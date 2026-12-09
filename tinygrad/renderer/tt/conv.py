"""TT lowering of tagged conv CALLs (see OpMixin._conv2d_tagged): every conv, forward and backward, becomes
  data movement (im2col / col2im) + one plain 2D (or grouped) matmul on tiles.

  conv2d    : y[n,co,oy,ox] = W2d[co,K] . col[(n,oy,ox),K]                 col = im2col(x)
  conv2d_dx : dx            = col2im( g2d[(n,oy,ox),co] @ W2d[co,K] )      col2im = vjp of im2col (sums overlapping windows)
  conv2d_dw : dW2d[co,K]    = g2d[(n,oy,ox),co].T @ col[(n,oy,ox),K]

`.contiguous()` is the kernel boundary: col / W2d / g2d are materialized in their own (r,16) tiles so every matmul reads
whole tiles, and the window indexing lives only in the im2col/col2im data-movement kernels.
"""
from __future__ import annotations
from dataclasses import replace
from tinygrad.helpers import prod, resolve_pool_pads
from tinygrad.uop.ops import UOp, Ops
from tinygrad.mixin.gradient import compute_gradient

def _im2col(x:UOp, HW:tuple[int, ...], groups:int, stride, dilation, padding) -> UOp:
  """x (bs, groups*cin, *spatial) -> col (groups, bs, prod(out), cin*prod(HW)): one image's output pixels per matrix (so no tile
  row straddles two images), cols are the (cin, *HW) taps."""
  bs, cin, n_sp = x.shape[0], x.shape[1] // groups, len(HW)
  pads = resolve_pool_pads(padding, n_sp)
  if all(k == 1 for k in HW) and all(p == 0 for p in pads) and all(s == 1 for s in (stride if isinstance(stride, tuple) else (stride,))):
    p = x.reshape(bs, groups, cin, *x.shape[2:], *HW)                                       # 1x1: no window, just a transpose
  else: p = x.pad(pads)._pool(HW, stride, dilation).reshape(bs, groups, cin, *_out_spatial(x, HW, stride, dilation, padding), *HW)
  oyx = p.shape[3:3+n_sp]
  return _padk(p.permute(1, 0, *range(3, 3+n_sp), 2, *range(3+n_sp, 3+2*n_sp)).reshape(groups, bs, prod(oyx), cin*prod(HW)))

def _padk(m:UOp) -> UOp:
  """zero-pad a K narrower than one tile (e.g. C_in=1, 3x3 -> K=9) to 16, so (.., P, K) stays a matrix instead of merging into rows"""
  return m if m.shape[-1] >= 16 else m.pad(((0, 0),)*(m.ndim-1) + ((0, 16 - m.shape[-1]),))

def _out_spatial(x:UOp, HW, stride, dilation, padding) -> tuple[int, ...]:
  return x.pad(resolve_pool_pads(padding, len(HW)))._pool(HW, stride, dilation).shape[2:2+len(HW)]

def _g4d(g:UOp, groups:int) -> UOp:
  """g (bs, cout, *oyx) -> (groups, bs, prod(oyx), cout/groups)"""
  bs, cout, oyx = g.shape[0], g.shape[1], g.shape[2:]
  g = g.reshape(bs, groups, cout // groups, *oyx)
  return g.permute(1, 0, *range(3, 3+len(oyx)), 2).reshape(groups, bs, prod(oyx), cout // groups)

def _w4d(w:UOp, groups:int) -> UOp:
  """(groups, 1, rcout, K) materialized: free when w is a plain weight buffer (stored (Cout, Cin*kh*kw)), a relayout for views
  (e.g. conv_transpose2d's flipped weight)"""
  return _padk(w.reshape(groups, 1, w.shape[0] // groups, prod(w.shape[1:]))).contiguous()

def conv_fwd(tag, x:UOp, w:UOp) -> UOp:
  groups, stride, dilation, padding = tag[1:5]
  HW, cout, bs = w.shape[2:], w.shape[0], x.shape[0]
  col = _im2col(x, HW, groups, stride, dilation, padding).contiguous()
  out = col.matmul(_w4d(w, groups).transpose(-1, -2)).contiguous()                     # (groups, bs, P, rcout)
  oyx = _out_spatial(x, HW, stride, dilation, padding)
  return out.permute(1, 0, 3, 2).reshape(bs, cout, *oyx)

def conv_dx(tag, g:UOp, w:UOp) -> UOp:
  groups, stride, dilation, padding, xshape = tag[1:6]
  dcol = _g4d(g, groups).contiguous().matmul(_w4d(w, groups)).contiguous()                # (groups, bs, P, Kpad)
  X = UOp.placeholder(xshape, w.dtype, 1 << 20)
  col = _im2col(X, w.shape[2:], groups, stride, dilation, padding)                          # vjp drops the zero K padding
  return compute_gradient(col, dcol.cast(col.dtype), {X})[X]

def conv_dw(tag, x:UOp, g:UOp) -> UOp:
  groups, stride, dilation, padding, wshape = tag[1:6]
  col = _im2col(x, wshape[2:], groups, stride, dilation, padding).contiguous()             # (groups, bs, P, K)
  dw = (_g4d(g, groups).contiguous().transpose(-1, -2).matmul(col)).sum(1)                  # sum images: (groups, rcout, Kpad)
  return dw[..., :prod(wshape[1:])].reshape(wshape)

LOWERINGS = {"conv2d": conv_fwd, "conv2d_dx": conv_dx, "conv2d_dw": conv_dw}

def tt_lower_call(c:UOp) -> UOp|None:
  if (fn := LOWERINGS.get(c.arg.tag[0])) is None: return None
  (store,) = c.body.src
  out_slot = store.src[0].unsharded_base.arg.slot
  params = {p.arg.slot: p for p in c.body.toposort() if p.op is Ops.PARAM and p.arg.slot >= 0 and p.arg.slot != out_slot}
  ins = [params[i].view_as(c.src[1+i].shape) for i in sorted(params)]
  val = fn(c.arg.tag, *ins).cast(store.src[1].dtype)
  return c.replace(src=(c.body.replace(src=(store.replace(src=(store.src[0], val)),)),) + c.src[1:], arg=replace(c.arg, tag=None))
