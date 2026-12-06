"""2D tiled device storage via standard movement ops + don't-care padding (TPU/Blackhole style).

A device with `Compiled.tile_shape = (tr, tc)` stores every tensor of logical shape `(*B, H, W)` in a normal flat
tinygrad buffer of physical shape `(*B, ceil(H/r), ceil(W/tc), r, tc)` (with `r = 1` when `H == 1` to avoid 8x bloat on
single-row decode tensors, and dense `(ceil(N/(tr*tc)), tr, tc)` for 1D vectors with `N > tc`).

Because the buffer's physical size IS `prod(phys_shape)`, `memory_plan_rewrite`, `HWQueue.copy`, `TinyJit`, and
`ParamArg` need zero layout metadata. Tiling and untiling are plain `RESHAPE`/`PERMUTE`/`SHRINK`/`PAD` movement ops:
  - reading a tiled buffer:  `untile(phys, logical_shape, ts)` (permute -> reshape -> shrink)
  - writing a tiled buffer:  `tile_val(val, ts)`               (pad_undef -> reshape -> permute)

In `prepare_rangeify`, `pad_undef` (padding with `Invalid`, meaning "don't care") pushes through elementwise ops,
broadcasts, permutes, and non-reduced axes of `REDUCE`, canceling the `SHRINK` of tiled inputs:
  - elementwise / broadcast / cast / stores: zero masks, identical code to tile-aligned shapes
  - reductions & matmul K-tails: masked with `identity_element` only on the reduced tail right before `REDUCE`
"""
from __future__ import annotations
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import all_int, argsort, ceildiv, prod
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UOp, UPat, graph_rewrite, identity_element, sint
from tinygrad.uop.movement import mop_cleanup

def dev_tile_shape(dev:str|tuple[str, ...]|None) -> tuple[int, int]|None:
  if dev is None: return None
  d = dev[0] if isinstance(dev, tuple) else dev
  if not isinstance(d, str): return None
  from tinygrad.device import Device
  return Device.get_class(d).tile_shape

def tiled_dims(shape:tuple[sint, ...], ts:tuple[int, int]) -> tuple[tuple[int, ...], tuple[int, ...]]|None:
  """Returns `(padded_logical_shape, phys_tiled_shape)` for a concrete non-empty tensor shape, or None if untiled."""
  if not shape or not all_int(shape) or 0 in shape: return None
  tr, tc = ts
  if len(shape) == 1:
    n = int(shape[0])
    if n <= tc: return (tc,), (tc,)
    nt = ceildiv(n, tr * tc)
    return (nt * tr * tc,), (nt, tr, tc)
  *b, h, w = (int(x) for x in shape)
  r = 1 if h == 1 else tr
  rt, ct = ceildiv(h, r), ceildiv(w, tc)
  return (*b, rt * r, ct * tc), (*b, rt, ct, r, tc)

def _tile_perm(nb:int) -> tuple[int, ...]: return (*range(nb), nb, nb + 2, nb + 1, nb + 3)

def pad_undef(x:UOp, padded:tuple[sint, ...]) -> UOp:
  """Pad `x` on the right to `padded` with `Invalid` ("don't care" tile padding)."""
  if x.shape == padded: return x
  return x.const_like(True, dtypes.bool).pad_to(padded).where(x.pad_to(padded), UOp.invalid())

def is_pad_undef(u:UOp) -> bool:
  return u.op is Ops.WHERE and u.src[2].base.is_invalid and u.src[1].op is Ops.PAD and u.src[0].op is Ops.PAD \
    and u.src[0].src[0].base.op is Ops.CONST and u.src[0].src[0].base.arg is True and u.src[0].marg == u.src[1].marg

def untile(phys:UOp, shape:tuple[int, ...], ts:tuple[int, int]) -> UOp:
  """Logical view of shape `shape` over a physical tiled buffer `phys` of shape `tiled_dims(shape, ts)[1]`."""
  if (td := tiled_dims(shape, ts)) is None: return phys
  padded, pshape = td
  assert phys.shape == pshape, f"untile shape mismatch: phys {phys.shape} != expected {pshape} for logical {shape}"
  if len(shape) == 1:
    flat = phys if len(pshape) == 1 else phys.reshape(padded)
    return flat.shrink_to(shape)
  perm = _tile_perm(len(shape) - 2)
  return phys.permute(perm).reshape(padded).shrink_to(shape)

def tile_val(val:UOp, ts:tuple[int, int]) -> UOp:
  """Tile a logical value `val` into physical tiled shape `tiled_dims(val.shape, ts)[1]` using don't-care padding."""
  if (td := tiled_dims(val.shape, ts)) is None: return val
  padded, pshape = td
  v = pad_undef(val, padded)
  if len(val.shape) == 1: return v if len(pshape) == 1 else v.reshape(pshape)
  nb = len(val.shape) - 2
  *b, rt, ct, r, tc = pshape
  return v.reshape((*b, rt, r, ct, tc)).permute(_tile_perm(nb))

def unwrap_tiled_view(u:UOp, after_ok:bool=False) -> tuple[UOp, tuple[int, ...], tuple[int, int]]|None:
  """If `u` is `untile(buf, shape, ts)` over storage `buf` on a tiled device, return `(buf, shape, ts)`."""
  if after_ok and u.op is Ops.AFTER: u = u.src[0]
  if (ts := dev_tile_shape(u.device)) is None or not all_int(u.shape) or (td := tiled_dims(u.shape, ts)) is None: return None
  shape = tuple(int(s) for s in u.shape)
  padded, pshape = td
  cur = u
  if cur.op is Ops.SHRINK:
    if cur.marg != tuple((0, s) for s in shape) or cur.src[0].shape != padded: return None
    cur = cur.src[0]
  elif cur.shape != padded: return None
  if len(shape) == 1:
    if cur.has_buffer_identity(after_ok=after_ok): return cur.reshape(pshape), shape, ts
    if len(pshape) > 1 and cur.op is Ops.RESHAPE and cur.src[0].shape == pshape and cur.src[0].has_buffer_identity(after_ok=after_ok):
      return cur.src[0], shape, ts
    return None
  else:
    if cur.op is not Ops.RESHAPE: return None
    cur = cur.src[0]
    if cur.op is not Ops.PERMUTE or cur.marg != _tile_perm(len(shape) - 2) or cur.src[0].shape != pshape: return None
    cur = cur.src[0]
  if cur.has_buffer_identity(after_ok=after_ok): return cur, shape, ts
  return None

def is_tiled_buf(u:UOp, after_ok:bool=False) -> bool: return unwrap_tiled_view(u, after_ok=after_ok) is not None

# **** pre-rangeify rewrites ****

# Safe elementwise ops where computing on undefined padding lanes never traps (avoid int div/mod by 0 on CPU).
_SAFE_PAD_ALU = GroupOp.ALU - {Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD}

def _pad_operand(s:UOp, S:tuple[sint, ...]) -> UOp:
  nleft = len(S) - len(s.shape)
  return pad_undef(s, tuple(1 if ds == 1 else S[nleft + i] for i, ds in enumerate(s.shape)))

def _push_pad_undef(w:UOp) -> UOp|None:
  if not is_pad_undef(w): return None
  p = w.src[1]
  x, S = p.src[0], p.shape
  # Only right-padding (offset 0 on every axis)
  if any(o != 0 for o, _ in p.marg): return None
  # 0. Merge nested pad_undef(pad_undef(y, S1), S2) -> pad_undef(y, S2)
  if is_pad_undef(x) and all(o == 0 for o, _ in x.src[1].marg):
    return pad_undef(x.src[1].src[0], S)
  # 1. Cancel or widen SHRINK starting at 0 into available pre-shrink storage
  if x.op is Ops.SHRINK and all_int(x.src[0].shape):
    src = x.src[0]
    if any(S[i] > x.shape[i] and x.marg[i][0] == 0 and x.shape[i] < src.shape[i] for i in range(len(S))):
      new_shrink = tuple((0, min(int(ns), int(full))) if (ns > sz and o == 0 and sz < full) else (o, sz)
                         for (o, sz), ns, full in zip(x.marg, S, src.shape))
      shrunk = src._mop(Ops.SHRINK, new_shrink)
      return pad_undef(shrunk, S) if shrunk.shape != S else shrunk
  # 2. Push through EXPAND (leading axes are broadcast, pad only the unexpanded suffix)
  if x.op is Ops.EXPAND:
    nlead = len(x.marg)
    return pad_undef(x.src[0], S[nlead:])._mop(Ops.EXPAND, S[:nlead])
  # 3. Push through PERMUTE
  if x.op is Ops.PERMUTE:
    inv = argsort(x.marg)
    return pad_undef(x.src[0], tuple(S[i] for i in inv)).permute(x.marg)
  # 4. Push through squeeze/unsqueeze RESHAPE (only adding/removing size-1 dims, padded dims stay 1-to-1)
  if x.op is Ops.RESHAPE and all_int(x.src[0].shape) and all_int(x.shape):
    in_nz = [(i, s) for i, s in enumerate(x.src[0].shape) if s != 1]
    out_nz = [(i, s) for i, s in enumerate(x.shape) if s != 1]
    if [s for _, s in in_nz] == [s for _, s in out_nz] and all(S[i] == 1 for i, s in enumerate(x.shape) if s == 1):
      in_S = list(x.src[0].shape)
      for (ii, _), (oi, _) in zip(in_nz, out_nz): in_S[ii] = S[oi]
      return pad_undef(x.src[0], tuple(in_S)).reshape(S)
  # 5. Push through safe elementwise ALU and CAST/BITCAST (same-width)
  if x.op in _SAFE_PAD_ALU or x.op is Ops.CAST or (x.op is Ops.BITCAST and x.dtype.itemsize == x.src[0].dtype.itemsize):
    padded = x.replace(src=tuple(_pad_operand(s, S) for s in x.src))
    return padded if padded.shape == S else None
  # 6. Push through non-reduced axes of REDUCE
  if x.op is Ops.REDUCE and x.arg[1] > 0:
    n = x.arg[1]
    return x.replace(src=(pad_undef(x.src[0], x.src[0].shape[:n] + S), *x.src[1:]))
  return None

def _drop_pad_undef(w:UOp) -> UOp|None:
  return w.src[1] if is_pad_undef(w) else None

def _commute_copy_untile(c:UOp) -> UOp|None:
  # COPY(untile(buf_tt), untiled_dev) -> untile(COPY(buf_tt, untiled_dev))
  if (info := unwrap_tiled_view(c.src[0], after_ok=True)) is None: return None
  buf, shape, ts = info
  if dev_tile_shape(c.arg) == ts:
    # Same tiling on both devices: copy raw tiled bytes, then untile on target
    return untile(c.replace(src=(buf, *c.src[1:])), shape, ts)
  if dev_tile_shape(c.arg) is None:
    return untile(c.replace(src=(buf, *c.src[1:])), shape, ts)
  return None

def _commute_store_untile(dst:UOp, val:UOp) -> UOp|None:
  # STORE(untile(buf_tt), val) -> STORE(buf_tt, tile_val(val))
  if (info := unwrap_tiled_view(dst, after_ok=False)) is None: return None
  buf, _, ts = info
  return buf.store(tile_val(val, ts))

def _can_compute(dev:str|tuple[str, ...]|None) -> bool:
  if not isinstance(dev, str): return False
  from tinygrad.device import Device
  return bool(Device.get_class(dev).renderers)

def _commute_tile_copy(dst:UOp, val:UOp) -> UOp|None:
  # When storing tile_val(COPY(x_untiled, tt)) into a tiled buffer, run tile_val on source device (or host for NPY/DISK) so COPY is a raw DMA.
  if (ts := dev_tile_shape(dst.device)) is None or not dst.has_buffer_identity(after_ok=False): return None
  copies = [u for u in val.toposort(gate=lambda u: u.op is not Ops.COPY) if u.op is Ops.COPY and u.arg == dst.device]
  if len(copies) != 1: return None
  cpy = copies[0]
  if any(u.op not in (GroupOp.Movement | {Ops.WHERE, Ops.CONST, Ops.COPY}) for u in val.toposort(gate=lambda u: u is not cpy)):
    return None
  src = cpy.src[0]
  if dev_tile_shape(src.device) is not None or src.device is None: return None
  if not _can_compute(src.device):
    from tinygrad.device import host_of
    host = host_of(dst.device) if isinstance(dst.device, str) else "CPU"
    if dev_tile_shape(host) is not None or not _can_compute(host): return None
    src = src.copy_to_device(host)
  val_on_src = val.substitute({cpy: src}, walk=True)
  return dst.store(cpy.replace(src=(val_on_src, *cpy.src[1:])))

def _pad_reduce_axes(red:UOp) -> UOp|None:
  """TPU EMITTER.md rule 3 & 4: pad reduced axes that read a shrunk tiled buffer up to tile multiples,
  masking with `identity_element` right before REDUCE (or 0 on both factors of a contraction)."""
  op, n = red.arg
  if n == 0 or (ts := dev_tile_shape(red.device)) is None: return None
  src = red.src[0]
  if not all_int(src.shape): return None
  tr, tc = ts
  # Find which reduced axes can cancel a SHRINK if padded to a multiple of tr or tc
  # Check candidate steps: prefer tc (columns), then tr (rows)
  target = list(src.shape[:n])
  changed = False
  for i in range(n):
    d = int(src.shape[i])
    if d <= 1: continue
    for step in (tc, tr) if tc != tr else (tc,):
      if d % step == 0: continue
      cand = ceildiv(d, step) * step
      # Test whether pad_undef on just axis i cancels at least one SHRINK inside src
      test_shape = src.shape[:i] + (cand,) + src.shape[i + 1:]
      pushed = graph_rewrite(pad_undef(src, test_shape), pm_push_pad_undef + mop_cleanup, name="tile probe reduce")
      if not is_pad_undef(pushed) and sum(1 for u in pushed.toposort() if u.op is Ops.SHRINK) < sum(1 for u in src.toposort() if u.op is Ops.SHRINK):
        target[i] = cand; changed = True; break
  if not changed: return None
  padded_shape = tuple(target) + src.shape[n:]
  mask = src.const_like(True, dtypes.bool).pad_to(padded_shape)
  # Contraction (sum of product): mask BOTH operands with 0 so 0 * NaN cannot produce NaN
  if op is Ops.ADD and src.op is Ops.MUL:
    a, b = src.src
    pa = mask.where(_pad_operand(a, padded_shape), UOp.const(0, a.dtype))
    pb = mask.where(_pad_operand(b, padded_shape), UOp.const(0, b.dtype))
    return red.replace(src=(pa * pb, *red.src[1:]))
  ident = identity_element(op, src.dtype)
  p_src = mask.where(pad_undef(src, padded_shape), UOp.const(ident, src.dtype))
  return red.replace(src=(p_src, *red.src[1:]))

pm_tile_io = PatternMatcher([
  (UPat(Ops.COPY, name="c"), _commute_copy_untile),
  (UPat(Ops.STORE, src=(UPat.var("dst"), UPat.var("val"))), _commute_store_untile),
  (UPat(Ops.STORE, src=(UPat.var("dst"), UPat.var("val"))), _commute_tile_copy),
])

pm_push_pad_undef = PatternMatcher([
  (UPat(Ops.WHERE, name="w"), _push_pad_undef),
])

pm_drop_pad_undef = PatternMatcher([
  (UPat(Ops.WHERE, name="w"), _drop_pad_undef),
])

pm_pad_reduce = PatternMatcher([
  (UPat(Ops.REDUCE, name="red"), _pad_reduce_axes),
])

def _stage_intermediate_reduces(sink:UOp) -> UOp:
  """On tiled devices, stage any REDUCE whose output feeds another REDUCE or a shape-changing consumer, so both
  producer and consumer get tiled physical storage before pad_undef cancellation runs."""
  topo = sink.toposort()
  consumers: dict[UOp, list[UOp]] = {u: [] for u in topo}
  for u in topo:
    for s in u.src:
      if s in consumers: consumers[s].append(u)
  # Walk backwards from REDUCEs to mark upstream REDUCEs that will become kernel boundaries anyway
  in_reduce: set[UOp] = set()
  for u in topo:
    if u.op is Ops.REDUCE:
      stack = [u.src[0]]
      while stack:
        n = stack.pop()
        if n in in_reduce: continue
        in_reduce.add(n)
        if n.op not in (GroupOp.Defines | {Ops.STAGE, Ops.AFTER}): stack.extend(n.src)
  memo: dict[UOp, UOp] = {}
  for u in topo:
    nu = u.replace(src=tuple(memo.get(s, s) for s in u.src)) if u.src else u
    if u.op is Ops.REDUCE and u in in_reduce and (ts := dev_tile_shape(u.device)) is not None and all_int(u.shape) and tiled_dims(u.shape, ts) is not None:
      nu = nu.contiguous()
    memo[u] = nu
  return memo[sink]

def has_tiled_device(u:UOp) -> bool:
  return any(dev_tile_shape(x.device) is not None for x in u.toposort())

def tile_pass_pre(sink:UOp) -> UOp:
  """Runs in `prepare_rangeify` before `earliest_rewrites`: commutes COPY/STORE across untile, stages intermediate reduces."""
  if not has_tiled_device(sink): return sink
  sink = graph_rewrite(sink, pm_tile_io + mop_cleanup, name="tile io")
  return _stage_intermediate_reduces(sink)

def bind_tiled_kernel_args(call:UOp):
  args, subs = list(call.src[1:]), {}
  for p in call.body.toposort():
    if p.op is not Ops.PARAM or p.addrspace is not AddrSpace.GLOBAL: continue
    arg = args[p.arg.slot]
    base = arg.base
    if base is arg or dev_tile_shape(arg.device) is None or not base.has_buffer_identity(after_ok=True): continue
    # Pass the physical storage to the worker. Index the logical view in the kernel,
    # including when this parameter is an output and must alias its caller's storage.
    param = UOp.param(p.arg.slot, p.dtype, base.numel(), device=p.device)
    subs[p] = arg.substitute({base:param.reshape(base.shape)}).reshape(p.shape)
    args[p.arg.slot] = base
  return call.replace(src=(call.body.substitute(subs, walk=True), *args)) if subs else None

pm_tile_call = PatternMatcher([(UPat(Ops.CALL, src=(UPat(Ops.SINK),), allow_any_len=True, name="call"), bind_tiled_kernel_args)])

def tile_pass_post(sink:UOp) -> UOp:
  """Runs in `prepare_rangeify` after `earliest_rewrites`: pushes `pad_undef` to cancel tiled shrinks, masks reduce tails."""
  if not has_tiled_device(sink): return sink
  sink = graph_rewrite(sink, pm_push_pad_undef + mop_cleanup, name="push pad_undef")
  sink = graph_rewrite(sink, pm_pad_reduce, name="pad reduce axes")
  sink = graph_rewrite(sink, pm_push_pad_undef + mop_cleanup, name="push pad_undef post reduce")
  return graph_rewrite(sink, pm_drop_pad_undef + pm_tile_call + mop_cleanup, name="drop remaining pad_undef")
