"""The TT pass over a whole schedule (Compiled.linear_passes), before its kernels compile.

  1. Layouts. A buffer realized from a Tensor came with one (layout.default_layout, from its shape); the TT buffers the schedule
     allocates get place.assign's, chosen from every kernel that touches them. Each kernel's PARAMs then carry their buffer's
     layout, so a kernel compiles against the layouts it's called on, and they're part of its cache key.
  2. Copies. A tiled buffer isn't its elements in order, so a copy to or from one is a DMA of its stored bytes, tiled or untiled by
     a CPU kernel on the host side: tilize writes the padding as zeros and a bool as the bf16 1.0 / 0.0 TT stores it as."""
from types import SimpleNamespace
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.device import host_of
from dataclasses import replace
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp, layout_nbytes
from . import layout as L

def _is_tt(dev) -> bool: return isinstance(dev, str) and dev.split(":")[0] == "TT"
def _base(u: UOp) -> UOp: return u.storage_base
def _lay(u: UOp):
  b = _base(u)
  return b.arg.layout if b.op in (Ops.EXTERN, Ops.ALLOC, Ops.BUFFER, Ops.PARAM) else None
def _whole(u: UOp) -> bool: return u.op in (Ops.EXTERN, Ops.ALLOC, Ops.BUFFER)

def is_tt_kernel(c: UOp) -> bool:
  return c.op is Ops.CALL and c.src[0].op is Ops.SINK and isinstance(c.src[0].arg, KernelInfo) and \
    any(_is_tt(a.device) for a in c.src[1:] if a.addrspace is AddrSpace.GLOBAL)

def is_copy(c: UOp) -> bool: return c.op is Ops.CALL and c.src[0].op is Ops.STORE and len(c.src) == 3

# ---- 1. layouts ----

def assign_layouts(linear: UOp) -> UOp:
  from . import place, uir
  calls = [c for c in linear.src if is_tt_kernel(c)]
  if not calls: return linear
  cut = [(uir.from_tinygrad(c.src[0]), tuple(SimpleNamespace(buf_uop=_base(a)) for a in c.src[1:])) for c in calls]
  given = {}
  for c in calls:
    for a in c.src[1:]:
      if (t := _lay(a)) is not None:
        lay, pitch = L.of_tuple(t)
        given[_base(a)] = place.Place(pitch, _base(a).max_numel(), lay)
  pl = place.assign(cut, given)
  # the TT buffers the schedule allocates: the layout place chose (a dtype TT can't store keeps none, its kernels are refused)
  new = {b: b.replace(arg=replace(b.arg, layout=L.as_tuple(p.layout, p.pitch, b.dtype)))
         for b, p in pl.places.items() if b.op is Ops.ALLOC and b.arg.layout is None and _is_tt(b.device) and L.storage_dtype(b.dtype) is not None}
  if new: linear = linear.substitute(new, walk=True, name="tt layouts")
  # each kernel's PARAMs get the layout of the buffer bound to them
  out = []
  for c in linear.src:
    if is_tt_kernel(c):
      body = c.src[0]
      sub = {p: p.replace(arg=replace(p.arg, layout=t)) for p in body.toposort() if p.op is Ops.PARAM and p.addrspace is AddrSpace.GLOBAL
             and (t := _lay(c.src[1 + p.arg.slot])) != p.arg.layout}
      if sub: c = c.replace(src=(body.substitute(sub, walk=True), *c.src[1:]))
    out.append(c)
  return linear.replace(src=tuple(out))

# ---- 2. copies ----

def _stored(n: int, t) -> int: return layout_nbytes(n, dtypes.uint8, t) // t[3]

def _phys(i: UOp, t) -> UOp:
  """Element i's place in tiled storage."""
  r, c, p, _ = t
  row, col = i // p, i % p
  return ((row // r) * -(-p // c) + col // c) * (r * c) + (row % r) * c + col % c

def tilize_kernel(n: int, d, t, out_dev: str, in_dev: str) -> UOp:
  """out[stored] (TT storage format) <- in[n] (row-major): each stored element from its logical one, zeros in the padding."""
  r, c, p, _ = t
  sd, ns = L.storage_dtype(d), _stored(n, t)
  out, inp = UOp.param(0, sd, ns, device=out_dev), UOp.param(1, d, n, device=in_dev)
  q = UOp.range(ns, 0, AxisType.WEAK)
  tile, w = q // (r * c), q % (r * c)
  row, col = (tile // -(-p // c)) * r + w // c, (tile % -(-p // c)) * c + w % c
  i = row * p + col
  v = inp.index(i.valid((col < p) & (i < n))).load().cast(sd)
  return out.index(q).store(v).end(q).sink(arg=KernelInfo(f"tt_tilize_{n}"))

def untilize_kernel(n: int, d, t, out_dev: str, in_dev: str) -> UOp:
  """out[n] (row-major) <- in[stored]"""
  sd, ns = L.storage_dtype(d), _stored(n, t)
  out, inp = UOp.param(0, d, n, device=out_dev), UOp.param(1, sd, ns, device=in_dev)
  i = UOp.range(n, 0, AxisType.WEAK)
  v = inp.index(_phys(i, t)).load()
  return out.index(i).store(v.ne(0) if d == dtypes.bool else v.cast(d)).end(i).sink(arg=KernelInfo(f"tt_untilize_{n}"))

def raw_copy(dst: UOp, src: UOp, nbytes: int) -> UOp:
  """A copy of nbytes of storage: what the copy queue moves is the stored bytes, the copy's size is src's (HWQueue.copy)."""
  body = UOp.param(0, dtypes.uint8, nbytes, device=dst.device).store(UOp.param(1, dtypes.uint8, nbytes, device=src.device))
  return body.call(dst, src)

def rewrite_copy(c: UOp) -> list[UOp]:
  dst, src = c.src[1], c.src[2]
  td, ts = _lay(dst), _lay(src)
  if td is None and ts is None: return [c]
  if td is not None and ts is not None:
    if td != ts: raise NotImplementedError(f"a copy between TT buffers in different layouts {td} -> {ts}")
    if not (_whole(dst) and _whole(src)): raise NotImplementedError("a copy of part of a tiled buffer")
    return [raw_copy(dst, src, layout_nbytes(dst.max_numel(), dst.dtype, td))]
  tiled, plain, t = (dst, src, td) if td is not None else (src, dst, ts)
  if not _whole(tiled): raise NotImplementedError("a copy of part of a tiled buffer")
  n, d, host = tiled.max_numel(), tiled.dtype, host_of(tiled.device)
  stage = UOp.alloc((_stored(n, t),), L.storage_dtype(d), device=host)
  # the host side as a whole buffer on the host, where a CPU kernel can read or write it
  direct = _whole(plain) and plain.device == host and plain.dtype == d and plain.max_numel() == n
  flat = plain if direct else UOp.alloc((n,), d, device=host)
  if td is not None:   # into the TT buffer
    pre = [] if direct else [flat.store_call(plain)]
    return pre + [tilize_kernel(n, d, t, host, host).call(stage, flat), raw_copy(tiled, stage, layout_nbytes(n, d, t))]
  post = [] if direct else [plain.store_call(flat)]
  return [raw_copy(stage, tiled, layout_nbytes(n, d, t)), untilize_kernel(n, d, t, host, host).call(flat, stage)] + post

def rewrite_copies(linear: UOp) -> UOp:
  out: list[UOp] = []
  changed = False
  for c in linear.src:
    if is_copy(c) and (new := rewrite_copy(c)) != [c]: out += new; changed = True
    else: out.append(c)
  return linear.replace(src=tuple(out)) if changed else linear

def tt_linear_pass(linear: UOp) -> UOp:
  if linear.op is not Ops.LINEAR or not any(_is_tt(d) for u in linear.toposort() if u.op in (Ops.EXTERN, Ops.ALLOC, Ops.BUFFER)
                                            for d in ((u.device,) if isinstance(u.device, str) else ())): return linear
  return rewrite_copies(assign_layouts(linear))
