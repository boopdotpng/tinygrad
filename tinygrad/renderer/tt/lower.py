"""Choose face axes from storage, then place tile values in L1, SrcA/SrcB and Dst."""
from __future__ import annotations
import functools, itertools, operator
from math import prod
from dataclasses import dataclass
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.simplify import merge_ranges, pm_flatten_range
from tinygrad.codegen.tile import lower_tiled_params
from tinygrad.renderer.tt.ops import const_arg, contiguous
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, StageOpts, UOp, UPat, graph_rewrite, identity_element
from tinygrad.uop.symbolic import sym

def drop_lane_gates(ctx:tuple[set[int], set[UOp]], idx:UOp):
  # A padded lane of tiled storage is padding of the output too, unless a reduction reads it: there the gate stays (and
  # PADTO's identity select on the REDUCE with it). Every other in-tile gate never guards memory, which holds whole tiles,
  # so only tile-level clauses are left, and those gate the whole step.
  tiled, reduced = ctx
  if idx.src[0].op is not Ops.PARAM or idx.src[0].arg.slot not in tiled or (off:=idx.src[1]).op is not Ops.WHERE: return None
  def needed(c:UOp) -> bool: return not any(r.axis_type is AxisType.UPCAST for r in c.ranges) or any(r in reduced for r in c.ranges)
  keep = [c for c in off.get_valid().split_uop(Ops.AND) if needed(c)]
  valid = functools.reduce(operator.and_, keep) if keep else None
  return idx.replace(src=(idx.src[0], off.get_idx() if valid is None else off.get_idx().valid(valid), *idx.src[2:]))

pm_tile_storage = pm_flatten_range+PatternMatcher([(UPat(Ops.INDEX, name="idx"), drop_lane_gates),
  (UPat(Ops.RANGE, src=(UPat(Ops.CONST, arg=1),), name="r"), lambda r: r.const_like(0))])
pm_merge_tiles = PatternMatcher([(UPat(Ops.SINK, name="u"), lambda u: merge_ranges(u, lambda a,b: a.axis_type is AxisType.WEAK))])

def view_dims(sink:UOp) -> dict[UOp, list[frozenset[int]]]:
  """For every range, which view dims of each tiled access it addresses."""
  dims: dict[UOp, list[frozenset[int]]] = {}
  idxs = [u for u in sink.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and u.src[0].arg.tile is not None]
  rngs = [r for r in sink.toposort() if r.op is Ops.RANGE]
  for idx in idxs:
    coords = idx.src[0].arg.tile.logical_to_view_coords(idx.src[1].get_idx())
    for r in rngs: dims.setdefault(r, []).append(frozenset(i for i,c in enumerate(coords) if r in c.simplify().ranges))
  return dims

def merge_view_dims(u:UOp):
  # ranges that together make one view dim of every tiled access (a W narrower than a tile, stored as H*W) become one range
  dims = view_dims(u)
  return merge_ranges(u, lambda a,b: dims.get(a) == dims.get(b) and any(dims.get(a, [])))

def split_flat(u:UOp):
  # a kernel whose (contiguous) accesses all merged into one flat range walks the stored view's dims: split it back into them
  for st in (x for x in u.toposort() if x.op is Ops.STORE and x.src[0].op is Ops.INDEX and x.src[0].src[0].op is Ops.PARAM):
    if (tl:=st.src[0].src[0].arg.tile) is None: continue
    coords = [c.simplify() for c in tl.logical_to_view_coords(st.src[0].src[1].get_idx())]
    if all(c.op is Ops.RANGE or c.op is Ops.CONST for c in coords): continue
    rngs = {r for c in coords for r in c.ranges}
    if len(rngs) != 1 or int((r:=rngs.pop()).vmax)+1 != prod(tl.view_shape): continue
    ids = itertools.count(max(x.arg[-1] for x in u.toposort() if x.op is Ops.RANGE)+1)
    flat = r.const_like(0)
    for n in tl.view_shape: flat = flat*n + (UOp.range(n, next(ids), r.axis_type, dtype=r.dtype) if n > 1 else r.const_like(0))
    return graph_rewrite(u.substitute({r:flat}), sym+pm_flatten_range, name="TT split flat range")
  return None

pm_merge_view = PatternMatcher([(UPat(Ops.SINK, name="u"), split_flat), (UPat(Ops.SINK, name="u"), merge_view_dims)])

def tile_lanes(sink, ren) -> Scheduler:
  """Deterministic preprocessing, not a search choice: the storage fixes the tile lanes (PADTO + SPLIT -> UPCAST), whole-tile
  storage drops the in-tile gates no reduction needs, and the parallel tile axes merge into one tile index t wherever
  their addresses allow. Search and replay (`opts_to_apply`) start from these ranges."""
  sink = graph_rewrite(sink, pm_merge_view, name="TT view dims")
  # Recover the physical coordinates while the ranges still have their logical bounds. Thus r*w+c
  # unravels to (r,c) even when PADTO will extend the range of c past the logical row.
  choices = {}
  stores = [st.src[0] for st in sink.toposort() if st.op is Ops.STORE]
  reductions = {r for u in sink.toposort() if u.op is Ops.REDUCE for r in u.src[1:]}
  for idx in (*stores, *(i for i in sink.toposort() if i.op is Ops.INDEX and i not in stores)):
    if idx.src[0].op is not Ops.PARAM or (tl:=idx.src[0].arg.tile) is None: continue
    for coord, width in zip(tl.logical_to_view_coords(idx.src[1].get_idx())[-2:], tl.tile):
      r = coord.simplify()
      if r.op is Ops.RANGE and width > 1 and (idx in stores or r in reductions): choices.setdefault(r, width)
  tiled = {u.arg.slot for u in sink.toposort() if u.op is Ops.PARAM and u.arg.tile is not None}
  sched = Scheduler(graph_rewrite(lower_tiled_params(sink), sym, name="TT physical storage"), ren)
  for rng, width in choices.items():
    if rng not in sched.rngs: continue
    # a lane spans the whole stored tile: PADTO doubles toward its width (each PADTO may at most quadruple an axis)
    while (n:=int(rng.vmax)+1) % width: rng = sched.apply_opt(Opt(OptOps.PADTO, sched.rngs.index(rng), min(width, 1 << n.bit_length())), append_opt=False)
    sched.apply_opt(Opt(OptOps.SPLIT, sched.rngs.index(rng), (width, AxisType.UPCAST)), append_opt=False)
  ast = graph_rewrite(sched.ast, pm_tile_storage, ctx=(tiled, sched.reduce_ranges), name="TT whole tiles")
  return Scheduler(graph_rewrite(ast, pm_merge_tiles, name="TT tile index"), ren)

def schedule_tiles(sink, ren):
  sched = tile_lanes(sink, ren)
  if sched.ast.arg.opts_to_apply is not None:
    for opt in sched.ast.arg.opts_to_apply: sched.apply_opt(opt)
  else:
    # Deal the T tiles of each parallel axis round-robin over P = min(T, cores left) cores: t = core + P*i. PADTO makes T a
    # multiple of P, and the padded iterations are a tile-level gate every role skips. The axes split until the grid is
    # full; the core index is their row-major combination (`grid_axes`).
    workers = ren.target.get("workers", 1)
    for rng in sorted((sched.rngs[i] for i in sched.axes_of(AxisType.WEAK, reduce=False)), key=lambda r:-int(r.vmax)):
      T, P = int(rng.vmax)+1, min(int(rng.vmax)+1, workers)
      if P < 2: break
      if T % P: rng = sched.apply_opt(Opt(OptOps.PADTO, sched.rngs.index(rng), P))
      sched.apply_opt(Opt(OptOps.SPLIT, sched.rngs.index(rng), (P, AxisType.GLOBAL)))
      workers //= P
    for rng in [r for r in sched.rngs if r.axis_type is AxisType.WEAK]:
      sched.apply_opt(Opt(OptOps.SPLIT, sched.rngs.index(rng), (0, AxisType.LOOP)))
  return graph_rewrite(sched.get_optimized_ast(), sym+pm_flatten_range, name="TT scheduled faces")

@dataclass(frozen=True)
class TileStage(StageOpts):
  engine: str = ""
  # SrcA/SrcB are consumed by the FPU op that reads them (its dvalid clears), so a source register stage belongs to exactly
  # one consumer: the key of the op it feeds keeps hash-consing from merging two unpacks of the same tile into one
  consumer: bytes = b""
  # how a SrcB operand with fewer lanes than its FPU op is read (ELW SrcB broadcast, see `read_mode`)
  bcast: str = ""
  transpose: bool = False   # a SrcA unpack transposes the tile (unpacker 0 only)

def lanes(u:UOp):
  return tuple(sorted((r for r in u.ranges if r.axis_type is AxisType.UPCAST), key=lambda r:r.axis_id))

def storage_lanes(idx):
  off = idx.src[1].get_idx()
  def stride(r):
    at = lambda v: off.substitute({r:r.const_like(v)})
    delta, span = (at(1)-at(0)).simplify(), (at(int(r.vmax))-at(0)).simplify()
    if delta.vmin != delta.vmax or span.vmin != span.vmax or span.vmin != delta.vmin*int(r.vmax):
      raise KernelOptError("TT non-affine in-tile coordinate")
    return int(delta.vmin)
  return tuple(sorted(lanes(idx), key=stride, reverse=True))

def stage(v, engine, axes, consumer=b"", bcast="", transpose=False):
  space = AddrSpace.LOCAL if engine in ("read", "pack") else AddrSpace.REG
  return v.stage(*axes, arg=TileStage(None,space,engine=engine,consumer=consumer,bcast=bcast,transpose=transpose)).index(*axes)

def is_stage(x): return x.op is Ops.INDEX and x.src[0].op is Ops.STAGE

def source(x, port, axes, consumer=b"", bcast=""):
  if x.op is Ops.INDEX and x.src[0].op is Ops.PARAM:
    mem = stage(x, "read", axes)
  elif is_stage(x):
    mem = stage(x, "pack", axes)
  else: return None
  return stage(mem, port, axes, consumer, bcast)

def layout(v): return v.src[1:] if is_stage(v) else storage_lanes(v)

def lane_stride(v, r) -> int:
  """The storage stride of lane `r` in the tile operand `v` reads (a staged value's lanes are packed row-major)."""
  if is_stage(v): return prod(int(a.vmax)+1 for a in v.src[1+v.src[1:].index(r)+1:])
  off = v.src[1].get_idx()
  return int((off.substitute({r:r.const_like(1)})-off.substitute({r:r.const_like(0)})).simplify().vmin)

def read_mode(v, axes) -> str|None:
  """How an operand with lanes `layout(v)` is read by a tile op over `axes` (row-major (row, col) lanes): whole tile (""),
  row broadcast (a contiguous row of the column lane), column broadcast (a contiguous row vector, one datum per row lane:
  transposed into a column by TRNSPSRCB), or scalar. None if it is none of these."""
  lanes = layout(v)
  if lanes == axes: return ""
  if lanes == (): return "scalar"
  if len(lanes) == 1 and lane_stride(v, lanes[0]) == 1:
    if lanes[0] == axes[-1]: return "row"
    if len(axes) == 2 and lanes[0] == axes[0]: return "col"
  return None

FLOATS = (dtypes.float, dtypes.half, dtypes.bfloat16)  # the formats SrcA/SrcB hold

def is_read(v): return v.op is Ops.INDEX and v.src[0].op is Ops.PARAM

def transposed(v:UOp, axes) -> bool:
  try: return len(axes) == 2 and layout(v) == axes[::-1]
  except KernelOptError: return False

def broadcast_mode(v:UOp, axes) -> str|None:
  try: return read_mode(v, axes)
  except KernelOptError: return None

def place_elw(x:UOp) -> UOp|None:
  """An FPU ELW op: ADD/SUB/MUL of two float tiles read from memory. The operand with every lane goes to SrcA; the other
  is read by SrcB, broadcast if it has fewer lanes (SrcB is the only port that broadcasts: a - b with a broadcast is
  -(b - a), the negation an SFPU epilogue on the Dst result)."""
  if x.op not in (Ops.ADD, Ops.SUB, Ops.MUL) or x.dtype not in FLOATS: return None
  a, b = x.src
  if not (is_read(a) and is_read(b)): return None
  if (swap:=len(layout(a)) < len(layout(b))): a, b = b, a
  axes = layout(a)
  if (mode:=read_mode(b, axes)) is None: return None
  out = stage(x.replace(src=(source(a,"srca",axes,x.key),source(b,"srcb",layout(b),x.key,mode))), "elw", axes)
  return -out if swap and x.op is Ops.SUB else out

pm_sub = PatternMatcher([(UPat.var("a")+(UPat.var("b")*UPat.cvar("c")), lambda a,b,c: a.alu(Ops.SUB,b) if c.val == -1 else None)])

def replace_leaves(v:UOp, subs:dict[UOp, UOp]) -> UOp:
  """Substitute the leaves of an ALU DAG, never descending into a tile read or a reduction."""
  @functools.cache
  def go(u:UOp) -> UOp:
    if u in subs: return subs[u]
    if u.op in (Ops.INDEX, Ops.REDUCE): return u
    return u.replace(src=tuple(go(s) for s in u.src))
  return go(v)

def leaves(v:UOp) -> list[UOp]:
  """The tile reads and reductions an ALU DAG reads directly."""
  if v.op in (Ops.INDEX, Ops.REDUCE): return [v]
  return list(dict.fromkeys(s for u in v.toposort(gate=lambda n:n.op not in (Ops.INDEX, Ops.REDUCE)) for s in u.src if s.op in (Ops.INDEX, Ops.REDUCE)))

def value_lanes(v:UOp) -> tuple[UOp, ...]:
  """The lanes of a computed value, in the row-major order of the widest tile it reads."""
  reads = [x for x in leaves(v) if x.op is Ops.INDEX]
  return max((layout(x) for x in reads), key=len, default=())

def place(v:UOp, axes:tuple[UOp, ...]) -> UOp:
  """Place a value that ends in Dst with lanes `axes`. A binary op on two memory tiles feeding a store or a reduction is an FPU
  ELW op; everything else is one fused SFPU program over fp32 Dst values (its leaves: tiles unpacked to Dst and FPU reductions).
  So an add or mul that feeds an SFPU op (a decomposed transcendental's polynomial, an epilogue) stays in that SFPU program,
  never rounded to TF32 on the FPU."""
  if (elw:=place_elw(v)) is not None: return elw if is_stage(elw) else stage(elw, "sfpu", axes)
  # a broadcast operand reaches Dst through SrcB: MOVB2D broadcasts a row to 8 rows and/or column 0 across a row
  if v.op is Ops.REDUCE: return place_reduce(v)
  subs = {}
  for x in leaves(v):
    if x.op is Ops.REDUCE:
      # a reduction with fewer lanes than the program (softmax's x - max) is broadcast like a tile read: its Dst row goes to L1
      # and comes back through SrcB
      subs[x] = r if layout(r:=place_reduce(x)) == axes or (mode:=read_mode(r, axes)) is None else \
        stage(source(r, "srcb", layout(r), x.key, mode), "movb2d", axes)
    elif layout(x) == axes: subs[x] = source(x, "dst", axes)
    elif x.dtype in FLOATS and (mode:=read_mode(x, axes)): subs[x] = stage(source(x, "srcb", layout(x), x.key, mode), "movb2d", axes)
    elif x.dtype in FLOATS and len(axes) == 2 and layout(x) == axes[::-1]:
      # a transposed tile: unpacker 0 transposes it into SrcA, MOVA2D copies it to Dst
      subs[x] = stage(stage(stage(x, "read", layout(x)), "srca", axes, x.key, transpose=True), "mova2d", axes)
    else: raise KernelOptError(f"TT SFPU operand needs a tile {'transpose' if x.dtype in FLOATS else f'broadcast of {x.dtype}'}")
    if subs[x].src[1:] != axes: raise KernelOptError("TT SFPU operand needs a tile broadcast or transpose")
  # a value that is one leaf (a broadcast, a reduction) is already in Dst: no SFPU program
  return out if is_stage(out:=replace_leaves(v, subs)) else stage(out, "sfpu", axes)

def is_contraction(v:UOp, rngs:tuple[UOp, ...]) -> bool:
  """A reduction of a product of two tiles that both read the reduced ranges, one of them broadcast along a range the other
  reads (matmul, matvec, conv): that is MVMUL's job. A product of two tiles over the same ranges (sum(x*y)) is not one."""
  red = set(rngs)
  for m in (v, *v.toposort(gate=lambda n:n.op not in (Ops.INDEX, Ops.REDUCE))):
    if m.op is Ops.MUL and all(any(x.op is Ops.INDEX for x in leaves(s)) for s in m.src):
      ra, rb = (set().union(*(x.ranges for x in leaves(s) if x.op is Ops.INDEX)) for s in m.src)
      if ra & red and rb & red and (ra - red) != (rb - red): return True
  return False

def place_reduce(red:UOp) -> UOp:
  """A row or column reduction of a tile on the FPU: GAPOOL (sum) / GMPOOL (max) of SrcA by a ones row in SrcB, accumulated in
  Dst across the reduce loops. Reducing the tile's columns (its stride-1 lane) reads it transposed, so both leave a row in Dst.
  Padded lanes are the reduction's identity, filled by the unpacker (a masked unpack)."""
  op, v, rngs = red.arg[0], red.src[0], red.src[1:]
  if is_contraction(v, rngs): raise NotImplementedError("TT matmul: dedicated session")
  if op not in (Ops.ADD, Ops.MAX) or red.dtype not in FLOATS:
    raise KernelOptError(f"TT {op.name} reduction of {red.dtype}")
  ident = identity_element(op, red.dtype)
  mask = None
  if v.op is Ops.WHERE and const_arg(v.src[2]) == ident: mask, v = v.src[0], v.src[1]
  if len(lane:=[r for r in rngs if r.axis_type is AxisType.UPCAST]) == 2:
    # the FPU reduces the loops and the tile's rows, leaving one Dst row; the SFPU reduces that row's lanes
    col = (layout(v) if is_read(v) else value_lanes(v))[-1]
    if col not in lane: raise KernelOptError("TT reduction over lanes its operand doesn't have")
    rows = place_reduce(red.replace(src=(red.src[0], *(r for r in rngs if r is not col))))
    return stage(red.replace(src=(rows, col)), "sfpu", ())
  if len(lane) > 2: raise KernelOptError("TT reduction over more than two tile lanes")
  if is_read(v):
    axes = layout(v)
    mem = stage(read_whole_tiles(v), "read", axes)
  else:
    axes = value_lanes(v)
    mem = stage(place(replace_leaves(v, {x:read_whole_tiles(x) for x in leaves(v) if is_read(x)}), axes), "pack", axes)
  if not lane or lane[0] not in axes: raise KernelOptError("TT reduction over a lane its operand doesn't have")
  rl = lane[0]
  out = tuple(a for a in axes if a is not rl)
  a = stage(mem if mask is None else mask.where(mem, mem.const_like(ident)), "srca", axes, red.key, transpose=rl is axes[-1])
  ones = stage(stage(red.const_like(1.0), "read", (rl,)), "srcb", (rl,), red.key)
  return stage(red.replace(src=(a*ones, *rngs)), "pool", out)

def read_whole_tiles(idx:UOp) -> UOp:
  """A reduction's read with its in-tile gate dropped: the unpacker masks the padded lanes, the transfer moves whole tiles."""
  if (off:=idx.src[1]).op is not Ops.WHERE: return idx
  keep = [c for c in off.get_valid().split_uop(Ops.AND) if not any(r.axis_type is AxisType.UPCAST for r in c.ranges)]
  return idx.replace(src=(idx.src[0], off.get_idx().valid(functools.reduce(operator.and_, keep)) if keep else off.get_idx(), *idx.src[2:]))

def pack_store(idx,v):
  axes = storage_lanes(idx)
  if v.dtype in dtypes.weaks: v = v.ccast(idx.dtype)
  # data movement: a tile read in the output's lane order is written back from its L1 slot, no compute; any other read of the
  # same datum size is gathered into the slot run by run
  if is_read(v) and v.dtype.itemsize == idx.dtype.itemsize:
    if contiguous(v, axes): return idx.store(stage(v, "read", axes))
    # a broadcast (expand) goes through SrcB like any broadcast operand, a transpose through SrcA; anything else is gathered
    if not (v.dtype in FLOATS and (set(v.ranges) & set(axes) != set(axes) and broadcast_mode(v, axes) or transposed(v, axes))):
      return idx.store(v.stage(*axes, arg=TileStage(None, AddrSpace.LOCAL, engine="read", bcast="gather")).index(*axes))
  v = place(v, axes)
  # a staged block is row-major over its lanes: the stored tile must be too (a row in Dst can't be packed as a column)
  if v.src[1:] != axes or any(lane_stride(idx, r) != lane_stride(v, r) for r in axes): raise KernelOptError("TT pack needs tile transpose")
  return idx.store(stage(v,"pack",axes))

pm_output = PatternMatcher([(UPat(Ops.INDEX, name="idx").store(UPat.var("v")), pack_store)])

def stage_tiles(sink):
  sink = graph_rewrite(sink, pm_sub, name="TT subtract")
  return graph_rewrite(sink, pm_output, walk=True, name="TT engine placement")
