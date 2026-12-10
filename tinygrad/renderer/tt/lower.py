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

def block_range(n:int, axis_id:int, dtype) -> UOp:
  """The innermost loop over the B tiles of a block: one CB slot and one Dst half hold all of them, so a channel steps once per
  block (`isel.allocate` leaves it out of a buffer's loops). Its RANGE arg carries a third field to tell it apart."""
  return UOp.range(n, axis_id, AxisType.LOOP, dtype=dtype).replace(arg=(AxisType.LOOP, axis_id, "block"))

def is_block(r:UOp) -> bool: return r.op is Ops.RANGE and len(r.arg) == 3 and r.arg[2] == "block"

def deal_runs(sched:Scheduler, rng:UOp, P:int, B:int=1):
  """Replace the tile range `rng` (T = nb*B tiles) by a GLOBAL core range and LOOP ranges: core c runs blocks c*q + min(c, r) + i
  for i < q + (c < r), where nb = q*P + r, and with B > 1 the B tiles of each block in an inner `block_range`. Every core gets a
  contiguous run, and runs differ by at most one block. The loop's bound is the core's run, q + (core < r) (a RANGE over the
  GLOBAL core range, vmax q): no step is past it, so nothing is gated. `trips` reads it back."""
  T = int(rng.vmax)+1
  assert T % B == 0, f"TT block of {B} doesn't divide {T} tiles"
  q, r = divmod(T // B, P)
  for red in sched.reduceops:
    if rng in red.src[1:]: raise KernelOptError("TT dealing a reduce range over cores")
  core = UOp.range(P, next(sched.opt_range), AxisType.GLOBAL, dtype=rng.dtype)
  i = UOp.range((core < r).where(q+1, q) if r else q, next(sched.opt_range), AxisType.LOOP, dtype=rng.dtype)
  tile = core*q + i + (core.minimum(r) if r else 0)
  if B > 1: tile = tile*B + block_range(B, next(sched.opt_range), rng.dtype)
  sched.ast = sched.ast.substitute({rng:tile}, extra_pm=pm_flatten_range, name=f"TT deal {T} tiles over {P} cores")

def trips(r:UOp, subs:dict[UOp, UOp]) -> UOp:
  """How many times loop `r` runs on a core, with `subs` mapping the grid ranges to the core's coordinates: its bound (a dealt
  run's depends on the core, `deal_runs`)."""
  return r.src[0].substitute(subs).simplify() if r.src[0].op is not Ops.CONST else r.src[0].const_like(int(r.vmax)+1)

def block_size(T:int, P:int, block:int) -> int:
  """The tiles per block for T tiles on P cores: the largest of `block`, its halves, that divides T and leaves every core a block."""
  B = block
  while B > 1 and (T % B or T // B < P): B //= 2
  return B

def schedule_tiles(sink, ren, block:int=1):
  """`block`: the most tiles per block (`deal_runs`); a kernel only blocks when its one parallel axis is all its loops (no reduce
  loop inside the block) and the tiles divide."""
  sched = tile_lanes(sink, ren)
  if sched.ast.arg.opts_to_apply is not None:
    for opt in sched.ast.arg.opts_to_apply: sched.apply_opt(opt)
  else:
    # Deal the T tiles of each parallel axis to P = min(T, cores left) cores as balanced contiguous runs (`deal_runs`), so a
    # core's consecutive tiles are neighbours in storage and the stream engine merges them into one request per slot. The axes
    # split until the grid is full; the core index is their row-major combination (`grid_axes`).
    workers = ren.target.get("workers", 1)
    parallel = sorted((sched.rngs[i] for i in sched.axes_of(AxisType.WEAK, reduce=False)), key=lambda r:-int(r.vmax))
    alone = len([r for r in sched.rngs if r.axis_type is AxisType.WEAK]) == 1
    for rng in parallel:
      T, P = int(rng.vmax)+1, min(int(rng.vmax)+1, workers)
      if P < 2: break
      deal_runs(sched, rng, P, block_size(T, P, block) if alone else 1)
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
  relu: bool = False        # a pack zeroes datums <= 0 on their way to L1 (`packer_relu`)
  lanes: str = ""           # an SFPU lane reduction: per operand lane (row-major) 'r' reduced or 'k' kept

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

def stage(v, engine, axes, consumer=b"", bcast="", transpose=False, relu=False, lanes=""):
  space = AddrSpace.LOCAL if engine in ("read", "pack") else AddrSpace.REG
  arg = TileStage(None,space,engine=engine,consumer=consumer,bcast=bcast,transpose=transpose,relu=relu,lanes=lanes)
  return v.stage(*axes, arg=arg).index(*axes)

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
TF32_EXACT = (dtypes.half, dtypes.bfloat16)             # the floats a TF32 Src register holds without rounding

def is_read(v): return v.op is Ops.INDEX and v.src[0].op is Ops.PARAM

def transposed(v:UOp, axes) -> bool:
  try: return len(axes) == 2 and layout(v) == axes[::-1]
  except KernelOptError: return False

def broadcast_mode(v:UOp, axes) -> str|None:
  try: return read_mode(v, axes)
  except KernelOptError: return None

def elw_operands(x:UOp):
  """(a, b, swap, axes, mode) if `x` may run as an FPU ELW op: ADD/SUB/MUL of two float tiles read from memory. The operand with
  every lane goes to SrcA; the other is read by SrcB, broadcast if it has fewer lanes (SrcB is the only port that broadcasts: a - b
  with a broadcast is -(b - a), the negation an SFPU epilogue on the Dst result). None if it can't."""
  if x.op not in (Ops.ADD, Ops.SUB, Ops.MUL) or x.dtype not in FLOATS: return None
  a, b = x.src
  if not (is_read(a) and is_read(b)): return None
  try:
    if (swap:=len(layout(a)) < len(layout(b))): a, b = b, a
    axes = layout(a)
    if (mode:=read_mode(b, axes)) is None: return None
  except KernelOptError: return None
  return a, b, swap, axes, mode

def place_elw(x:UOp) -> UOp|None:
  """`x` as an FPU ELW op (see `elw_operands`), or None."""
  if (ops:=elw_operands(x)) is None: return None
  a, b, swap, axes, mode = ops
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

DST_ENGINES = ("elw", "pool", "movb2d", "mova2d", "sfpu", "dst")

def in_dst(x:UOp) -> bool: return is_stage(x) and x.src[0].arg.engine in DST_ENGINES

def lane_values(v:UOp, axes) -> list[UOp]:
  """The largest parts of an ALU DAG computed from the tile's lanes alone (triu's `col < row`, an arange): no tile read, reduction
  or loop index, so each is the same constant tile at every step."""
  def pure(u:UOp) -> bool:
    nodes = u.toposort(gate=lambda n:n.op not in (Ops.INDEX, Ops.REDUCE))
    rngs = [n for n in nodes if n.op is Ops.RANGE]
    return bool(rngs) and all(r in axes for r in rngs) and not any(x.op in (Ops.INDEX, Ops.REDUCE) for n in nodes for x in (n, *n.src))
  out: list[UOp] = []
  seen: set[UOp] = set()
  def go(u:UOp):
    if u in seen or u.op in (Ops.INDEX, Ops.REDUCE): return
    seen.add(u)
    if pure(u): out.append(u)
    else:
      for s in u.src: go(s)
  go(v)
  return out

def lane_tile(e:UOp, axes) -> UOp:
  """A lane value as a constant tile in Dst: trisc0 fills it once (`isel.select_fill` evaluates it per datum), the unpacker reads
  it. A tile holds 32-bit datums: a bool or narrower value is filled as int32 and narrowed on the SFPU."""
  wide = e if e.dtype.itemsize == 4 and e.dtype not in dtypes.weaks else e.cast(dtypes.float32 if dtypes.is_float(e.dtype) else dtypes.int32)
  t = stage(stage(wide, "read", axes), "dst", axes)
  if e.dtype is dtypes.bool: return t.ne(t.const_like(0))
  return t if wide is e or e.dtype in dtypes.weaks else t.cast(e.dtype)

def exact_leaves(v:UOp) -> set[UOp]:
  """The tile reads and reductions a comparison of two values reads through the ALU DAG (`placement.compares_values`): they must
  reach it as fp32, not rounded to TF32 by a broadcast or a transpose through SrcA/SrcB."""
  from tinygrad.renderer.tt.placement import compares_values
  return {x for u in (v, *v.toposort(gate=lambda n:n.op not in (Ops.INDEX, Ops.REDUCE))) if compares_values(u) for x in leaves(u)}

def place(v:UOp, axes:tuple[UOp, ...], plan) -> UOp:
  """Place a value that ends in Dst with lanes `axes`, as `plan` (`placement.Plan`) says: each node of `plan.fpu` is an FPU ELW op,
  everything else one fused SFPU program over fp32 Dst values. Its leaves: tiles unpacked to Dst, FPU results (ELW ops,
  reductions, broadcasts moved into Dst) the SFPU reads after them on trisc1."""
  if v in plan.fpu and (elw:=place_elw(v)) is not None: return elw if is_stage(elw) else stage(elw, "sfpu", axes)
  if v.op is Ops.REDUCE: return place_reduce(v, plan)
  # FPU nodes inside the program: their Dst results are leaves of the SFPU program
  inner = {u:e for u in v.toposort(gate=lambda n:n.op not in (Ops.INDEX, Ops.REDUCE)) if u is not v and u in plan.fpu and (e:=place_elw(u)) is not None}
  if inner: v = replace_leaves(v, inner)
  subs = {e:lane_tile(e, axes) for e in lane_values(v, axes)}
  exact = exact_leaves(v)
  for x in leaves(v):
    if in_dst(x):
      if x.src[1:] != axes: raise KernelOptError("TT SFPU operand needs a Dst broadcast")
      subs[x] = x
      continue
    # SrcA/SrcB hold TF32: a broadcast or transpose through them rounds a fp32 value, wrong for one a comparison or a
    # transcendental reads (exact broadcasts and transposes are SFPU work not done yet)
    rounds = x.dtype is dtypes.float32 and x in exact
    if x.op is Ops.REDUCE:
      # a reduction with fewer lanes than the program (softmax's x - max) is broadcast like a tile read: its Dst row goes to L1
      # and comes back through SrcB
      if (r:=place_reduce(x, plan)).src[1:] != axes and read_mode(r, axes) is not None:
        if x.dtype not in FLOATS: raise KernelOptError(f"TT SFPU operand needs a tile broadcast of {x.dtype}")
        if rounds: raise KernelOptError("TT exact broadcast of a reduction (SrcB rounds fp32 to TF32)")
      subs[x] = r if layout(r) == axes or (mode:=read_mode(r, axes)) is None else \
        stage(source(r, "srcb", layout(r), x.key, mode), "movb2d", axes)
    elif layout(x) == axes: subs[x] = source(x, "dst", axes)
    elif rounds: raise KernelOptError("TT exact broadcast or transpose (SrcA/SrcB round fp32 to TF32)")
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

def place_reduce(red:UOp, plan) -> UOp:
  """A row or column reduction of a tile on the FPU: GAPOOL (sum) / GMPOOL (max) of SrcA by a ones row in SrcB, accumulated in
  Dst across the reduce loops. Reducing the tile's columns (its stride-1 lane) reads it transposed, so both leave a row in Dst.
  Padded lanes are the reduction's identity, filled by the unpacker (a masked unpack)."""
  op, v, rngs = red.arg[0], red.src[0], red.src[1:]
  if is_contraction(v, rngs): raise NotImplementedError("TT matmul: dedicated session")
  # the FPU pools float sums (TF32 operands, fp32 Dst), and maxes of floats TF32 holds exactly (fp16, bf16). A max is a selection:
  # of fp32 values GMPOOL would return a TF32 rounding, no element of the operand (argmax's x == x.max() finds nothing), so fp32
  # maxes, every other dtype and products reduce on the SFPU
  if red.dtype not in FLOATS or not (op is Ops.ADD or (op is Ops.MAX and red.dtype in TF32_EXACT)): return place_reduce_sfpu(red, plan)
  ident = identity_element(op, red.dtype)
  mask = None
  if v.op is Ops.WHERE and const_arg(v.src[2]) == ident: mask, v = v.src[0], v.src[1]
  if len(lane:=[r for r in rngs if r.axis_type is AxisType.UPCAST]) == 2:
    # the FPU reduces the loops and the tile's rows, leaving one Dst row; the SFPU reduces that row's lanes
    col = (layout(v) if is_read(v) else value_lanes(v))[-1]
    if col not in lane: raise KernelOptError("TT reduction over lanes its operand doesn't have")
    rows = place_reduce(red.replace(src=(red.src[0], *(r for r in rngs if r is not col))), plan)
    return stage(red.replace(src=(rows, col)), "sfpulanes", (), lanes="r")
  if len(lane) > 2: raise KernelOptError("TT reduction over more than two tile lanes")
  if is_read(v):
    axes = layout(v)
    mem = stage(read_whole_tiles(v), "read", axes)
  else:
    axes = value_lanes(v)
    whole = {x:read_whole_tiles(x) for x in leaves(v) if is_read(x)}
    mem = stage(place(replace_leaves(v, whole), axes, plan.substitute(whole, replace_leaves)), "pack", axes)
  if not lane or lane[0] not in axes: raise KernelOptError("TT reduction over a lane its operand doesn't have")
  rl = lane[0]
  out = tuple(a for a in axes if a is not rl)
  # GAPOOL/GMPOOL read all 16 rows of a SrcA face: a tile smaller than a face is unpacked into a bank filled with the
  # identity first (the masked unpack, with an always-true mask), never onto whatever the bank held before
  if mask is None and prod(int(r.vmax)+1 for r in axes) < 256: mask = UOp.const(True, dtypes.bool)
  a = stage(mem if mask is None else UOp(Ops.WHERE, (mask, mem, mem.const_like(ident))), "srca", axes, red.key,
            transpose=rl is axes[-1])
  # the ones row is fp32 whatever the operand's float format (1.0 is exact in all of them; a constant tile holds 32-bit datums)
  ones = stage(stage(UOp.const(1.0, dtypes.float32), "read", (rl,)), "srcb", (rl,), red.key)
  return stage(red.replace(src=(a*ones, *rngs)), "pool", out)

def place_reduce_sfpu(red:UOp, plan) -> UOp:
  """A reduction on the SFPU, exact in its dtype: the operand placed in Dst over its own lanes, an SFPU accumulator that combines it
  into its Dst tile across the reduce loops (ending them, as a pool does), then an SFPU lane reduction over the reduced tile lanes.
  Padded lanes reach the accumulator as the identity (the WHERE the padding put on the operand, a constant tile mask)."""
  op, v, rngs = red.arg[0], red.src[0], red.src[1:]
  if op not in (Ops.ADD, Ops.MAX, Ops.MUL): raise KernelOptError(f"TT {op.name} reduction of {red.dtype}")
  loops, lane = [r for r in rngs if r.axis_type is not AxisType.UPCAST], [r for r in rngs if r.axis_type is AxisType.UPCAST]
  whole = {x:read_whole_tiles(x) for x in leaves(v) if is_read(x)}
  v = replace_leaves(v, whole)
  axes = layout(v) if is_read(v) else value_lanes(v)
  if any(r not in axes for r in lane): raise KernelOptError("TT reduction over a lane its operand doesn't have")
  acc = place(v, axes, plan.substitute(whole, replace_leaves))
  if acc.src[1:] != axes: raise KernelOptError("TT SFPU reduction operand not in its own lanes")
  if loops: acc = stage(red.replace(src=(acc, *loops)), "sfpuacc", axes)
  if not lane: return acc
  return stage(red.replace(src=(acc, *lane)), "sfpulanes", tuple(a for a in axes if a not in lane),
               lanes="".join("r" if a in lane else "k" for a in axes))

def read_whole_tiles(idx:UOp) -> UOp:
  """A reduction's read with its in-tile gate dropped: the unpacker masks the padded lanes, the transfer moves whole tiles."""
  if (off:=idx.src[1]).op is not Ops.WHERE: return idx
  keep = [c for c in off.get_valid().split_uop(Ops.AND) if not any(r.axis_type is AxisType.UPCAST for r in c.ranges)]
  return idx.replace(src=(idx.src[0], off.get_idx().valid(functools.reduce(operator.and_, keep)) if keep else off.get_idx(), *idx.src[2:]))

def same_phase(a:UOp, b:UOp, axes) -> bool:
  """Whether two tile transfers start at the same offset within a 64-byte granule, at every tile."""
  def off(x): return x.src[1].get_idx().substitute({r:r.const_like(0) for r in axes}) * x.dtype.itemsize
  d = ((off(a) - off(b)) % 64).simplify()
  return d.op is Ops.CONST and d.arg == 0

def packer_relu(v:UOp) -> UOp|None:
  """x for a stored float relu, `max(x, 0)` (what symbolic makes of `(x > 0).where(x, 0)`) or the WHERE itself: the packer's
  ZERO_RELU writes datums <= 0 as zero on their way to L1 (tt-isa Packers/ReLU.md), so the ReLU costs no SFPU program."""
  if v.dtype not in FLOATS: return None
  if v.op is Ops.MAX:
    zero = [i for i,s in enumerate(v.src) if const_arg(s) == 0]
    return v.src[1-zero[0]] if zero else None
  if v.op is not Ops.WHERE or const_arg(v.src[2]) != 0: return None
  c, x = v.src[0], v.src[1]
  return x if c.op is Ops.CMPLT and const_arg(c.src[0]) == 0 and c.src[1] is x else None

def pack_store(ctx, idx, v):
  plan = ctx
  axes = storage_lanes(idx)
  if v.dtype in dtypes.weaks: v = v.ccast(idx.dtype)
  relu = (x:=packer_relu(v)) is not None
  if x is not None: v = x
  # data movement: a tile read in the output's lane order is written back from its L1 slot, no compute; any other read of the
  # same datum size is gathered into the slot run by run
  if is_read(v) and v.dtype.itemsize == idx.dtype.itemsize and not relu:
    # the engine writes a slot from where its read landed: the read's 64-byte phase must be the write's. Otherwise the TRISCs copy
    # the tile, unpacking it at its phase (a slice at an element offset)
    if contiguous(v, axes) and same_phase(v, idx, axes): return idx.store(stage(v, "read", axes))
    # a broadcast (expand) goes through SrcB like any broadcast operand, a transpose through SrcA; anything else is a gather, which
    # the stream engine can't walk yet (DESIGN.md "Gathers")
    if not (contiguous(v, axes) or v.dtype in FLOATS and (set(v.ranges) & set(axes) != set(axes) and broadcast_mode(v, axes) or transposed(v, axes))):
      raise KernelOptError("TT gather: tile datums from more than one contiguous run need a gather stream (firmware)")
  v = place(v, axes, plan)
  # a staged block is row-major over its lanes: the stored tile must be too (a row in Dst can't be packed as a column)
  if v.src[1:] != axes or any(lane_stride(idx, r) != lane_stride(v, r) for r in axes): raise KernelOptError("TT pack needs tile transpose")
  return idx.store(stage(v,"pack",axes,relu=relu))

pm_output = PatternMatcher([(UPat(Ops.INDEX, name="idx").store(UPat.var("v")), pack_store)])

def stage_tiles(sink, plan=None):
  """Step 4: place every value (`placement.choose` picks the plan by cost unless one is given) and stage the moves between spaces."""
  from tinygrad.renderer.tt.placement import choose
  sink = graph_rewrite(sink, pm_sub, name="TT subtract")
  if plan is None: plan = choose(sink)
  return graph_rewrite(sink, pm_output, ctx=plan, walk=True, name="TT engine placement")
