import itertools
from tinygrad.codegen import pm_cast_float_alu
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.codegen.opt.postrange import Scheduler, split_targets
from tinygrad.codegen.simplify import pm_flatten_range, pm_reduce_unparented, mark_range_mod, do_substitute
from tinygrad.codegen.tile import apply_tile_layout, view_coords
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import ceildiv, prod
from tinygrad.renderer.tt import TTRenderer
from tinygrad.uop.ops import AxisType, BottomUpGate, GroupOp, Ops, PatternMatcher, StageOpts, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import sym

_inner = UPat.var("x").reduce(arg=Ops.ADD, allow_any_len=True, name="inner")
pm_tt_logical = PatternMatcher([
  (_inner.reduce(arg=Ops.ADD, allow_any_len=True, name="outer"),
   lambda x,inner,outer: outer.replace(src=(x, *inner.src[1:], *outer.src[1:])) if inner.dtype == outer.dtype else None),
  (UPat.var("g").where(_inner, UPat.const(0)).reduce(arg=Ops.ADD, allow_any_len=True, name="outer"),
   lambda g,x,inner,outer: outer.replace(src=(g.where(x, 0), *inner.src[1:], *outer.src[1:]))
   if inner.dtype == outer.dtype and all(r not in g.ranges for r in inner.src[1:]) else None),
])

def tt_stage1(sink:UOp) -> UOp:
  return graph_rewrite(sink, sym + pm_reduce_unparented + pm_cast_float_alu + pm_tt_logical, name="tt stage1")

pm_mark_mod = PatternMatcher([(UPat(Ops.RANGE, name="r")%UPat.cvar("c"), mark_range_mod)])

def split_view_ranges(sink:UOp) -> UOp:
  """A flat range indexing a tiled buffer unravels into its view dims with // and %: split it there (as pm_split_ranges does), so each
  tile row and column has its own range."""
  for _ in range(8):
    coords = [c for u in sink.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and (tl:=u.src[0].arg.tile) is not None
              for c in view_coords(u.src[1], tl)]
    marks: dict[UOp, UOp|None] = {}
    graph_rewrite(UOp.sink(*coords), pm_mark_mod, ctx=marks, name="tt mark view ranges")
    # only output ranges: splitting a reduce range here interacts with the padded-reduce masks of apply_tile_layout
    for r in {r for u in sink.toposort() if u.op is Ops.REDUCE for r in u.src[1:]}: marks.pop(r, None)
    split = do_substitute(marks, sink, lambda k,v: k.replace(src=(k.src[0]//v,), arg=k.arg+(0,))*v + k.replace(src=(v,), arg=k.arg+(1,)))
    if split is None: return sink
    sink = graph_rewrite(split, sym + pm_flatten_range, name="tt split view ranges")
  return sink

def tt_stage2(sink:UOp, ren:TTRenderer) -> UOp:
  sink = split_view_ranges(sink)
  tile_steps: dict[UOp, int] = {}
  sched = Scheduler(apply_tile_layout(sink, pad=True, tile_steps=tile_steps), ren)
  for rng, step in tile_steps.items():
    if step > 1 and rng.src[0].op is Ops.CONST and rng.src[0].arg % step == 0:
      sched.shift_to(rng, step, AxisType.UPCAST)
  # sym folds a one-tile outer RANGE to zero. Drop that constant from END and REDUCE range lists.
  return graph_rewrite(sched.ast, sym + pm_flatten_range, name="tt stage2 sym")

GridAxis = tuple[int, int]|None
GridLoad = tuple[int, tuple[int, ...], int]

AICLK_GHZ = 1.35
DRAM_PAGE = 2048        # research.md §1: the reader-scaling measurements use 2 KiB pages
# blackhole-py-archive/research.md §1 reader scaling (GB/s by DRAM readers, spread over columns, paced): few readers can't hide DRAM latency
DRAM_GBPS_BY_READERS = ((0, 0.0), (14, 426.7), (28, 448.1), (42, 493.2), (56, 496.5), (64, 503.1), (138, 506.0))
def dram_b_per_cyc(readers:int) -> float:
  for (r0,b0),(r1,b1) in zip(DRAM_GBPS_BY_READERS, DRAM_GBPS_BY_READERS[1:]):
    if readers <= r1: return (b0 + (b1-b0)*(readers-r0)/(r1-r0)) / AICLK_GHZ
  return DRAM_GBPS_BY_READERS[-1][1] / AICLK_GHZ
MAC_PER_CYC = 1024      # research.md §1: HiFi2 delivers 2048 FLOP/cycle/core, two FLOPs per MAC.
ELW_PER_CYC = 128       # blackhole-py-archive/compiler/DESIGN.md: FPU ELW processes 8x16 datums/cycle.
NOC_B_PER_CYC = 64      # tt-isa-documentation/BlackholeA0/NoC/README.md: one 512-bit flit per link per cycle.

def grid_cycles(extents:tuple[int, ...], parts:tuple[int, ...], loads:tuple[GridLoad, ...], store_bytes:int,
                work_other:int, contraction:bool) -> tuple[float, float, float]:
  """Compute, chip DRAM and busiest core's inbound NoC cycles, assuming multicast on every independent grid axis."""
  inbound, dram = 0, store_bytes
  for elem_bytes,deps,other_elems in loads:
    local = elem_bytes * other_elems * prod(extents[i] for i in deps)
    inbound += local
    dram += local * prod(parts[i] for i in deps)
  # a shared input's reader rotates within its multicast group, so every core reads; one with less than a page adds no bandwidth
  readers = max(1, min(prod(parts), dram // DRAM_PAGE))
  return prod(extents)*work_other / (MAC_PER_CYC if contraction else ELW_PER_CYC), dram / dram_b_per_cyc(readers), inbound / NOC_B_PER_CYC

def choose_grid(sizes:tuple[int, ...], loads:tuple[GridLoad, ...], store_bytes:int, work_other:int, contraction:bool,
                limits:tuple[int, int, int]=TTRenderer.global_max,
                no_pad:frozenset[int]=frozenset()) -> tuple[GridAxis, GridAxis]:
  """Return (axis, cores) for x and y. Input extents are in axis-id order, and None denotes a single core along that dimension."""
  def choices(limit:int) -> list[GridAxis]:
    return [None, *((i, g) for i, size in enumerate(sizes) if size > 1 for g in range(2, limit+1))]
  work, best = prod(sizes), None
  result:tuple[GridAxis, GridAxis] = (None, None)
  for x,y in itertools.product(choices(limits[0]), choices(limits[1])):
    parts = [1] * len(sizes)
    axes = [a for a in (x,y) if a is not None]
    for i,g in axes: parts[i] *= g
    extents = [ceildiv(t, g) for t,g in zip(sizes, parts)]
    if any(t % g and (i in no_pad or t <= e*g//4) for i,(t,g,e) in enumerate(zip(sizes, parts, extents))): continue
    time = max(grid_cycles(tuple(extents), tuple(parts), loads, store_bytes, work_other, contraction))
    cores = prod(parts)
    cost = (time, cores, prod(extents)*cores-work, tuple(i for i,_ in axes), x is None, -(x[1] if x else 1))
    if best is None or cost < best: best, result = cost, (x, y)
  return result

def tt_stage3_grid(sink:UOp, ren:TTRenderer) -> UOp:
  sched = Scheduler(sink, ren)
  stores = [u.src[0] for u in sched.ast.backward_slice if u.op is Ops.STORE]
  if not stores or any(s.op is not Ops.INDEX for s in stores): return sink
  common = set.intersection(*(set(s.ranges) for s in stores)) - sched.reduce_ranges
  ranges = sorted((r for r in common if r.axis_type in split_targets[AxisType.GLOBAL] and r.src[0].op is Ops.CONST and r.src[0].arg > 1),
                  key=lambda r: r.axis_id)
  if not ranges: return sink
  other = {r:int(r.src[0].vmax) for r in sched.ast.backward_slice if r.op is Ops.RANGE and r not in ranges}
  def global_buffer(s:UOp) -> bool: return s.src[0].op is Ops.PARAM and s.src[0].arg.addrspace is AddrSpace.GLOBAL
  reads = dict.fromkeys(s for u in sched.ast.toposort() for s in (u.src[1:] if u.op is Ops.STORE else u.src) if s.op is Ops.INDEX)
  loads = tuple((s.dtype.itemsize, tuple(i for i,r in enumerate(ranges) if r in s.ranges), prod(other[r] for r in s.ranges if r in other))
                for s in reads if global_buffer(s))
  store_bytes = sum(s.dtype.itemsize * prod(int(r.src[0].vmax) for r in s.ranges) for s in stores if global_buffer(s))
  def is_mul(u:UOp) -> bool:
    if u.op is Ops.CAST: return is_mul(u.src[0])
    if u.op is Ops.WHERE: return any(is_mul(s) for s in u.src[1:])
    return u.op is Ops.MUL
  contraction = any(r.arg[0] is Ops.ADD and is_mul(r.src[0]) for r in sched.reduceops)
  no_pad = frozenset(i for u in sched.ast.backward_slice if u.op is Ops.CALL for i,r in enumerate(ranges) if r in u.ranges)
  grid = choose_grid(tuple(r.src[0].arg for r in ranges), loads, store_bytes, prod(other.values()), contraction, ren.global_max, no_pad)
  axes = [a for a in reversed(grid) if a is not None]
  # For a shared axis, pad once to gx*gy, then split off y and split x from its contiguous remainder.
  for i,r in enumerate(ranges):
    multiple = prod(g for axis,g in axes if axis == i)
    if r.src[0].arg % multiple: ranges[i] = sched.apply_opt(Opt(OptOps.PADTO, sched.rngs.index(r), multiple))
  for i,g in axes:
    ranges[i], _ = sched.apply_opt(Opt(OptOps.SPLIT, sched.rngs.index(ranges[i]), (g, AxisType.GLOBAL, True)))
  return sched.ast

def grid_size(sink:UOp) -> tuple[int, int, int]:
  # GLOBAL ids increase with each split: y first, then x. A one-dimensional grid always uses x.
  axes = sorted((r for r in sink.backward_slice if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL), key=lambda r: r.axis_id, reverse=True)
  assert len(axes) <= 2
  gx,gy,*_ = [r.src[0].arg for r in axes] + [1, 1]
  return gx, gy, 1

SLAB_TILES = 8  # blackhole-py-archive/examples/prefill/summa_projection.ttrv: SG = 8 K tiles per slab

def stage_load(ld:UOp) -> UOp:
  if ld.op is not Ops.INDEX or (p:=ld.src[0]).op is not Ops.PARAM or p.arg.addrspace is not AddrSpace.GLOBAL: return ld
  rs = sorted((r for r in ld.ranges if r.axis_type not in (AxisType.GLOBAL, AxisType.LOOP)), key=lambda r: r.axis_id)
  return ld.stage(*rs, arg=StageOpts(None, AddrSpace.LOCAL)).index(*rs)

def stage_reads(u:UOp) -> UOp:
  # Stage value edges: the same INDEX can be both a read and a STORE destination.
  start = int(u.op in (Ops.STORE, Ops.CALL))  # skip the destination or CALL body
  return u.replace(src=u.src[:start]+tuple(stage_load(ld) for ld in u.src[start:]))

pm_tt_stage_loads = PatternMatcher([(UPat(GroupOp.All, custom_early_reject={Ops.INDEX}, name="u"), stage_reads)])
def keep_stage(): raise BottomUpGate
pm_keep_stage = PatternMatcher([(UPat(Ops.STAGE), keep_stage)])

def tt_stage4_stage(sink:UOp, ren:TTRenderer) -> UOp:
  sched = Scheduler(sink, ren)
  for r in sorted(sched.reduce_ranges, key=lambda r: r.axis_id):
    if r.axis_type is AxisType.UPCAST or r.src[0].op is not Ops.CONST: continue
    tiles = r.src[0].arg
    sg = next((d for d in range(min(SLAB_TILES, tiles), 1, -1) if tiles % d == 0), 1)
    # A top split takes the outer extent. One slab already fits in the original WEAK range.
    if 1 < sg < tiles: sched.apply_opt(Opt(OptOps.SPLIT, sched.rngs.index(r), (tiles//sg, AxisType.LOOP, True)))
  # a core walks its output tiles in order: its WEAK output ranges become LOOPs, so each STAGE below is one tile (or one slab)
  red = sched.reduce_ranges
  ast = sched.ast.substitute({r:r.replace(arg=(AxisType.LOOP,)+r.axis_id) for r in sched.ast.backward_slice
                              if r.op is Ops.RANGE and r.axis_type is AxisType.WEAK and r not in red}, name="tt output loops")
  return graph_rewrite(ast, pm_tt_stage_loads, bpm=pm_keep_stage, name="tt stage4")

def mcast_axes(stage:UOp, sink:UOp) -> tuple[UOp, ...]:
  return tuple(sorted((r for r in sink.backward_slice if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL and r not in stage.src[0].ranges),
                      key=lambda r: r.axis_id))

def stage_bytes(stage:UOp) -> int: return stage.dtype.itemsize * prod(int(r.src[0].vmax) for r in stage.src[1:])
