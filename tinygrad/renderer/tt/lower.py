import itertools
from tinygrad.codegen import pm_cast_float_alu
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.codegen.opt.postrange import Scheduler, split_targets
from tinygrad.codegen.simplify import pm_flatten_range, pm_reduce_unparented
from tinygrad.codegen.tile import apply_tile_layout
from tinygrad.helpers import ceildiv, prod
from tinygrad.renderer.tt import TTRenderer
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UOp, UPat, graph_rewrite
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

def tt_stage2(sink:UOp, ren:TTRenderer) -> UOp:
  tile_steps: dict[UOp, int] = {}
  sched = Scheduler(apply_tile_layout(sink, pad=True, tile_steps=tile_steps), ren)
  for rng, step in tile_steps.items():
    if step > 1 and rng.src[0].op is Ops.CONST and rng.src[0].arg % step == 0:
      sched.shift_to(rng, step, AxisType.UPCAST)
  # sym folds a one-tile outer RANGE to zero. Drop that constant from END and REDUCE range lists.
  return graph_rewrite(sched.ast, sym + pm_flatten_range, name="tt stage2 sym")

GridAxis = tuple[int, int]|None

def choose_grid(sizes:tuple[int, ...], limits:tuple[int, int, int]=TTRenderer.global_max,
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
    makespan, cores = prod(extents), prod(parts)
    cost = (makespan, cores, makespan*cores-work, tuple(i for i,_ in axes), x is None, -(x[1] if x else 1))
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
  no_pad = frozenset(i for u in sched.ast.backward_slice if u.op is Ops.CALL for i,r in enumerate(ranges) if r in u.ranges)
  axes = [a for a in reversed(choose_grid(tuple(r.src[0].arg for r in ranges), ren.global_max, no_pad)) if a is not None]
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
