from tinygrad.codegen import pm_cast_float_alu
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.simplify import pm_flatten_range, pm_reduce_unparented
from tinygrad.codegen.tile import apply_tile_layout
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
