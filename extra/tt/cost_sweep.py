"""Run a set of kernels through TT placement search and the cost model, on NULL (no hardware): every legal placement plan, and the
chosen one lowered at each block size (B tiles per CB slot and per channel step).

  python3 extra/tt/cost_sweep.py [case,case] [N]"""
import sys, time
from unittest.mock import patch
from tinygrad import Device, Tensor, dtypes
from tinygrad.codegen import preprocess_logical_sink
from tinygrad.helpers import Context, Target
from tinygrad.renderer.tt import TTRenderer
from tinygrad.renderer.tt.lower import schedule_tiles, stage_tiles
from tinygrad.renderer.tt.ops import insert_sync, lower_tile_ops, tile_ins
from tinygrad.renderer.tt.placement import candidates, search, rule_plan
from tinygrad.renderer.tt.cost import estimate
from tinygrad.renderer.tt.lower import is_block
from tinygrad.uop.ops import Ops

REN = TTRenderer(Target("TT", props="workers=138"))
def kernels(f, shapes, dtype):
  with patch.object(Device.get_class("NULL"), "tile_shape", (16,16)), Context(DEV="NULL"):
    ins = [Tensor.empty(*s, dtype=dtype).realize() for s in shapes]
    return [preprocess_logical_sink(c.body) for c in f(*ins).schedule_linear().src if c.op is Ops.CALL and c.body.op is Ops.SINK]

N = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
M2 = ((N, N), (N, N))
M3 = ((N, N), (N, N), (N, N))
CASES = {
  "add":       (lambda a,b: a+b, M2),
  "mul":       (lambda a,b: a*b, M2),
  "add_row":   (lambda a,b: a+b[0:1], M2),
  "fma":       (lambda a,b,c: a*b+c, M3),
  "mul_add_self": (lambda a,b: a*b+a, M2),
  "relu":      (lambda a,b: a.relu(), M2),
  "exp":       (lambda a,b: a.exp(), M2),
  "mul_exp":   (lambda a,b: (a*b).exp(), M2),
  "exp_mul":   (lambda a,b: a.exp()*b, M2),
  "cube":      (lambda a,b: a*a*a, M2),
  "gelu":      (lambda a,b: a.gelu(), M2),
  "swiglu":    (lambda a,b: a.silu()*b, M2),
  "sigmoid_mul_add": (lambda a,b,c: (a*b).sigmoid()+a*c, M3),
  "mse":       (lambda a,b: ((a-b)*(a-b)).sum(1), M2),
  "sum_rows":  (lambda a,b: a.sum(1), M2),
  "max_rows":  (lambda a,b: a.max(1), M2),
  "sumsq_rows":(lambda a,b: (a*a).sum(1), M2),
  "softmax":   (lambda a,b: a.softmax(1), M2),
  "rmsnorm":   (lambda a,b: a*(a*a).mean(1,keepdim=True).add(1e-6).rsqrt(), M2),
  "layernorm": (lambda a,b: a.layernorm(1), M2),
  "resid_rms": (lambda a,b: (a+b)*((a+b)*(a+b)).mean(1,keepdim=True).add(1e-6).rsqrt(), M2),
  "transpose": (lambda a,b: a.T.contiguous(), M2),
}
BLOCKS = (1, 2, 4, 8)

def run(name, dtype):
  f, shapes = CASES[name]
  for i, k in enumerate(kernels(f, shapes, dtype)):
    tag = f"{name}[{i}]"
    try:
      t0 = time.perf_counter()
      sched = schedule_tiles(k, REN)
      from tinygrad.renderer.tt.lower import pm_sub
      from tinygrad.uop.ops import graph_rewrite
      sub = graph_rewrite(sched, pm_sub)
      cands = candidates(sub)
      tried = search(sub, cands)
      rule = rule_plan(sub, cands)
      t1 = time.perf_counter()
      best = tried[0]
      synced = insert_sync(lower_tile_ops(stage_tiles(sched, best.plan)))
      ops = sorted(f"{x.op.name}:{x.mode}" for x in (tile_ins(u) for u in synced.toposort()) if x is not None and x.op.name in ("FPU", "SFPU"))
      blk = {}
      for B in BLOCKS:
        s = insert_sync(lower_tile_ops(stage_tiles(schedule_tiles(k, REN, B), best.plan)))
        got = next((int(r.vmax)+1 for r in s.toposort() if is_block(r)), 1)
        try: blk.setdefault(got, estimate(s))
        except Exception as e: print(f"{'':18s} B={B}: {type(e).__name__}: {str(e)[:100]}")
      plans = "  ".join(f"{len(c.plan.fpu)}fpu{'*' if c.plan == rule else ''}={c.cycles:.0f}" for c in tried)
      print(f"{tag:18s} search {1e3*(t1-t0):5.0f}ms  cands {len(cands)}  plans: {plans}")
      print(f"{'':18s} chosen math: {', '.join(ops)}; bottleneck {blk[1].bottleneck}; per tile {blk[1].per_iteration:.0f}")
      print(f"{'':18s} blocks: " + "  ".join(f"B={B} {e.per_iteration:.0f}/tile ({blk[1].cycles/e.cycles:.2f}x)" for B, e in blk.items()))
    except Exception as e: print(f"{tag:18s} FAIL {type(e).__name__}: {str(e)[:120]}")

if __name__ == "__main__":
  sel = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else list(CASES)
  for dt in (dtypes.float32,):
    print(f"#### {dt}, {N}x{N}, 138 cores; plan list: <#FPU ops>=<cycles>, * = the old fixed rule")
    for name in sel: run(name, dt)
