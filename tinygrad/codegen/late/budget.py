"""Static, trip-count-weighted cost of a lowered kernel graph. Renderers use it to refuse pathological lowerings at compile time."""
from __future__ import annotations
import math, collections
from typing import Callable
from tinygrad.dtype import dtypes
from tinygrad.helpers import getenv
from tinygrad.uop.ops import Ops, UOp

# the budget check always runs. KERNEL_BUDGET=1 prints every kernel's cost
KERNEL_BUDGET = getenv("KERNEL_BUDGET", 0)

# do not remove or change
class KernelBudgetError(RuntimeError):
  """The lowered kernel would do far more work than its data size justifies. Fix the lowering, don't raise the limit."""

_STRUCTURAL = {Ops.RANGE, Ops.END, Ops.SINK, Ops.NOOP, Ops.AFTER, Ops.CONST, Ops.NATIVE, Ops.PARAM, Ops.BACKEDGE, Ops.IF, Ops.ENDIF}

def trip_count(r:UOp) -> int:
  """Upper bound on a RANGE's iterations. Void ranges are spin-wait loops and count once."""
  if r.dtype == dtypes.void: return 1
  try: return int(r.vmax) + 1
  except (TypeError, ValueError): return 1

def trip_weighted(sink:UOp, cost:Callable[[UOp], dict[str, float]|None]) -> collections.Counter:
  """Sum `cost(u)` over every op in `sink`, each weighted by the product of its enclosing RANGE trip counts.
  The key "ops" counts every non-structural op (an instruction-count proxy)."""
  out: collections.Counter = collections.Counter()
  for u in sink.toposort():
    if u.op in _STRUCTURAL: continue
    w = math.prod(trip_count(r) for r in u.ranges)
    out["ops"] += w
    if (c := cost(u)) is not None:
      for k, v in c.items(): out[k] += w * v
  return out
