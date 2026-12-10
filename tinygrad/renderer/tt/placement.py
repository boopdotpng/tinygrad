"""Step 4, choose: which engine computes each value, picked by the cost model.

Placement is a choice per node of the kernel's ALU DAG between the spaces that may hold its result (DESIGN.md "Placement"):
- **FPU**: an ELW op on two tiles from memory through SrcA/SrcB (`lower.elw_operands`), TF32 operands;
- **SFPU**: part of one fused fp32 SFPU program over Dst values.
Both run on trisc1, in order: a choice trades unpack work (two Src tiles vs one Dst tile) against FPU vs SFPU cycles.
Reductions, broadcasts and transposes have one legal space each today (FPU pools, SrcB + MOVB2D, SrcA + MOVA2D), so they are
not choices. `candidates` is the legality pass, `choose` prices every assignment with `cost.estimate` and keeps the cheapest,
and `lower.stage_tiles` materializes it (the moves between spaces become STAGEs).

The search is static and cheap: a kernel has a handful of candidate nodes, each assignment is one lowering (~5 ms) plus one
cost run (~5 ms). More than `MAX_EXHAUSTIVE` candidates fall back to greedy single flips from the rule plan.

`TT_PLACE` picks the mode: `cost` (default), `rules` (FPU only for an ELW feeding a store or a reduction, the old rule), `sfpu`
(nothing on the FPU), `fpu` (every candidate on the FPU), `random:<seed>`. Every mode must lower correctly: the cost model only
chooses among legal plans."""
from __future__ import annotations
import itertools, random
from dataclasses import dataclass
from tinygrad.codegen.opt import KernelOptError
from tinygrad.helpers import DEBUG, getenv
from tinygrad.uop.ops import Ops, UOp

# ops the SFPU decomposes into polynomials: anything they read stays exact fp32 (never rounded to TF32 in SrcA/SrcB), DESIGN.md
# "fp32-only values never enter SrcA/SrcB"
TRANSCENDENTAL = {Ops.EXP2, Ops.LOG2, Ops.SIN, Ops.SQRT, Ops.RECIP, Ops.FDIV, Ops.POW}
def compares_values(u:UOp) -> bool:
  """An equality of two computed values (x == x.max() in argmax): rounding either one to TF32 makes it false. An order comparison
  (x < y, maximum) only flips for values within a TF32 ulp, a rounding error like any other; one against a constant keeps its
  answer (rounding is monotonic and keeps the sign)."""
  from tinygrad.renderer.tt.ops import const_arg
  return u.op in (Ops.CMPNE, Ops.CMPEQ) and all(const_arg(s) is None for s in u.src)
MAX_EXHAUSTIVE = 6

@dataclass(frozen=True)
class Plan:
  fpu: frozenset[UOp] = frozenset()     # ALU nodes computed by an FPU ELW op; every other value is SFPU work
  def substitute(self, m:dict[UOp, UOp], rewrite) -> Plan:
    """The same plan on a graph whose leaves `m` replaced (`rewrite(node, m)` rebuilds a node over the new leaves)."""
    return Plan(frozenset(rewrite(u, m) for u in self.fpu) | self.fpu) if m else self

@dataclass
class Choice:
  plan: Plan
  cycles: float
  stages: int
  note: str = ""

def fp32_only(sink:UOp) -> set[UOp]:
  """The ALU nodes a transcendental or a comparison reads, directly or through other ALU nodes (never through a tile read or a
  reduction)."""
  out: set[UOp] = set()
  for u in sink.toposort():
    if u.op in TRANSCENDENTAL or compares_values(u):
      out |= {n for s in u.src for n in s.toposort(gate=lambda n: n.op not in (Ops.INDEX, Ops.REDUCE))}
  return out

def candidates(sink:UOp) -> list[UOp]:
  """The nodes with a real choice: an FPU ELW op is legal (two float tiles from memory, broadcastable through SrcB) and they don't
  feed a transcendental."""
  from tinygrad.renderer.tt.lower import elw_operands
  exact = fp32_only(sink)
  return [u for u in sink.toposort() if u not in exact and elw_operands(u) is not None]

def rule_plan(sink:UOp, cands:list[UOp]) -> Plan:
  """The previous fixed rule: FPU only for an ELW op whose value is stored or reduced directly."""
  roots = {u.src[1] for u in sink.toposort() if u.op is Ops.STORE} | {u.src[0] for u in sink.toposort() if u.op is Ops.REDUCE}
  return Plan(frozenset(u for u in cands if u in roots))

def price(sink:UOp, plan:Plan) -> Choice:
  from tinygrad.renderer.tt.lower import stage_tiles
  from tinygrad.renderer.tt.ops import insert_sync, lower_tile_ops
  from tinygrad.renderer.tt.cost import estimate
  placed = stage_tiles(sink, plan)
  synced = insert_sync(lower_tile_ops(placed))
  stages = sum(u.op is Ops.STAGE for u in placed.toposort())
  return Choice(plan, estimate(synced).cycles, stages)

def search(sink:UOp, cands:list[UOp]|None=None) -> list[Choice]:
  """Every plan tried, cheapest first (ties: fewer staged moves, then fewer FPU ops). Illegal plans (a lowering error) drop out."""
  cands = candidates(sink) if cands is None else cands
  if len(cands) <= MAX_EXHAUSTIVE:
    plans = [Plan(frozenset(c for c, on in zip(cands, bits) if on)) for bits in itertools.product((0, 1), repeat=len(cands))]
  else:
    base = rule_plan(sink, cands)
    plans = [base, Plan(), Plan(frozenset(cands))] + [Plan(base.fpu ^ {c}) for c in cands]
  out = []
  for plan in dict.fromkeys(plans):
    try: out.append(price(sink, plan))
    except (KernelOptError, NotImplementedError) as e:
      if DEBUG >= 4: print(f"TT placement: plan with {len(plan.fpu)} FPU ops is illegal: {e}")
  return sorted(out, key=lambda c: (round(c.cycles), c.stages, len(c.plan.fpu)))

def choose(sink:UOp) -> Plan:
  cands = candidates(sink)
  mode = getenv("TT_PLACE", "cost")
  if mode == "rules": return rule_plan(sink, cands)
  if mode == "sfpu": return Plan()
  if mode == "fpu": return Plan(frozenset(cands))
  if mode.startswith("random:"):
    rng = random.Random(int(mode.split(":")[1]))
    return Plan(frozenset(c for c in cands if rng.random() < 0.5))
  if mode != "cost": raise ValueError(f"TT_PLACE={mode}: cost, rules, sfpu, fpu or random:<seed>")
  if not cands: return Plan()
  tried = search(sink, cands)
  if not tried: return rule_plan(sink, cands)
  if DEBUG >= 3:
    for c in tried: print(f"TT placement: {len(c.plan.fpu)}/{len(cands)} on the FPU: {c.cycles:.0f} cycles, {c.stages} stages")
  return tried[0].plan
