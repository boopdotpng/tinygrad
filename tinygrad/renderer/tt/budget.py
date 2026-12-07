"""Refuse TT kernels whose lowering is pathological (per-lane NoC traffic, long RISC loops) before they ever run."""
from __future__ import annotations
import math
from tinygrad.helpers import ansistrip
from tinygrad.uop.ops import Ops, UOp
from tinygrad.codegen.late.budget import KERNEL_BUDGET, KernelBudgetError, trip_weighted
from tinygrad.renderer.tt.rv32 import RVOps
from tinygrad.runtime.autogen.tt import hw

# Measured on Blackhole (boop-docs/notes/noc_findings.md): a blocking DRAM read round trip is ~430 cycles, a write ack ~330,
# and one RISC streams ~60 B/cycle per NoC. The model is a per-core lower bound on the busiest RISC.
CLK_HZ, SYNC_READ_CYC, SYNC_WRITE_CYC, NOC_BYTES_PER_CYC, KAPI_CALL_CYC = 1.35e9, 430, 330, 60.0, 25
# A NoC transaction smaller than a 64 B flit only makes sense for a handful of scalars, never per tile lane.
MAX_SMALL_DMA = 256  # per core, per kernel. do not remove or change
MAX_KERNEL_US = 20000  # modeled per-core time of the busiest RISC. do not remove or change

def _cval(u:UOp):
  while u.op is Ops.CAST: u = u.src[0]
  return u.arg if u.op is Ops.CONST else None

def _cost(u:UOp) -> dict[str, float]|None:
  if u.op is not Ops.CALL or u.body.op is not Ops.NATIVE or u.body.arg.code is not RVOps.CALL_KAPI: return None
  entry, *args = u.src_without_body
  if (e := _cval(entry)) == hw.KAPI_L1_COPY: return {"l1_copy": 1, "cyc": KAPI_CALL_CYC}
  if e != hw.KAPI_DMA: return {"cyc": KAPI_CALL_CYC}
  # KAPI_DMA(off, &ext, l1, size, tid, write, niu); tid == 0 is synchronous
  size, tid, write = args[3], args[4], args[5]
  nbytes = _cval(size) if _cval(size) is not None else int(size.vmax)
  sync, is_write = _cval(tid) == 0, _cval(write) == 1
  cyc = KAPI_CALL_CYC + ((SYNC_WRITE_CYC if is_write else SYNC_READ_CYC) if sync else nbytes / NOC_BYTES_PER_CYC)
  return {"dma": 1, "dma_sync": int(sync), "dma_small": int(nbytes < 64), "bytes": nbytes, "cyc": cyc}

def role_costs(lowered:UOp) -> dict[str, dict]:
  from tinygrad.renderer.tt import Role
  out = {}
  for u in lowered.src:
    if u.op is Ops.CALL and u.body.op is Ops.NATIVE and isinstance(r := u.body.arg.code, Role):
      c = trip_weighted(UOp.sink(*u.src_without_body), _cost)
      c["cyc"] += c["ops"]  # ~1 cycle per other op: optimistic for RV32 loops and Tensix pushes
      out[r.name] = c
  return out

def check_budget(kernel:UOp, lowered:UOp) -> None:
  costs = role_costs(lowered)
  if not costs: return
  name = ansistrip(kernel.arg.name) if kernel.arg is not None else "?"
  cores = math.prod(int(u.vmax) + 1 for u in kernel.toposort() if u.op is Ops.SPECIAL)
  uniq = sum(b.max_numel() * b.dtype.itemsize for b in {u for u in kernel.toposort() if u.op is Ops.PARAM})
  crit = max(costs, key=lambda r: costs[r]["cyc"])
  us = costs[crit]["cyc"] / CLK_HZ * 1e6
  ideal_us = uniq / max(cores, 1) / NOC_BYTES_PER_CYC / CLK_HZ * 1e6
  small = max(c["dma_small"] for c in costs.values())
  summary = (f"{name}: {cores} cores, ~{us:.1f} us modeled on {crit} (data-movement floor {ideal_us:.2f} us), " +
             ", ".join(f"{r}: {int(c['dma'])} dma ({int(c['dma_sync'])} sync, {int(c['dma_small'])} <64B, {int(c['bytes'])} B), {int(c['ops'])} ops"
                       for r, c in costs.items()))
  if KERNEL_BUDGET: print(f"TT budget {summary}")
  problems = []
  if small > MAX_SMALL_DMA: problems.append(f"{small} sub-64B NoC transactions per core (limit {MAX_SMALL_DMA}): per-lane DMA")
  if us > MAX_KERNEL_US: problems.append(f"modeled {us:.0f} us per core (limit {MAX_KERNEL_US})")
  # do not remove or change: a refused kernel means the lowering is wrong; fix the lowering, never the limits or this check
  if problems: raise KernelBudgetError(f"TT lowering refused, {'; '.join(problems)}\n  {summary}")
