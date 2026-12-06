"""Blackhole hardware counters for PROFILE/VIZ: the Tensix perf counter banks and the NIU (NoC interface) counters.

Ported from blackhole-py tinybh/counters.py. The hcq3-v1 firmware zeroes and starts the 5 Tensix banks of each worker before a
PKT_EXEC with EXEC_PROFILE and stops them after it (fw/worker.c perf_cmd), so the counts of a launch stay in the worker's debug
registers until the next profiled launch. The host reads them, and snapshots the free running NIU counters around the launch.

Future firmware: a PKT_PMC_DUMP packet (or EXEC_PROFILE writing the banks into a per-launch DRAM slot from the worker BRISC after
perf_cmd(2), like AMD's COPY_DATA from the perf registers) would capture every launch of a batch without the host synchronizing
after each one; the record layout below (cycles, then EVENTS in order) is what such a dump would carry per core."""
from __future__ import annotations
from dataclasses import dataclass, field
from tinygrad.helpers import ProfileEvent

DEBUG_REGS = 0xFFB12000
# (ref_period, mode, control, out_l, out_h) offsets of each bank from DEBUG_REGS (tt-1xx RISCV_DEBUG_REG_PERF_CNT_*)
BANKS = {"instrn": (0x0, 0x4, 0x8, 0x100, 0x104), "unpack": (0xC, 0x10, 0x14, 0x108, 0x10C),
         "fpu": (0x18, 0x1C, 0x20, 0x120, 0x124), "l1": (0x30, 0x34, 0x38, 0x118, 0x11C),
         "pack": (0xF0, 0xF4, 0xF8, 0x110, 0x114)}
MUX_CTRL, L1_MUX_MASK = 0x218, 0x7 << 4
PERF_CNT_ALL = 0x3C # starts only INSTRN and FPU and leaves them running; kept at 0
# The INSTRN, UNPACK and PACK banks stop with the Tensix clock gated; FPU and L1 always count, so the L1 bank's reference count is
# the length of a core's counter window (its share of the launch). Event selects: tt-llk tools/include/perf_counters/blackhole.h.
EVENTS:dict[str, tuple[str, int]] = {
  "fpu": ("fpu", 0), "sfpu": ("fpu", 1), "math": ("fpu", 257),
  "math_src_ready": ("unpack", 0), "math_not_d2s_stalled": ("unpack", 1),
  "math_instr_started": ("unpack", 3), "math_instr_avail": ("unpack", 4),
  "srcb_write_req": ("unpack", 5), "srca_write_req": ("unpack", 6),
  "unpack0_busy": ("unpack", 7), "unpack1_busy": ("unpack", 8),
  "pack_dest_read_req": ("pack", 11), "pack_busy": ("pack", 18),
  # L1 mux 0: unpacker 0 port, the RISC and TRISC TDMA bundles, NoC ring 0 in/out (cycles with a request at the port)
  "l1_unpacker0": ("l1", 0), "l1_risc": ("l1", 2), "l1_trisc": ("l1", 3),
  "l1_noc0_out0": ("l1", 4), "l1_noc0_out1": ("l1", 5), "l1_noc0_in0": ("l1", 6), "l1_noc0_in1": ("l1", 7),
  "l1_unpacker0_grant": ("l1", 256), "l1_noc0_in0_grant": ("l1", 262), "l1_noc0_in1_grant": ("l1", 263),
  # coprocessor threads: 0 unpack, 1 math, 2 pack
  "stall_t0": ("instrn", 24), "stall_t1": ("instrn", 25), "stall_t2": ("instrn", 26),
  "wait_srca_clear": ("instrn", 27), "wait_srcb_clear": ("instrn", 28),
  "wait_srca_valid": ("instrn", 29), "wait_srcb_valid": ("instrn", 30),
  "wait_unpack_idle_t0": ("instrn", 32), "wait_math_idle_t0": ("instrn", 34), "wait_sem_t0": ("instrn", 35),
  "wait_semfull_t0": ("instrn", 36), "wait_math_idle_t1": ("instrn", 43), "wait_sem_t1": ("instrn", 44),
  "wait_semfull_t1": ("instrn", 45), "wait_sfpu_idle_t1": ("instrn", 48),
  "wait_pack_idle_t2": ("instrn", 51), "wait_math_idle_t2": ("instrn", 52), "wait_sem_t2": ("instrn", 53),
  "wait_semfull_t2": ("instrn", 54),
  "math_avail_t1": ("instrn", 16), "unpack_avail_t0": ("instrn", 18), "pack_avail_t2": ("instrn", 23),
  "instrs_t0": ("instrn", 256), "instrs_t1": ("instrn", 264), "instrs_t2": ("instrn", 272),
}
CYCLE_EVENTS = {e for e in EVENTS if not e.startswith("instrs_") and e not in ("math_instr_started", "srca_write_req", "srcb_write_req",
                                                                                    "pack_dest_read_req")}
DRAM_PIN_GBS = 514.6 # 8 GDDR6 controllers at 2.01 GHz (boop-docs hardware/gddr6.md)

# NIU counters (NOC_STATUS index): worker initiator side, worker target side, DRAM port target side
NIU = (0xFFB20000, 0xFFB30000) # NoC0, NoC1
NIU_MST = {"rd_words": 0x3, "rd_reqs": 0x5, "np_wr_words": 0x8, "p_wr_words": 0x9, "np_wr_reqs": 0xA, "p_wr_reqs": 0xB}
NIU_SLV = {"slv_rd_words": 0x33, "slv_rd_reqs": 0x35, "slv_np_wr_words": 0x38, "slv_p_wr_words": 0x39}
# bytes per NIU data word (a NoC flit): a 1 MB host copy into DRAM is 16384 DRAM port write words on p150a. A request smaller than a flit
# still takes one, so words count link occupancy, and words per request shows how well a kernel fills the flits it moves
NOC_WORD = 64
# The host reads these counters through a NoC0 TLB, so each snapshot adds one NoC0 slave read (1 req, 1 word) per register read on
# that core: 20 per worker (10 registers x 2 NIUs) and 8 per DRAM port, measured idle on p150a.
HOST_READS_WORKER, HOST_READS_DRAM = 2 * len(NIU_MST | NIU_SLV), 2 * len(NIU_SLV)

def launch_cores(nworkers:int, rows:int) -> list[tuple[int, int]]:
  """the NoC cores the CP sends a launch of nworkers to, gy rows per column (fw/cp.c set_dest): column by column, the last partial"""
  cols = (nworkers + rows - 1) // rows
  rows, partial = (nworkers, 0) if cols == 1 else (rows, nworkers % rows)
  phys_x = lambda lx: lx + 1 if lx < 7 else lx + 3 # NoC columns 8 and 9 aren't Tensix
  return [(phys_x(c), r + 2) for c in range(cols) for r in range(partial if partial and c == cols - 1 else rows)]

@dataclass(frozen=True)
class ProfileTTPMCEvent(ProfileEvent):
  device:str; kern:int; exec_tag:int; name:str # noqa: E702
  us:float                                     # the launch's time, from the CP timestamps around it (or its longest core window)
  aiclk:float                                  # MHz
  cores:tuple[tuple[int, int], ...]
  cycles:tuple[int, ...]                       # per core: the length of its counter window
  ev:dict[str, tuple[int, ...]]                # per core: the Tensix events
  noc:dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = field(default_factory=dict)  # per NoC, per core: worker NIU deltas
  dram:dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = field(default_factory=dict) # per NoC, per DRAM port: DRAM NIU deltas
  us_from_window:bool = False                  # the CP timestamps were empty: us is the longest core counter window

class TTCounters:
  def __init__(self, iface, dram_ports:list[tuple[int, int]]):
    self.iface, self.dram_ports, self.ready = iface, dram_ports, set()
    self.by_bank:dict[str, list[tuple[str, int]]] = {}
    for e, (bank, sel) in EVENTS.items(): self.by_bank.setdefault(bank, []).append((e, sel))

  def setup(self, cores):
    rd, wr = self.iface.read32, self.iface.write32
    for core in cores:
      if core in self.ready: continue
      wr(core, DEBUG_REGS + PERF_CNT_ALL, 0)
      for rp, mode, *_ in BANKS.values():
        wr(core, DEBUG_REGS + rp, 0xFFFFFFFF)
        wr(core, DEBUG_REGS + mode, 0)
      wr(core, DEBUG_REGS + MUX_CTRL, rd(core, DEBUG_REGS + MUX_CTRL) & ~L1_MUX_MASK) # L1 mux 0
      self.ready.add(core)

  def _niu(self, cores, idx:dict[str, int]) -> dict[str, list[list[int]]]:
    out = {k: [[0] * len(cores) for _ in NIU] for k in idx}
    for j, core in enumerate(cores):
      for n, base in enumerate(NIU):
        for k, i in idx.items(): out[k][n][j] = self.iface.read32(core, base + 0x200 + 4 * i)
    return out

  def niu_snapshot(self, workers) -> tuple[dict, dict]: return self._niu(workers, NIU_MST | NIU_SLV), self._niu(self.dram_ports, NIU_SLV)

  def read_tensix(self, workers) -> tuple[list[int], dict[str, list[int]]]:
    rd, wr = self.iface.read32, self.iface.write32
    cycles, ev = [0] * len(workers), {e: [0] * len(workers) for e in EVENTS}
    for j, core in enumerate(workers):
      cycles[j] = rd(core, DEBUG_REGS + BANKS["l1"][3])
      for bank, sels in self.by_bank.items():
        _, mode, _, _, out_h = BANKS[bank]
        for e, sel in sels:
          wr(core, DEBUG_REGS + mode, sel << 8)
          while rd(core, DEBUG_REGS + mode) != sel << 8: pass
          ev[e][j] = rd(core, DEBUG_REGS + out_h)
    return cycles, ev

def niu_delta(a:dict, b:dict, host_reads:int) -> dict[str, tuple[tuple[int, ...], ...]]:
  out = {k: tuple(tuple((y - x) & 0xFFFFFFFF for x, y in zip(ra, rb)) for ra, rb in zip(a[k], b[k])) for k in a}
  for k in ("slv_rd_words", "slv_rd_reqs"): # the host's own reads on NoC0
    if k in out: out[k] = (tuple(max(v - host_reads, 0) for v in out[k][0]), *out[k][1:])
  return out

# ***** the summary: one table, the same in DEBUG, VIZ and the CLI

def _stats(v) -> tuple[float, int, int]: return (sum(v) / len(v), min(v), max(v)) if v else (0.0, 0, 0)
def _tot(d:dict, *ks) -> int: return sum(sum(sum(n) for n in d[k]) for k in ks if k in d)
def _si(v:float, unit:str) -> str:
  for p, d in (("T", 1e12), ("G", 1e9), ("M", 1e6), ("K", 1e3)):
    if abs(v) >= d: return f"{v / d:.2f} {p}{unit}"
  return f"{v:.0f} {unit}"

def _flits(d:dict, *words:str) -> str: return f"{(n:=_tot(d, *words))} flits ({_si(n * NOC_WORD, 'B')})"
def _per_req(d:dict, words:tuple[str, ...], reqs:tuple[str, ...]) -> str:
  return f" in {n} reqs ({_tot(d, *words) / n:.1f} flits/req)" if (n:=_tot(d, *reqs)) else ""

WAITS = ("wait_srca_valid", "wait_sem_t0", "wait_sem_t1", "wait_sem_t2", "wait_semfull_t0", "wait_semfull_t1", "wait_semfull_t2",
         "wait_unpack_idle_t0", "wait_pack_idle_t2")
L1_PORTS = ("l1_unpacker0", "l1_risc", "l1_trisc", "l1_noc0_out0", "l1_noc0_out1", "l1_noc0_in0", "l1_noc0_in1")

def summary(e:ProfileTTPMCEvent) -> list[tuple[str, str|float]]:
  """(metric, value) rows: core windows, DRAM bandwidth, busy %, waits, L1 ports and NoC bytes"""
  window = [max(c, 1) for c in e.cycles]
  pct = lambda k: 100 * sum(v / w for v, w in zip(e.ev.get(k, ()), window)) / len(window) if window else 0.0
  m, lo, hi = _stats(e.cycles)
  rows:list[tuple[str, str|float]] = [("Cores", len(e.cores)), ("Core window cycles", f"{m:.0f} (min {lo}, max {hi})")]
  rows.append(("Time", f"{e.us:.2f} us" + (" (longest core window)" if e.us_from_window else "")))
  if e.dram:
    rd, wr = _tot(e.dram, "slv_rd_words") * NOC_WORD, _tot(e.dram, "slv_np_wr_words", "slv_p_wr_words") * NOC_WORD
    gbs = (rd + wr) / (e.us * 1e-6) / 1e9 if e.us > 0 else 0.0
    rows += [("DRAM bandwidth", f"{gbs:.1f} GB/s of flits ({100 * gbs / DRAM_PIN_GBS:.1f}% of {DRAM_PIN_GBS} pin)"),
             ("DRAM read", _flits(e.dram, "slv_rd_words") + _per_req(e.dram, ("slv_rd_words",), ("slv_rd_reqs",))),
             ("DRAM write", _flits(e.dram, "slv_np_wr_words", "slv_p_wr_words"))]
  rows += [("Math busy", f"{pct('math'):.1f}% (fpu {pct('fpu'):.1f}%, sfpu {pct('sfpu'):.1f}%)"),
           ("Unpack busy", f"{pct('unpack0_busy'):.1f}%"), ("Pack busy", f"{pct('pack_busy'):.1f}%")]
  rows += [(f"Wait {k[5:]}", f"{pct(k):.1f}%") for k in WAITS]
  rows += [(f"L1 port {k[3:]}", f"{pct(k):.1f}%") for k in L1_PORTS]
  if e.noc:
    rows += [("NoC worker read", _flits(e.noc, "rd_words") + _per_req(e.noc, ("rd_words",), ("rd_reqs",))),
             ("NoC worker write", _flits(e.noc, "np_wr_words", "p_wr_words") +
              _per_req(e.noc, ("np_wr_words", "p_wr_words"), ("np_wr_reqs", "p_wr_reqs"))),
             ("NoC L1 served", _flits(e.noc, "slv_rd_words"))]
  return rows

def pmc_table(e:ProfileTTPMCEvent) -> dict:
  """the VIZ PMC table: the summary, then every Tensix event with a nested per-core table (like AMD's per-WGP samples)"""
  rows:list[list] = [[k, v] for k, v in summary(e)]
  cols = ["X", "Y", "window", "value", "% window"]
  for k, v in e.ev.items():
    per_core = [[x, y, c, n, f"{100 * n / max(c, 1):.1f}%" if k in CYCLE_EVENTS else ""] for (x, y), c, n in zip(e.cores, e.cycles, v)]
    rows.append([k, sum(v), {"cols": cols, "rows": per_core}])
  return {"rows": rows, "cols": ["Name", "Value"], "detail_debug": 3}

def format_event(e:ProfileTTPMCEvent) -> str:
  s = dict(summary(e))
  head = (f"{e.name}: {e.us:.2f} us{' (core window)' if e.us_from_window else ''} ({e.us * e.aiclk:.0f} cycles @ {e.aiclk:.0f} MHz) "
          f"on {len(e.cores)} cores, core window {s['Core window cycles']}")
  lines = [head]
  if "DRAM bandwidth" in s: lines.append(f"  dram     {s['DRAM bandwidth']}  rd {s['DRAM read']}  wr {s['DRAM write']}")
  lines.append(f"  busy     math {s['Math busy']}  unpack {s['Unpack busy']}  pack {s['Pack busy']}")
  lines.append("  waits    " + "  ".join(f"{k[5:]} {s[f'Wait {k[5:]}']}" for k in WAITS))
  lines.append("  l1       " + "  ".join(f"{k[3:]} {s[f'L1 port {k[3:]}']}" for k in L1_PORTS))
  if "NoC worker read" in s: lines.append(f"  noc      rd {s['NoC worker read']}  wr {s['NoC worker write']}  l1 served {s['NoC L1 served']}")
  return "\n".join(lines)
