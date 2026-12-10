"""The compute cost model: a timed run of the synced TRISC programs from the input CBs to the output CBs.

It ranks candidates (placements) against each other; it is not a cycle-exact predictor. The NoC is outside the model: the
firmware's stream engine keeps every IN full and every OUT drained at the hardware's rate whatever the kernel does
(`streams.py`), so an IN signals and an OUT frees the moment the channel allows. What's left is what the core's compute pipeline
(unpack on trisc0, FPU then SFPU on trisc1, pack on trisc2, and their channels) can sustain. Each role runs its program in order
through the same loops, first/last gating and channel counters isel emits (`isel.emit_role`), each op taking its cycles from the
table below; roles block on channel counts exactly like the hardware, so pipelining across the three threads, a deeper CB, Dst
halves and blocks come out of the run. Work on one thread adds: the FPU and the SFPU share trisc1 (boop-docs PIPE.md).

Every op costs a fixed part (setup, stalls) plus a part per 16x16 tile; config words a loop doesn't change are set before it
(`dst.hoist_config`) and not charged. Deterministic and cheap (op costs are cached per node): the placement search calls it per candidate."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
import functools
from math import prod
from tinygrad.helpers import ceildiv
from tinygrad.uop.ops import UOp
from tinygrad.renderer.tt.ops import TTOps, ChannelInstruction, TileInstruction, code, is_stream, tile_ins, role_programs, event_owner

# ---- cycle table (Tensix clock). Every number names its source; "est" = not measured directly ----
# pipe = boop-docs data/overlap.json pipe-components / pipe-pack (card 1, 2026-12-09, tinygrad's words, one unit per thread)
FPU_INSTR = 1.0          # boop-docs data/fpu.json#issue: ELW*/GAPOOL/GMPOOL/MOVB2D/MOVD2x, 1 per 8x16 block per fidelity phase
FPU_CHAIN = 6.0          # fpu.json#dst-chain: accumulating into the same 8x16 block re-issues every 6 cycles
MOVA2D_8ROW = 1.5        # fpu.json#moves
STALLWAIT = 2.5          # sync.json#stallwait: condition already met 2-3
MATH_SETUP = 10.0        # pipe: an SFPU op's fixed part (SETC16, SETRWC, stalls) is 7-10; est the same for an FPU op
ELWMUL_TILE = 34.0 - MATH_SETUP  # pipe: an ELWMUL HiFi4 op (ZEROACC + 8 ELWMUL) costs its thread 34 per tile
SFPU_WORD = 1.09         # pipe: SFPU exp 472 words in 514 cycles, issued from a RISC loop
UNPACK_DST = 40.0        # est: pipe 64 per tile with the 23-word config re-emitted per tile, minus those words
UNPACK_SRC = 35.0        # est: pipe 120 per A + B pair (60 each) with the config re-emitted per tile, minus ~20 words each
PACK_FIXED = 8.0         # pipe-pack: the WRCFG of the L1 address and its STALLWAIT(CFG)
PACK_TILE = 8.0          # pipe-pack: 8 per tile (4 PACRs of an fp32 16x16)
SEM_SYNC = 2.0           # sync.json#semaphores: SEMWAIT + SEMPOST + SEMGET = 4 per pair
CB_WAIT = 12.25          # riscv.json#loads: an L1 counter poll (lw + fence) that is already satisfied
CB_SIGNAL_TRISC = 35.0   # pipe-pack: drain + signal 12-35 (STALLWAIT(SYNC) + Tensix idle via PC buffer + fences + sw)
CB_LATENCY = 29.5        # sync.json#riscsync: L1 word handoff between RISCs
SEM_LATENCY = 10.0       # overlap.json#epilogue-sync: T1 -> T2 Dst handoff

@functools.cache
def sfpu_cost(x:UOp) -> tuple[float, float]:
  """An SFPU program's (fixed, work) cycles: its words, prologue once and body once per footprint (`isel.sfpu_program`, the
  same build isel emits; hazard NOPs included)."""
  from tinygrad.renderer.tt.isel import acc_words, lane_reduce_words, sfpu_program
  # a lane reduction / an accumulator step: its words at placeholder rows (the rows don't change the count). An accumulator's
  # first step copies, the rest combine: charge the combine
  if (mode:=tile_ins(x).mode).startswith("LANES_"): return MATH_SETUP + STALLWAIT, SFPU_WORD * len(lane_reduce_words(x, 0, 16, 32))
  if mode.startswith("ACC_"): return MATH_SETUP + STALLWAIT, SFPU_WORD * len(acc_words(x, False))
  rows:dict = {}
  pre, body, nops, nfp, _ = sfpu_program(x, lambda u: rows.setdefault(u, 16*len(rows)), 240, 256)
  return MATH_SETUP + STALLWAIT, SFPU_WORD * (len(pre) + nops + nfp*len(body))

@functools.cache
def op_cost(x:UOp) -> float:
  """Cycles the issuing role is busy with tile op `x`, one tile (its unit runs it to completion before the role signals)."""
  i: TileInstruction = tile_ins(x)
  n = prod(i.shape)
  if i.op in (TTOps.IN, TTOps.OUT): return 0.0   # the stream engine: the NoC is outside the model
  if i.op is TTOps.FILL: return 4.0 * n            # a sw per datum
  if i.op is TTOps.UNPACK: return UNPACK_DST if i.mode == "dst" else UNPACK_SRC
  if i.op is TTOps.PACK: return PACK_FIXED + PACK_TILE * n / 256
  if i.op is TTOps.SFPU: return sum(sfpu_cost(x))
  blocks = ceildiv(ceildiv(n, 16), 8)
  fpu = MATH_SETUP + STALLWAIT
  if i.mode in ("ELWADD", "ELWSUB"): return fpu + blocks * FPU_INSTR
  if i.mode == "ELWMUL": return MATH_SETUP + ELWMUL_TILE
  if i.mode == "GAPOOL": return fpu + FPU_INSTR + FPU_CHAIN   # ZEROACC/seed + 2 chained phases
  if i.mode == "GMPOOL": return fpu + FPU_INSTR
  if i.mode == "MOVB2D": return fpu + 1 + ceildiv(n, 64 if i.bcast == "col" else 128) * FPU_INSTR
  if i.mode == "MOVA2D": return fpu + blocks * MOVA2D_8ROW
  raise NotImplementedError(f"TT cost of {i.op} {i.mode}")

def event_cycles(e:ChannelInstruction) -> float:
  if is_stream(e.role): return 0.0
  if e.channel.kind != "CB": return SEM_SYNC
  return CB_WAIT if e.op is TTOps.WAIT else CB_SIGNAL_TRISC

# ---- the timed run ----

@dataclass
class RoleTime:
  busy: float = 0.0                                   # cycles running ops and events
  waits: dict[str, float] = field(default_factory=lambda: defaultdict(float))  # cycles blocked, by "kind producer->consumer"
  end: float = 0.0

@dataclass
class Estimate:
  cycles: float                  # one core, first op to last
  iterations: int                # tiles of that core: iterations of its innermost loops
  roles: dict[str, RoleTime]
  @property
  def per_iteration(self) -> float: return self.cycles / max(self.iterations, 1)
  @property
  def bottleneck(self) -> str: return max((r for r in self.roles if not is_stream(r)), key=lambda r: self.roles[r].busy, default="streams")
  def __str__(self) -> str:
    lines = [f"predicted {self.cycles:.0f} cycles = {self.per_iteration:.1f} per tile x {self.iterations}, bottleneck {self.bottleneck}"]
    for r, t in self.roles.items():
      if is_stream(r): continue
      w = ", ".join(f"{k} {v/max(self.cycles,1):.0%}" for k, v in sorted(t.waits.items(), key=lambda kv: -kv[1]) if v > 0)
      lines.append(f"  {r:7s} busy {t.busy/max(self.cycles,1):6.1%}" + (f"  waits: {w}" if w else ""))
    return "\n".join(lines)

def _expand(program:list[UOp], owner:dict, ops:dict, res) -> list[tuple]:
  """The steps a role runs, in order, with every loop unrolled: ("op", x, cycles) / ("wait"|"signal", channel instr, count).
  Loops and channel iterations follow `isel.role_graph`: each item runs in the loops `isel.place_events` places it in, a channel
  steps once per iteration of its buffer's loops, and an event left inside loops its buffer isn't indexed by waits on their first
  iteration and signals on their last."""
  from tinygrad.renderer.tt.isel import place_events
  placed = place_events(program, owner, ops, res)
  n = lambda r: int(r.vmax)+1
  steps: list[tuple] = []
  def walk(i:int, env:dict):
    # run placed[i:] at the current loop nest; returns at the end of the program or when a loop of env closes
    while i < len(placed):
      x, need = placed[i]
      if any(r not in need for r in env): return i
      if (new:=[r for r in need if r not in env]):
        r = new[0]
        start = i
        for v in range(n(r)): i = walk(start, {**env, r:v})
        continue
      if isinstance(e:=code(x), ChannelInstruction):
        buf = res.loops[ops[e.channel.producer]]
        edge = [(env[r], n(r)-1) for r in env if r not in buf]
        if all((v == 0) if e.op is TTOps.WAIT else (v == last) for v, last in edge):
          it = 0
          for r in buf: it = it*n(r) + env[r]
          steps.append(("wait" if e.op is TTOps.WAIT else "signal", e, it))
      else: steps.append(("op", x, op_cost(x)))
      i += 1
    return i
  walk(0, {})
  return steps

def estimate(synced:UOp) -> Estimate:
  """Run the role programs of one core (every core runs the same programs; trip counts are the per-core loops)."""
  from tinygrad.renderer.tt.isel import allocate, channel_depth, op_loops
  res, owner, programs = allocate(synced), event_owner(synced), role_programs(synced)
  ops = {e.channel.producer:owner[x] for x in owner if isinstance(e:=code(x), ChannelInstruction) and e.free == (e.op is TTOps.WAIT)}
  steps = {role: _expand(p, owner, ops, res) for role, p in programs.items()}
  iterations = max((prod(int(r.vmax)+1 for r in op_loops(x)) for x in synced.toposort() if tile_ins(x) is not None), default=1)
  # (channel, free?) -> times at which its count reached 1, 2, ... (a signal writes count = iteration + 1)
  posted: dict[tuple, dict[int, float]] = defaultdict(dict)
  t = {r: 0.0 for r in steps}
  pc = {r: 0 for r in steps}
  times = {r: RoleTime() for r in steps}
  def ready(e:ChannelInstruction, it:int) -> float|None:
    producer = e.free  # the producer waits for free slots: count >= it + 1 - depth; the consumer for full ones: count >= it + 1
    need = it + 1 - (channel_depth(e.channel.kind) if producer else 0)
    if need <= 0: return 0.0
    return posted[(e.channel, e.free)].get(need)
  while any(pc[r] < len(steps[r]) for r in steps):
    progress = False
    for r in steps:
      while pc[r] < len(steps[r]):
        kind, x, arg = steps[r][pc[r]]
        if kind == "op":
          t[r] += arg; times[r].busy += arg
        elif kind == "wait":
          if (at:=ready(x, arg)) is None: break
          lat = 0.0 if is_stream(r) else CB_LATENCY if x.channel.kind == "CB" else SEM_LATENCY
          if at > 0 and at + lat > t[r]:
            times[r].waits[f"{x.channel.kind} {'free' if x.free else 'full'}"] += at + lat - t[r]
            t[r] = at + lat
          c = event_cycles(x); t[r] += c; times[r].busy += c
        else:
          c = event_cycles(x); t[r] += c; times[r].busy += c
          # a signal of a free slot answers the producer's wait; of a full one the consumer's
          posted[(x.channel, x.free)][arg + 1] = t[r]
        pc[r] += 1
        progress = True
    if not progress: raise RuntimeError("TT cost model: the role programs deadlock")
  for r in steps: times[r].end = t[r]
  return Estimate(max(t.values(), default=0.0), iterations, times)
