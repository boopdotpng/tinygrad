"""Data movement is a stream table: what BRISC and NCRISC do, derived from the synced graph. They get no generated code.

The firmware's stream engine (blackhole-py `tinybh/fw/streams.c`, `KAPI_STREAMS`) keeps every CB full (reads, BRISC / NoC0) or
drained (writes, NCRISC / NoC1) from a table; a kernel's BRISC / NCRISC program is a 5-word stub calling it. One stream per IN
(a CB the engine fills) and per OUT (a buffer it drains a CB to):

  chunk g of a stream is at buffer byte offset  off + sum_k idx_k(g) * stride_k   (idx: the mixed-radix digits of g over count)
  slot s holds chunks s*per_slot .. s*per_slot + per_slot - 1, merged into one NoC request wherever they are consecutive in the
  buffer (split at DRAM pages); with cores > 1 the slots are dealt in contiguous runs, core c = CORE_ID gets start c*q + min(c, r),
  length q + (c < r): exactly `lower.deal_runs`.

So the graph only has to say, per IN / OUT, which chunks in which order. `derive` reads that off it numerically: it evaluates the
tile's byte offset at every (core, loop iteration) it runs (its tile-level gate applied), and fits the global sequence to a walk
of at most 4 (count, stride) loops. A 2-D core grid is no special case: its axes combine row-major into CORE_ID, so with equal
runs per core they are just the walk's outer digits. Anything that doesn't fit (more than 4 loops, per-core offsets that aren't a
dealt run) is `NotStreamable`: a compile error naming what the engine would need.

**Request size.** DRAM needs requests of >= ~1 KiB to saturate (boop-docs noc_findings.md: a bank serves a request in
max(18, bytes / 47.4) cycles; blackhole-py bench/stream_tiles.py: 16x16 bf16 tiles one per request reach 249 of ~480 GB/s,
bfp8 137). A request is one run of consecutive chunks inside one slot: a block of B tiles (`lower.deal_runs`) is one slot, so
consecutive tiles merge (`requests` reports the sizes)."""
from __future__ import annotations
import functools, struct
from dataclasses import dataclass
from math import prod
import numpy as np
from tinygrad.codegen.opt import KernelOptError
from tinygrad.dtype import dtypes
from tinygrad.runtime.autogen.tt import hw
from tinygrad.uop.ops import Ops, UOp
from tinygrad.renderer.tt.lower import is_block
from tinygrad.renderer.tt.ops import Channel, TTOps, code, event_owner, tile_gate, tile_ins, tile_operands

DRAM_PAGE = 4096   # interleaved DRAM pages (ops_tt.DRAM_PAGE): the engine splits a run at page boundaries
MAX_WALK = 4

class NotStreamable(KernelOptError): pass

@dataclass(frozen=True)
class Stream:
  write: bool                          # CB -> buffer (OUT, NCRISC) instead of buffer -> CB (IN, BRISC)
  arg: int                             # kernel argument slot holding the buffer's address
  cb: int                              # L1 address of slot 0
  slot_bytes: int
  depth: int
  counter: int                         # L1 address of the CB's full count (freed count at + 32)
  chunk: int                           # bytes per chunk (one tile)
  per_slot: int                        # chunks per slot
  total: int                           # slots in the whole walk
  cores: int                           # deal the slots over this many cores (<= 1: every core walks them all)
  off: int                             # buffer byte offset of chunk 0
  walk: tuple[tuple[int, int], ...]    # (count, byte stride) per loop, innermost first
  kind: str = "stream"                 # "stream": a slot per step of its consumer; "reuse": its consumers re-read each slot over
                                       # loops it doesn't run in (filled once, or once per outer iteration)

  def words(self) -> list[int]:
    walk = list(self.walk) + [(1, 0)] * (MAX_WALK - len(self.walk))
    w = [0] * hw.STREAM_WORDS
    w[hw.S_FLAGS] = int(self.write) | self.arg << 8
    w[hw.S_CB], w[hw.S_SLOT_BYTES], w[hw.S_DEPTH], w[hw.S_COUNTER] = self.cb, self.slot_bytes, self.depth, self.counter
    w[hw.S_CHUNK], w[hw.S_PER_SLOT], w[hw.S_TOTAL], w[hw.S_CORES], w[hw.S_OFF] = self.chunk, self.per_slot, self.total, self.cores, self.off
    for k, (c, s) in enumerate(walk): w[hw.S_COUNT+k], w[hw.S_STRIDE+k] = c, s & 0xFFFFFFFF
    return w

  def chunk_offsets(self) -> np.ndarray:
    """Buffer offset of every chunk of the walk, in order."""
    off = np.full(1, self.off, dtype=np.int64)
    for count, stride in reversed(self.walk): off = (off[:, None] + stride * np.arange(count, dtype=np.int64)[None, :]).reshape(-1)
    return off

# ---- evaluating an address over every (core, loop iteration) ----

_ALU = {Ops.ADD: np.add, Ops.MUL: np.multiply, Ops.MAX: np.maximum, Ops.CMPLT: np.less, Ops.CMPNE: np.not_equal,
        Ops.CMPEQ: np.equal, Ops.AND: np.bitwise_and, Ops.OR: np.bitwise_or, Ops.XOR: np.bitwise_xor, Ops.SUB: np.subtract}

def evaluate(u:UOp, env:dict[UOp, np.ndarray]) -> np.ndarray:
  """`u` (integer / bool index math over RANGEs) at every point of `env` (one broadcastable array per range)."""
  @functools.cache
  def go(x:UOp) -> np.ndarray:
    if x in env: return env[x]
    if x.op is Ops.CONST: return np.array(x.arg, dtype=np.bool_ if x.dtype == dtypes.bool else np.int64)
    if x.op in (Ops.CAST, Ops.BITCAST): return go(x.src[0]).astype(np.bool_ if x.dtype == dtypes.bool else np.int64)
    if x.op is Ops.NEG: return -go(x.src[0])
    if x.op is Ops.WHERE: return np.where(go(x.src[0]), go(x.src[1]), go(x.src[2]))
    if x.op in (Ops.TRUNCDIV, Ops.TRUNCMOD):
      a, b = go(x.src[0]), go(x.src[1])
      q = np.sign(a) * np.sign(b) * (np.abs(a) // np.abs(b))   # C semantics, like the RISC-V code
      return q if x.op is Ops.TRUNCDIV else a - q * b
    if x.op is Ops.DIV: return go(x.src[0]) // go(x.src[1])
    if x.op is Ops.MOD: return go(x.src[0]) % go(x.src[1])
    if x.op is Ops.SHL: return go(x.src[0]) << go(x.src[1])
    if x.op is Ops.SHR: return go(x.src[0]) >> go(x.src[1])
    if x.op in _ALU: return _ALU[x.op](go(x.src[0]), go(x.src[1]))
    raise NotStreamable(f"address uses {x.op}")
  return go(u)

def core_sequences(x:UOp, offset:UOp, gate:UOp, axes:tuple[UOp, ...]) -> list[np.ndarray]:
  """For each core, the byte offsets transfer `x` moves, in the order its role runs them (its loops outermost first). `axes` are
  the kernel's grid axes, which combine row-major into CORE_ID (`isel.core_coords`): a core's sequence is a row of the flattened
  grid, also along axes this address doesn't use."""
  from tinygrad.renderer.tt.isel import op_loops
  loops = op_loops(x)
  rngs = (*axes, *loops)
  shape = tuple(int(r.vmax)+1 for r in rngs)
  env = {r: np.arange(n, dtype=np.int64).reshape([n if i == k else 1 for i in range(len(rngs))]) for k, (r, n) in enumerate(zip(rngs, shape))}
  if (stray:=[r for r in offset.sink(gate).ranges if r not in env]): raise NotStreamable(f"address uses ranges outside its loops: {stray}")
  off = np.broadcast_to(evaluate(offset, env), shape).reshape(prod(shape[:len(axes)]), -1)
  # a dealt loop runs as many steps as its core's run (`lower.deal_runs`): its bound is a function of the grid axes
  on = evaluate(gate, env).astype(bool)
  for r in loops:
    if r.src[0].op is not Ops.CONST: on = on & (env[r] < evaluate(r.src[0], env))
  on = np.broadcast_to(on, shape).reshape(off.shape)
  return [o[m] for o, m in zip(off, on)]

def fit_walk(seq:np.ndarray) -> tuple[int, tuple[tuple[int, int], ...]]:
  """(off, walk): seq[g] = off + sum_k idx_k(g) * stride_k, innermost first, at most MAX_WALK loops."""
  if len(seq) == 0: raise NotStreamable("empty stream")
  off, walk, cur = int(seq[0]), [], seq - seq[0]
  while len(cur) > 1:
    if len(walk) == MAX_WALK: raise NotStreamable(f"walk needs more than {MAX_WALK} loops")
    stride = int(cur[1] - cur[0])
    run = 1
    while run < len(cur) and cur[run] - cur[run-1] == stride: run += 1
    # the longest inner count that divides the sequence and repeats the same ramp in every block
    for count in range(run, 0, -1):
      if count < 2 and run >= 2: continue
      if len(cur) % count: continue
      blocks = cur.reshape(-1, count)
      if (blocks - blocks[:, :1] == stride * np.arange(count)).all(): break
    else: raise NotStreamable("not an affine walk")
    if count == 1: raise NotStreamable("not an affine walk")
    walk.append((count, stride))
    cur = blocks[:, 0]
  return off, tuple(walk)

def transfer(x:UOp) -> tuple[UOp, UOp, UOp, UOp]:
  """(buffer PARAM, byte offset, tile-level gate, CB op) of an IN / OUT."""
  if tile_ins(x).op is TTOps.IN: return *x.src_without_body[:2], tile_gate(x), x
  buf, off, gate, value = x.src_without_body[:4]   # then its channel WAITs
  return buf, off, gate, tile_operands(value)[0]


def derive(synced:UOp, res=None) -> list[Stream]:
  """One stream per IN / OUT, a block of tiles per slot. Raises NotStreamable for anything the engine can't walk."""
  from tinygrad.renderer.tt.isel import CB_DEPTH, allocate, blocked, cb_dtype, consumers, grid_axes, op_loops
  res = allocate(synced) if res is None else res
  axes = grid_axes(synced)
  # the CB channel each stream is a side of (an IN produces it, an OUT consumes it): through the op its events belong to
  chans: dict[UOp, Channel] = {o: c.channel for e, o in event_owner(synced).items() if (c:=code(e)).channel.kind == "CB"}
  users = consumers(synced)
  out = []
  for x in synced.toposort():
    if (i:=tile_ins(x)) is None or i.op not in (TTOps.IN, TTOps.OUT): continue
    buf, off, gate, cb = transfer(x)
    if res.loops[cb] != tuple(r for r in op_loops(x) if not is_block(r)): raise NotStreamable("TT stream in more loops than its CB")
    B = blocked(x)
    seqs = core_sequences(x, off, gate, axes)
    chunk = prod(i.shape) * cb_dtype(cb).itemsize
    if all(len(s) == len(seqs[0]) and (s == seqs[0]).all() for s in seqs): cores, seq = 1, seqs[0]
    else:
      # the engine deals slots: each core's run is a whole number of blocks
      P, T = len(seqs), sum(map(len, seqs)) // B
      if [len(s) for s in seqs] != [B*(T // P + (c < T % P)) for c in range(P)]: raise NotStreamable("TT per-core runs aren't a dealt run")
      cores, seq = P, np.concatenate(seqs)
    # a read lands at its 64-byte phase in the slot (a row vector smaller than a granule): it must fit there
    if i.op is TTOps.IN and int((seq & 63).max()) + chunk > res.slot[cb]: raise NotStreamable("TT a read's 64-byte phase overflows its slot")
    base, walk = fit_walk(seq)
    reuse = i.op is TTOps.IN and any(set(op_loops(u)) - set(op_loops(x)) for u in users.get(cb, []))
    out.append(Stream(i.op is TTOps.OUT, buf.arg.slot, res.l1[cb], res.slot[cb], CB_DEPTH, res.counters[chans[x]], chunk, B, len(seq) // B,
                      cores, base, walk, "reuse" if reuse else "stream"))
  for write in (False, True):
    if (n:=sum(s.write == write for s in out)) > hw.STREAMS_PER_ENGINE:
      raise NotStreamable(f"TT {n} streams on one engine, {hw.STREAMS_PER_ENGINE} fit")
  return out

def table(streams:list[Stream]) -> bytes:
  words = [0, len(streams), 0, 0] + [w for s in streams for w in s.words()]
  assert len(words) == hw.STREAMS_HDR_WORDS + len(streams) * hw.STREAM_WORDS
  return struct.pack(f"<{len(words)}I", *words)

def stub(role:int, tbl:bytes) -> bytes:
  """BRISC (engine 0) or NCRISC (1) program: KAPI_STREAMS(table, kernel args, engine), then back to the firmware. The table
  follows the code, found PC-relative (blackhole-py tinybh/streams.py `stub`)."""
  from tinygrad.renderer.tt import RET
  from tinygrad.runtime.autogen.tt import rv32
  A0, A1, A2, RA = 10, 11, 12, 1
  code = [rv32.addi(rd=A1, rs1=A0, imm=0), rv32.auipc(rd=A0, imm=0), rv32.addi(rd=A0, rs1=A0, imm=4*(5+3)-4), rv32.addi(rd=A2, rs1=0, imm=role),
          rv32.jalr(rd=RA, rs1=0, imm=hw.KAPI_STREAMS)]
  return struct.pack("<5I", *map(int, code)) + RET + tbl

def images(streams:list[Stream]) -> dict[str, bytes]:
  tbl = table(streams)
  return {role: stub(k, tbl) for k, role in enumerate(("brisc", "ncrisc")) if any(s.write == bool(k) for s in streams)}

# ---- what the NoC sees ----

def requests(s:Stream, per_slot:int|None=None) -> list[int]:
  """Request sizes (bytes) the engine issues for one core's share of stream `s` (core 0) with `per_slot` chunks per slot: runs of
  consecutive chunks inside a slot, split at DRAM pages."""
  B = s.per_slot if per_slot is None else per_slot
  offs = s.chunk_offsets()
  if s.cores > 1: offs = offs[:len(offs) // s.cores]
  sizes = []
  for k in range(0, len(offs), B):
    run_start, run_len = None, 0
    for o in offs[k:k+B]:
      if run_start is not None and o == run_start + run_len: run_len += s.chunk
      else:
        if run_start is not None: sizes += _split(run_start, run_len)
        run_start, run_len = int(o), s.chunk
    sizes += _split(run_start, run_len)
  return sizes

def _split(start:int, n:int) -> list[int]:
  out = []
  while n:
    k = min(n, DRAM_PAGE - start % DRAM_PAGE)
    out.append(k); start += k; n -= k
  return out
