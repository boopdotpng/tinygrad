"""BRISC (NoC0) and NCRISC (NoC1) lowering. The NoC work itself (DRAM/host DMA) is in the resident worker firmware
(fw/kernel_noc.c); a kernel puts the arguments in a0..a7 and calls the firmware's entry through its fixed jump table
(fw.KAPI_*)."""
from __future__ import annotations
from tinygrad.uop.ops import UOp
from . import hw as fw
from . import isa
from .alloc import Layout
from .rv import A0, A1, A2, A3, A4, A5, A6, A7, RA, RvAsm, Scalar, T0, T1, T2, ZERO, base, l1_ptr
from .ttops import Param, Role, TTOps, code, operands, param_of, ring_of, src0, value

# What a firmware call may overwrite: the RISC-V calling convention's caller-saved registers, minus t3..t6, which the
# worker firmware is built never to touch (fw.WORKER_FIXED_REGS). The allocator keeps live values elsewhere.
CALL_CLOBBERS = (RA, T0, T1, T2, A0, A1, A2, A3, A4, A5, A6, A7)
ROLE: tuple[Role, Role] = ("brisc", "ncrisc")
DMA = (TTOps.DRAM_TO_L1, TTOps.L1_TO_DRAM)
CALLS = (*DMA, TTOps.READ_SCALAR)   # what calls the firmware

def call(a: RvAsm, entry: int):
  assert 0 <= entry < 2048, f"firmware entry {entry:#x} is not reachable from x0"
  a.emit(isa.jalr(rd=RA, rs1=ZERO, imm=entry))

def _mov(a: RvAsm, rd: int, v: Scalar):
  if isinstance(v, int): a.li(rd, v); return
  if (r := a.reg(v, rd)) != rd: a.emit(isa.addi(rd=rd, rs1=r, imm=0))

def emit_noc_init(a: RvAsm, niu: int):
  a.li(A0, niu); call(a, fw.KAPI_NOC_INIT)

SCRATCH_BYTES = 192   # L1 after the rings (Layout.l1_end): unaligned DRAM reads land here first (BRISC)

def scratch(layout: Layout) -> int: return (layout.l1_end + 63) & ~63

# ---- gather / scatter: a block whose elements aren't one of its buffer's tiles ----
# A gather reads each stored tile its elements are in, whole (one aligned NoC read), into a small cache in L1 and copies the
# elements out of it; a scatter writes each element on its own. Both run a loop on the data mover whose state lives in t3..t6
# (x28..x31, which a firmware call keeps) and a frame in L1, so they clobber those too.
T3, T4, T5, T6 = 28, 29, 30, 31
GATHER_CLOBBERS = (*CALL_CLOBBERS, T3, T4, T5, T6)
CACHE_TILES, CACHE_TILE_BYTES = 4, 1024   # direct-mapped by stored tile index; room for a T(16) tile of 4-byte values
# BRISC (gather) and NCRISC (scatter) run at once: each has its own frame of [4 cache tags], e0, gate, rlo, rhi, clo, chi, saved
def frame(layout: Layout) -> int: return scratch(layout) + SCRATCH_BYTES                  # BRISC's
def cache(layout: Layout) -> int: return frame(layout) + 64
def scatter_frame(layout: Layout) -> int: return cache(layout) + CACHE_TILES * CACHE_TILE_BYTES   # NCRISC's
def stage(layout: Layout) -> int: return scatter_frame(layout) + 64                      # a scatter's value, at its offset mod 16
GATHER_ARGS = 14   # DRAM_TO_L1 / L1_TO_DRAM operands of a gather / scatter (before the split's slot)

PARTIAL_ARGS = 8   # L1_TO_DRAM (slot, offset, nbytes, rows [lo, hi), columns [lo, end), value bytes): a tile store owning part of its tile

def is_gather(u: UOp) -> bool:
  """A gather / scatter / partial store: a loop on the data mover, its state in t3..t6."""
  return code(u) in DMA and len(operands(u)) >= (PARTIAL_ARGS if code(u) is TTOps.L1_TO_DRAM else GATHER_ARGS)
def clobbers(u: UOp) -> tuple[int, ...]: return GATHER_CLOBBERS if is_gather(u) else CALL_CLOBBERS

def _elem(a: RvAsm, f: int, sr: int, sc: int, P: int, r: int):
  """From i (T3) and j (T4): A3 = the stored tile of logical element e0 (in frame f) + i * sr + j * sc, A4 = its index in that tile."""
  a.lw_abs(A0, f + 16, T0)
  for reg, stride in ((T3, sr), (T4, sc)):
    if stride:
      a.li(T0, stride); a.emit(isa.mul(rd=T1, rs1=reg, rs2=T0)); a.emit(isa.add(rd=A0, rs1=A0, rs2=T1))
  a.li(T0, P); a.emit(isa.divu(rd=A1, rs1=A0, rs2=T0)); a.emit(isa.remu(rd=A2, rs1=A0, rs2=T0))   # row, col
  a.li(T0, r); a.emit(isa.divu(rd=A3, rs1=A1, rs2=T0)); a.emit(isa.remu(rd=A4, rs1=A1, rs2=T0))   # tile row, row in it
  a.li(T0, -(-P // 16)); a.emit(isa.mul(rd=A3, rs1=A3, rs2=T0))
  a.emit(isa.srli(rd=T1, rs1=A2, shamt=4)); a.emit(isa.add(rd=A3, rs1=A3, rs2=T1))
  a.emit(isa.slli(rd=A4, rs1=A4, shamt=4)); a.emit(isa.andi(rd=T1, rs1=A2, imm=15)); a.emit(isa.add(rd=A4, rs1=A4, rs2=T1))

def _outside(a: RvAsm, f: int, target: str):
  """Branch to target unless rlo <= i (T3) < rhi and clo <= j (T4) < chi (frame f)."""
  for off, reg, below in ((24, T3, True), (28, T3, False), (32, T4, True), (36, T4, False)):
    a.lw_abs(T0, f + off, T1)
    if below: a.j_cond(isa.blt, reg, T0, target)
    else: a.j_cond(isa.bge, reg, T0, target)

def _ld(esz: int): return isa.lw if esz == 4 else isa.lhu
def _st(esz: int): return isa.sw if esz == 4 else isa.sh

def _slot_elem(a: RvAsm, rd: int, esz: int):
  """rd = the slot (T5) + (i * 16 + j) * esz, element (i, j) of the block in the slot"""
  a.emit(isa.slli(rd=rd, rs1=T3, shamt=4)); a.emit(isa.add(rd=rd, rs1=rd, rs2=T4))
  a.emit(isa.slli(rd=rd, rs1=rd, shamt=esz.bit_length() - 1)); a.emit(isa.add(rd=rd, rs1=rd, rs2=T5))

def emit_gather(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """DRAM_TO_L1 (e0, gate, vrows, vcols, R, C, sr, sc, P, r, esz, slot bytes, slot): slot element (i, j) for i < R, j < C, at
  i * 16 + j, is the argument's logical element e0 + i * sr + j * sc, zero where i >= vrows, j >= vcols or the gate is 0. The
  argument is a row-major [., P] matrix in T(r) tiles of esz-byte values."""
  o = operands(u)
  scal = [base(x) for x in o[:6]]   # e0, gate, rlo, rhi, clo, chi
  R, C, sr, sc, P, r, esz = (int(value(x)) for x in o[6:13])
  tb, f, arg_off = r * 16 * esz, frame(layout), params[param_of(src0(u)).arg.slot].offset
  assert tb <= CACHE_TILE_BYTES, f"a gather from T({r}) tiles of {esz}-byte values"
  a.li(T0, -1)
  for w in range(CACHE_TILES): a.sw_abs(f + 4 * w, T0, T1)   # no stored tile cached yet
  for i, v in enumerate(scal):
    _mov(a, T0, v); a.sw_abs(f + 16 + 4 * i, T0, T1)
  l1_ptr(a, ring_of(o[-1]), 0, T5, consumer=False)
  rows, cols, nxt, zero, hit = a.new_label("g_row"), a.new_label("g_col"), a.new_label("g_next"), a.new_label("g_zero"), a.new_label("g_hit")
  a.li(T3, 0)
  a.label(rows)
  a.li(T4, 0)
  a.label(cols)
  _slot_elem(a, A7, esz)
  a.lw_abs(T0, f + 20, T1); a.j_cond(isa.beq, T0, ZERO, zero)
  _outside(a, f, zero)
  _elem(a, f, sr, sc, P, r)
  a.emit(isa.andi(rd=A5, rs1=A3, imm=CACHE_TILES - 1)); a.emit(isa.slli(rd=A5, rs1=A5, shamt=2))
  a.emit(isa.add(rd=A5, rs1=A5, rs2=a.const(f, T0))); a.emit(isa.lw(rd=T1, rs1=A5, imm=0))
  a.j_cond(isa.beq, T1, A3, hit)
  # a miss: the whole stored tile into its cache slot (the call keeps only t3..t6: the tile in T6, the index in the frame)
  a.emit(isa.addi(rd=T6, rs1=A3, imm=0)); a.sw_abs(f + 40, A4, T1)
  a.li(T0, tb); a.emit(isa.mul(rd=A0, rs1=A3, rs2=T0))
  a.emit(isa.andi(rd=T1, rs1=A3, imm=CACHE_TILES - 1)); a.emit(isa.mul(rd=T1, rs1=T1, rs2=T0))
  a.emit(isa.add(rd=A2, rs1=T1, rs2=a.const(cache(layout), T2)))
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=arg_off))
  a.li(A3, tb); a.li(A4, 0); a.li(A5, 0); a.li(A6, niu)
  call(a, fw.KAPI_DMA)
  a.emit(isa.andi(rd=T1, rs1=T6, imm=CACHE_TILES - 1)); a.emit(isa.slli(rd=T1, rs1=T1, shamt=2))
  a.emit(isa.add(rd=T1, rs1=T1, rs2=a.const(f, T0))); a.emit(isa.sw(rs1=T1, rs2=T6, imm=0))
  a.emit(isa.addi(rd=A3, rs1=T6, imm=0)); a.lw_abs(A4, f + 40, T1)
  _slot_elem(a, A7, esz)
  a.label(hit)
  a.emit(isa.andi(rd=T1, rs1=A3, imm=CACHE_TILES - 1)); a.li(T0, tb); a.emit(isa.mul(rd=T1, rs1=T1, rs2=T0))
  a.emit(isa.add(rd=T1, rs1=T1, rs2=a.const(cache(layout), T2)))
  a.emit(isa.slli(rd=T2, rs1=A4, shamt=esz.bit_length() - 1)); a.emit(isa.add(rd=T1, rs1=T1, rs2=T2))
  a.emit(_ld(esz)(rd=T0, rs1=T1, imm=0)); a.emit(_st(esz)(rs1=A7, rs2=T0, imm=0))
  a.j(nxt)
  a.label(zero)
  a.emit(_st(esz)(rs1=A7, rs2=ZERO, imm=0))
  a.label(nxt)
  a.emit(isa.addi(rd=T4, rs1=T4, imm=1)); a.li(T0, C); a.j_cond(isa.blt, T4, T0, cols)
  a.emit(isa.addi(rd=T3, rs1=T3, imm=1)); a.li(T0, R); a.j_cond(isa.blt, T3, T0, rows)

def emit_partial_store(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """L1_TO_DRAM (slot, offset, nbytes, rlo, rhi, clo, cend, esz): a tile (or tile rows) of 16-value rows to its place. A
  store owns only its rows [rlo, rhi) and columns [clo, cend) of the tile (another store, or another core, may own the
  rest), so unless it owns all of it, it writes each of its rows' columns on their own."""
  o = operands(u)
  off, nbytes, esz = base(o[1]), int(value(o[2])), int(value(o[7]))
  rlo, rhi, clo, cend = (base(x) for x in o[3:7])
  rb, arg_off, sh = 16 * esz, params[param_of(src0(u)).arg.slot].offset, esz.bit_length() - 1
  part, loop, done = a.new_label("p_part"), a.new_label("p_row"), a.new_label("p_done")
  l1_ptr(a, ring_of(o[0]), 0, T5, consumer=True)
  for v, want in ((rlo, 0), (rhi, nbytes // rb), (clo, 0), (cend, 16)):
    a.li(T1, want); a.j_cond(isa.bne, a.reg(v, T0), T1, part)
  _mov(a, A0, off); a.emit(isa.addi(rd=A1, rs1=a.args, imm=arg_off)); a.emit(isa.addi(rd=A2, rs1=T5, imm=0))
  a.li(A3, nbytes); a.li(A4, 0); a.li(A5, 1); a.li(A6, niu)
  call(a, fw.KAPI_DMA)
  a.j(done)
  a.label(part)
  _mov(a, T3, rlo)
  a.label(loop)
  a.j_cond(isa.bge, T3, a.reg(rhi, T0), done)
  # row T3's columns [clo, cend): from slot + T3 * rb + clo * esz to offset + the same (both 16-byte congruent)
  a.li(T1, rb); a.emit(isa.mul(rd=T2, rs1=T3, rs2=T1))
  _mov(a, T1, clo); a.emit(isa.slli(rd=T1, rs1=T1, shamt=sh)); a.emit(isa.add(rd=T2, rs1=T2, rs2=T1))
  _mov(a, A0, off); a.emit(isa.add(rd=A0, rs1=A0, rs2=T2)); a.emit(isa.add(rd=A2, rs1=T5, rs2=T2))
  _mov(a, A3, cend); _mov(a, T1, clo); a.emit(isa.sub(rd=A3, rs1=A3, rs2=T1)); a.emit(isa.slli(rd=A3, rs1=A3, shamt=sh))
  skip = a.new_label("p_skip")
  a.j_cond(isa.bge, ZERO, A3, skip)
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=arg_off)); a.li(A4, 0); a.li(A5, 1); a.li(A6, niu)
  call(a, fw.KAPI_DMA)
  a.label(skip)
  a.emit(isa.addi(rd=T3, rs1=T3, imm=1)); a.j(loop)
  a.label(done)

def emit_scatter(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """L1_TO_DRAM (slot, e0, gate, vrows, vcols, R, C, sr, sc, P, r, esz): slot element (i, j) (at i * 16 + j) for i < vrows,
  j < vcols to the argument's logical element e0 + i * sr + j * sc, each written on its own, from the stage at its
  destination's offset mod 16 (L1 -> DRAM writes need the two congruent mod 16). Nothing else in the tile is written."""
  o = operands(u)
  scal = [base(x) for x in o[1:7]]   # e0, gate, rlo, rhi, clo, chi
  R, C, sr, sc, P, r, esz = (int(value(x)) for x in o[7:14])
  tb, f, arg_off = r * 16 * esz, scatter_frame(layout), params[param_of(src0(u)).arg.slot].offset
  for i, v in enumerate(scal):
    _mov(a, T0, v); a.sw_abs(f + 16 + 4 * i, T0, T1)
  l1_ptr(a, ring_of(o[0]), 0, T5, consumer=True)
  rows, cols, nxt, done = a.new_label("s_row"), a.new_label("s_col"), a.new_label("s_next"), a.new_label("s_done")
  a.lw_abs(T0, f + 20, T1); a.j_cond(isa.beq, T0, ZERO, done)
  a.li(T3, 0)
  a.label(rows)
  a.li(T4, 0)
  a.label(cols)
  _outside(a, f, nxt)
  _elem(a, f, sr, sc, P, r)
  # A0 = the element's byte offset in the buffer; its value from the slot to the stage at A0 mod 16
  a.li(T0, tb); a.emit(isa.mul(rd=A0, rs1=A3, rs2=T0))
  a.emit(isa.slli(rd=T1, rs1=A4, shamt=esz.bit_length() - 1)); a.emit(isa.add(rd=A0, rs1=A0, rs2=T1))
  _slot_elem(a, A7, esz)
  a.emit(_ld(esz)(rd=T0, rs1=A7, imm=0))
  a.emit(isa.andi(rd=A2, rs1=A0, imm=15)); a.emit(isa.add(rd=A2, rs1=A2, rs2=a.const(stage(layout), T2)))
  a.emit(_st(esz)(rs1=A2, rs2=T0, imm=0))
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=arg_off))
  a.li(A3, esz); a.li(A4, 0); a.li(A5, 1); a.li(A6, niu)
  call(a, fw.KAPI_DMA)
  a.label(nxt)
  a.emit(isa.addi(rd=T4, rs1=T4, imm=1)); a.li(T0, C); a.j_cond(isa.blt, T4, T0, cols)
  a.emit(isa.addi(rd=T3, rs1=T3, imm=1)); a.li(T0, R); a.j_cond(isa.blt, T3, T0, rows)
  a.label(done)

def _dram_read(a: RvAsm, u: UOp, off_reg: int, l1: int, nbytes: int, params: dict[int, Param], niu: int):
  """Synchronous read of nbytes from u's argument at byte offset A0 (in off_reg's place) into L1 address `l1`."""
  if off_reg != A0: a.emit(isa.addi(rd=A0, rs1=off_reg, imm=0))
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=params[param_of(src0(u)).arg.slot].offset))
  a.li(A2, l1); a.li(A3, nbytes); a.li(A4, 0); a.li(A5, 0); a.li(A6, niu)
  call(a, fw.KAPI_DMA)

def _aligned_off(a: RvAsm, off: Scalar):
  """A0 = off rounded down to 64 bytes (DRAM reads need source and L1 destination congruent mod 64: NoC/Alignment.md)."""
  _mov(a, A0, off)
  a.emit(isa.andi(rd=A0, rs1=A0, imm=-64))

def _inner(a: RvAsm, rd: int, off: Scalar, layout: Layout):
  """rd = scratch + (off % 64): where a value read through the scratch area starts."""
  _mov(a, rd, off)
  a.emit(isa.andi(rd=rd, rs1=rd, imm=63))
  a.emit(isa.add(rd=rd, rs1=rd, rs2=a.const(scratch(layout), T2)))

def emit_read_scalar(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """READ_SCALAR (offset): the 64 bytes holding the value into the scratch area, then a load from it."""
  off = base(operands(u)[0])
  _aligned_off(a, off)
  _dram_read(a, u, A0, scratch(layout), 64, params, niu)
  _inner(a, T0, off, layout)
  rd = a.dst_reg(u, T1)
  a.emit(isa.lw(rd=rd, rs1=T0, imm=0))
  a.commit_dst(u, rd)

def emit_dma(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """DRAM_TO_L1 (offset, nbytes, gate, misaligned, slot bytes, slot) or L1_TO_DRAM (slot, offset, nbytes): one
  synchronous transfer between the argument at `offset` and this core's ring slot. A read under a gate fills the slot's
  nbytes with zeros where the gate is 0; a misaligned read goes through the scratch area (the 64-byte-aligned span
  holding it) and is copied into the slot word by word."""
  if is_gather(u):
    if code(u) is TTOps.DRAM_TO_L1: emit_gather(a, u, layout, params, niu)
    elif len(operands(u)) >= GATHER_ARGS: emit_scatter(a, u, layout, params, niu)
    else: emit_partial_store(a, u, layout, params, niu)
    return
  is_wr = code(u) is TTOps.L1_TO_DRAM
  o = operands(u)
  if is_wr: slot, off, nbytes = o[0], o[1], o[2]
  else: off, nbytes, gate, mis, slot = o[0], o[1], base(o[2]), int(value(o[3])), o[-1]
  n = int(value(nbytes))
  gated = not is_wr and not (isinstance(gate, int) and gate == 1)
  if not is_wr and (mis or gated):
    zero, done = a.new_label("dma_zero"), a.new_label("dma_done")
    if gated: a.j_cond(isa.beq, a.reg(gate, T0), ZERO, zero)
    if mis:
      assert n % 4 == 0 and n + 64 <= SCRATCH_BYTES, f"a misaligned read of {n} bytes"
      _aligned_off(a, base(off))
      _dram_read(a, u, A0, scratch(layout), (n + 127) & ~63, params, niu)
      l1_ptr(a, ring_of(slot), 0, A7, consumer=False)   # (uses T1, T2)
      _inner(a, T0, base(off), layout)
      for w in range(0, n, 4):
        a.emit(isa.lw(rd=T1, rs1=T0, imm=w)); a.emit(isa.sw(rs1=A7, rs2=T1, imm=w))
    else:
      l1_ptr(a, ring_of(slot), 0, A2, consumer=False)
      _mov(a, A0, off)
      a.emit(isa.addi(rd=A1, rs1=a.args, imm=params[param_of(src0(u)).arg.slot].offset))
      a.li(A3, n); a.li(A4, 0); a.li(A5, 0); a.li(A6, niu)
      call(a, fw.KAPI_DMA)
    if gated:
      a.j(done)
      a.label(zero)
      l1_ptr(a, ring_of(slot), 0, A7, consumer=False)
      for w in range(0, n, 4): a.emit(isa.sw(rs1=A7, rs2=ZERO, imm=w))
    a.label(done)
    return
  l1_ptr(a, ring_of(slot), 0, A2, consumer=is_wr)
  _mov(a, A0, off)
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=params[param_of(src0(u)).arg.slot].offset))
  _mov(a, A3, n)
  a.li(A4, 0)   # tid 0: synchronous
  a.li(A5, int(is_wr)); a.li(A6, niu)
  call(a, fw.KAPI_DMA)
