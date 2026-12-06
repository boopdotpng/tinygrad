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
CALLS = (*DMA, TTOps.READ_SCALAR, TTOps.GATHER_ELEM, TTOps.BRISC_DMA_WAIT, TTOps.STREAM_FILL)   # what calls the firmware

def call(a: RvAsm, entry: int):
  assert 0 <= entry < 2048, f"firmware entry {entry:#x} is not reachable from x0"
  a.emit(isa.jalr(rd=RA, rs1=ZERO, imm=entry))

def _mov(a: RvAsm, rd: int, v: Scalar):
  if isinstance(v, int): a.li(rd, v); return
  if (r := a.reg(v, rd)) != rd: a.emit(isa.addi(rd=rd, rs1=r, imm=0))

def emit_noc_init(a: RvAsm, niu: int):
  a.li(A0, niu); call(a, fw.KAPI_NOC_INIT)

def emit_dma_wait(a: RvAsm, tid: int, writes: int, niu: int):
  a.li(A0, tid); a.li(A1, writes); a.li(A2, niu); call(a, fw.KAPI_DMA_WAIT)

def emit_stream_fill(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """STREAM_FILL (off, size, rows, stride, mode, gate, slot_bytes, slot, state_addr):
  k_stream_fill(&ext, off, l1_slot, size | rows << 24, state, rect, leader, members << 24 | slots << 16 | stride / 64).
  mode 0: single-core async 2D strided read (members=1, leader=CORE_NOC; skipped if gate==0);
  mode 1: column multicast across all 10 rows of this core's column (members=10, leader=(2<<6)|noc_x)."""
  assert niu == 0, "STREAM_FILL runs on BRISC"
  o = operands(u)
  off_v, size, rows, stride, mode, gate_v = base(o[0]), int(value(o[1])), int(value(o[2])), int(value(o[3])), int(value(o[4])), base(o[5])
  r, state = ring_of(o[7]), int(value(o[8]))
  assert stride % 64 == 0 and stride // 64 < 65536 and 1 <= rows <= 255 and size < (1 << 24)
  gated = mode == 0 and not (isinstance(gate_v, int) and gate_v == 1)
  done = a.new_label("sf_done") if gated else None
  if gated: a.j_cond(isa.beq, a.reg(gate_v, T0), ZERO, done)
  _mov(a, A1, off_v)
  l1_ptr(a, r, 0, A2, consumer=False)
  a.emit(isa.addi(rd=A0, rs1=a.args, imm=params[param_of(src0(u)).arg.slot].offset))
  a.li(A3, size | (rows << 24))
  a.li(A4, state)
  if mode == 0:
    a.li(A5, 0)
    a.lw_abs(A6, fw.CORE_NOC, T0)
    members = 1
  elif mode == 1:
    a.lw_abs(T0, fw.CORE_NOC, T1)
    a.emit(isa.andi(rd=T0, rs1=T0, imm=63))
    a.emit(isa.ori(rd=A6, rs1=T0, imm=2 << 6))
    a.emit(isa.ori(rd=T1, rs1=T0, imm=11 << 6))
    a.emit(isa.slli(rd=A5, rs1=A6, shamt=12))
    a.emit(isa.or_(rd=A5, rs1=A5, rs2=T1))
    members = 10
  else: raise NotImplementedError(f"STREAM_FILL mode {mode}")
  a.li(A7, (members << 24) | (r.depth << 16) | (stride // 64))
  call(a, fw.KAPI_STREAM_FILL)
  if done is not None: a.label(done)

SCRATCH_BYTES = 192   # L1 after the rings (Layout.l1_end): unaligned DRAM reads land here first (BRISC)

def scratch(layout: Layout) -> int: return (layout.l1_end + 63) & ~63

# ---- gather / scatter: a block whose elements aren't one of its buffer's tiles ----
# A gather reads each stored tile its elements are in, whole (one aligned NoC read), into a 16-tile direct-mapped cache in L1
# (keyed by (arg_slot << 27) | tile_idx, persisting across calls in a kernel for read-only args) and copies the elements out of it;
# a scatter writes each element on its own. Both run on the data mover using t3..t6 (x28..x31, which firmware calls preserve).
T3, T4, T5, T6 = 28, 29, 30, 31
GATHER_CLOBBERS = (*CALL_CLOBBERS, T3, T4, T5, T6)
CACHE_TILES, CACHE_TILE_BYTES = 16, 1024   # direct-mapped by (tile_idx + arg_slot * 5); room for a T(16) tile of 4-byte values
# BRISC (gather) and NCRISC (scatter) run at once:
# frame: [16 cache tags (64 B)], frame_vars: [e0, gate, rlo, rhi, clo, chi, saved (64 B)]
def frame(layout: Layout) -> int: return scratch(layout) + SCRATCH_BYTES                  # BRISC's cache tags (64 B)
def frame_vars(layout: Layout) -> int: return frame(layout) + CACHE_TILES * 4             # BRISC's gather vars (64 B)
def cache(layout: Layout) -> int: return frame_vars(layout) + 64
def scatter_frame(layout: Layout) -> int: return cache(layout) + CACHE_TILES * CACHE_TILE_BYTES   # NCRISC's
def stage(layout: Layout) -> int: return scatter_frame(layout) + 64                      # a scatter's value, at its offset mod 16
GATHER_ARGS = 14   # DRAM_TO_L1 / L1_TO_DRAM operands of a gather / scatter (before the split's slot)

PARTIAL_ARGS = 8   # L1_TO_DRAM (slot, offset, nbytes, rows [lo, hi), columns [lo, end), value bytes): a tile store owning part of its tile

def is_gather(u: UOp) -> bool:
  """A gather / scatter / partial store: uses t3..t6 on the data mover."""
  if code(u) is TTOps.GATHER_ELEM: return True
  return code(u) in DMA and len(operands(u)) >= (PARTIAL_ARGS if code(u) is TTOps.L1_TO_DRAM else GATHER_ARGS)
def clobbers(u: UOp) -> tuple[int, ...]: return GATHER_CLOBBERS if is_gather(u) else CALL_CLOBBERS

def emit_cache_init(a: RvAsm, layout: Layout):
  """Reset all gather cache tags to -1 (empty) once in BRISC prologue."""
  a.li(T0, -1)
  f = frame(layout)
  for w in range(CACHE_TILES): a.sw_abs(f + 4 * w, T0, T1)

def _elem_from_a0(a: RvAsm, P: int, r: int):
  """From logical element index in A0: A3 = stored tile index, A4 = element index within that tile."""
  if P == 1:
    a.emit(isa.addi(rd=A1, rs1=A0, imm=0))
    a.emit(isa.addi(rd=A2, rs1=ZERO, imm=0))
  elif P > 0 and (P & (P - 1)) == 0:
    sh = P.bit_length() - 1
    a.emit(isa.srli(rd=A1, rs1=A0, shamt=sh))
    if P - 1 < 2048: a.emit(isa.andi(rd=A2, rs1=A0, imm=P - 1))
    else: a.li(T0, P - 1); a.emit(isa.and_(rd=A2, rs1=A0, rs2=T0))
  else:
    a.li(T0, P); a.emit(isa.divu(rd=A1, rs1=A0, rs2=T0)); a.emit(isa.remu(rd=A2, rs1=A0, rs2=T0))
  r_sh = r.bit_length() - 1
  a.emit(isa.srli(rd=A3, rs1=A1, shamt=r_sh))
  a.emit(isa.andi(rd=A4, rs1=A1, imm=r - 1))
  tiles_c = -(-P // 16)
  if tiles_c > 1:
    if (tiles_c & (tiles_c - 1)) == 0: a.emit(isa.slli(rd=A3, rs1=A3, shamt=tiles_c.bit_length() - 1))
    else: a.li(T0, tiles_c); a.emit(isa.mul(rd=A3, rs1=A3, rs2=T0))
  if P > 1:
    a.emit(isa.srli(rd=T1, rs1=A2, shamt=4)); a.emit(isa.add(rd=A3, rs1=A3, rs2=T1))
  a.emit(isa.slli(rd=A4, rs1=A4, shamt=4))
  if P > 1:
    a.emit(isa.andi(rd=T1, rs1=A2, imm=15)); a.emit(isa.add(rd=A4, rs1=A4, rs2=T1))

def _elem(a: RvAsm, fv: int, sr: int, sc: int, P: int, r: int):
  """From i (T3) and j (T4): A3 = the stored tile of logical element e0 (in frame_vars fv) + i * sr + j * sc, A4 = its index in that tile."""
  a.lw_abs(A0, fv, T0)
  for reg, stride in ((T3, sr), (T4, sc)):
    if stride:
      if stride > 0 and (stride & (stride - 1)) == 0:
        a.emit(isa.slli(rd=T1, rs1=reg, shamt=stride.bit_length() - 1))
      elif stride == -1:
        a.emit(isa.sub(rd=T1, rs1=ZERO, rs2=reg))
      else:
        a.li(T0, stride); a.emit(isa.mul(rd=T1, rs1=reg, rs2=T0))
      a.emit(isa.add(rd=A0, rs1=A0, rs2=T1))
  _elem_from_a0(a, P, r)

def _outside(a: RvAsm, fv: int, target: str):
  """Branch to target unless rlo <= i (T3) < rhi and clo <= j (T4) < chi (in frame_vars fv)."""
  for off, reg, below in ((8, T3, True), (12, T3, False), (16, T4, True), (20, T4, False)):
    a.lw_abs(T0, fv + off, T1)
    if below: a.j_cond(isa.blt, reg, T0, target)
    else: a.j_cond(isa.bge, reg, T0, target)

def _ld(esz: int): return isa.lw if esz == 4 else isa.lhu
def _st(esz: int): return isa.sw if esz == 4 else isa.sh

def _slot_elem(a: RvAsm, rd: int, esz: int):
  """rd = the slot (T5) + (i * 16 + j) * esz, element (i, j) of the block in the slot"""
  assert rd != T5
  a.emit(isa.slli(rd=rd, rs1=T3, shamt=4)); a.emit(isa.add(rd=rd, rs1=rd, rs2=T4))
  a.emit(isa.slli(rd=rd, rs1=rd, shamt=esz.bit_length() - 1)); a.emit(isa.add(rd=rd, rs1=rd, rs2=T5))

def _cache_slot(a: RvAsm, rd: int, tile_reg: int, arg_slot: int):
  """rd = (tile_reg + arg_slot * 5) & (CACHE_TILES - 1)."""
  if arg_slot: a.emit(isa.addi(rd=rd, rs1=tile_reg, imm=(arg_slot * 5) & (CACHE_TILES - 1)))
  else: a.emit(isa.addi(rd=rd, rs1=tile_reg, imm=0))
  a.emit(isa.andi(rd=rd, rs1=rd, imm=CACHE_TILES - 1))

def _emit_cache_ptr(a: RvAsm, layout: Layout, arg_slot: int, arg_off: int, tb: int, esz: int, niu: int):
  """Given tile_idx in A3, elem_in_tile in A4: look up tile in the 16-tile L1 cache, DMA on miss,
  and leave T1 = &cache[slot][elem_in_tile * esz]. Clobbers A0..A6, T0..T2, T6; preserves T3, T4, T5."""
  f, cbase, tag_hi = frame(layout), cache(layout), arg_slot << 27
  hit = a.new_label("g_hit")
  _cache_slot(a, A5, A3, arg_slot)
  a.emit(isa.slli(rd=T1, rs1=A5, shamt=2))
  a.emit(isa.add(rd=T1, rs1=T1, rs2=a.const(f, T0)))
  a.emit(isa.lw(rd=T2, rs1=T1, imm=0))
  if tag_hi: a.emit(isa.or_(rd=A6, rs1=A3, rs2=a.const(tag_hi, T0)))
  else: a.emit(isa.addi(rd=A6, rs1=A3, imm=0))
  if arg_slot not in layout.written_slots:
    a.j_cond(isa.beq, T2, A6, hit)
  # Miss: DMA the whole stored tile into cache[A5 * CACHE_TILE_BYTES]
  a.emit(isa.addi(rd=T6, rs1=A3, imm=0))
  a.sw_abs(frame_vars(layout) + 24, A4, T1)
  if (tb & (tb - 1)) == 0: a.emit(isa.slli(rd=A0, rs1=A3, shamt=tb.bit_length() - 1))
  else: a.li(T0, tb); a.emit(isa.mul(rd=A0, rs1=A3, rs2=T0))
  a.emit(isa.slli(rd=T1, rs1=A5, shamt=10))   # CACHE_TILE_BYTES == 1024
  a.emit(isa.add(rd=A2, rs1=T1, rs2=a.const(cbase, T2)))
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=arg_off))
  a.li(A3, tb); a.li(A4, 0); a.li(A5, 0); a.li(A6, niu)
  call(a, fw.KAPI_DMA)
  _cache_slot(a, A5, T6, arg_slot)
  a.emit(isa.slli(rd=T1, rs1=A5, shamt=2))
  a.emit(isa.add(rd=T1, rs1=T1, rs2=a.const(f, T0)))
  if tag_hi: a.emit(isa.or_(rd=T2, rs1=T6, rs2=a.const(tag_hi, T0)))
  else: a.emit(isa.addi(rd=T2, rs1=T6, imm=0))
  a.emit(isa.sw(rs1=T1, rs2=T2, imm=0))
  a.lw_abs(A4, frame_vars(layout) + 24, T1)
  a.label(hit)
  a.emit(isa.slli(rd=T1, rs1=A5, shamt=10))
  a.emit(isa.add(rd=T1, rs1=T1, rs2=a.const(cbase, T2)))
  a.emit(isa.slli(rd=T2, rs1=A4, shamt=esz.bit_length() - 1)); a.emit(isa.add(rd=T1, rs1=T1, rs2=T2))

def _emit_cache_load(a: RvAsm, layout: Layout, arg_slot: int, arg_off: int, tb: int, esz: int, niu: int, dst_addr_reg: int | None):
  """Look up tile in L1 cache and load element into T0 (storing to dst_addr_reg if given)."""
  _emit_cache_ptr(a, layout, arg_slot, arg_off, tb, esz, niu)
  a.emit(_ld(esz)(rd=T0, rs1=T1, imm=0))
  if dst_addr_reg is not None: a.emit(_st(esz)(rs1=dst_addr_reg, rs2=T0, imm=0))

def _tile_from_row_col(a: RvAsm, P: int, r: int):
  """Given row in A1, col in A2: A3 = tile_idx, A4 = elem_in_tile."""
  r_sh = r.bit_length() - 1
  a.emit(isa.srli(rd=A3, rs1=A1, shamt=r_sh))
  a.emit(isa.andi(rd=A4, rs1=A1, imm=r - 1))
  tiles_c = -(-P // 16)
  if tiles_c > 1:
    if (tiles_c & (tiles_c - 1)) == 0: a.emit(isa.slli(rd=A3, rs1=A3, shamt=tiles_c.bit_length() - 1))
    else: a.li(T0, tiles_c); a.emit(isa.mul(rd=A3, rs1=A3, rs2=T0))
  if P > 1:
    a.emit(isa.srli(rd=T1, rs1=A2, shamt=4)); a.emit(isa.add(rd=A3, rs1=A3, rs2=T1))
  a.emit(isa.slli(rd=A4, rs1=A4, shamt=4))
  if P > 1:
    a.emit(isa.andi(rd=T1, rs1=A2, imm=15)); a.emit(isa.add(rd=A4, rs1=A4, rs2=T1))

def _divmod_p(a: RvAsm, P: int):
  """Given A0: A1 = A0 // P, A2 = A0 % P."""
  if P == 1:
    a.emit(isa.addi(rd=A1, rs1=A0, imm=0)); a.emit(isa.addi(rd=A2, rs1=ZERO, imm=0))
  elif P > 0 and (P & (P - 1)) == 0:
    a.emit(isa.srli(rd=A1, rs1=A0, shamt=P.bit_length() - 1))
    if P - 1 < 2048: a.emit(isa.andi(rd=A2, rs1=A0, imm=P - 1))
    else: a.li(T0, P - 1); a.emit(isa.and_(rd=A2, rs1=A0, rs2=T0))
  else:
    a.li(T0, P); a.emit(isa.divu(rd=A1, rs1=A0, rs2=T0)); a.emit(isa.remu(rd=A2, rs1=A0, rs2=T0))

def emit_gather_elem(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """GATHER_ELEM (slot, elem_idx, gate, i, j, P, r, esz): fetch logical element `elem_idx` (or 0 if gate==0)
  into ring slot at (i * 16 + j) * esz, using the persistent 16-tile L1 cache."""
  o = operands(u)
  elem_v, gate_v, iv, jv = base(o[1]), base(o[2]), base(o[3]), base(o[4])
  P, r, esz = int(value(o[5])), int(value(o[6])), int(value(o[7]))
  arg_slot = param_of(src0(u)).arg.slot
  tb, arg_off = r * 16 * esz, params[arg_slot].offset
  assert tb <= CACHE_TILE_BYTES, f"a gather from T({r}) tiles of {esz}-byte values"
  # Compute destination slot element address into T5 (survives KAPI_DMA)
  l1_ptr(a, ring_of(o[0]), 0, T5, consumer=False)
  _mov(a, T3, iv); _mov(a, T4, jv)
  _slot_elem(a, A7, esz)
  a.emit(isa.addi(rd=T5, rs1=A7, imm=0))
  zero, done = a.new_label("ge_zero"), a.new_label("ge_done")
  if not (isinstance(gate_v, int) and gate_v == 1):
    a.j_cond(isa.beq, a.reg(gate_v, T0), ZERO, zero)
  _mov(a, A0, elem_v)
  _elem_from_a0(a, P, r)
  _emit_cache_load(a, layout, arg_slot, arg_off, tb, esz, niu, T5)
  a.j(done)
  a.label(zero)
  a.emit(_st(esz)(rs1=T5, rs2=ZERO, imm=0))
  a.label(done)

def emit_gather(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """DRAM_TO_L1 (e0, gate, rlo, rhi, clo, chi, R, C, sr, sc, P, r, esz, slot bytes, slot): slot element (i, j) for i < R, j < C, at
  i * 16 + j, is the argument's logical element e0 + i * sr + j * sc, zero where outside [rlo,rhi)x[clo,chi) or gate==0."""
  o = operands(u)
  scal = [base(x) for x in o[:6]]   # e0, gate, rlo, rhi, clo, chi
  R, C, sr, sc, P, r, esz = (int(value(x)) for x in o[6:13])
  arg_slot = param_of(src0(u)).arg.slot
  tb, fv, arg_off = r * 16 * esz, frame_vars(layout), params[arg_slot].offset
  assert tb <= CACHE_TILE_BYTES, f"a gather from T({r}) tiles of {esz}-byte values"
  for i, v in enumerate(scal):
    _mov(a, T0, v); a.sw_abs(fv + 4 * i, T0, T1)
  l1_ptr(a, ring_of(o[-1]), 0, T5, consumer=False)
  if sc == 1 and P > 1:
    # Fast row-chunk gather: 1 divmod by P per row, 1 cache lookup per contiguous tile-row chunk, tight L1 copy loop.
    sh = esz.bit_length() - 1
    zall, zall_l, rows, row_z, row_zl, zpre_l, chunk_l, cp_l, zpost, zpost_l, rnxt, done = (
      a.new_label(s) for s in ("gz_all", "gz_al", "g_row", "g_rz", "g_rzl", "g_zpre", "g_chk", "g_cp", "g_zpost", "g_zpl", "g_rnxt", "g_done"))
    a.lw_abs(T0, fv + 4, T1); a.j_cond(isa.beq, T0, ZERO, zall)
    a.li(T3, 0)
    a.label(rows)
    a.lw_abs(T0, fv + 8, T1); a.j_cond(isa.blt, T3, T0, row_z)
    a.lw_abs(T0, fv + 12, T1); a.j_cond(isa.bge, T3, T0, row_z)
    # Zero prefix [0, clo)
    a.lw_abs(T2, fv + 16, T1)
    a.li(T4, 0)
    a.j_cond(isa.bge, T4, T2, zpost) if False else None
    pre_done = a.new_label("g_pred")
    a.j_cond(isa.bge, T4, T2, pre_done)
    a.label(zpre_l)
    _slot_elem(a, A7, esz); a.emit(_st(esz)(rs1=A7, rs2=ZERO, imm=0))
    a.emit(isa.addi(rd=T4, rs1=T4, imm=1)); a.j_cond(isa.blt, T4, T2, zpre_l)
    a.label(pre_done)
    # Valid span [clo, chi): compute (row, col) ONCE for this row
    a.lw_abs(T0, fv + 20, T1)
    a.j_cond(isa.bge, T4, T0, zpost)
    a.lw_abs(A0, fv, T0)
    if sr:
      if sr > 0 and (sr & (sr - 1)) == 0: a.emit(isa.slli(rd=T1, rs1=T3, shamt=sr.bit_length() - 1))
      elif sr == -1: a.emit(isa.sub(rd=T1, rs1=ZERO, rs2=T3))
      else: a.li(T0, sr); a.emit(isa.mul(rd=T1, rs1=T3, rs2=T0))
      a.emit(isa.add(rd=A0, rs1=A0, rs2=T1))
    a.emit(isa.add(rd=A0, rs1=A0, rs2=T4))   # + clo
    _divmod_p(a, P)
    a.sw_abs(fv + 28, A1, T0); a.sw_abs(fv + 32, A2, T0)
    a.label(chunk_l)
    a.lw_abs(A1, fv + 28, T0); a.lw_abs(A2, fv + 32, T0)
    _tile_from_row_col(a, P, r)
    _emit_cache_ptr(a, layout, arg_slot, arg_off, tb, esz, niu)   # T1 = src ptr in L1 cache
    # chunk = min(chi - T4, 16 - (col & 15), P - col)
    a.lw_abs(A6, fv + 20, T0); a.emit(isa.sub(rd=A6, rs1=A6, rs2=T4))
    a.lw_abs(A2, fv + 32, T0)
    a.emit(isa.andi(rd=T2, rs1=A2, imm=15)); a.li(T0, 16); a.emit(isa.sub(rd=T2, rs1=T0, rs2=T2))
    skip1, skip2 = a.new_label("g_m1"), a.new_label("g_m2")
    a.j_cond(isa.bge, T2, A6, skip1); a.emit(isa.addi(rd=A6, rs1=T2, imm=0)); a.label(skip1)
    a.li(T0, P); a.emit(isa.sub(rd=T2, rs1=T0, rs2=A2))
    a.j_cond(isa.bge, T2, A6, skip2); a.emit(isa.addi(rd=A6, rs1=T2, imm=0)); a.label(skip2)
    a.emit(isa.addi(rd=T6, rs1=A6, imm=0))   # save chunk count in T6
    _slot_elem(a, A7, esz)
    a.label(cp_l)
    a.emit(_ld(esz)(rd=T0, rs1=T1, imm=0)); a.emit(_st(esz)(rs1=A7, rs2=T0, imm=0))
    a.emit(isa.addi(rd=T1, rs1=T1, imm=esz)); a.emit(isa.addi(rd=A7, rs1=A7, imm=esz))
    a.emit(isa.addi(rd=A6, rs1=A6, imm=-1)); a.j_cond(isa.bne, A6, ZERO, cp_l)
    # Advance T4 += T6, col += T6; wrap col == P -> col = 0, row += 1
    a.emit(isa.add(rd=T4, rs1=T4, rs2=T6))
    a.lw_abs(A2, fv + 32, T0); a.emit(isa.add(rd=A2, rs1=A2, rs2=T6))
    nowrap = a.new_label("g_nw")
    a.li(T0, P); a.j_cond(isa.blt, A2, T0, nowrap)
    a.emit(isa.addi(rd=A2, rs1=ZERO, imm=0))
    a.lw_abs(A1, fv + 28, T0); a.emit(isa.addi(rd=A1, rs1=A1, imm=1)); a.sw_abs(fv + 28, A1, T0)
    a.label(nowrap)
    a.sw_abs(fv + 32, A2, T0)
    a.lw_abs(T0, fv + 20, T1); a.j_cond(isa.blt, T4, T0, chunk_l)
    # Zero suffix [T4, C)
    a.label(zpost)
    a.li(T2, C); a.j_cond(isa.bge, T4, T2, rnxt)
    a.label(zpost_l)
    _slot_elem(a, A7, esz); a.emit(_st(esz)(rs1=A7, rs2=ZERO, imm=0))
    a.emit(isa.addi(rd=T4, rs1=T4, imm=1)); a.j_cond(isa.blt, T4, T2, zpost_l)
    a.j(rnxt)
    # Whole row outside [rlo, rhi): zero C elements
    a.label(row_z)
    a.li(T4, 0); a.li(T2, C)
    a.label(row_zl)
    _slot_elem(a, A7, esz); a.emit(_st(esz)(rs1=A7, rs2=ZERO, imm=0))
    a.emit(isa.addi(rd=T4, rs1=T4, imm=1)); a.j_cond(isa.blt, T4, T2, row_zl)
    a.label(rnxt)
    a.emit(isa.addi(rd=T3, rs1=T3, imm=1)); a.li(T0, R); a.j_cond(isa.blt, T3, T0, rows)
    a.j(done)
    # Gate == 0: zero entire R x 16 slot
    a.label(zall)
    a.emit(isa.addi(rd=A7, rs1=T5, imm=0)); a.li(T0, R * 16 * esz)
    a.label(zall_l)
    a.emit(isa.sw(rs1=A7, rs2=ZERO, imm=0)); a.emit(isa.addi(rd=A7, rs1=A7, imm=4))
    a.emit(isa.addi(rd=T0, rs1=T0, imm=-4)); a.j_cond(isa.bne, T0, ZERO, zall_l)
    a.label(done)
    return
  rows, cols, nxt, zero = a.new_label("g_row"), a.new_label("g_col"), a.new_label("g_next"), a.new_label("g_zero")
  a.li(T3, 0)
  a.label(rows)
  a.li(T4, 0)
  a.label(cols)
  a.lw_abs(T0, fv + 4, T1); a.j_cond(isa.beq, T0, ZERO, zero)
  _outside(a, fv, zero)
  _elem(a, fv, sr, sc, P, r)
  _emit_cache_load(a, layout, arg_slot, arg_off, tb, esz, niu, None)
  _slot_elem(a, A7, esz)
  a.emit(_st(esz)(rs1=A7, rs2=T0, imm=0))
  a.j(nxt)
  a.label(zero)
  _slot_elem(a, A7, esz)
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
  a.li(A3, nbytes); a.li(A4, 2); a.li(A5, 1); a.li(A6, niu)
  call(a, fw.KAPI_DMA); emit_dma_wait(a, 2, 1, niu)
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
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=arg_off)); a.li(A4, 2); a.li(A5, 1); a.li(A6, niu)
  call(a, fw.KAPI_DMA); emit_dma_wait(a, 2, 1, niu)
  a.label(skip)
  a.emit(isa.addi(rd=T3, rs1=T3, imm=1)); a.j(loop)
  a.label(done)

def emit_scatter(a: RvAsm, u: UOp, layout: Layout, params: dict[int, Param], niu: int):
  """L1_TO_DRAM (slot, e0, gate, rlo, rhi, clo, chi, R, C, sr, sc, P, r, esz): slot element (i, j) (at i * 16 + j) for
  rlo <= i < rhi, clo <= j < chi to the argument's logical element e0 + i * sr + j * sc. Coalesces contiguous runs
  when sc == 1 and uses async tid=2 (writes=1 wait for L1 leave, final writes=2 ACK in NCRISC epilogue)."""
  o = operands(u)
  scal = [base(x) for x in o[1:7]]   # e0, gate, rlo, rhi, clo, chi
  R, C, sr, sc, P, r, esz = (int(value(x)) for x in o[7:14])
  tb, f, arg_off = r * 16 * esz, scatter_frame(layout), params[param_of(src0(u)).arg.slot].offset
  for i, v in enumerate(scal):
    _mov(a, T0, v); a.sw_abs(f + 4 * i, T0, T1)
  l1_ptr(a, ring_of(o[0]), 0, T5, consumer=True)
  done = a.new_label("s_done")
  a.lw_abs(T0, f + 4, T1); a.j_cond(isa.beq, T0, ZERO, done)
  if sc == 1 and P > 1:
    sh = esz.bit_length() - 1
    rows, chunk_l, cp_l, skip1, skip2, nowrap = (a.new_label(s) for s in ("sc_row", "sc_chk", "sc_cp", "sc_m1", "sc_m2", "sc_nw"))
    a.lw_abs(T3, f + 8, T0); a.lw_abs(T1, f + 12, T0); a.j_cond(isa.bge, T3, T1, done)
    a.lw_abs(T4, f + 16, T0); a.lw_abs(T1, f + 20, T0); a.j_cond(isa.bge, T4, T1, done)
    a.label(rows)
    a.lw_abs(T4, f + 16, T0)
    a.lw_abs(A0, f, T0)
    if sr:
      if sr > 0 and (sr & (sr - 1)) == 0: a.emit(isa.slli(rd=T1, rs1=T3, shamt=sr.bit_length() - 1))
      elif sr == -1: a.emit(isa.sub(rd=T1, rs1=ZERO, rs2=T3))
      else: a.li(T0, sr); a.emit(isa.mul(rd=T1, rs1=T3, rs2=T0))
      a.emit(isa.add(rd=A0, rs1=A0, rs2=T1))
    a.emit(isa.add(rd=A0, rs1=A0, rs2=T4))
    _divmod_p(a, P)
    a.sw_abs(f + 28, A1, T0); a.sw_abs(f + 32, A2, T0)
    a.label(chunk_l)
    a.lw_abs(A1, f + 28, T0); a.lw_abs(A2, f + 32, T0)
    _tile_from_row_col(a, P, r)
    if (tb & (tb - 1)) == 0: a.emit(isa.slli(rd=A0, rs1=A3, shamt=tb.bit_length() - 1))
    else: a.li(T0, tb); a.emit(isa.mul(rd=A0, rs1=A3, rs2=T0))
    a.emit(isa.slli(rd=T1, rs1=A4, shamt=sh)); a.emit(isa.add(rd=A0, rs1=A0, rs2=T1))
    # chunk = min(chi - T4, 16 - (col & 15), P - col)
    a.lw_abs(A6, f + 20, T0); a.emit(isa.sub(rd=A6, rs1=A6, rs2=T4))
    a.emit(isa.andi(rd=T2, rs1=A2, imm=15)); a.li(T0, 16); a.emit(isa.sub(rd=T2, rs1=T0, rs2=T2))
    a.j_cond(isa.bge, T2, A6, skip1); a.emit(isa.addi(rd=A6, rs1=T2, imm=0)); a.label(skip1)
    a.li(T0, P); a.emit(isa.sub(rd=T2, rs1=T0, rs2=A2))
    a.j_cond(isa.bge, T2, A6, skip2); a.emit(isa.addi(rd=A6, rs1=T2, imm=0)); a.label(skip2)
    a.emit(isa.addi(rd=T6, rs1=A6, imm=0))
    _slot_elem(a, A7, esz)
    a.emit(isa.andi(rd=A2, rs1=A0, imm=15)); a.emit(isa.add(rd=A2, rs1=A2, rs2=a.const(stage(layout), T2)))
    a.emit(isa.addi(rd=T1, rs1=A2, imm=0))
    a.label(cp_l)
    a.emit(_ld(esz)(rd=T0, rs1=A7, imm=0)); a.emit(_st(esz)(rs1=T1, rs2=T0, imm=0))
    a.emit(isa.addi(rd=A7, rs1=A7, imm=esz)); a.emit(isa.addi(rd=T1, rs1=T1, imm=esz))
    a.emit(isa.addi(rd=A6, rs1=A6, imm=-1)); a.j_cond(isa.bne, A6, ZERO, cp_l)
    a.emit(isa.addi(rd=A1, rs1=a.args, imm=arg_off))
    a.emit(isa.slli(rd=A3, rs1=T6, shamt=sh)); a.li(A4, 2); a.li(A5, 1); a.li(A6, niu)
    call(a, fw.KAPI_DMA); emit_dma_wait(a, 2, 1, niu)
    a.emit(isa.add(rd=T4, rs1=T4, rs2=T6))
    a.lw_abs(A2, f + 32, T0); a.emit(isa.add(rd=A2, rs1=A2, rs2=T6))
    a.li(T0, P); a.j_cond(isa.blt, A2, T0, nowrap)
    a.emit(isa.addi(rd=A2, rs1=ZERO, imm=0))
    a.lw_abs(A1, f + 28, T0); a.emit(isa.addi(rd=A1, rs1=A1, imm=1)); a.sw_abs(f + 28, A1, T0)
    a.label(nowrap)
    a.sw_abs(f + 32, A2, T0)
    a.lw_abs(T0, f + 20, T1); a.j_cond(isa.blt, T4, T0, chunk_l)
    a.emit(isa.addi(rd=T3, rs1=T3, imm=1)); a.lw_abs(T0, f + 12, T1); a.j_cond(isa.blt, T3, T0, rows)
    a.label(done)
    return
  rows, cols, nxt = a.new_label("s_row"), a.new_label("s_col"), a.new_label("s_next")
  a.li(T3, 0)
  a.label(rows)
  a.li(T4, 0)
  a.label(cols)
  _outside(a, f, nxt)
  _elem(a, f, sr, sc, P, r)
  # A0 = the element's byte offset in the buffer; its value from the slot to the stage at A0 mod 16
  if (tb & (tb - 1)) == 0: a.emit(isa.slli(rd=A0, rs1=A3, shamt=tb.bit_length() - 1))
  else: a.li(T0, tb); a.emit(isa.mul(rd=A0, rs1=A3, rs2=T0))
  a.emit(isa.slli(rd=T1, rs1=A4, shamt=esz.bit_length() - 1)); a.emit(isa.add(rd=A0, rs1=A0, rs2=T1))
  _slot_elem(a, A7, esz)
  a.emit(_ld(esz)(rd=T0, rs1=A7, imm=0))
  a.emit(isa.andi(rd=A2, rs1=A0, imm=15)); a.emit(isa.add(rd=A2, rs1=A2, rs2=a.const(stage(layout), T2)))
  a.emit(_st(esz)(rs1=A2, rs2=T0, imm=0))
  a.emit(isa.addi(rd=A1, rs1=a.args, imm=arg_off))
  a.li(A3, esz); a.li(A4, 2); a.li(A5, 1); a.li(A6, niu)
  call(a, fw.KAPI_DMA); emit_dma_wait(a, 2, 1, niu)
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
  if is_wr: slot, off, nbytes, tid = o[0], o[1], o[2], 2
  else: off, nbytes, gate, mis, slot, tid = o[0], o[1], base(o[2]), int(value(o[3])), o[5], (int(value(o[6])) if len(o) > 6 else 0)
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
  a.li(A4, tid)
  a.li(A5, int(is_wr)); a.li(A6, niu)
  call(a, fw.KAPI_DMA)
  if is_wr: emit_dma_wait(a, 2, 1, niu)
