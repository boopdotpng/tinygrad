"""TRISC1 SFPU codegen: fuses contiguous vector runs into 32-lane footprint loops with liveness LReg alloc & NOP insertion."""
from __future__ import annotations
import math, struct
from tinygrad.dtype import dtypes
from typing import NamedTuple
from tinygrad.uop.ops import Ops, UOp
from . import hw, isa, sfpu_lat
from .alloc import Layout
from .rv import RvAsm, T0, T1, T2, ZERO
from .ttops import SFPU_ACC, SFPU_BINARY, SFPU_SELECT, SFPU_UNARY, TTOps, code, dst_base, dst_of, is_tt, last_reads, operands, src0, value

L0, L1, L2, L3, L4, L5, L6, L7 = range(8)
L_ZERO, L_ONE, L_NEG1 = isa.LReg.ZERO, isa.LReg.ONE, isa.LReg.NEG_ONE

FUSABLE_SFPU = (TTOps.SFPU_FILL, *SFPU_BINARY, *SFPU_UNARY, *SFPU_ACC, *SFPU_SELECT)   # contiguous runs fuse into one 32-lane loop
_BINARY_OF = {TTOps.SFPU_ACC_MUL: TTOps.SFPU_MUL, TTOps.SFPU_ACC_ADD: TTOps.SFPU_ADD, TTOps.SFPU_ACC_MAX: TTOps.SFPU_MAX}

def faces(u: UOp) -> int: return dst_of(operands(u)[0] if code(u) in SFPU_ACC else u).shape[0] // 128

class _D(NamedTuple):
  """A Dst register as the LReg cache sees it: values are named by their first face."""
  name: str; base: int
def _dst(u: UOp) -> _D: return _D(f"d{(b := dst_base(u))}", b)

def _f32_bits(v: float | int) -> int:
  return struct.unpack("<I", struct.pack("<f", float(v)))[0]

# Read-only LReg[9] = 0 and LReg[10] = 1.0 (LReg.md); LReg[11] = -1.0, set by the worker firmware on every launch
_CONST_LREG = {0x00000000: L_ZERO, 0x3F800000: L_ONE, 0xBF800000: L_NEG1}

def _const_lreg(val: float | int, is_int: bool = False) -> int | None:
  return _CONST_LREG.get((int(val) & 0xFFFFFFFF) if is_int else _f32_bits(val))

def _li_f32(out: list[int], rd: int, val: float | int, is_int: bool = False):
  bits = (int(val) & 0xFFFFFFFF) if is_int else _f32_bits(val)
  if is_int and bits <= 0xFFFF:
    out.append(int(isa.SFPLOADI(lreg=rd, mode=isa.LoadImm.USHORT, imm=bits)))
  elif not is_int and (bits & 0xFFFF) == 0:
    out.append(int(isa.SFPLOADI(lreg=rd, mode=isa.LoadImm.FLOATB, imm=bits >> 16)))
  else:
    out.append(int(isa.SFPLOADI(lreg=rd, mode=isa.LoadImm.UPPER, imm=bits >> 16)))
    out.append(int(isa.SFPLOADI(lreg=rd, mode=isa.LoadImm.LOWER, imm=bits & 0xFFFF)))

def _emit_recip(w: list[int], x: int, t0: int, t1: int, t2: int):
  w.append(int(isa.SFPMOV(src=x, dest=L4)))
  w.append(int(isa.SFPARECIP(src=x, dest=t0)))
  w.append(int(isa.SFPMAD(a=x, b=t0, c=L_ONE, dest=t1, mode=1)))
  w.append(int(isa.SFPMAD(a=t1, b=t1, c=t1, dest=t2)))
  w.append(int(isa.SFPMAD(a=t2, b=t1, c=t1, dest=t2)))
  w.append(int(isa.SFPSWAP(src=L_ONE, dest=t2, mode=1)))
  w.append(int(isa.SFPMAD(a=t2, b=t0, c=t0, dest=x)))
  # Newton refinement is undefined for infinity and NaN. Recover the IEEE result from the original bits.
  w.append(int(isa.SFPABS(src=L4, dest=t1, mode=1)))
  _li_f32(w, t2, math.inf)
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPMOV(src=t1, dest=t0)))
  w.append(int(isa.SFPXOR(src=t2, dest=t0)))
  w.append(int(isa.SFPSETCC(src=t0, mode=6)))
  w.append(int(isa.SFPMOV(src=L4, dest=x)))
  w.append(int(isa.SFPSETSGN(src=L_ZERO, dest=x)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=t1, mode=6)))
  w.append(int(isa.SFPMOV(src=L4, dest=x)))
  w.append(int(isa.SFPSETSGN(src=t2, dest=x)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPGT(src=t2, dest=t1, mode=1)))
  w.append(int(isa.SFPMOV(src=L4, dest=x)))
  w.append(int(isa.SFPENCC(imm=0, mode=2)))


def _emit_rsqrt(w: list[int], x: int, v: int, y: int, t: int, c1: int, c2: int, half: int):
  w.append(int(isa.SFPMOV(src=x, dest=v)))
  w.append(int(isa.SFPMOV(src=v, dest=y)))
  w.append(int(isa.SFPSHFT(imm=(-1) & 0xFFF, src=y, dest=y, mode=5)))
  _li_f32(w, t, 0x5F1110A0, is_int=True)
  w.append(int(isa.SFPIADD(src=t, dest=y, mode=6)))  # y = 0x5F1110A0 - (x >> 1)
  w.append(int(isa.SFPMUL(a=v, b=y, c=L_ZERO, dest=t)))
  w.append(int(isa.SFPMUL(a=y, b=t, c=L_ZERO, dest=t, mode=1)))
  _li_f32(w, c1, 2.2825186); _li_f32(w, c2, 2.2533049)
  w.append(int(isa.SFPADD(a=L_ONE, b=c2, c=t, dest=x)))   # x is dead between the first MOV and the last MAD
  w.append(int(isa.SFPMAD(a=t, b=x, c=c1, dest=t)))
  w.append(int(isa.SFPMUL(a=y, b=t, c=L_ZERO, dest=y)))
  w.append(int(isa.SFPMUL(a=v, b=y, c=L_ZERO, dest=t)))
  w.append(int(isa.SFPMUL(a=y, b=t, c=L_ZERO, dest=t, mode=1)))
  w.append(int(isa.SFPADD(a=L_ONE, b=L_ONE, c=t, dest=t)))
  _li_f32(w, half, 0.5)
  w.append(int(isa.SFPMUL(a=y, b=half, c=L_ZERO, dest=v)))   # v is dead after its last use above
  w.append(int(isa.SFPMAD(a=t, b=v, c=y, dest=x)))

def _emit_imul(w, ra, rb, rd, hi, term):
  # Low word of the 23-bit product plus both 9-bit cross terms.
  w.append(int(isa.SFPMUL24(a=ra, b=rb, c=L_ZERO, dest=hi, mode=1)))
  for xreg, yreg in ((ra, rb), (rb, ra)):
    w.append(int(isa.SFPSHFT(imm=(-23) & 0xfff, src=xreg, dest=term, mode=5)))
    w.append(int(isa.SFPMUL24(a=term, b=yreg, c=L_ZERO, dest=term)))
    w.append(int(isa.SFPIADD(src=term, dest=hi, mode=4)))
  w.append(int(isa.SFPSHFT(imm=23, src=hi, dest=hi, mode=5)))
  w.append(int(isa.SFPMUL24(a=ra, b=rb, c=L_ZERO, dest=rd)))
  w.append(int(isa.SFPOR(src=hi, dest=rd)))

def _emit_lt_sign(w, ra, rb, sr, t, unsigned):
  # The sign of a-b orders same-sign operands. For opposite signs use the sign of a (signed) or b (unsigned).
  w.append(int(isa.SFPMOV(src=ra, dest=t)))
  w.append(int(isa.SFPXOR(src=rb, dest=t)))
  w.append(int(isa.SFPMOV(src=rb, dest=sr)))
  w.append(int(isa.SFPIADD(src=ra, dest=sr, mode=6)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=t, mode=0)))
  w.append(int(isa.SFPMOV(src=rb if unsigned else ra, dest=sr)))
  w.append(int(isa.SFPENCC(imm=0, mode=2)))

def _emit_imax(w, a, b, rd, sign, tmp, unsigned):
  _emit_lt_sign(w, a, b, sign, tmp, unsigned)
  # If rd already holds b, select a under the complementary predicate.
  if rd != a and rd != b: w.append(int(isa.SFPMOV(src=a, dest=rd)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=sign, mode=4 if rd == b else 0)))
  w.append(int(isa.SFPMOV(src=a if rd == b else b, dest=rd)))
  w.append(int(isa.SFPENCC(imm=0, mode=2)))

def _emit_divmod(w: list[int], op: Ops, signed: bool, a: int, b: int, q: int, r: int, d: int, t: int):
  # Restoring division. q initially supplies numerator bits and receives one quotient bit per iteration.
  def predicate(reg, mode):
    w.append(int(isa.SFPENCC(imm=1, mode=2)))
    w.append(int(isa.SFPSETCC(src=reg, mode=mode)))
  def all_lanes(): w.append(int(isa.SFPENCC(imm=0, mode=2)))
  def mov(src, dst): w.append(int(isa.SFPMOV(src=src, dest=dst)))
  def neg(reg): w.append(int(isa.SFPIADD(src=L_ZERO, dest=reg, mode=6)))
  def incr(reg): w.append(int(isa.SFPIADD(imm=1, src=reg, dest=reg, mode=5)))
  remainder = op in (Ops.MOD, Ops.TRUNCMOD)
  mov(a, q)
  mov(b, d)
  if signed:
    for reg in (q, d):
      predicate(reg, 0)
      neg(reg)
      all_lanes()
  mov(L_ZERO, r)
  for _ in range(32):
    w.append(int(isa.SFPSHFT(imm=1, src=r, dest=r, mode=5)))
    w.append(int(isa.SFPSHFT(imm=(-31) & 0xfff, src=q, dest=t, mode=5)))
    w.append(int(isa.SFPOR(src=t, dest=r)))
    w.append(int(isa.SFPSHFT(imm=1, src=q, dest=q, mode=5)))
    mov(d, t)
    w.append(int(isa.SFPIADD(src=r, dest=t, mode=6)))
    predicate(t, 4)
    mov(t, r)
    incr(q)
    all_lanes()
  if signed:
    mov(a, t)
    w.append(int(isa.SFPXOR(src=b, dest=t)))
    if op in (Ops.DIV, Ops.MOD):
      predicate(t, 0)
      w.append(int(isa.SFPSETCC(src=r, mode=2)))
      if remainder: w.append(int(isa.SFPIADD(src=d, dest=r, mode=6)))
      else: incr(q)
      all_lanes()
    predicate((b if op is Ops.MOD else a) if remainder else t, 0)
    neg(r if remainder else q)
    all_lanes()
  else:
    # For a denominator above INT_MAX, the quotient is zero or one. Compare same-sign inputs by subtraction.
    predicate(b, 0)
    mov(L_ZERO, q)
    mov(a, r)
    mov(b, t)
    w.append(int(isa.SFPIADD(src=a, dest=t, mode=6)))
    w.append(int(isa.SFPSETCC(src=a, mode=0)))
    w.append(int(isa.SFPSETCC(src=t, mode=4)))
    incr(q)
    mov(t, r)
    all_lanes()
  if remainder: mov(r, q)
  predicate(b, 6)
  mov(a if remainder else L_ZERO, q)
  all_lanes()

def _emit_narrow(w: list[int], fp16: bool):
  # Round the FP32 mantissa to nearest even, retaining the rounded value in an FP32 Dst lane.
  drop = 13 if fp16 else 16
  w.append(int(isa.SFPABS(src=L0, dest=L1, mode=1)))
  w.append(int(isa.SFPSHFT(imm=(-drop) & 0xfff, src=L1, dest=L2, mode=5)))
  _li_f32(w, L3, 1, is_int=True)
  w.append(int(isa.SFPAND(src=L3, dest=L2)))
  _li_f32(w, L3, (1 << (drop-1))-1, is_int=True)
  w.append(int(isa.SFPIADD(src=L3, dest=L2, mode=4)))
  w.append(int(isa.SFPIADD(src=L1, dest=L2, mode=4)))
  _li_f32(w, L3, -(1 << drop), is_int=True)
  w.append(int(isa.SFPAND(src=L3, dest=L2)))
  if fp16:
    # Values below 2^-14 are rounded in units of 2^-24, the spacing of FP32 at 0.5.
    _li_f32(w, L3, 2**-14)
    w.append(int(isa.SFPENCC(imm=1, mode=2)))
    w.append(int(isa.SFPLE(src=L3, dest=L1, mode=1)))
    _li_f32(w, L3, 0.5)
    w.append(int(isa.SFPADD(a=L_ONE, b=L3, c=L1, dest=L2)))
    w.append(int(isa.SFPMAD(a=L_NEG1, b=L3, c=L2, dest=L2)))
    w.append(int(isa.SFPENCC(imm=0, mode=2)))
    _li_f32(w, L3, 65504.)
    w.append(int(isa.SFPENCC(imm=1, mode=2)))
    w.append(int(isa.SFPGT(src=L3, dest=L2, mode=1)))
    _li_f32(w, L2, math.inf)
    w.append(int(isa.SFPENCC(imm=0, mode=2)))
  _li_f32(w, L3, math.inf)
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPGT(src=L3, dest=L1, mode=1)))
  _li_f32(w, L2, math.nan)
  w.append(int(isa.SFPENCC(imm=0, mode=2)))
  w.append(int(isa.SFPSETSGN(src=L2, dest=L0)))

def _emit_trunc(w: list[int]):
  # Clear the low 23-e mantissa bits. Integral values and special values already have the desired representation.
  w.append(int(isa.SFPEXEXP(src=L0, dest=L1)))
  _li_f32(w, L2, 23, is_int=True)
  w.append(int(isa.SFPIADD(src=L1, dest=L2, mode=6)))
  _li_f32(w, L3, -1, is_int=True)
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=L2, mode=0)))
  w.append(int(isa.SFPIADD(src=L_ZERO, dest=L2, mode=6)))
  w.append(int(isa.SFPSHFT(src=L2, dest=L3)))
  w.append(int(isa.SFPAND(src=L3, dest=L0)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=L1, mode=0)))
  _li_f32(w, L3, 0x80000000, is_int=True)
  w.append(int(isa.SFPAND(src=L3, dest=L0)))
  w.append(int(isa.SFPENCC(imm=0, mode=2)))

def _emit_i32_to_float(w: list[int]):
  _li_f32(w, L1, 0x80000000, is_int=True)
  w.append(int(isa.SFPXOR(src=L0, dest=L1)))
  w.append(int(isa.SFPCAST(src=L0, dest=L0, mode=3)))
  w.append(int(isa.SFPCAST(src=L0, dest=L0)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=L1, mode=6)))
  _li_f32(w, L0, -(2**31))
  w.append(int(isa.SFPENCC(imm=0, mode=2)))

def _emit_float_to_i32(w: list[int]):
  w.append(int(isa.SFPEXEXP(src=L0, dest=L1)))
  w.append(int(isa.SFPIADD(imm=(-23) & 0xfff, src=L1, dest=L2, mode=5)))
  w.append(int(isa.SFPEXMAN(src=L0, dest=L3)))
  w.append(int(isa.SFPSHFT(src=L2, dest=L3)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=L0, mode=0)))
  w.append(int(isa.SFPIADD(src=L_ZERO, dest=L3, mode=6)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=L1, mode=0)))
  w.append(int(isa.SFPMOV(src=L_ZERO, dest=L3)))
  w.append(int(isa.SFPENCC(imm=0, mode=2)))
  w.append(int(isa.SFPMOV(src=L3, dest=L0)))

def _emit_sqrt(w: list[int], sqrt: bool):
  w.append(int(isa.SFPMOV(src=L0, dest=L7)))
  _emit_rsqrt(w, L0, L6, L1, L2, L3, L4, L5)
  if sqrt: w.append(int(isa.SFPMUL(a=L0, b=L7, c=L_ZERO, dest=L0)))
  # Handle infinity, NaNs and negative inputs before restoring both signs of zero.
  _li_f32(w, L2, math.inf)
  w.append(int(isa.SFPABS(src=L7, dest=L1, mode=1)))
  w.append(int(isa.SFPMOV(src=L1, dest=L3)))
  w.append(int(isa.SFPXOR(src=L2, dest=L3)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=L3, mode=6)))
  w.append(int(isa.SFPMOV(src=L2 if sqrt else L_ZERO, dest=L0)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPGT(src=L2, dest=L1, mode=1)))
  w.append(int(isa.SFPMOV(src=L7, dest=L0)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=L7, mode=0)))
  _li_f32(w, L0, math.nan)
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=L1, mode=6)))
  w.append(int(isa.SFPMOV(src=L7, dest=L0)))
  if not sqrt: w.append(int(isa.SFPSETSGN(src=L2, dest=L0)))
  w.append(int(isa.SFPENCC(imm=0, mode=2)))

def _emit_log2(w: list[int]):
  # log2(x) = e + log1p(m-1)/ln(2), m in [sqrt(1/2), sqrt(2)]. Keep x for exceptional lanes.
  x, e, m, t, p, c = L0, L1, L2, L3, L4, L5
  # For subnormals the integer significand represents x * 2^149. Normalize it without FP arithmetic on x.
  w.append(int(isa.SFPMOV(src=x, dest=m)))
  w.append(int(isa.SFPMOV(src=L_ZERO, dest=L6)))
  w.append(int(isa.SFPEXEXP(src=x, dest=t, mode=1)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=t, mode=6)))
  w.append(int(isa.SFPEXMAN(src=x, dest=m, mode=1)))
  w.append(int(isa.SFPCAST(src=m, dest=m)))
  _li_f32(w, L6, -149.0)
  w.append(int(isa.SFPENCC(imm=0, mode=2)))
  w.append(int(isa.SFPEXEXP(src=m, dest=e)))
  w.append(int(isa.SFPCAST(src=e, dest=e, mode=3)))
  w.append(int(isa.SFPCAST(src=e, dest=e)))
  w.append(int(isa.SFPADD(a=L_ONE, b=L6, c=e, dest=e)))
  w.append(int(isa.SFPSETEXP(imm=127, src=m, dest=m, mode=1)))
  _li_f32(w, t, math.sqrt(2))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPMOV(src=m, dest=p)))
  w.append(int(isa.SFPGT(src=t, dest=p, mode=1)))
  w.append(int(isa.SFPSETEXP(imm=126, src=m, dest=m, mode=1)))
  w.append(int(isa.SFPADD(a=L_ONE, b=L_ONE, c=e, dest=e)))
  w.append(int(isa.SFPENCC(imm=0, mode=2)))
  w.append(int(isa.SFPADD(a=L_ONE, b=m, c=L_NEG1, dest=t)))
  _li_f32(w, p, -math.log2(math.e)/16)
  for n in range(15, 0, -1):
    _li_f32(w, c, (-1)**(n+1)*math.log2(math.e)/n)
    w.append(int(isa.SFPMAD(a=p, b=t, c=c, dest=p)))
  w.append(int(isa.SFPMAD(a=p, b=t, c=e, dest=p)))
  # The all-ones exponent passes through +inf and NaNs. Negative inputs give NaN and either zero gives -inf.
  w.append(int(isa.SFPEXEXP(src=x, dest=t, mode=1)))
  w.append(int(isa.SFPIADD(imm=(-255)&0xfff, src=t, dest=t, mode=5)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=t, mode=6)))
  w.append(int(isa.SFPMOV(src=x, dest=p)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=x, mode=0)))
  _li_f32(w, p, math.nan)
  w.append(int(isa.SFPENCC(imm=0, mode=2)))
  w.append(int(isa.SFPABS(src=x, dest=t, mode=1)))
  w.append(int(isa.SFPENCC(imm=1, mode=2)))
  w.append(int(isa.SFPSETCC(src=t, mode=6)))
  _li_f32(w, p, -math.inf)
  w.append(int(isa.SFPENCC(imm=0, mode=2)))
  w.append(int(isa.SFPMOV(src=p, dest=x)))

def _fold_loadmacro(words: list[int], start_tmpl: int = 0) -> tuple[list[int], dict[int, int], dict[int, int], int, int]:
  out: list[int] = []
  tmpls: dict[int, int] = {}
  macros: dict[int, int] = {}
  uses_load, max_delay, slot = 0, 0, 0
  i, n = 0, len(words)
  while i < n:
    d0 = isa.decode(words[i])
    d1 = isa.decode(words[i + 1]) if i + 1 < n else None
    folded = False
    if (isinstance(d0, isa.SfpuMem) and d0.op is isa.TensixOp.SFPLOAD and d0.lreg < 4 and (d0.addr & 1) == 0
        and isinstance(d1, isa.SfpuMad) and d1.op in (isa.TensixOp.SFPADD, isa.TensixOp.SFPMUL, isa.TensixOp.SFPMAD)
        and d1.dest == d0.lreg and d1.mode == 0 and slot < 4):
      x, va, vb, vc = int(d0.lreg), int(d1.a), int(d1.b), int(d1.c)
      if d1.op is isa.TensixOp.SFPMUL and va == x and vb != x: va, vb = vb, va
      if va != x and (vb == x) != (vc == x):
        d2 = isa.decode(words[i + 2]) if i + 2 < n else None
        has_st = (isinstance(d2, isa.SfpuMem) and d2.op is isa.TensixOp.SFPSTORE
                  and d2.lreg == x and d2.addr == d0.addr and d2.format == d0.format)
        prev = sfpu_lat.sfpu_decode(words[i - 1]) if i > 0 else None
        other_mask = (1 << va) | (1 << (vc if vb == x else vb))
        prev_haz = prev is not None and prev.lat == 2 and bool(prev.writes & other_mask)
        x_in_vb = int(vb == x)
        tw = int(type(d1)(d1.op, a=va, b=0 if x_in_vb else vb, c=0 if not x_in_vb else vc, dest=0, mode=0))
        # The macro writes the product to LReg[16] and stores it asynchronously. Only fold a terminal store:
        # later arithmetic can still read x, and a spill reload can alias the pending store.
        if has_st and i + 3 == n and not prev_haz and (tw in tmpls or start_tmpl + len(tmpls) < 4):
          tidx = tmpls.setdefault(tw, start_tmpl + len(tmpls))
          mad_byte = (4 + tidx) | (1 << 6) | (x_in_vb << 7)
          seq = (mad_byte << 8) | ((3 | (2 << 3) | (1 << 6)) << 24)
          uses_load |= 1 << slot
          max_delay = max(max_delay, 2)
          macros[slot] = seq
          out.append(int(isa.SFPLOADMACRO(lreg=(slot << 2) | x, format=d0.format, addr_mod=0, addr=d0.addr)))
          slot += 1
          i += 3
          folded = True
    if not folded:
      out.append(words[i]); i += 1
  return out, {tidx: tw for tw, tidx in tmpls.items()}, macros, uses_load, max_delay

def _macro_setup(tmpls: dict[int, int], macros: dict[int, int], uses_load: int, known: dict | None) -> list[int]:
  """LoadMacro config words for a fused loop, skipping the parts `known` (StateTracker.misc) says are already set."""
  if not macros: return []
  known = {} if known is None else known
  setup: list[int] = []
  for tidx, tw in tmpls.items():   # an instruction with VD = 12 + i writes InstructionTemplate[i] (backdoor load)
    if known.get(("sfpm_t", tidx)) != tw: setup.append(tw | ((12 + tidx) << 4)); known[("sfpm_t", tidx)] = tw
  for slot, seq in macros.items():
    if known.get(("sfpm_s", slot)) == seq: continue
    known[("sfpm_s", slot)] = seq
    if seq >> 16:
      setup += [int(isa.SFPLOADI(lreg=0, mode=isa.LoadImm.UPPER, imm=seq >> 16)),
                int(isa.SFPLOADI(lreg=0, mode=isa.LoadImm.LOWER, imm=seq & 0xFFFF)),
                int(isa.SFPCONFIG(imm=0, target=4 + slot, mode=0))]
    else: setup.append(int(isa.SFPCONFIG(imm=seq, target=4 + slot, mode=1)))
  if known.get("sfpm_misc") != uses_load:
    known["sfpm_misc"] = uses_load
    setup.append(int(isa.SFPCONFIG(imm=uses_load << 4, target=8, mode=1)))
  if setup: setup.append(int(isa.SFPNOP()))   # SFPLOADMACRO.md: SFPNOP after an SFPCONFIG of LoadMacroConfig
  return setup

_LOADI, _ENCC = int(isa.TensixOp.SFPLOADI), int(isa.TensixOp.SFPENCC)

def _hoist_consts(words: list[int]) -> tuple[dict[int, tuple[int, ...]], list[int]]:
  """Split a repeated SFPU body into ({lreg: load words}, body): constant loads (SFPLOADI, or an UPPER+LOWER pair) into
  an LReg the body never writes otherwise, never reads before the load, and always loads with the same value can run
  once in front of the loop. Loads under a lane predicate stay put (they only write the enabled lanes)."""
  loads: dict[int, tuple[int, ...]] = {}
  keep, pinned, pred, i = [], 0, False, 0
  while i < len(words):
    w = words[i]
    d = sfpu_lat.sfpu_decode(w)
    if d is None or d.op in ("SFPPUSHC", "SFPPOPC", "SFPCOMPC", "SFPLOADMACRO"): return {}, words
    if w >> 24 == _ENCC:   # mode=2 (EI) sets UseLaneFlagsForLaneEnable from imm bit 0; other modes: give up
      if w & 15 != 2: return {}, words
      pred = bool(w >> 12 & 1)
    if w >> 24 == _LOADI and not pred:
      reg, mode = w >> 20 & 15, w >> 16 & 15
      nxt = words[i + 1] if i + 1 < len(words) else 0
      if mode == isa.LoadImm.UPPER and nxt >> 24 == _LOADI and (nxt >> 20 & 15) == reg and (nxt >> 16 & 15) == isa.LoadImm.LOWER:
        grp = (w, nxt)
      elif mode in (isa.LoadImm.UPPER, isa.LoadImm.LOWER): grp = ()
      else: grp = (w,)
      if grp and not pinned >> reg & 1 and loads.get(reg, grp) == grp:
        loads[reg] = grp; keep.append((reg, grp)); i += len(grp); continue
    pinned |= (d.reads & ~sum(1 << r for r in loads)) | d.writes
    keep.append((None, (w,))); i += 1
  ok = {r: g for r, g in loads.items() if not pinned >> r & 1}
  return ok, [x for r, grp in keep if r not in ok for x in grp]

def _writes(words: list[int]) -> int:
  m = 0
  for w in words:
    d = sfpu_lat.sfpu_decode(w)
    m |= 0xFF if d is None else d.writes
  return m & 0xFF

def _load_consts(loads: dict[int, tuple[int, ...]], known: dict | None) -> list[int]:
  """The hoisted loads, minus those whose LReg `known` says already holds the value; records the new contents."""
  out = [x for r, g in sorted(loads.items()) if known is None or known.get(("lreg", r)) != g for x in g]
  if known is not None:
    for r, g in loads.items(): known[("lreg", r)] = g
  return out

def _clobber(known: dict | None, mask: int = 0xFF):
  if known is None: return
  for r in range(8):
    if mask >> r & 1: known.pop(("lreg", r), None)

def _emit_large_body(a: RvAsm, body: list[int]):
  """Outline recurring instruction sequences so a wide integer expression fits the worker's program memory."""
  from collections import Counter
  counts = {n: Counter(tuple(body[i:i+n]) for i in range(len(body)-n+1)) for n in (32, 16, 8, 4)}
  pieces: list[tuple[int, ...]] = []
  i = 0
  while i < len(body):
    for n, freq in counts.items():
      piece = tuple(body[i:i+n])
      if freq[piece] >= 3: break
    else: piece = (body[i],)
    pieces.append(piece)
    i += len(piece)
  labels = {piece: a.new_label("sfp_seq") for piece, count in Counter(pieces).items() if len(piece) > 1 and count > 1}
  for piece in pieces:
    if piece in labels: a.call(labels[piece], link=T2)
    else:
      for w in piece: a.tt(w)
  end = a.new_label("sfp_end")
  a.j(end)
  for piece, label in labels.items():
    a.label(label)
    for w in piece: a.tt(w)
    a.ret(link=T2)
  a.label(end)

def _emit_footprint_loop(a: RvAsm, words: list[int], n_faces: int, *, start_tmpl: int = 0, rows: int = 32,
                         known: dict | None = None):
  loads, words = _hoist_consts(words)
  folded, tmpls, macros, uses_load, max_delay = _fold_loadmacro(words, start_tmpl)
  try:
    body = sfpu_lat.fix_sfpu_hazards(folded, macros=macros or None, is_loop=True)
  except sfpu_lat.SfpuError:
    tmpls, macros, max_delay = {}, {}, 0
    body = sfpu_lat.fix_sfpu_hazards(words, is_loop=True)
  setup = _macro_setup(tmpls, macros, uses_load, known)
  _clobber(known, _writes(setup) | _writes(words))   # the setup goes through L0, so constants load after it
  setup += _load_consts(loads, known)
  if setup:
    for w in sfpu_lat.fix_sfpu_hazards(setup): a.tt(w)
  n_fp = rows if n_faces == 8 else 4 * n_faces
  face_gap = 16 - rows if n_faces == 8 and rows < 16 else 0
  a.tt(isa.SETRWC(mask=0xF))
  if len(body) <= 31:
    a.tt(isa.REPLAY(start=0, length=len(body) + 1, execute=0, record=1))
    for w in body: a.tt(w)
    a.tt(isa.INCRWC(dst=2))
    if face_gap:
      # Skip the unused rows between the two horizontal faces.
      replay = isa.REPLAY(start=0, length=len(body) + 1, execute=0, record=0)
      for _ in range(rows // 2): a.tt(replay)
      a.tt(isa.INCRWC(dst=face_gap))
      for _ in range(rows // 2): a.tt(replay)
    else:
      a.li(T0, n_fp)
      l_top = a.new_label("sfp")
      a.label(l_top)
      a.tt(isa.REPLAY(start=0, length=len(body) + 1, execute=0, record=0))
      a.emit(isa.addi(rd=T0, rs1=T0, imm=-1))
      a.j_cond(isa.bne, T0, ZERO, l_top)
  else:
    a.li(T0, n_fp)
    l_top = a.new_label("sfp")
    a.label(l_top)
    if len(body) > 4096: _emit_large_body(a, body)
    else:
      for w in body: a.tt(w)
    a.tt(isa.STALLWAIT(stall=isa.Stall.MATH, wait=isa.Wait.SFPU))
    a.tt(isa.INCRWC(dst=2))
    a.emit(isa.addi(rd=T0, rs1=T0, imm=-1))
    if face_gap:
      skip = a.new_label("same_face")
      a.li(T1, rows // 2)
      a.branch(isa.bne, T0, T1, skip)
      a.tt(isa.INCRWC(dst=face_gap))
      a.label(skip)
    a.j_cond(isa.bne, T0, ZERO, l_top)
  if macros:
    for _ in range(4 + max_delay): a.tt(isa.SFPNOP())
  a.tt(isa.STALLWAIT(stall=isa.Stall.MATH | isa.Stall.SYNC, wait=isa.Wait.SFPU))
  a.tt(isa.SETRWC(mask=0xF))

class SfpuEmitter:
  """Lowers contiguous runs of SFPU instructions (FUSABLE_SFPU) into TRISC1 SFPU streams."""
  def __init__(self, layout: Layout, rows: int = 32, st=None):
    self.rows, self.layout, self.st = rows, layout, st   # st: TRISC1's StateTracker (its misc follows control flow)
    self.dead: set[str] = set()   # Dst registers whose value was read for the last time (no write-back needed)

  def _known(self) -> dict | None: return None if self.st is None else self.st.misc

  def _consume(self, u: UOp) -> list[str]:
    """The registers u reads for the last time (its `last` mask), now dead."""
    m = last_reads(u)
    dead = [_dst(o).name for i, o in enumerate(operands(u)) if m >> i & 1]
    self.dead.update(dead)
    return dead

  def emit_run(self, a: RvAsm, run: list[UOp]):
    n_faces = faces(run[0])
    w: list[int] = []
    cache: dict[str, int] = {}   # Dst name -> lreg (0..7)
    dirty: set[str] = set()
    buf_obj: dict[str, _D] = {}
    lru: list[str] = []

    def dst_row(d: _D) -> int: return d.base * 8
    fmt = isa.SfpuFormat.INT32  # raw FP32 encoding, including integer payloads and subnormals

    def drop_dead(names: list[str], keep: str | None = None) -> int | None:
      freed = None
      for nm in names:
        if nm == keep: continue
        if (r := cache.pop(nm, None)) is not None and freed is None: freed = r
        if nm in lru: lru.remove(nm)
        dirty.discard(nm)
      return freed

    def flush_one(name: str):
      r = cache.pop(name)
      if name in lru: lru.remove(name)
      if name in dirty:
        dirty.discard(name)
        if name not in self.dead:
          d = buf_obj[name]
          w.append(int(isa.SFPSTORE(lreg=r, format=fmt, addr=dst_row(d))))

    def flush_all():
      for name in list(cache): flush_one(name)

    def bind_reg(d: _D, r: int) -> int:
      buf_obj[d.name] = d
      if d.name in cache:
        if cache[d.name] == r:
          lru.remove(d.name); lru.append(d.name)
          return r
        flush_one(d.name)
      cache[d.name] = r; lru.append(d.name)
      return r

    def ensure_reg(d: _D, load: bool, forbid: frozenset[int] | set[int] = frozenset()) -> int:
      buf_obj[d.name] = d
      if d.name in cache and cache[d.name] not in forbid:
        lru.remove(d.name); lru.append(d.name)
        return cache[d.name]
      if d.name in cache: flush_one(d.name)
      used = set(cache.values()) | set(forbid)
      free = [r for r in range(8) if r not in used]
      if not free:
        victim = next(nm for nm in lru if cache[nm] not in forbid)
        flush_one(victim)
        free = [r for r in range(8) if r not in set(cache.values()) | set(forbid)]
      r = free[0]
      cache[d.name] = r; lru.append(d.name)
      if load: w.append(int(isa.SFPLOAD(lreg=r, format=fmt, addr=dst_row(d))))
      return r

    def temp_reg(forbid: set[int]) -> int:
      used = set(cache.values()) | set(forbid)
      free = [r for r in range(8) if r not in used]
      if not free:
        victim = next(nm for nm in lru if cache[nm] not in forbid)
        flush_one(victim)
        free = [r for r in range(8) if r not in set(cache.values()) | set(forbid)]
      return free[0]

    for u in run:
      k, o = code(u), operands(u)
      expr = src0(u)
      assert expr is not None
      dst = _dst(o[0]) if k in SFPU_ACC else _dst(u)   # an accumulation writes its accumulator's register
      k = _BINARY_OF.get(k, k)
      if k is TTOps.SFPU_FILL:
        rd = ensure_reg(dst, load=False)
        _li_f32(w, rd, value(expr), is_int=dtypes.is_int(expr.dtype))
        dirty.add(dst.name)
      elif k is TTOps.SFPU_ACC_MAD:
        acc_d, x_d, y_d = _dst(o[0]), _dst(o[1]), _dst(o[2])
        rc = ensure_reg(acc_d, load=True)
        ra = ensure_reg(x_d, load=True, forbid={rc})
        rb = ra if x_d.name == y_d.name else ensure_reg(y_d, load=True, forbid={rc, ra})
        dead = self._consume(u)
        drop_dead(dead, keep=dst.name)
        w.append(int(isa.SFPMAD(a=ra, b=rb, c=rc, dest=rc)))
        dirty.add(dst.name)
      elif k in SFPU_UNARY:
        src = _dst(o[0])
        dead = self._consume(u)
        if k is not TTOps.SFPU_NEG:   # exp / rsqrt / recip / sqrt: a fixed sequence on L0 that uses every LReg
          src_reg = cache.get(src.name)
          if src_reg is not None and (dst.name == src.name or src.name in dead): dirty.discard(src.name)
          elif src_reg is not None and src.name in dirty:
            # The source leaves the cache below (moved into L0 and clobbered); write it back if it is read again later.
            dirty.discard(src.name)
            if src.name not in self.dead:
              w.append(int(isa.SFPSTORE(lreg=src_reg, format=fmt, addr=dst_row(src))))
          if src_reg is not None and src_reg != L0:
            if L0 in cache.values():
              l0_name = next(nm for nm, r in cache.items() if r == L0)
              flush_one(l0_name)
            w.append(int(isa.SFPMOV(src=src_reg, dest=L0)))
            cache.pop(src.name, None)
            if src.name in lru: lru.remove(src.name)
          elif src_reg == L0:
            cache.pop(src.name, None)
            if src.name in lru: lru.remove(src.name)
          flush_all()
          buf_obj[dst.name] = dst
          if src_reg is None: w.append(int(isa.SFPLOAD(lreg=L0, format=fmt, addr=dst_row(src))))
          if k is TTOps.SFPU_RECIP: _emit_recip(w, L0, L1, L2, L3)
          elif k is TTOps.SFPU_NARROW: _emit_narrow(w, fp16=expr.dtype == dtypes.half)
          elif k is TTOps.SFPU_TRUNC: _emit_trunc(w)
          elif k is TTOps.SFPU_I32_TO_FLOAT: _emit_i32_to_float(w)
          elif k is TTOps.SFPU_FLOAT_TO_I32: _emit_float_to_i32(w)
          elif k is TTOps.SFPU_LOG2: _emit_log2(w)
          elif k in (TTOps.SFPU_RSQRT, TTOps.SFPU_SQRT): _emit_sqrt(w, sqrt=k is TTOps.SFPU_SQRT)
          cache[dst.name] = L0; lru.append(dst.name); dirty.add(dst.name)
        else:
          rs = ensure_reg(src, load=True)
          freed = drop_dead(dead, keep=dst.name)
          if dst.name == src.name: rd = rs
          elif freed is not None: rd = bind_reg(dst, freed)
          else: rd = ensure_reg(dst, load=False, forbid={rs})
          if dtypes.is_int(expr.dtype):
            if rd != rs: w.append(int(isa.SFPMOV(src=rs, dest=rd)))
            w.append(int(isa.SFPIADD(src=L_ZERO, dest=rd, mode=6)))
          else: w.append(int(isa.SFPMUL(a=rs, b=L_NEG1, c=L_ZERO, dest=rd)))
          dirty.add(dst.name)
      elif k in SFPU_BINARY:
        raw_int = dtypes.is_int(expr.dtype)
        x = _dst(o[0])
        if is_tt(o[1]):   # a Dst value (its instruction or a RECV), else an immediate
          y = _dst(o[1])
          if x.name == y.name: ra = rb = ensure_reg(x, load=True)
          else:
            rb = ensure_reg(y, load=True)
            ra = ensure_reg(x, load=True, forbid={rb})
        else:
          c = value(o[1])
          if (literal := _const_lreg(c, raw_int)) is None:
            rb = temp_reg({cache[x.name]} if x.name in cache else set())
            _li_f32(w, rb, c, raw_int)
          else: rb = literal
          ra = ensure_reg(x, load=True, forbid={rb})
        dead = self._consume(u)
        freed = drop_dead(dead, keep=dst.name)
        if dst.name == x.name: rd = ra
        elif freed is not None: rd = bind_reg(dst, freed)
        else: rd = ensure_reg(dst, load=False, forbid={ra, rb})
        if raw_int and k in (TTOps.SFPU_ADD, TTOps.SFPU_SUB):
          if k is TTOps.SFPU_ADD and rd == ra: ra, rb = rb, ra
          if rd == ra and ra != rb:  # subtraction needs the minuend after loading the subtrahend into rd
            t = temp_reg({ra, rb, rd})
            w.append(int(isa.SFPMOV(src=ra, dest=t)))
            ra = t
          if rd != rb: w.append(int(isa.SFPMOV(src=rb, dest=rd)))
          w.append(int(isa.SFPIADD(src=ra, dest=rd, mode=6 if k is TTOps.SFPU_SUB else 4)))
        elif raw_int and k is TTOps.SFPU_MUL:
          hi = temp_reg({ra, rb, rd})
          term = temp_reg({ra, rb, rd, hi})
          _emit_imul(w, ra, rb, rd, hi, term)
        elif k is TTOps.SFPU_ADD: w.append(int(isa.SFPADD(a=L_ONE, b=ra, c=rb, dest=rd)))
        elif k is TTOps.SFPU_SUB: w.append(int(isa.SFPMAD(a=L_ONE, b=ra, c=rb, dest=rd, mode=2)))
        elif k is TTOps.SFPU_MUL: w.append(int(isa.SFPMUL(a=ra, b=rb, c=L_ZERO, dest=rd)))
        elif k in (TTOps.SFPU_SHL, TTOps.SFPU_SHR):
          # SFPSHFT takes the signed distance in a register and shifts its destination in place.
          shift = temp_reg({ra, rb, rd})
          w.append(int(isa.SFPMOV(src=rb, dest=shift)))
          if k is TTOps.SFPU_SHR: w.append(int(isa.SFPIADD(src=L_ZERO, dest=shift, mode=6)))
          if rd != ra: w.append(int(isa.SFPMOV(src=ra, dest=rd)))
          w.append(int(isa.SFPSHFT(src=shift, dest=rd, mode=2 if k is TTOps.SFPU_SHR and not dtypes.is_unsigned(expr.dtype) else 0)))
        elif k in (TTOps.SFPU_AND, TTOps.SFPU_OR, TTOps.SFPU_XOR):
          if rd == rb: ra, rb = rb, ra
          if rd != ra: w.append(int(isa.SFPMOV(src=ra, dest=rd)))
          alu = {TTOps.SFPU_AND: isa.SFPAND, TTOps.SFPU_OR: isa.SFPOR, TTOps.SFPU_XOR: isa.SFPXOR}[k]
          w.append(int(alu(src=rb, dest=rd)))
        elif raw_int and k is TTOps.SFPU_MAX:
          sign = temp_reg({ra, rb, rd})
          _emit_imax(w, ra, rb, rd, sign, temp_reg({ra, rb, rd, sign}), dtypes.is_unsigned(expr.dtype))
        elif k is TTOps.SFPU_MAX:
          t = temp_reg({ra, rb, rd})
          w.append(int(isa.SFPMOV(src=rb, dest=t)))   # copy b first: rd may reuse b's register when b dies here
          w.append(int(isa.SFPMOV(src=ra, dest=rd)))
          w.append(int(isa.SFPSWAP(src=t, dest=rd, mode=1)))
          w.append(int(isa.SFPMOV(src=t, dest=rd)))
        dirty.add(dst.name)
      elif k in SFPU_SELECT:
        # the result is computed in a free register s, which then becomes dst's: its inputs stay intact until it's done
        regs: list[int] = []
        for i, operand in enumerate(o[:-3]):   # the inputs: then faces, d, last
          integer = dtypes.is_int(expr.dtype) if k is TTOps.SFPU_WHERE else all(dtypes.is_int(v.dtype) for v in expr.src)
          if is_tt(operand): regs.append(ensure_reg(_dst(operand), load=True, forbid=set(regs)))
          else:
            val = expr.dtype.const(value(operand)) if k is TTOps.SFPU_WHERE and i else value(operand)
            if (r := _const_lreg(val, integer)) is None:
              r = temp_reg(set(regs))
              _li_f32(w, r, val, integer)
            regs.append(r)
        sr = temp_reg(set(regs))
        if k is TTOps.SFPU_DIVMOD:
          used = {*regs, sr}
          work = []
          for _ in range(3):
            r = temp_reg(used)
            used.add(r)
            work.append(r)
          _emit_divmod(w, expr.op, not dtypes.is_unsigned(expr.dtype), regs[0], regs[1], sr, work[0], work[1], work[2])
        elif k is TTOps.SFPU_LT and all(dtypes.is_int(v.dtype) for v in expr.src):
          ra, rb = regs
          t = temp_reg({ra, rb, sr})
          _emit_lt_sign(w, ra, rb, sr, t, unsigned=any(dtypes.is_unsigned(v.dtype) for v in expr.src))
          w.append(int(isa.SFPSHFT(imm=(-31) & 0xfff, src=sr, dest=sr, mode=5)))
          w.append(int(isa.SFPCAST(src=sr, dest=sr)))
        elif k is TTOps.SFPU_LT:   # SFPGT sets s to -1 (all ones) where s > a, i.e. a < b; AND with 1.0's bits: 1.0 / 0.0
          ra, rb = regs
          w.append(int(isa.SFPMOV(src=rb, dest=sr)))
          w.append(int(isa.SFPGT(src=ra, dest=sr, mode=8)))
          w.append(int(isa.SFPAND(src=L_ONE, dest=sr)))
          if dtypes.is_float(expr.src[0].dtype):
            # SFPGT orders sign-magnitude bits, including NaNs. IEEE ordered comparisons with NaN must be false.
            t = temp_reg({ra, rb, sr})
            w.append(int(isa.SFPMOV(src=ra, dest=t)))
            w.append(int(isa.SFPOR(src=rb, dest=t)))
            w.append(int(isa.SFPSHFT(imm=1, src=t, dest=t, mode=5)))
            w.append(int(isa.SFPENCC(imm=1, mode=2)))
            w.append(int(isa.SFPSETCC(src=t, mode=6)))
            w.append(int(isa.SFPMOV(src=L_ZERO, dest=sr)))
            w.append(int(isa.SFPENCC(imm=0, mode=2)))
            limit = temp_reg({ra, rb, sr, t})
            _li_f32(w, limit, math.inf)
            for r in (ra, rb):
              w.append(int(isa.SFPABS(src=r, dest=t, mode=1)))
              w.append(int(isa.SFPENCC(imm=1, mode=2)))
              w.append(int(isa.SFPGT(src=limit, dest=t, mode=1)))
              w.append(int(isa.SFPMOV(src=L_ZERO, dest=sr)))
              w.append(int(isa.SFPENCC(imm=0, mode=2)))
        elif k is TTOps.SFPU_EQ:
          ra, rb = regs
          w.append(int(isa.SFPMOV(src=ra, dest=sr)))
          w.append(int(isa.SFPXOR(src=rb, dest=sr)))
          if dtypes.is_float(expr.src[0].dtype):
            # Opposite signs of zero compare equal. Identical NaN payloads compare unequal.
            t = temp_reg({ra, rb, sr})
            w.append(int(isa.SFPMOV(src=ra, dest=t)))
            w.append(int(isa.SFPOR(src=rb, dest=t)))
            w.append(int(isa.SFPSHFT(imm=1, src=t, dest=t, mode=5)))
            w.append(int(isa.SFPENCC(imm=1, mode=2)))
            w.append(int(isa.SFPSETCC(src=t, mode=6)))
            w.append(int(isa.SFPMOV(src=L_ZERO, dest=sr)))
            w.append(int(isa.SFPENCC(imm=0, mode=2)))
            limit = temp_reg({ra, rb, sr, t})
            _li_f32(w, t, 0x7fffffff, is_int=True)
            w.append(int(isa.SFPAND(src=ra, dest=t)))
            _li_f32(w, limit, math.inf)
            w.append(int(isa.SFPGT(src=limit, dest=t, mode=8)))
            w.append(int(isa.SFPOR(src=t, dest=sr)))
          w.append(int(isa.SFPENCC(imm=1, mode=2)))
          w.append(int(isa.SFPSETCC(src=sr, mode=6)))
          w.append(int(isa.SFPMOV(src=L_ONE, dest=sr)))
          w.append(int(isa.SFPCOMPC()))
          w.append(int(isa.SFPMOV(src=L_ZERO, dest=sr)))
          w.append(int(isa.SFPENCC(imm=0, mode=2)))
        elif k is TTOps.SFPU_EQ_ZERO:
          # Both signs of floating-point zero compare equal. SFPSETCC tests all 32 bits.
          w.append(int(isa.SFPABS(src=regs[0], dest=sr, mode=1)))
          w.append(int(isa.SFPENCC(imm=1, mode=2)))
          w.append(int(isa.SFPSETCC(src=sr, mode=6)))
          w.append(int(isa.SFPMOV(src=L_ONE, dest=sr)))
          w.append(int(isa.SFPCOMPC()))
          w.append(int(isa.SFPMOV(src=L_ZERO, dest=sr)))
          w.append(int(isa.SFPENCC(imm=0, mode=2)))
        else:   # s = f, then t in the lanes where c != 0
          rc, rt, rf = regs
          w.append(int(isa.SFPMOV(src=rf, dest=sr)))
          w.append(int(isa.SFPENCC(imm=1, mode=2)))
          w.append(int(isa.SFPSETCC(src=rc, mode=2)))
          w.append(int(isa.SFPMOV(src=rt, dest=sr)))
          w.append(int(isa.SFPENCC(imm=0, mode=2)))
        drop_dead(self._consume(u))
        bind_reg(dst, sr)
        dirty.add(dst.name)
      else: raise NotImplementedError(f"SFPU {k}")
      self.dead.discard(dst.name)   # written: a new value

    flush_all()
    _emit_footprint_loop(a, w, n_faces, rows=self.rows, known=self._known())

  def emit_scalar(self, a: RvAsm, u: UOp):
    # Insert the two halves of a runtime RV32 value into SFPLOADI instructions for TRISC1's instruction buffer.
    scalar, faces = operands(u)[:2]
    r = a.reg(scalar, T2)
    for mode in (isa.LoadImm.UPPER, isa.LoadImm.LOWER):
      if mode == isa.LoadImm.UPPER: a.emit(isa.srli(rd=T0, rs1=r, shamt=16))
      else:
        a.emit(isa.slli(rd=T0, rs1=r, shamt=16))
        a.emit(isa.srli(rd=T0, rs1=T0, shamt=16))
      header = a.const(int(isa.SFPLOADI(lreg=L0, mode=mode, imm=0)), T1)
      a.emit(isa.or_(rd=T0, rs1=T0, rs2=header))
      a.sw_abs(hw.INSTRN_BUF, T0, T1)
    _clobber(self._known(), 1 << L0)
    _emit_footprint_loop(a, [int(isa.SFPSTORE(lreg=L0, format=isa.SfpuFormat.INT32, addr=dst_base(u)*8))],
                         int(value(faces)), rows=self.rows, known=self._known())
    self.dead.discard(_dst(u).name)

  def emit_col_index(self, a: RvAsm, u: UOp):
    """SFPU_COL_INDEX: each value of the tile set to its column (0.0 .. 15.0). An SFPLOAD / SFPSTORE at row g takes the
    even columns of rows g..g+3 as 8 lanes a row, at g + 2 the odd ones; LReg[15] holds 2 * lane, so 2 * lane & 14 is
    the lane's even column."""
    _clobber(self._known(), (1 << L0) | (1 << L1) | (1 << L2))
    drow, n = dst_base(u) * 8, int(value(operands(u)[0]))
    w: list[int] = []
    w.append(int(isa.SFPLOADI(lreg=L0, mode=isa.LoadImm.USHORT, imm=14)))
    w.append(int(isa.SFPMOV(src=isa.LReg.LANE_X2, dest=L1)))
    w.append(int(isa.SFPAND(src=L0, dest=L1)))
    w.append(int(isa.SFPIADD(imm=1, src=L1, dest=L2, mode=5)))
    for f in range(n):
      for g in (0, 4):
        w.append(int(isa.SFPSTORE(lreg=L1, format=isa.SfpuFormat.INT32, addr=drow + 8 * f + g)))
        w.append(int(isa.SFPSTORE(lreg=L2, format=isa.SfpuFormat.INT32, addr=drow + 8 * f + g + 2)))
    a.tt(isa.SETRWC(mask=0xF))
    for ins in sfpu_lat.fix_sfpu_hazards(w): a.tt(ins)
    a.tt(isa.STALLWAIT(stall=isa.Stall.MATH | isa.Stall.SYNC, wait=isa.Wait.SFPU))
    self.dead.discard(_dst(u).name)

  def emit_row_index(self, a: RvAsm, u: UOp):
    """SFPU_ROW_INDEX: each value of the tile set to its row (0.0 .. 8 * faces - 1). An SFPLOAD / SFPSTORE at row g takes
    rows g..g+3 as 8 lanes a row (even columns at g, odd at g + 2): (2 * lane) >> 4 is the lane's row in them."""
    _clobber(self._known(), (1 << L0) | (1 << L1) | (1 << L2))
    drow, n = dst_base(u) * 8, int(value(operands(u)[0]))
    w: list[int] = []
    w.append(int(isa.SFPMOV(src=isa.LReg.LANE_X2, dest=L1)))
    w.append(int(isa.SFPSHFT(imm=(-4) & 0xFFF, src=L1, dest=L1, mode=5)))
    for f in range(n):
      for g in (0, 4):
        w.append(int(isa.SFPIADD(imm=8*f+g, src=L1, dest=L2, mode=5)))
        w.append(int(isa.SFPSTORE(lreg=L2, format=isa.SfpuFormat.INT32, addr=drow + 8 * f + g)))
        w.append(int(isa.SFPSTORE(lreg=L2, format=isa.SfpuFormat.INT32, addr=drow + 8 * f + g + 2)))
    a.tt(isa.SETRWC(mask=0xF))
    for ins in sfpu_lat.fix_sfpu_hazards(w): a.tt(ins)
    a.tt(isa.STALLWAIT(stall=isa.Stall.MATH | isa.Stall.SYNC, wait=isa.Wait.SFPU))
    self.dead.discard(_dst(u).name)

  def emit_row_reduce(self, a: RvAsm, u: UOp):
    """SFPU_ROW_SUM / SFPU_ROW_MAX: n 8x16 faces -> one face holding each row's sum (or max) over all n*16 columns, in
    every column. SFPLOAD at row g (+2) takes the even (odd) columns of rows g..g+3 as 4 rows x 8 lanes. In place is
    safe: rows g, g + 2 of the first face are stored only after they were read."""
    _clobber(self._known())
    self._consume(u)
    o = operands(u)
    n, srow, drow = int(value(o[1])), dst_base(o[0]) * 8, dst_base(u) * 8
    expr = src0(u)
    assert expr is not None
    dtype = expr.dtype
    def combine(d: int, r: int, out: list[int]):
      if code(u) is TTOps.SFPU_ROW_SUM:
        out.append(int(isa.SFPIADD(src=r, dest=d, mode=4) if dtypes.is_int(dtype) else isa.SFPADD(a=L_ONE, b=d, c=r, dest=d)))
      elif code(u) is TTOps.SFPU_ROW_PROD:
        if dtypes.is_int(dtype): _emit_imul(out, d, r, d, L4, L5)
        else: out.append(int(isa.SFPMUL(a=d, b=r, c=L_ZERO, dest=d)))
      elif dtypes.is_int(dtype): _emit_imax(out, d, r, d, L4, L5, dtypes.is_unsigned(dtype))
      else: out.append(int(isa.SFPSWAP(src=d, dest=r, mode=1)))
    def ld(r: int, row: int) -> int: return int(isa.SFPLOAD(lreg=r, format=isa.SfpuFormat.INT32, addr=row))
    w: list[int] = []
    for g in (0, 4):
      w += [ld(L0, srow + g), ld(L1, srow + g + 2)]
      for f in range(1, n):
        w.append(ld(L2, srow + 8 * f + g)); combine(L0, L2, w)
        w.append(ld(L3, srow + 8 * f + g + 2)); combine(L1, L3, w)
      combine(L0, L1, w)
      for shift in (4, 2, 1):   # across the 8 lanes of each row
        w.append(int(isa.SFPSHFT2(src=L0, dest=L1, mode=3)))
        for _ in range(1, shift): w.append(int(isa.SFPSHFT2(src=L1, dest=L1, mode=3)))
        combine(L0, L1, w)
      w += [int(isa.SFPSTORE(lreg=L0, format=isa.SfpuFormat.INT32, addr=drow + g)),
            int(isa.SFPSTORE(lreg=L0, format=isa.SfpuFormat.INT32, addr=drow + g + 2))]
    a.tt(isa.SETRWC(mask=0xF))
    for ins in sfpu_lat.fix_sfpu_hazards(w): a.tt(ins)
    a.tt(isa.STALLWAIT(stall=isa.Stall.MATH | isa.Stall.SYNC, wait=isa.Wait.SFPU))
    self.dead.discard(_dst(u).name)
