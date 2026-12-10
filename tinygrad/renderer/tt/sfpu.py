# flake8: noqa: E702
"""TRISC1 SFPU lowerer: LReg allocation via tinygrad's LinearScanRegallocContext, native transcendentals & THREEFRY,
generalized SFPLOADMACRO folding, MOP+REPLAY emission (zero RV32 inner loops), and hardware-verified hazard fixing."""
from __future__ import annotations
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import Target, flatten
from tinygrad.uop import FastEnum, Ops, auto
from tinygrad.uop.ops import PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.codegen.late.linearizer import linearize
from tinygrad.codegen.late.regalloc import LinearScanRegallocContext, pm_regalloc_rewrite
from tinygrad.renderer.x86 import ISARenderer, LinearContext, regs, rdef, vdef, vreg
from tinygrad.renderer.tt.isa import TensixInsn, ins, modify
from tinygrad.runtime.autogen.tt import tensix

# ---- Hardware-verified SFPU pipeline / hazard model (boop-docs/notes/SFPU.md, 3551 probe cases) ----

ALL_LREGS, WRITABLE_LREGS = 0xFFFF, 0x00FF

class SfpuError(RuntimeError): pass

@dataclass(frozen=True, slots=True)
class SfpuInsn:
  op: str; reads: int; writes: int; seen_r: int; seen_w: int; lat: int; block: int; unit: str

def _mask(*rs:int) -> int: return sum(1 << r for r in set(rs))
def _lowest_reg(m:int) -> int: return (m & -m).bit_length() - 1

def loadmacro_units(seq:int) -> list[tuple[str, int, bool]]:
  bs = [(u, seq >> (8 * n) & 0xFF) for n, u in enumerate(("simple", "mad", "round", "store"))]
  return [(u, b >> 3 & 7, bool(b & 0x40)) for u, b in bs if b & 7]

@lru_cache(maxsize=4096)
def sfpu_effects(u:UOp) -> SfpuInsn | None:
  w = u.body.arg.code
  op = w.op.name
  vd, vc = w.field("dest", w.field("target", 0)), w.field("src", w.field("c", 0))
  vb, va, mod = w.field("b", w.field("imm", 0) & 15), w.field("a", 0), w.field("mode", 0)
  ld, mod0 = w.field("lreg", 0), w.field("format", mod)
  r = s = wr = block = 0
  seen_w, lat, unit = None, 1, "simple"
  match op:
    case "SFPMAD" | "SFPADD" | "SFPMUL" | "SFPMUL24":
      r = _mask(va, vb, vc) | (0x80 if mod & 12 else 0)
      s, wr, lat, unit = ALL_LREGS if mod & 4 else r, WRITABLE_LREGS if mod & 8 else 1 << vd, 2, "mad"
    case "SFPADDI" | "SFPMULI":
      r = s = 1 << vd | (0x80 if mod & 8 else 0)
      wr, lat, unit = WRITABLE_LREGS if mod & 8 else 1 << vd, 2, "mad"
    case "SFPLUT":
      r = s = 0x0F | (0x80 if mod0 & 8 else 0)
      wr, lat, unit = WRITABLE_LREGS if mod0 & 8 else 1 << ld, 2, "mad"
    case "SFPLUTFP32":
      r, wr, lat, unit = 0x7F, 1 << vd, 2, "mad"
      s, seen_w = (ALL_LREGS, ALL_LREGS) if va & 8 else (ALL_LREGS & ~0x80, wr)
    case "SFPMOV" | "SFPABS" | "SFPNOT" | "SFPLZ" | "SFPEXEXP" | "SFPEXMAN" | "SFPCAST" | "SFPDIVP2": r, s, wr = 1 << vc, 1 << vc, 1 << vd
    case "SFPIADD": r, s, wr = (1 << vc) if mod & 1 else _mask(vc, vd), 1 << vc, 1 << vd
    case "SFPSHFT":
      r = (1 << vc) if mod & 5 == 5 else (1 << vd) if mod & 1 else _mask(vc, vd)
      s, wr = r if mod & 1 else 1 << vc, 1 << vd
    case "SFPAND" | "SFPOR": r, s, wr = _mask(vc, vb if mod & 1 else vd), _mask(vc, vd), 1 << vd
    case "SFPXOR": r, s, wr = _mask(vc, vd), _mask(vc, vd), 1 << vd
    case "SFPSETEXP" | "SFPSETMAN" | "SFPSETSGN":
      r, s = ((1 << vc), _mask(vc, vd)) if mod & 1 else (_mask(vc, vd), 1 << vc)
      wr = 1 << vd
    case "SFPARECIP": r, s, wr = (_mask(vc, vb), _mask(vc, vd), 1 << vd) if mod == 1 else (1 << vc, 1 << vc, 1 << vd)
    case "SFP_STOCH_RND":
      r = 1 << vc | (1 << vb if mod & 7 in (4, 5) and not mod & 8 else 0)
      s, wr, unit = 1 << vc | (0 if mod & 8 else 1 << vb), 1 << vd, "round"
    case "SFPSETCC": r = s = 1 << vc
    case "SFPGT" | "SFPLE": r, s, wr = _mask(vc, vd), _mask(vc, vd), (1 << vd) if mod & 8 else 0
    case "SFPSWAP": r, wr, block = 0 if mod == 0 else _mask(vc, vd), _mask(vc, vd), 1
    case "SFPSHFT2":
      unit = "round"
      match mod:
        case 0: r = s = 0x0E | 1 << vc; wr = 0x0F
        case 1: r = s = 0x0F | 1 << vc; wr = 0x0F
        case 2: r, wr, block = 0x0E | 1 << vc, 0x0F, 1
        case 3 | 4: r, wr, block = 1 << vc, 1 << vd, 1
        case 5: r, s, wr = _mask(vb, vc), _mask(vc, vd), 1 << vd
        case 6: r, s, wr = 1 << vb, 1 << vd, 1 << vd
    case "SFPTRANSP": r = s = wr = WRITABLE_LREGS
    case "SFPSTORE": r, s, unit = 1 << ld, 1 << ld, "store"
    case "SFPCONFIG": r, wr = 0 if mod & 1 else 1, (1 << vd) if 11 <= vd < 15 else 0
    case "SFPLOADI" | "SFPLOAD":
      half = mod0 in ((8, 10) if op == "SFPLOADI" else (14, 15))
      r, wr, unit = (1 << ld) if half else 0, 1 << ld, "load"
    case "SFPLOADMACRO": wr, unit = 1 << ((ld & 3) | (w.field("addr") & 1) << 2), "load"
    case "SFPNOP": unit = "load"
    case "SFPENCC" | "SFPPUSHC" | "SFPPOPC" | "SFPCOMPC": pass
    case _: return None
  return SfpuInsn(op, r, wr, s, (wr if lat == 2 else 0) if seen_w is None else seen_w, lat, block, unit)

def sfpu_cost(prev, w:UOp, macros:dict[int, int]|None=None):
  t_prev, blocked, pending, sched = prev or (-10, -10, (), ())
  t = t0 = t_prev + 1
  i = sfpu_effects(w)
  if i is None or i.op == "SFPNOP":
    return 0, None, (t, blocked, tuple(p for p in pending if p[0] > t), tuple(s for s in sched if s[1] >= t))
  while t == blocked or any(ready > t and seen & i.seen_r for ready, seen, _ in pending): t += 1
  hazard:tuple[str,int|str]|None = None
  for ready, _, writes in pending:
    if ready > t and (hit := writes & i.reads): hazard = ("stale", _lowest_reg(hit))
  if any(u == i.unit and c == t for u, c in sched): hazard = ("dropped", i.unit)
  live = tuple(p for p in pending if p[0] > t) + (((t + 2, i.seen_w, i.writes),) if i.lat == 2 and i.writes else ())
  sched = tuple(s for s in sched if s[1] >= t)
  if i.op == "SFPLOADMACRO" and macros:
    x = _lowest_reg(i.writes)
    for unit, delay, l16 in loadmacro_units(macros.get(w.body.arg.code.field("lreg") >> 2, 0)):
      sched += ((unit, at := t + 1 + delay),)
      if unit != "store": live += ((at + (2 if unit == "mad" else 1), 0, 1 << (16 if l16 else x)),)
  return t - t0, hazard, (t, t + 1 if i.block else blocked, live, sched)

def fix_sfpu_hazards(words:Sequence[UOp], macros:dict[int, int]|None=None, *, is_loop:bool=False) -> list[UOp]:
  nop, out, state, cfg_gap = ins(tensix.SFPNOP), [], None, False
  for w in words:
    dec = sfpu_effects(w)
    if cfg_gap and dec is not None and dec.op != "SFPNOP":
      _, _, state = sfpu_cost(state, nop, macros); out.append(nop)
    _, hz, nxt = sfpu_cost(state, w, macros)
    if hz is not None:
      if hz[0] != "stale": raise SfpuError(f"SFPU hazard {hz} on {w!r}")
      _, _, state = sfpu_cost(state, nop, macros); out.append(nop)
      _, hz, nxt = sfpu_cost(state, w, macros)
      if hz is not None: raise SfpuError(f"unresolvable SFPU hazard {hz} on {w!r}")
    out.append(w); state = nxt
    cfg_gap = dec is not None and dec.op == "SFPCONFIG"
  if is_loop and out:
    # Check loop wrap-around: back-edge from last instruction to first instruction of next iteration
    _, hz, _ = sfpu_cost(state, out[0], macros)
    if hz is not None: out.append(nop)
  return out

# ---- LReg physical register file (allocated via tinygrad LinearScanRegallocContext) ----

LREGS = tuple(UOp.placeholder((1,), dtypes.float32, i, AddrSpace.REG, name=f"L{i}") for i in range(8))
L0, L1, L2, L3, L4, L5, L6, L7 = LREGS
L_ZERO = UOp.placeholder((1,), dtypes.float32, int(tensix.LReg.ZERO), AddrSpace.REG, name="L_ZERO")
L_ONE = UOp.placeholder((1,), dtypes.float32, int(tensix.LReg.ONE), AddrSpace.REG, name="L_ONE")
L_NEG1 = UOp.placeholder((1,), dtypes.float32, int(tensix.LReg.NEG_ONE), AddrSpace.REG, name="L_NEG1")
L_C0 = UOp.placeholder((1,), dtypes.float32, int(tensix.LReg.CONFIG0), AddrSpace.REG, name="L_C0")
L_C1 = UOp.placeholder((1,), dtypes.float32, int(tensix.LReg.CONFIG1), AddrSpace.REG, name="L_C1")
L_C2 = UOp.placeholder((1,), dtypes.float32, int(tensix.LReg.CONFIG2), AddrSpace.REG, name="L_C2")
L_LANE_X2 = UOp.placeholder((1,), dtypes.float32, int(tensix.LReg.LANE_X2), AddrSpace.REG, name="L_LANE_X2")
_PHYS_LREGS = frozenset((*LREGS, L_ZERO, L_ONE, L_NEG1, L_C0, L_C1, L_C2, L_LANE_X2))
_CONST_LREG = {0x00000000: L_ZERO, 0x3F800000: L_ONE, 0xBF800000: L_NEG1}

def _f32_bits(v:float|int) -> int: return struct.unpack("<I", struct.pack("<f", float(v)))[0]
def _cc(v:int) -> UOp: return UOp.cconst(v, dtypes.int32)
def _imm_val(x:UOp) -> int:
  if x.op is Ops.BUFFER and x.arg.name == "dst": return x.arg.slot
  return int(x.arg if x.op is Ops.CONST else x.src[0].arg)

def li_f32_words(rd:int, bits:int, is_int:bool=False) -> list[UOp]:
  bits &= 0xFFFFFFFF
  if is_int and bits <= 0xFFFF: return [ins(tensix.SFPLOADI, lreg=rd, mode=tensix.LoadImm.USHORT, imm=bits)]
  if not is_int and (bits & 0xFFFF) == 0: return [ins(tensix.SFPLOADI, lreg=rd, mode=tensix.LoadImm.FLOATB, imm=bits >> 16)]
  return [ins(tensix.SFPLOADI, lreg=rd, mode=tensix.LoadImm.UPPER, imm=bits >> 16),
          ins(tensix.SFPLOADI, lreg=rd, mode=tensix.LoadImm.LOWER, imm=bits & 0xFFFF)]

# ---- Native SFPU transcendental & THREEFRY instruction sequences ----

def param_words(rd:int, slot:int) -> list[UOp]:
  """Broadcast the 32-bit runtime scalar kernargs[slot] into LReg `rd`. The SFPLOADI imm fields are filled in by TRISC1 at run
  time (see `param_word`): each word carries a NOOP tag `(slot, shift)` selecting the 16-bit half of the scalar."""
  return [UOp.ins(TensixInsn.named("SFPLOADI", lreg=rd, mode=m), (UOp(Ops.NOOP, arg=(slot, sh)),), dtypes.void)
          for m, sh in ((tensix.LoadImm.UPPER, 16), (tensix.LoadImm.LOWER, 0))]

def param_word(w:UOp) -> tuple[int, int]|None:
  """`(kernarg slot, shift)` of a runtime-scalar SFPLOADI from `param_words`, None for a static word."""
  tag = w.src[1].arg if len(w.src) == 2 and w.src[1].op is Ops.NOOP else None
  return tag if isinstance(tag, tuple) and len(tag) == 2 else None

def scalar_words(rd:int, k:int) -> list[UOp]:
  """Broadcast step scalar `k` (a value TRISC1 computes once per step) into LReg `rd`, tagged like `param_words`."""
  return [UOp.ins(TensixInsn.named("SFPLOADI", lreg=rd, mode=m), (UOp(Ops.NOOP, arg=("step", k, sh)),), dtypes.void)
          for m, sh in ((tensix.LoadImm.UPPER, 16), (tensix.LoadImm.LOWER, 0))]

def scalar_word(w:UOp) -> tuple[int, int]|None:
  """`(step scalar, shift)` of an SFPLOADI from `scalar_words`, None otherwise."""
  tag = w.src[1].arg if len(w.src) == 2 and w.src[1].op is Ops.NOOP else None
  return tag[1:] if isinstance(tag, tuple) and len(tag) == 3 and tag[0] == "step" else None

def _emit_recip(w:list[UOp], x:int, t0:int, t1:int, t2:int):
  w.append(ins(tensix.SFPARECIP, src=x, dest=t0))
  w.append(ins(tensix.SFPMAD, a=x, b=t0, c=tensix.LReg.ONE, dest=t1, mode=1))
  w.append(ins(tensix.SFPMAD, a=t1, b=t1, c=t1, dest=t2))
  w.append(ins(tensix.SFPMAD, a=t2, b=t1, c=t1, dest=t2))
  w.append(ins(tensix.SFPSWAP, src=tensix.LReg.ONE, dest=t2, mode=1))
  w.append(ins(tensix.SFPMAD, a=t2, b=t0, c=t0, dest=x))

def _emit_rsqrt(w:list[UOp], x:int, v:int, y:int, t:int, c1:int, c2:int, half:int):
  w.append(ins(tensix.SFPMOV, src=x, dest=v))
  w.append(ins(tensix.SFPMOV, src=v, dest=y))
  w.append(ins(tensix.SFPSHFT, imm=(-1) & 0xFFF, src=y, dest=y, mode=5))
  w.extend(li_f32_words(t, 0x5F1110A0, is_int=True))
  w.append(ins(tensix.SFPIADD, src=t, dest=y, mode=6))
  w.append(ins(tensix.SFPMUL, a=v, b=y, c=tensix.LReg.ZERO, dest=t))
  w.append(ins(tensix.SFPMUL, a=y, b=t, c=tensix.LReg.ZERO, dest=t, mode=1))
  w.extend(li_f32_words(c1, _f32_bits(2.2825186)))
  w.extend(li_f32_words(c2, _f32_bits(2.2533049)))
  w.append(ins(tensix.SFPADD, a=tensix.LReg.ONE, b=c2, c=t, dest=x))
  w.append(ins(tensix.SFPMAD, a=t, b=x, c=c1, dest=t))
  w.append(ins(tensix.SFPMUL, a=y, b=t, c=tensix.LReg.ZERO, dest=y))
  w.append(ins(tensix.SFPMUL, a=v, b=y, c=tensix.LReg.ZERO, dest=t))
  w.append(ins(tensix.SFPMUL, a=y, b=t, c=tensix.LReg.ZERO, dest=t, mode=1))
  w.append(ins(tensix.SFPADD, a=tensix.LReg.ONE, b=tensix.LReg.ONE, c=t, dest=t))
  w.extend(li_f32_words(half, _f32_bits(0.5)))
  w.append(ins(tensix.SFPMUL, a=y, b=half, c=tensix.LReg.ZERO, dest=v))
  w.append(ins(tensix.SFPMAD, a=t, b=v, c=y, dest=x))

def _emit_exp2(w:list[UOp], x:int, t0:int, t1:int, t2:int, c4:int, c5:int, c6:int, c7:int):
  # Round x to an integer using a float with unit-spaced significands. Subtract the rounded value
  # from the original x to retain small residuals near zero, where sinh subtracts two exponentials.
  w.extend(li_f32_words(c4,_f32_bits(1.5*2**23)))
  w.append(ins(tensix.SFPADD,a=tensix.LReg.ONE,b=x,c=c4,dest=t0))
  w.append(ins(tensix.SFPMAD,a=tensix.LReg.ONE,b=t0,c=c4,dest=t1,mode=2))
  w.append(ins(tensix.SFPMAD,a=tensix.LReg.ONE,b=x,c=t1,dest=t1,mode=2))
  w.append(ins(tensix.SFPSHFT,imm=23,src=t0,dest=t0,mode=5))
  coeffs = (0.69314718056,0.24022650696,0.05550410866,0.00961812911,0.00133335581,0.00015403530)
  w.extend(li_f32_words(t2,_f32_bits(coeffs[-1])))
  for c in reversed(coeffs[:-1]):
    w.extend(li_f32_words(c5,_f32_bits(c)))
    w.append(ins(tensix.SFPMAD,a=t2,b=t1,c=c5,dest=t2))
  w.append(ins(tensix.SFPMAD,a=t2,b=t1,c=tensix.LReg.ONE,dest=t2))
  w.append(ins(tensix.SFPIADD,src=t0,dest=t2,mode=4))
  w.extend(li_f32_words(c6,_f32_bits(128.0)))
  w.extend(li_f32_words(c7,_f32_bits(-126.0)))
  w.append(ins(tensix.SFPENCC,imm=1,mode=2))
  w.append(ins(tensix.SFPLE,src=x,dest=c6,mode=1))
  w.extend(li_f32_words(t2,_f32_bits(float("inf"))))
  w.append(ins(tensix.SFPENCC,imm=0,mode=2))
  w.append(ins(tensix.SFPENCC,imm=1,mode=2))
  w.append(ins(tensix.SFPGT,src=x,dest=c7,mode=1))
  w.append(ins(tensix.SFPMOV,src=tensix.LReg.ZERO,dest=t2))
  w.append(ins(tensix.SFPENCC,imm=0,mode=2))
  w.append(ins(tensix.SFPMOV,src=t2,dest=x))

def _emit_log2(w:list[UOp], x:int, t0:int, t1:int, t2:int, c4:int, c5:int, c6:int):
  # log2(x) = exp + log2(m), m in [1, 2), u = (m - 1) / (m + 1), log2(m) = (2/ln2) * u * (1 + u^2/3 + u^4/5 + u^6/7)
  w.append(ins(tensix.SFPEXEXP, src=x, dest=t0))                      # unbiased exponent (two's complement int32)
  # Center the mantissa around one, so log2(nextafter(1,0)) does not subtract two nearly equal terms.
  w.append(ins(tensix.SFPSETEXP, imm=127, src=x, dest=x, mode=1))
  w.extend(li_f32_words(c4,_f32_bits(1.5)))
  w.extend([ins(tensix.SFPENCC, imm=1, mode=2), ins(tensix.SFPGT, src=c4, dest=x, mode=1),
            ins(tensix.SFPSETEXP, imm=126, src=x, dest=x, mode=1), ins(tensix.SFPIADD, imm=1, src=t0, dest=t0, mode=5),
            ins(tensix.SFPENCC, imm=0, mode=2), ins(tensix.SFPCAST, src=t0,dest=t0,mode=3), ins(tensix.SFPCAST, src=t0,dest=t0)])
  w.append(ins(tensix.SFPADD, a=tensix.LReg.ONE, b=x, c=tensix.LReg.NEG_ONE, dest=t1))  # m - 1
  w.append(ins(tensix.SFPADD, a=tensix.LReg.ONE, b=x, c=tensix.LReg.ONE, dest=t2))      # m + 1
  _emit_recip(w, t2, c4, c5, c6)                                      # t2 = 1 / (m + 1)
  w.append(ins(tensix.SFPMUL, a=t1, b=t2, c=tensix.LReg.ZERO, dest=t1))  # u = (m - 1)/(m + 1)
  w.append(ins(tensix.SFPMUL, a=t1, b=t1, c=tensix.LReg.ZERO, dest=t2))  # u^2
  w.extend(li_f32_words(c4, _f32_bits(0.32059890)))
  w.extend(li_f32_words(c5, _f32_bits(0.41219859)))
  w.append(ins(tensix.SFPMAD, a=t2, b=c4, c=c5, dest=c4))                   # (2/ln2)/7
  w.extend(li_f32_words(c5, _f32_bits(0.57707802)))                   # (2/ln2)/5
  w.extend(li_f32_words(c6, _f32_bits(0.96179669)))                   # (2/ln2)/3
  w.append(ins(tensix.SFPMAD, a=t2, b=c4, c=c5, dest=c4))
  w.append(ins(tensix.SFPMAD, a=t2, b=c4, c=c6, dest=c4))
  w.extend(li_f32_words(c5, _f32_bits(2.88539008)))                   # 2/ln2
  w.append(ins(tensix.SFPMAD, a=t2, b=c4, c=c5, dest=c4))
  w.append(ins(tensix.SFPMAD, a=t1, b=c4, c=t0, dest=x))              # u * poly + exp

def _emit_sin(w:list[UOp], x:int, t0:int, t1:int, t2:int, c4:int, c5:int, c6:int):
  # Range reduction mod 2*pi via round-to-nearest + odd minimax polynomial on [-pi, pi]
  w.extend(li_f32_words(c4, _f32_bits(0.15915494309189535)))          # 1/(2*pi)
  w.extend(li_f32_words(c5, _f32_bits(12582912.0)))                   # 3 * 2^22 (IEEE round-to-nearest magic)
  w.append(ins(tensix.SFPMAD, a=x, b=c4, c=c5, dest=t0))
  w.append(ins(tensix.SFPMAD, a=tensix.LReg.ONE, b=t0, c=c5, dest=t0, mode=2))  # k = round(x / 2pi)
  # Split 2*pi so the leading product is exact at large integer quotients.
  w.extend(li_f32_words(c4, _f32_bits(-6.25)))
  w.append(ins(tensix.SFPMAD, a=t0, b=c4, c=x, dest=t1))
  w.extend(li_f32_words(c4, _f32_bits(-0.03318530717958648)))
  w.append(ins(tensix.SFPMAD, a=t0, b=c4, c=t1, dest=t0))
  # Fold [-pi, pi] -> [-pi/2, pi/2]: sin(pi - r) = sin(r)
  w.extend(li_f32_words(c4, _f32_bits(1.5707963267948966)))           # pi/2
  w.extend(li_f32_words(c5, _f32_bits(3.141592653589793)))            # pi
  w.append(ins(tensix.SFPABS, src=t0, dest=t1, mode=1))               # |r| (float abs)
  w.append(ins(tensix.SFPMAD, a=tensix.LReg.ONE, b=c4, c=t1, dest=t2, mode=2))  # pi/2 - |r| < 0 if |r| > pi/2
  w.append(ins(tensix.SFPMOV, src=t0, dest=t1))                       # t1 gets sign of r
  w.append(ins(tensix.SFPSETSGN, src=c5, dest=t1, mode=0))            # t1 = copysign(pi, r)
  w.append(ins(tensix.SFPMAD, a=tensix.LReg.ONE, b=t1, c=t0, dest=t1, mode=2))  # copysign(pi, r) - r
  w.append(ins(tensix.SFPENCC, imm=1, mode=2))
  w.append(ins(tensix.SFPSETCC, src=t2, mode=0))                      # lanes where |r| > pi/2
  w.append(ins(tensix.SFPMOV, src=t1, dest=t0))
  w.append(ins(tensix.SFPENCC, imm=0, mode=2))
  # Odd polynomial r * (1 + r^2 * (-1/6 + r^2 * (1/120 + r^2 * (-1/5040 + r^2 * 1/362880))))
  w.append(ins(tensix.SFPMUL, a=t0, b=t0, c=tensix.LReg.ZERO, dest=t1))  # r^2
  w.extend(li_f32_words(c4, _f32_bits(2.75573192e-6)))
  w.extend(li_f32_words(c5, _f32_bits(-1.98412698e-4)))
  w.extend(li_f32_words(c6, _f32_bits(8.33333333e-3)))
  w.append(ins(tensix.SFPMAD, a=t1, b=c4, c=c5, dest=t2))
  w.append(ins(tensix.SFPMAD, a=t1, b=t2, c=c6, dest=t2))
  w.extend(li_f32_words(c4, _f32_bits(-0.16666667)))
  w.append(ins(tensix.SFPMAD, a=t1, b=t2, c=c4, dest=t2))
  w.append(ins(tensix.SFPMAD, a=t1, b=t2, c=tensix.LReg.ONE, dest=t2))
  w.append(ins(tensix.SFPMUL, a=t0, b=t2, c=tensix.LReg.ZERO, dest=x))

def emit_threefry2x32(w:list[UOp], x0:int=0, x1:int=1, k0:int=2, k1:int=3, k2:int=4, t0:int=5, t1:int=6):
  """Exact tinygrad threefry2x32 on 32-lane Blackhole SFPU (pure 1-cycle simple-unit ops, fits in L0..L6, 0 spills).
  Inputs in (x0, x1, k0, k1); outputs in (x0, x1)."""
  # ks = [k1, k0 ^ k1 ^ 0x1BD11BDA, k0] -> store ks[0]=k1, ks[1]=k2, ks[2]=k0
  w.extend(li_f32_words(k2, 0x1BD11BDA, is_int=True))
  w.append(ins(tensix.SFPXOR, src=k0, dest=k2))
  w.append(ins(tensix.SFPXOR, src=k1, dest=k2))
  ks = (k1, k2, k0)
  # xr = [x0 + ks[-1], x1 + ks[0]]
  w.append(ins(tensix.SFPIADD, src=ks[2], dest=x0, mode=4))
  w.append(ins(tensix.SFPIADD, src=ks[0], dest=x1, mode=4))
  rotations = ((13, 15, 26, 6), (17, 29, 16, 24))
  for i in range(5):
    for r in rotations[i % 2]:
      # x0 = x0 + x1; x1 = x0 ^ ((x1 << r) | (x1 >> (32 - r)))
      w.append(ins(tensix.SFPIADD, src=x1, dest=x0, mode=4))
      w.append(ins(tensix.SFPSHFT, imm=r, src=x1, dest=t0, mode=5))               # t0 = x1 << r
      w.append(ins(tensix.SFPSHFT, imm=(-(32 - r)) & 0xFFF, src=x1, dest=t1, mode=5))  # t1 = x1 >>> (32 - r)
      w.append(ins(tensix.SFPOR, src=t0, dest=t1))                                # t1 = rotl(x1, r)
      w.append(ins(tensix.SFPMOV, src=t1, dest=x1))
      w.append(ins(tensix.SFPXOR, src=x0, dest=x1))
    w.append(ins(tensix.SFPIADD, src=ks[i % 3], dest=x0, mode=4))
    w.append(ins(tensix.SFPIADD, src=ks[(i + 1) % 3], dest=x1, mode=4))
    w.append(ins(tensix.SFPIADD, imm=i + 1, src=x1, dest=x1, mode=5))

# ---- SFPU ISARenderer backed by tinygrad LinearScanRegallocContext ----

class SFPUOps(FastEnum):
  def __reduce_ex__(self, protocol): return getattr, (type(self), self.name)
  LOAD = auto(); STORE = auto(); LOADI = auto(); LOADP = auto(); LOADS = auto(); MOV = auto()
  FADD = auto(); FSUB = auto(); FMUL = auto(); FMAD = auto(); FNEG = auto(); FMAX = auto()
  IADD = auto(); ISUB = auto(); AND = auto(); OR = auto(); XOR = auto(); SHL = auto(); SHR = auto(); SAR = auto()
  MUL_LO = auto(); MUL_HI = auto(); VSHL = auto(); VSAR = auto()
  IDIV = auto(); IREM = auto(); UDIV = auto(); UREM = auto()
  THREEFRY_LO = auto(); THREEFRY_HI = auto()
  TOTAL_LT = auto(); ABS = auto(); WHERE = auto()
  CAST_I2F = auto(); CAST_F2I = auto(); ROUND_F16 = auto(); ROUND_BF16 = auto()
  RECIP = auto(); EXP2 = auto(); LOG2 = auto(); SQRT = auto(); SIN = auto()
  # Cross-lane reductions of LReg0 (op in the name): ROWS4 combines the four 8-lane rows (SFPTRANSP), LANES8 the eight lanes of
  # each row (SFPSHFT2 rotate). The result is broadcast over the reduced lanes.
  ROWS4_ADD = auto(); ROWS4_IADD = auto(); ROWS4_MUL = auto(); ROWS4_MAX = auto()
  LANES8_ADD = auto(); LANES8_IADD = auto(); LANES8_MUL = auto(); LANES8_MAX = auto()
  # Lane moves: ROR rotates each 8-lane row right by one lane (lane i takes lane i-1). ROWBCASTr puts row r in all four rows.
  ROR = auto(); ROWBCAST0 = auto(); ROWBCAST1 = auto(); ROWBCAST2 = auto(); ROWBCAST3 = auto()

_TWO_ADDR = {SFPUOps.VSHL, SFPUOps.VSAR, SFPUOps.IADD, SFPUOps.ISUB, SFPUOps.AND, SFPUOps.OR, SFPUOps.XOR, SFPUOps.FMAX}
_FIXED_REGS = {SFPUOps.RECIP:4, SFPUOps.EXP2:8, SFPUOps.LOG2:7, SFPUOps.SQRT:8, SFPUOps.SIN:7, SFPUOps.CAST_F2I:4}
_ROWS4 = {SFPUOps.ROWS4_ADD:"add", SFPUOps.ROWS4_IADD:"iadd", SFPUOps.ROWS4_MUL:"mul", SFPUOps.ROWS4_MAX:"max"}
_LANES8 = {SFPUOps.LANES8_ADD:"add", SFPUOps.LANES8_IADD:"iadd", SFPUOps.LANES8_MUL:"mul", SFPUOps.LANES8_MAX:"max"}
_FIXED_REGS.update({op:8 for op in _ROWS4})   # SFPTRANSP permutes L4-L7 too
_FIXED_REGS.update({op:2 for op in _LANES8})
ROWBCAST = (SFPUOps.ROWBCAST0, SFPUOps.ROWBCAST1, SFPUOps.ROWBCAST2, SFPUOps.ROWBCAST3)
_FIXED_REGS.update({op:8 for op in ROWBCAST})
LANE_REDUCE = {(kind, op.name.split("_")[1].lower()):op for kind,ops in (("rows4",_ROWS4),("lanes8",_LANES8)) for op in ops}

def _combine(d:int, s:int, kind:str) -> UOp:
  """LReg d = d (kind) s. A max leaves the minimum in s."""
  if kind == "add": return ins(tensix.SFPADD, a=tensix.LReg.ONE, b=d, c=s, dest=d)
  if kind == "mul": return ins(tensix.SFPMUL, a=d, b=s, c=tensix.LReg.ZERO, dest=d)
  if kind == "iadd": return ins(tensix.SFPIADD, src=s, dest=d, mode=4)
  return ins(tensix.SFPSWAP, src=s, dest=d, mode=9)

def _emit_rows4(w:list[UOp], kind:str):
  # blackhole-py-archive examples/common/reduce_lanes.ttrv: with L0-L3 equal, SFPTRANSP puts row i of L0 in every row of Li.
  w += [ins(tensix.SFPMOV, src=0, dest=r) for r in (1,2,3)]
  w += [ins(tensix.SFPTRANSP), *(_combine(0, r, kind) for r in (1,2,3))]

def _emit_lanes8(w:list[UOp], kind:str):
  # blackhole-py-archive examples/common/attention.ttrv row_sum_l0: rotate right by 4, 2 and 1 lanes within each 8-lane row.
  for k in (4, 2, 1):
    w.append(ins(tensix.SFPMOV, src=0, dest=1))
    for _ in range(k): w += [ins(tensix.SFPSHFT2, src=1, dest=1, mode=3), ins(tensix.SFPNOP)]
    w.append(_combine(0, 1, kind))

class SFPULinearContext(LinearContext):
  def __init__(self, ren:ISARenderer, uops:list[UOp], spill_base_row:int=240, spill_rows:int=16):
    super().__init__(ren, uops)
    self.spill_base_row, self.spill_rows = spill_base_row, spill_rows
  def assign_spill_slot(self, r:UOp) -> int:
    row = self.spill_base_row + self.stack_size * self.spill_rows
    self.stack_size += 1
    return row

class SFPURenderer(ISARenderer):
  device = "TT"
  has_local = False
  pre_isel_matcher = isel_matcher = pre_regalloc_matcher = post_regalloc_matcher = PatternMatcher([])

  def physical_reg(self, u:UOp) -> UOp|None:
    if u.op not in (Ops.PARAM, Ops.BUFFER) or u.addrspace is not AddrSpace.REG or u.arg.name is None: return None
    r = UOp.placeholder((1,), dtypes.float32, u.arg.slot, AddrSpace.REG, name=u.arg.name)
    return r if r in _PHYS_LREGS else None

  def regbuf_reg(self, x:UOp) -> tuple[UOp, ...]:
    if x.arg.name == "dst": return ()
    if (r:=self.physical_reg(x)) is not None: return (r,)
    return vreg(x.arg.slot, x.dtype, LREGS)

  def is_two_address(self, x:UOp) -> bool: return x.op is Ops.CALL and x.body.arg.code in _TWO_ADDR
  def spill(self, spill_slot:int, x:UOp) -> UOp: return UOp.ins(SFPUOps.STORE, (x, _cc(spill_slot)), dtypes.void)
  def fill(self, spill_slot:int, x:UOp, reg:UOp) -> UOp: return UOp.ins(SFPUOps.LOAD, (_cc(spill_slot),), x.dtype, reg)

def _dst_format(buf:UOp) -> tensix.SfpuFormat:
  if buf.op is Ops.BUFFER:
    if buf.dtype.itemsize == 1: return tensix.SfpuFormat.INT8  # an unpacked byte, as 0..255
    return {dtypes.float16:tensix.SfpuFormat.FP16, dtypes.bfloat16:tensix.SfpuFormat.BF16,
            dtypes.uint16:tensix.SfpuFormat.UINT16, dtypes.int16:tensix.SfpuFormat.UINT16}.get(buf.dtype, tensix.SfpuFormat.INT32)
  return tensix.SfpuFormat.INT32  # spills always hold raw LReg bits

# Narrow integers sit in 16-bit Dst rows as their unsigned bits: the unpacker gives a byte as 0..255 (with math.srca_unsigned) and a
# half zero-extended. Bytes TRISC1 writes leave Dst as pairs: elements 2m and 2m+1 are the same lane of the two column parities of a
# footprint group, and become the low and high byte of one UINT16 datum at the group's even columns; the packer keeps only those
# (downsample mask 0x5555), which writes the bytes in element order (UINT16 identity pack, verified for every byte value).
# Why not the packer's INT8 output: tt-isa-documentation Packers/FormatConversion.md gives INT32 Dst -> INT8 as In_data_format=INT8,
# Read_32b_data=1, Read_unsigned=1 (min(mag, 255)). blackhole-py-archive/cfgprobe/t1_int.py reproduces that on this card (also with
# SFPU-written Dst) when TRISC0 issues the PACRs, but from TRISC2 in this pipeline every INT8 (and INT16-from-32-bit) output comes out
# zero, with Round_10b_mant, INT_DESCALE_Enable and Dstacc_override cleared, Read_raw on or off, and the config set before every pack;
# INT32 and FLOAT32 identity packs of the same Dst are correct. 16-bit Dst with INT8 in/out also packs garbage. Unexplained.
# An LReg holds every integer as int32, and a bool as the 1.0 (or 0) the SFPU comparisons produce.
def byte_pairs(buf_dtype, dtype) -> bool: return dtype.itemsize == 1 and buf_dtype == dtypes.uint16

def dst_load(buf:UOp, dtype, parity:int=0) -> UOp:
  """The value of `dtype` a Dst buffer holds, in LReg form. A byte pair buffer is addressed at its group, `parity` picks the byte."""
  if buf.dtype.itemsize == 4 or buf.dtype in dtypes.floats: return UOp.ins(SFPUOps.LOAD, (buf,), dtype)
  raw = UOp.ins(SFPUOps.LOAD, (buf,), dtypes.int32)
  if byte_pairs(buf.dtype, dtype): raw = _binary(SFPUOps.AND, _shift(raw, -8) if parity else raw, 0xff)
  if dtype is dtypes.bool: return UOp.ins(SFPUOps.WHERE, (raw, L_ONE, L_ZERO), dtype)
  if dtype in dtypes.sints and (sh:=32-8*dtype.itemsize): return UOp.ins(SFPUOps.SAR, (_shift(raw, sh), _cc(sh)), dtype)
  return UOp.ins(SFPUOps.MOV, (raw,), dtype)

def _narrow_bits(val:UOp, bits:int) -> UOp:
  if val.dtype is dtypes.bool: return UOp.ins(SFPUOps.WHERE, (_op_src(val), _sfpu_const_uop(UOp.const(1, dtypes.uint32)), L_ZERO), dtypes.uint32)
  return _binary(SFPUOps.AND, val, (1 << bits)-1)

def dst_store(val:UOp, buf:UOp, odd:UOp|None=None) -> UOp:
  """Store an LReg value into a Dst buffer, narrow integers as their unsigned bits. A byte pair buffer stores the even parity value
  `val` and the odd parity value `odd` of a footprint group."""
  if byte_pairs(buf.dtype, val.dtype):
    assert odd is not None, "a byte pair store needs both column parities"
    v = _binary(SFPUOps.OR, _narrow_bits(val, 8), _shift(_narrow_bits(odd, 8), 8))
  elif buf.dtype.itemsize < 4 and buf.dtype not in dtypes.floats: v = _narrow_bits(val, 8*buf.dtype.itemsize)
  else: v = _op_src(val)
  return UOp.ins(SFPUOps.STORE, (v, buf), dtypes.void)

def _sfpu_const_uop(c:UOp) -> UOp:
  v = c.arg if c.op is Ops.CONST else c.src[0].arg
  is_int = c.dtype in dtypes.ints
  bits = (int(v) & 0xFFFFFFFF) if is_int else _f32_bits(v)
  if (r := _CONST_LREG.get(bits)) is not None: return r
  return UOp.ins(SFPUOps.LOADI, (_cc(bits), _cc(int(is_int))), c.dtype)

def _is_const_leaf(x:UOp) -> bool: return x.op is Ops.CONST or (x.op is Ops.CAST and x.src[0].op is Ops.CONST)

def _op_src(s:UOp) -> UOp: return _sfpu_const_uop(s) if _is_const_leaf(s) else s

def _bits(x:UOp|int) -> UOp: return _sfpu_const_uop(UOp.const(x,dtypes.uint32)) if isinstance(x,int) else _op_src(x)
def _binary(op:SFPUOps, a:UOp|int, b:UOp|int) -> UOp: return UOp.ins(op,(_bits(a),_bits(b)),dtypes.uint32)
def _shift(a:UOp, n:int) -> UOp: return UOp.ins(SFPUOps.SHR if n < 0 else SFPUOps.SHL,(a,_cc(abs(n))),dtypes.uint32)
def _select(c:UOp, a:UOp|int, b:UOp|int) -> UOp: return UOp.ins(SFPUOps.WHERE,(c,_bits(a),_bits(b)),dtypes.uint32)
def _lt(a:UOp|int,b:UOp|int) -> UOp: return UOp.ins(SFPUOps.TOTAL_LT,(_bits(a),_bits(b)),dtypes.bool)

def half_bits(x:UOp, dt, *, quiet_nan:bool=True) -> UOp:
  """IEEE half bits, including ties-to-even, signed zero, and NaN payloads."""
  mag = _binary(SFPUOps.AND,x,0x7fffffff)
  sign = _binary(SFPUOps.AND,_shift(x,-16),0x8000)
  # The round unit rounds midpoint ties away from zero. Subtract one FP32 ULP
  # when the retained significand is even so the midpoint instead rounds down.
  discard = 16 if dt is dtypes.bfloat16 else 13
  odd = _binary(SFPUOps.AND,_shift(mag,-discard),1)
  adjusted = _binary(SFPUOps.IADD,mag,_binary(SFPUOps.IADD,odd,0xffffffff))
  rounded = UOp.ins(SFPUOps.ROUND_BF16 if dt is dtypes.bfloat16 else SFPUOps.ROUND_F16,(adjusted,),dtypes.float32)
  if dt is dtypes.bfloat16:
    upper = _shift(mag,-16)
    # SFP_STOCH_RND flushes exponent zero, including the adjusted minimum normal.
    bias = _binary(SFPUOps.IADD,0x7fff,odd)
    sub = _shift(_binary(SFPUOps.IADD,mag,bias),-16)
    bits = _select(_lt(mag,0x00800001),sub,_shift(rounded,-16))
    bits = _select(_lt(0x7f800000,mag),_binary(SFPUOps.OR,upper,0x40) if quiet_nan else upper,bits)
  else:
    normal = _binary(SFPUOps.ISUB,_shift(rounded,-13),112<<10)
    # Adding 0.5 rounds at the binary16 subnormal spacing of 2^-24.
    sub = _binary(SFPUOps.ISUB,UOp.ins(SFPUOps.FADD,(mag,_bits(0x3f000000)),dtypes.float32),0x3f000000)
    bits = _select(_lt(mag,0x38800000),sub,_select(_lt(mag,0x477ff000),normal,0x7c00))
    bits = _select(_lt(0x7f800000,mag),_binary(SFPUOps.OR,_binary(SFPUOps.AND,_shift(mag,-13),1023),0x7e00 if quiet_nan else 0x7c00),bits)
  return _binary(SFPUOps.OR,sign,bits)

def half_value(bits:UOp, dt) -> UOp:
  if dt is dtypes.bfloat16: value = _shift(bits,16)
  else:
    mag = _binary(SFPUOps.AND,bits,0x7fff)
    sign = _shift(_binary(SFPUOps.AND,bits,0x8000),16)
    mant = _shift(_binary(SFPUOps.AND,mag,1023),13)
    normal = _binary(SFPUOps.IADD,_shift(mag,13),112<<23)
    sub = UOp.ins(SFPUOps.FMUL,(UOp.ins(SFPUOps.CAST_I2F,(mag,),dtypes.float32),_bits(_f32_bits(2**-24))),dtypes.float32)
    value = _binary(SFPUOps.OR,sign,_select(_lt(mag,1024),sub,_select(_lt(mag,0x7c00),normal,_binary(SFPUOps.OR,mant,0x7f800000))))
  return UOp.ins(SFPUOps.MOV,(value,),dt)

def _bitcast(x:UOp, a:UOp) -> UOp:
  if a.dtype.itemsize == 2 and x.dtype in dtypes.floats: return half_value(_op_src(a),x.dtype)
  value = half_bits(_op_src(a),a.dtype,quiet_nan=False) if a.dtype.itemsize == 2 and a.dtype in dtypes.floats else _op_src(a)
  if x.dtype is dtypes.int16: return UOp.ins(SFPUOps.SAR,(_shift(value,16),_cc(16)),x.dtype)
  return UOp.ins(SFPUOps.MOV,(value,),x.dtype)

def ieee_compare(x:UOp) -> UOp:
  a, b = map(_op_src, x.src)
  def lt(a:UOp, b:UOp): return UOp.ins(SFPUOps.TOTAL_LT, (a, b), dtypes.bool)
  def mag(a:UOp): return UOp.ins(SFPUOps.ABS, (a,), dtypes.float32)
  def either(a:UOp, b:UOp): return UOp.ins(SFPUOps.OR, (a,b), dtypes.bool)
  def invert(a:UOp): return UOp.ins(SFPUOps.XOR, (a,L_ONE), dtypes.bool)
  if (dt:=x.src[0].dtype) in dtypes.ints+(dtypes.bool,):
    def key(v:UOp):
      if dt is dtypes.bool: return v
      if dt in dtypes.uints: v = UOp.ins(SFPUOps.XOR, (v, _op_src(UOp.const(0x80000000,dtypes.uint32))), dtypes.uint32)
      sign = UOp.ins(SFPUOps.SAR, (v, _cc(31)), dtypes.int32)
      mask = UOp.ins(SFPUOps.SHR, (sign, _cc(1)), dtypes.uint32)
      return UOp.ins(SFPUOps.XOR, (v,mask), dtypes.uint32)
    if x.op is Ops.CMPLT: return lt(key(a),key(b))
    diff = either(lt(a,b),lt(b,a))
    return diff if x.op is Ops.CMPNE else invert(diff)
  # SFPGT implements a total ordering of sign-magnitude bits, including NaNs and signed zeros.
  ma, mb = mag(a), mag(b)
  inf = _sfpu_const_uop(UOp.const(float("inf"), dtypes.float32))
  nan = either(lt(inf, ma), lt(inf, mb))
  nonzero = either(lt(L_ZERO, ma), lt(L_ZERO, mb))
  ordered = UOp.ins(SFPUOps.AND, (nonzero,invert(nan)), dtypes.bool)
  if x.op is Ops.CMPLT: return UOp.ins(SFPUOps.AND, (lt(a,b),ordered), dtypes.bool)
  diff = either(nan, UOp.ins(SFPUOps.AND, (either(lt(a,b),lt(b,a)),nonzero), dtypes.bool))
  return diff if x.op is Ops.CMPNE else invert(diff)

def sfpu_unary(x:UOp, op:SFPUOps) -> UOp:
  a = _op_src(x)
  ret = UOp.ins(op, (a,), dtypes.float32)
  def select(cond:UOp, yes:UOp, no:UOp): return UOp.ins(SFPUOps.WHERE, (cond, _op_src(yes), _op_src(no)), dtypes.float32)
  mag = UOp.ins(SFPUOps.ABS, (a,), dtypes.float32)
  inf = _sfpu_const_uop(UOp.const(float("inf"), dtypes.float32))
  def lt(a:UOp,b:UOp): return UOp.ins(SFPUOps.TOTAL_LT, (a,b), dtypes.bool)
  if op is SFPUOps.RECIP:
    sign = _binary(SFPUOps.AND,a,0x80000000)
    ret = select(lt(mag,inf),ret,sign)
    ret = select(lt(L_ZERO,mag),ret,_binary(SFPUOps.OR,sign,0x7f800000))
  if op is SFPUOps.LOG2:
    # A subnormal represents its integer significand times 2^-149.
    sub = lt(mag,_bits(0x00800000))
    integer = UOp.ins(SFPUOps.CAST_I2F,(mag,),dtypes.float32)
    ret = UOp.ins(op,(select(sub,integer,a),),dtypes.float32)
    ret = select(sub,UOp.ins(SFPUOps.FADD,(ret,_bits(_f32_bits(-149.0))),dtypes.float32),ret)
  if op in (SFPUOps.SQRT, SFPUOps.LOG2):
    # At +/-zero use the exact limiting value, and at +infinity propagate the input.
    ret = select(lt(mag, inf), ret, a)
    ret = select(lt(L_ZERO, mag), ret, a if op is SFPUOps.SQRT else x.const_like(-float("inf")))
    neg = UOp.ins(SFPUOps.AND, (lt(a,L_ZERO), lt(L_ZERO,mag)), dtypes.bool)
    ret = select(neg, x.const_like(float("nan")), ret)
  return select(lt(inf,mag), a, ret)

def _cast_int_float(x:UOp, a:UOp) -> UOp:
  src = _op_src(a)
  value = UOp.ins(SFPUOps.CAST_I2F,(src,),dtypes.float32)
  if a.dtype is dtypes.int32:
    # Converting INT_MIN to signed magnitude produces negative zero.
    value = _select(_binary(SFPUOps.XOR,src,0x80000000),value,_f32_bits(-2**31))
  elif a.dtype is dtypes.uint32:
    # Halve into the signed range with a sticky low bit, round, then double exactly.
    half = _binary(SFPUOps.OR,_shift(src,-1),_binary(SFPUOps.AND,src,1))
    f = UOp.ins(SFPUOps.CAST_I2F,(half,),dtypes.float32)
    value = _select(_lt(src,0),UOp.ins(SFPUOps.FADD,(f,f),dtypes.float32),value)
  if x.dtype.itemsize == 2: return UOp.ins(SFPUOps.ROUND_BF16 if x.dtype is dtypes.bfloat16 else SFPUOps.ROUND_F16, (value,), x.dtype)
  return UOp.ins(SFPUOps.MOV,(value,),x.dtype)

def _int_mul(x:UOp) -> UOp:
  a,b = map(_op_src,x.src)
  # MUL24 returns either 23-bit half of a 23x23 product. The two cross products supply bits 23..31.
  upper = _binary(SFPUOps.MUL_HI,a,b)
  for hi,lo in ((a,b),(b,a)): upper = _binary(SFPUOps.IADD,upper,_binary(SFPUOps.MUL_LO,_shift(hi,-23),lo))
  return UOp.ins(SFPUOps.OR,(_binary(SFPUOps.MUL_LO,a,b),_shift(upper,23)),x.dtype)

def _narrow_cast(x:UOp,a:UOp) -> UOp:
  bits = 8*x.dtype.itemsize
  v = _op_src(a)
  if bits < 32:
    v = UOp.ins(SFPUOps.SAR if x.dtype in dtypes.sints else SFPUOps.SHR,(_shift(v,32-bits),_cc(32-bits)),x.dtype)
  return UOp.ins(SFPUOps.MOV,(v,),x.dtype)

def _int_shift(x:UOp) -> UOp:
  a,c = x.src
  left, signed = x.op is Ops.SHL, x.dtype in dtypes.sints
  if _is_const_leaf(c):
    return UOp.ins(SFPUOps.SHL if left else SFPUOps.SAR if signed else SFPUOps.SHR,(_op_src(a),_cc(_imm_val(c)&31)),x.dtype)
  shift = _binary(SFPUOps.AND,c,31)
  return UOp.ins(SFPUOps.VSAR if signed and not left else SFPUOps.VSHL,(_op_src(a),shift if left else _binary(SFPUOps.ISUB,0,shift)),x.dtype)

def _trunc(x:UOp) -> UOp:
  a = _op_src(x.src[0])
  small = _lt(_binary(SFPUOps.AND,a,0x7fffffff),_f32_bits(2**23))
  integer = UOp.ins(SFPUOps.CAST_F2I,(a,),dtypes.int32)
  truncated = UOp.ins(SFPUOps.CAST_I2F,(integer,),x.dtype)
  return UOp.ins(SFPUOps.WHERE,(small,_binary(SFPUOps.OR,truncated,_binary(SFPUOps.AND,a,0x80000000)),a),x.dtype)

# the tinygrad ALU ops `_SFPU_ISEL` selects: the generic decompositions rewrite everything else into them (floor DIV/MOD)
SFPU_ALU = (Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.MAX, Ops.MULACC, Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR, Ops.TRUNCDIV, Ops.TRUNCMOD,
            Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE, Ops.WHERE, Ops.EXP2, Ops.LOG2, Ops.SIN, Ops.SQRT, Ops.RECIP, Ops.TRUNC, Ops.THREEFRY)

_SFPU_ISEL = PatternMatcher([
  # runtime scalar (Variable) arg: same raw 32-bit lane layout as LOADI (two's complement ints, IEEE fp32)
  (UPat(Ops.PARAM, name="p"), lambda p: UOp.ins(SFPUOps.LOADP, (_cc(p.arg.slot),), p.dtype)
   if p.addrspace is AddrSpace.ALU and p.dtype.itemsize == 4 else None),
  (UPat(Ops.CALL, name="x"), lambda x: x.replace(src=(x.body, *map(_op_src, x.src_without_body)))
   if x.body.arg.code in (SFPUOps.THREEFRY_LO, SFPUOps.THREEFRY_HI) and any(_is_const_leaf(s) for s in x.src_without_body) else None),
  # Float binary / ternary / unary (fuse a*b + c -> SFPMAD directly on floats without polluting int index math)
  (UPat.var("a", dtypes.floats) * UPat.var("b") + UPat.var("c"), lambda a, b, c:
   UOp.ins(SFPUOps.FMAD, (_op_src(a), _op_src(b), _op_src(c)), a.dtype)),
  (UPat(Ops.MULACC, dtypes.floats, name="x"), lambda x: UOp.ins(SFPUOps.FMAD, tuple(map(_op_src, x.src)), x.dtype)),
  (UPat(Ops.ADD, dtypes.floats, name="x"), lambda x: UOp.ins(SFPUOps.FADD, tuple(map(_op_src, x.src)), x.dtype)),
  (UPat(Ops.SUB, dtypes.floats, name="x"), lambda x: UOp.ins(SFPUOps.FSUB, tuple(map(_op_src, x.src)), x.dtype)),
  (UPat(Ops.MUL, dtypes.floats, name="x"), lambda x: UOp.ins(SFPUOps.FMUL, tuple(map(_op_src, x.src)), x.dtype)),
  (UPat(Ops.NEG, dtypes.floats, name="x"), lambda x: UOp.ins(SFPUOps.FNEG, (_op_src(x.src[0]),), x.dtype)),
  (UPat(Ops.MAX, dtypes.floats, name="x"), lambda x: UOp.ins(SFPUOps.FMAX, tuple(map(_op_src, x.src)), x.dtype)),
  # Transcendentals
  (UPat(Ops.RECIP, dtypes.floats, name="x"), lambda x: sfpu_unary(x.src[0], SFPUOps.RECIP)),
  (UPat(Ops.EXP2, dtypes.floats, name="x"), lambda x: sfpu_unary(x.src[0], SFPUOps.EXP2)),
  (UPat(Ops.LOG2, dtypes.floats, name="x"), lambda x: sfpu_unary(x.src[0], SFPUOps.LOG2)),
  (UPat(Ops.SQRT, dtypes.floats, name="x"), lambda x: sfpu_unary(x.src[0], SFPUOps.SQRT)),
  (UPat(Ops.SIN, dtypes.floats, name="x"), lambda x: UOp.ins(SFPUOps.SIN, (_op_src(x.src[0]),), x.dtype)),
  (UPat(Ops.TRUNC, name="x"), _trunc),
  (UPat(Ops.MUL, dtypes.ints, name="x"), _int_mul),
  (UPat(Ops.NEG, dtypes.ints, name="x"), lambda x: UOp.ins(SFPUOps.ISUB,(L_ZERO,_op_src(x.src[0])),x.dtype)),
  (UPat(Ops.MAX, dtypes.ints, src=(UPat.var("a"),UPat.var("b"))), lambda a,b: (a<b).where(b,a)),
  # bools are 1.0 or 0: max is OR, mul is AND
  (UPat((Ops.MAX, Ops.MUL), dtypes.bool, name="x"), lambda x: UOp.ins(SFPUOps.OR if x.op is Ops.MAX else SFPUOps.AND,
                                                                     tuple(map(_op_src, x.src)), x.dtype)),
  (UPat(Ops.CAST, dtypes.ints, src=(UPat.var("a", dtypes.ints),), name="x"), _narrow_cast),
  (UPat((Ops.TRUNCDIV,Ops.TRUNCMOD), dtypes.ints, name="x"), lambda x: UOp.ins(
    {(True,True):SFPUOps.IDIV,(True,False):SFPUOps.IREM,(False,True):SFPUOps.UDIV,(False,False):SFPUOps.UREM}[
      x.dtype in dtypes.sints,x.op is Ops.TRUNCDIV],tuple(map(_op_src,x.src)),x.dtype)),
  # Int32 / bitwise
  (UPat(Ops.ADD, dtypes.ints, name="x"), lambda x: UOp.ins(SFPUOps.IADD, tuple(map(_op_src, x.src)), x.dtype)),
  (UPat(Ops.SUB, dtypes.ints, name="x"), lambda x: UOp.ins(SFPUOps.ISUB, tuple(map(_op_src, x.src)), x.dtype)),
  (UPat(Ops.AND, dtypes.ints+(dtypes.bool,), name="x"), lambda x: UOp.ins(SFPUOps.AND, tuple(map(_op_src, x.src)), x.dtype)),
  (UPat(Ops.OR, dtypes.ints+(dtypes.bool,), name="x"), lambda x: UOp.ins(SFPUOps.OR, tuple(map(_op_src, x.src)), x.dtype)),
  (UPat(Ops.XOR, dtypes.ints+(dtypes.bool,), name="x"), lambda x: UOp.ins(SFPUOps.XOR, tuple(map(_op_src, x.src)), x.dtype)),
  (UPat((Ops.SHL,Ops.SHR), dtypes.ints, name="x"), _int_shift),
  # Comparisons & select
  (UPat((Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE), name="x"), ieee_compare),
  (UPat(Ops.CAST, dtypes.bool, src=(UPat.var("x", dtypes.floats),)), lambda x: ieee_compare(x.ne(0))),
  (UPat(Ops.CAST, dtypes.floats, src=(UPat.var("x", dtypes.bool),)), lambda x: UOp.ins(SFPUOps.MOV, (_op_src(x),), dtypes.float32)),
  (UPat(Ops.WHERE, name="x"), lambda x: UOp.ins(SFPUOps.WHERE, tuple(map(_op_src, x.src)), x.dtype)),
  (UPat(Ops.CAST, dtypes.ints, src=(UPat.var("a", dtypes.bool),), name="x"), lambda a,x:
   UOp.ins(SFPUOps.WHERE, (_op_src(a), _sfpu_const_uop(UOp.const(1, dtypes.uint32)), L_ZERO), x.dtype)),
  # Casts (FP32 <-> INT32; bf16/fp16 in 32-bit Dst is already FP32)
  (UPat(Ops.CAST, dtypes.floats, src=(UPat.var("a", dtypes.ints),), name="x"), _cast_int_float),
  (UPat(Ops.CAST, dtypes.ints, src=(UPat.var("a", dtypes.floats),), name="x"), lambda a,x: UOp.ins(SFPUOps.CAST_F2I, (_op_src(a),), x.dtype)),
  (UPat(Ops.CAST, dtypes.floats, src=(UPat.var("a", dtypes.floats),), name="x"), lambda x,a:
   UOp.ins(SFPUOps.ROUND_BF16 if x.dtype is dtypes.bfloat16 else SFPUOps.ROUND_F16, (_op_src(a),), x.dtype)
   if x.dtype.itemsize == 2 else UOp.ins(SFPUOps.MOV,(_op_src(a),),x.dtype)),
  (UPat(Ops.BITCAST, src=(UPat.var("a"),),name="x"), _bitcast),
])

def _emit_div(w:list[UOp], op:SFPUOps):
  signed = op in (SFPUOps.IDIV,SFPUOps.IREM)
  quotient = op in (SFPUOps.IDIV,SFPUOps.UDIV)
  def emit(fn,**kw): w.append(ins(fn,**kw))
  def negate_if_negative(r:int,sign:int):
    emit(tensix.SFPENCC,imm=1,mode=2)
    emit(tensix.SFPSETCC,src=sign,mode=0)
    emit(tensix.SFPIADD,src=tensix.LReg.ZERO,dest=r,mode=6)
    emit(tensix.SFPENCC,imm=0,mode=2)
  if signed:
    emit(tensix.SFPMOV,src=0,dest=7)
    if quotient: emit(tensix.SFPXOR,src=1,dest=7)
    negate_if_negative(0,0)
    negate_if_negative(1,1)
  emit(tensix.SFPMOV,src=tensix.LReg.ZERO,dest=2)  # remainder
  for _ in range(32):
    emit(tensix.SFPSHFT,imm=(-31)&4095,src=0,dest=3,mode=5)
    emit(tensix.SFPSHFT,imm=1,src=0,dest=0,mode=5)
    emit(tensix.SFPSHFT,imm=1,src=2,dest=2,mode=5)
    emit(tensix.SFPOR,src=3,dest=2)
    # Borrow out of rem-divisor is the sign of (~rem & divisor) | (~(rem ^ divisor) & diff).
    emit(tensix.SFPMOV,src=1,dest=3)
    emit(tensix.SFPIADD,src=2,dest=3,mode=6)
    emit(tensix.SFPNOT,src=2,dest=4)
    emit(tensix.SFPAND,src=1,dest=4)
    emit(tensix.SFPMOV,src=2,dest=5)
    emit(tensix.SFPXOR,src=1,dest=5)
    emit(tensix.SFPNOT,src=5,dest=5)
    emit(tensix.SFPAND,src=3,dest=5)
    emit(tensix.SFPOR,src=5,dest=4)
    emit(tensix.SFPENCC,imm=1,mode=2)
    emit(tensix.SFPSETCC,src=4,mode=0)
    emit(tensix.SFPCOMPC)
    emit(tensix.SFPMOV,src=3,dest=2)
    emit(tensix.SFPIADD,imm=1,src=0,dest=0,mode=5)
    emit(tensix.SFPENCC,imm=0,mode=2)
  if not quotient: emit(tensix.SFPMOV,src=2,dest=0)
  if signed: negate_if_negative(0,7)

def _alloc_sfpu_vregs(ctx:SFPULinearContext, x:UOp) -> tuple[UOp, list[UOp]]:
  op = x.body.arg.code
  def release(result:UOp, pins:list[UOp]) -> tuple[UOp,list[UOp]]:
    # Fixed LRegs only constrain the instruction itself. Later uses (including spill fills) may need two such results at once.
    value = UOp.ins(SFPUOps.MOV,(result,),x.dtype,*vreg(next(ctx.vregs),x.dtype,LREGS))
    return value,[*pins,result,value]
  if op in (SFPUOps.IDIV,SFPUOps.IREM,SFPUOps.UDIV,SFPUOps.UREM):
    pins = [UOp.ins(SFPUOps.MOV,(s,),x.dtype,*vreg(next(ctx.vregs),x.dtype,(r,))) for s,r in zip(x.src_without_body,LREGS)]
    defs = flatten(vreg(next(ctx.vregs),x.dtype,(r,)) for r in LREGS)
    ret = UOp.ins(op,tuple(pins),x.dtype,*defs)
    return release(ret,pins)
  if op in (SFPUOps.THREEFRY_LO, SFPUOps.THREEFRY_HI):
    pins = [UOp.ins(SFPUOps.MOV, (_op_src(s),), dtypes.uint32, *vreg(next(ctx.vregs), dtypes.uint32, (r,)))
            for s,r in zip(x.src_without_body,LREGS)]
    output = L0 if op is SFPUOps.THREEFRY_LO else L1
    defs = flatten(vreg(next(ctx.vregs), dtypes.uint32, (r,)) for r in (output, *(r for r in LREGS[:7] if r is not output)))
    ret = UOp.ins(op, tuple(pins), dtypes.uint32, *defs)
    return release(ret,pins)
  if op in _FIXED_REGS:
    pin0 = UOp.ins(SFPUOps.MOV, (x.src_without_body[0],), dtypes.float32, *vreg(next(ctx.vregs), dtypes.float32, (L0,)))
    out_def = vreg(next(ctx.vregs), x.dtype, (L0,))
    clobs = flatten(vreg(next(ctx.vregs), dtypes.float32, (LREGS[i],)) for i in range(1, _FIXED_REGS[op]))
    ret = UOp.ins(op, (pin0,), x.dtype, *out_def, *clobs)
    return release(ret,[pin0])
  defs = list(regs(x, ctx.ren))
  if x.dtype is not dtypes.void and vdef(x, ctx.ren) is None:
    defs = list(vreg(next(ctx.vregs), x.dtype, LREGS))
  operands = x.src_without_body[::-1] if op is SFPUOps.ISUB else x.src_without_body
  ret = UOp.ins(op, operands, x.dtype, *defs)
  return ret, [ret]

_PRE_SFPU_REGALLOC = PatternMatcher([(UPat(Ops.CALL, name="x"), _alloc_sfpu_vregs)])

def compile_sfpu_dag(sink:UOp, spill_base_row:int=240, spill_rows:int=16) -> list[UOp]:
  """Compile an SFPU UOp sink (loads from Dst rows -> ALU/transcendentals -> stores to Dst rows) to SFPU Tensix words
  using tinygrad's LinearScanRegallocContext over LReg0..7."""
  from tinygrad.codegen import line_rewrite
  ren = SFPURenderer(Target("TT"))
  sink = graph_rewrite(sink, _SFPU_ISEL, name="sfpu isel", bottom_up=True)
  lst = linearize(sink)
  lin_ctx = SFPULinearContext(ren, lst, spill_base_row=spill_base_row, spill_rows=spill_rows)
  lst = line_rewrite(lst, _PRE_SFPU_REGALLOC, lin_ctx)
  regalloc_ctx = LinearScanRegallocContext(lin_ctx, lst, ren)
  lst = line_rewrite(lst, pm_regalloc_rewrite, regalloc_ctx)

  def lno(u:UOp) -> int:
    while u.op in (Ops.AFTER, Ops.CAST, Ops.BITCAST): u = u.src[0]
    if (r := ren.physical_reg(u)) is not None: return r.arg.slot
    if (r := rdef(u, ren)) is not None: return r.arg.slot
    raise RuntimeError(f"unallocated SFPU operand: {u}")

  w: list[UOp] = []
  for u in lst:
    if u.op is not Ops.CALL: continue
    op, srcs = u.body.arg.code, u.src_without_body
    if op is SFPUOps.LOAD:
      fmt = _dst_format(srcs[0])
      w.append(ins(tensix.SFPLOAD, lreg=lno(u), format=fmt, addr=_imm_val(srcs[0])))
    elif op is SFPUOps.STORE:
      fmt = _dst_format(srcs[1])
      w.append(ins(tensix.SFPSTORE, lreg=lno(srcs[0]), format=fmt, addr=_imm_val(srcs[1])))
    elif op is SFPUOps.LOADI:
      w.extend(li_f32_words(lno(u), _imm_val(srcs[0]), bool(_imm_val(srcs[1]))))
    elif op is SFPUOps.LOADP: w.extend(param_words(lno(u), _imm_val(srcs[0])))
    elif op is SFPUOps.LOADS: w.extend(scalar_words(lno(u), _imm_val(srcs[0])))
    elif op is SFPUOps.MOV:
      rd, rs = lno(u), lno(srcs[0])
      if rd != rs: w.append(ins(tensix.SFPMOV, src=rs, dest=rd))
    elif op is SFPUOps.FADD: w.append(ins(tensix.SFPADD, a=tensix.LReg.ONE, b=lno(srcs[0]), c=lno(srcs[1]), dest=lno(u)))
    elif op is SFPUOps.FSUB: w.append(ins(tensix.SFPMAD, a=tensix.LReg.ONE, b=lno(srcs[0]), c=lno(srcs[1]), dest=lno(u), mode=2))
    elif op is SFPUOps.FMUL: w.append(ins(tensix.SFPMUL, a=lno(srcs[0]), b=lno(srcs[1]), c=tensix.LReg.ZERO, dest=lno(u)))
    elif op is SFPUOps.FMAD: w.append(ins(tensix.SFPMAD, a=lno(srcs[0]), b=lno(srcs[1]), c=lno(srcs[2]), dest=lno(u)))
    elif op is SFPUOps.FNEG: w.append(ins(tensix.SFPMUL, a=lno(srcs[0]), b=tensix.LReg.NEG_ONE, c=tensix.LReg.ZERO, dest=lno(u)))
    elif op is SFPUOps.FMAX:
      rd, ra, rb = lno(u), lno(srcs[0]), lno(srcs[1])
      if rd == rb and rd != ra: ra, rb = rb, ra
      if rd != ra: w.append(ins(tensix.SFPMOV, src=ra, dest=rd))
      if rb >= 8: w.append(ins(tensix.SFPSWAP, src=rb, dest=rd, mode=9))  # 1-cycle max with const LReg (e.g. ReLU)!
      else:
        w.append(ins(tensix.SFPENCC, imm=1, mode=2))
        w.append(ins(tensix.SFPGT, src=rd, dest=rb, mode=1))  # LaneFlags = (rb > rd)
        w.append(ins(tensix.SFPMOV, src=rb, dest=rd))
        w.append(ins(tensix.SFPENCC, imm=0, mode=2))
    elif op is SFPUOps.IADD:
      rd, ra, rb = lno(u), lno(srcs[0]), lno(srcs[1])
      if rd == rb and rd != ra: ra, rb = rb, ra
      if rd != ra: w.append(ins(tensix.SFPMOV, src=ra, dest=rd))
      w.append(ins(tensix.SFPIADD, src=rb, dest=rd, mode=4))
    elif op is SFPUOps.ISUB:
      rd, rb, ra = lno(u), lno(srcs[0]), lno(srcs[1])
      if rd != rb: w.append(ins(tensix.SFPMOV, src=rb, dest=rd))
      w.append(ins(tensix.SFPIADD, src=ra, dest=rd, mode=6))
    elif op in (SFPUOps.AND, SFPUOps.OR, SFPUOps.XOR):
      rd, ra, rb = lno(u), lno(srcs[0]), lno(srcs[1])
      if rd == rb and rd != ra: ra, rb = rb, ra
      if rd != ra: w.append(ins(tensix.SFPMOV, src=ra, dest=rd))
      fn = {SFPUOps.AND: tensix.SFPAND, SFPUOps.OR: tensix.SFPOR, SFPUOps.XOR: tensix.SFPXOR}[op]
      w.append(ins(fn, src=rb, dest=rd))
    elif op in (SFPUOps.MUL_LO,SFPUOps.MUL_HI):
      w.append(ins(tensix.SFPMUL24,a=lno(srcs[0]),b=lno(srcs[1]),c=tensix.LReg.ZERO,dest=lno(u),mode=int(op is SFPUOps.MUL_HI)))
    elif op in (SFPUOps.VSHL,SFPUOps.VSAR):
      if lno(u) != lno(srcs[0]): w.append(ins(tensix.SFPMOV,src=lno(srcs[0]),dest=lno(u)))
      w.append(ins(tensix.SFPSHFT,src=lno(srcs[1]),dest=lno(u),mode=2 if op is SFPUOps.VSAR else 0))
    elif op in (SFPUOps.IDIV,SFPUOps.IREM,SFPUOps.UDIV,SFPUOps.UREM): _emit_div(w,op)
    elif op is SFPUOps.SHL: w.append(ins(tensix.SFPSHFT, imm=_imm_val(srcs[1]), src=lno(srcs[0]), dest=lno(u), mode=5))
    elif op is SFPUOps.SHR: w.append(ins(tensix.SFPSHFT, imm=(-_imm_val(srcs[1])) & 0xFFF, src=lno(srcs[0]), dest=lno(u), mode=5))
    elif op is SFPUOps.SAR: w.append(ins(tensix.SFPSHFT, imm=(-_imm_val(srcs[1])) & 0xFFF, src=lno(srcs[0]), dest=lno(u), mode=7))
    elif op is SFPUOps.ABS: w.append(ins(tensix.SFPABS, src=lno(srcs[0]), dest=lno(u), mode=1))
    elif op is SFPUOps.TOTAL_LT:
      rd, ra, rb = lno(u), lno(srcs[0]), lno(srcs[1])
      w.extend([ins(tensix.SFPENCC, imm=1, mode=2), ins(tensix.SFPGT, src=ra, dest=rb, mode=1),
                ins(tensix.SFPMOV, src=tensix.LReg.ONE, dest=rd), ins(tensix.SFPCOMPC),
                ins(tensix.SFPMOV, src=tensix.LReg.ZERO, dest=rd), ins(tensix.SFPENCC, imm=0, mode=2)])
    elif op is SFPUOps.WHERE:
      rd, rc, rt, rf = lno(u), lno(srcs[0]), lno(srcs[1]), lno(srcs[2])
      w.append(ins(tensix.SFPENCC, imm=1, mode=2))
      w.append(ins(tensix.SFPSETCC, src=rc, mode=2))  # true lanes (rc != 0)
      if rd != rt: w.append(ins(tensix.SFPMOV, src=rt, dest=rd))
      w.append(ins(tensix.SFPCOMPC))                # false lanes (rc == 0)
      if rd != rf: w.append(ins(tensix.SFPMOV, src=rf, dest=rd))
      w.append(ins(tensix.SFPENCC, imm=0, mode=2))
    elif op in (SFPUOps.ROUND_F16,SFPUOps.ROUND_BF16):
      w.append(ins(tensix.SFP_STOCH_RND,b=9,src=lno(srcs[0]),dest=lno(u),mode=int(op is SFPUOps.ROUND_BF16)))
    elif op is SFPUOps.CAST_I2F:
      w.append(ins(tensix.SFPCAST, src=lno(srcs[0]), dest=lno(u), mode=3))  # two's complement -> sign-magnitude
      w.append(ins(tensix.SFPCAST, src=lno(u), dest=lno(u), mode=0))        # sign-magnitude -> FP32
    elif op is SFPUOps.CAST_F2I:
      # Shift the explicit 24-bit significand by the unbiased exponent minus 23.
      w.extend([ins(tensix.SFPEXEXP, src=0, dest=1), ins(tensix.SFPEXMAN, src=0, dest=2),
                ins(tensix.SFPIADD, imm=(-23)&0xfff, src=1, dest=3, mode=5), ins(tensix.SFPSHFT, src=3, dest=2),
                ins(tensix.SFPENCC, imm=1, mode=2), ins(tensix.SFPSETCC, src=0, mode=0),
                ins(tensix.SFPIADD, src=tensix.LReg.ZERO, dest=2, mode=6), ins(tensix.SFPENCC, imm=0, mode=2),
                ins(tensix.SFPMOV, src=2, dest=0), ins(tensix.SFPENCC, imm=1, mode=2), ins(tensix.SFPSETCC, src=1, mode=0),
                ins(tensix.SFPMOV, src=tensix.LReg.ZERO, dest=0), ins(tensix.SFPENCC, imm=0, mode=2)])
    elif op in (SFPUOps.THREEFRY_LO, SFPUOps.THREEFRY_HI): emit_threefry2x32(w)
    elif op is SFPUOps.RECIP: _emit_recip(w, 0, 1, 2, 3)
    elif op is SFPUOps.EXP2: _emit_exp2(w, 0, 1, 2, 3, 4, 5, 6, 7)
    elif op is SFPUOps.LOG2: _emit_log2(w, 0, 1, 2, 3, 4, 5, 6)
    elif op is SFPUOps.SQRT:
      w.append(ins(tensix.SFPMOV, src=0, dest=7))
      _emit_rsqrt(w, 0, 6, 1, 2, 3, 4, 5)
      w.append(ins(tensix.SFPMUL, a=0, b=7, c=tensix.LReg.ZERO, dest=0))
    elif op is SFPUOps.SIN: _emit_sin(w, 0, 1, 2, 3, 4, 5, 6)
    elif op in _ROWS4: _emit_rows4(w, _ROWS4[op])
    elif op in ROWBCAST:
      # blackhole-py-archive examples/common/reduce_lanes.ttrv: with L0-L3 equal, SFPTRANSP puts row i of L0 in every row of Li.
      w += [*(ins(tensix.SFPMOV, src=0, dest=r) for r in (1,2,3)), ins(tensix.SFPTRANSP)]
      if (r:=ROWBCAST.index(op)): w.append(ins(tensix.SFPMOV, src=r, dest=0))
    elif op is SFPUOps.ROR: w += [ins(tensix.SFPSHFT2, src=lno(srcs[0]), dest=lno(u), mode=3), ins(tensix.SFPNOP)]
    elif op in _LANES8: _emit_lanes8(w, _LANES8[op])
  return w

# ---- Constant hoisting + generalized SFPLOADMACRO folding + MOP/REPLAY ----


def hoist_sfpu_consts(words:list[UOp]) -> tuple[dict[int, tuple[UOp, ...]], list[UOp]]:
  """Lift loop-invariant SFPLOADI loads out of a repeated SFPU footprint body."""
  loads: dict[int, tuple[UOp, ...]] = {}
  keep, pinned, pred, i = [], 0, False, 0
  while i < len(words):
    w = words[i]
    d = sfpu_effects(w)
    if d is None or d.op in ("SFPPUSHC", "SFPPOPC", "SFPCOMPC", "SFPLOADMACRO"): return {}, words
    code = w.body.arg.code
    if code.op is tensix.TensixOp.SFPENCC:
      if code.field("mode") != 2: return {}, words
      pred = bool(code.field("imm") & 1)
    if code.op is tensix.TensixOp.SFPLOADI and not pred:
      reg, mode = code.field("lreg"), code.field("mode")
      nxt = words[i + 1] if i + 1 < len(words) else None
      if (mode == tensix.LoadImm.UPPER and nxt is not None and nxt.body.arg.code.op is tensix.TensixOp.SFPLOADI and
          nxt.body.arg.code.field("lreg") == reg and nxt.body.arg.code.field("mode") == tensix.LoadImm.LOWER):
        grp: tuple[UOp, ...] = (w, nxt)
      elif mode in (tensix.LoadImm.UPPER, tensix.LoadImm.LOWER): grp = ()
      else: grp = (w,)
      if grp and not (pinned >> reg & 1) and loads.get(reg, grp) == grp:
        loads[reg] = grp; keep.append((reg, grp)); i += len(grp); continue
    pinned |= (d.reads & ~sum(1 << r for r in loads)) | d.writes
    keep.append((None, (w,))); i += 1
  ok = {r: g for r, g in loads.items() if not (pinned >> r & 1)}
  return ok, [x for r, grp in keep if r not in ok for x in grp]

def fold_loadmacro(words:list[UOp]) -> tuple[list[UOp], dict[int, UOp], dict[int, int], int, int]:
  """Fold `SFPLOAD -> [MAD/ADD/MUL] -> SFPSTORE` chains into 1-cycle SFPLOADMACRO instructions."""
  out: list[UOp] = []
  tmpls: dict[UOp, int] = {}
  macros: dict[int, int] = {}
  uses_load, max_delay, slot, i, n = 0, 0, 0, 0, len(words)
  while i < n:
    d0 = words[i].body.arg.code
    d1 = words[i + 1].body.arg.code if i + 1 < n else None
    folded = False
    if (d0.op is tensix.TensixOp.SFPLOAD and d0.field("lreg") < 4 and (d0.field("addr") & 1) == 0
        and d1 is not None and d1.op in (tensix.TensixOp.SFPADD, tensix.TensixOp.SFPMUL, tensix.TensixOp.SFPMAD)
        and d1.field("dest") == d0.field("lreg") and d1.field("mode") == 0 and slot < 4):
      x, va, vb, vc = int(d0.field("lreg")), int(d1.field("a")), int(d1.field("b")), int(d1.field("c"))
      if d1.op is tensix.TensixOp.SFPMUL and va == x and vb != x: va, vb = vb, va
      if va != x and (vb == x) != (vc == x):
        d2 = words[i + 2].body.arg.code if i + 2 < n else None
        has_st = (d2 is not None and d2.op is tensix.TensixOp.SFPSTORE
                  and d2.field("lreg") == x and d2.field("addr") == d0.field("addr") and d2.field("format") == d0.field("format"))
        prev = sfpu_effects(words[i - 1]) if i > 0 else None
        other_mask = (1 << va) | (1 << (vc if vb == x else vb))
        prev_haz = prev is not None and prev.lat == 2 and bool(prev.writes & other_mask)
        x_in_vb = int(vb == x)
        tw = modify(words[i+1], a=va, b=0 if x_in_vb else vb, c=0 if not x_in_vb else vc, dest=0, mode=0)
        if has_st and not prev_haz and (len(tmpls) + 1 <= 4):
          t_mad = tmpls.setdefault(tw, len(tmpls))
          mad_byte = (4 + t_mad) | (1 << 6) | (x_in_vb << 7)
          st_byte = 3 | (2 << 3) | (1 << 6)
          seq = (mad_byte << 8) | (st_byte << 24)
          uses_load |= 1 << slot
          max_delay = max(max_delay, 2)
          macros[slot] = seq
          out.append(ins(tensix.SFPLOADMACRO, lreg=(slot << 2) | x, format=d0.field("format"), addr_mod=0, addr=d0.field("addr")))
          slot += 1; i += 3; folded = True
    if not folded: out.append(words[i]); i += 1
  return out, {tidx: tw for tw, tidx in tmpls.items()}, macros, uses_load, max_delay

def loadmacro_setup_words(tmpls:dict[int, UOp], macros:dict[int, int], uses_load:int) -> list[UOp]:
  if not macros: return []
  setup: list[UOp] = []
  for tidx, tw in tmpls.items(): setup.append(modify(tw, dest=12 + tidx))
  for slot, seq in macros.items():
    if seq >> 16:
      setup += [ins(tensix.SFPLOADI, lreg=0, mode=tensix.LoadImm.UPPER, imm=seq >> 16),
                ins(tensix.SFPLOADI, lreg=0, mode=tensix.LoadImm.LOWER, imm=seq & 0xFFFF),
                ins(tensix.SFPCONFIG, imm=0, target=4 + slot, mode=0)]
    else: setup.append(ins(tensix.SFPCONFIG, imm=seq, target=4 + slot, mode=1))
  setup.append(ins(tensix.SFPCONFIG, imm=uses_load << 4, target=8, mode=1))
  setup.append(ins(tensix.SFPNOP))
  return setup

def build_sfpu_program(raw_words:list[UOp], n_footprints:int, step:int=2) -> tuple[list[UOp], list[UOp], int]:
  """Prepare an SFPU footprint body for zero-overhead MOP+REPLAY execution.
  Returns `(prologue_words, replay_body_with_incrwc, epilogue_nops)`.
  When `len(replay_body) <= 32`, TRISC1 records it into REPLAY once and runs all `n_footprints` via ONE `MOP(template=1)`."""
  consts, core = hoist_sfpu_consts(raw_words)
  folded, tmpls, macros, uses_load, max_delay = fold_loadmacro(core)
  try: body = fix_sfpu_hazards(folded, macros=macros or None, is_loop=(n_footprints > 1))
  except SfpuError:
    tmpls, macros, uses_load, max_delay = {}, {}, 0, 0
    body = fix_sfpu_hazards(core, is_loop=(n_footprints > 1))
  setup = loadmacro_setup_words(tmpls, macros, uses_load)
  for _, g in sorted(consts.items()): setup.extend(g)
  if setup: setup = fix_sfpu_hazards(setup)
  epilogue = (4 + max_delay) if macros else 0
  return setup, body + [ins(tensix.INCRWC, dst=step)], epilogue
