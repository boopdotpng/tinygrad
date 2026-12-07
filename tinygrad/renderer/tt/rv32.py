# flake8: noqa: E702
"""RV32IM + inline Tensix ISARenderer backed by tinygrad's LinearScanRegallocContext."""
from __future__ import annotations
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import Target, flatten
from tinygrad.uop import FastEnum, Ops, auto
from tinygrad.uop.ops import PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.renderer.x86 import ISARenderer, LinearContext, regs, rdef, vdef, vreg, reg_req
from tinygrad.renderer.tt.isa import TensixInsn
from tinygrad.runtime.autogen.tt import hw, rv32, tensix

# RV32 ABI on Tenstorrent worker cores (blackhole-py tinybh/fw/worker.c):
#   entry: a0 (x10) = kernargs pointer (16 x u64); sp (x2) = firmware stack (restored by firmware on return)
#   s0 (x8): pinned kernargs pointer; gp (x3): pinned CTRL_BASE + 0x800 (1-insn lw/sw for CB rings); tp (x4): INSTRN_BUF
#   t0..t2 (x5..x7): emitter scratch (never allocated); KAPI calls clobber ra (x1), t0..t2, a0..a7 and keep s0..s11, t3..t6
_NAMES = ("zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1",
          *(f"a{i}" for i in range(8)), *(f"s{i}" for i in range(2, 12)), *(f"t{i}" for i in range(3, 7)))
GPR = tuple(UOp.placeholder((1,), dtypes.uint32, i, AddrSpace.REG, name=n) for i, n in enumerate(_NAMES))
ZERO, RA, SP, GP, TP, T0, T1, T2, S0, S1 = GPR[:10]
A0, A1, A2, A3, A4, A5, A6, A7 = GPR[10:18]
S2, S3, S4, S5, S6, S7, S8, S9, S10, S11 = GPR[18:28]
T3, T4, T5, T6 = GPR[28:32]
# Prefer KAPI-preserved registers (s1..s11, t3..t6) before caller-saved (a0..a7) so values survive KAPI calls without spilling
ALLOC_GPR = (S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, T3, T4, T5, T6, A0, A1, A2, A3, A4, A5, A6, A7)
KAPI_CLOBBERS = (RA, A0, A1, A2, A3, A4, A5, A6, A7)
_PHYS = frozenset(GPR)
GP_BASE = hw.CTRL_BASE + 0x800

class RVOps(FastEnum):
  def __reduce_ex__(self, protocol): return getattr, (type(self), self.name)
  LABEL = auto(); LI = auto(); MOV = auto()
  ADD = auto(); ADDI = auto(); SUB = auto(); MUL = auto(); DIV = auto(); DIVU = auto(); REM = auto(); REMU = auto()
  AND = auto(); ANDI = auto(); OR = auto(); ORI = auto(); XOR = auto(); XORI = auto()
  SLL = auto(); SLLI = auto(); SRL = auto(); SRLI = auto(); SRA = auto(); SRAI = auto()
  SLT = auto(); SLTI = auto(); SLTU = auto(); SLTIU = auto()
  LB = auto(); LBU = auto(); LH = auto(); LHU = auto(); SB = auto(); SH = auto()
  LW = auto(); SW = auto(); LW_ABS = auto(); SW_ABS = auto()
  BEQ = auto(); BNE = auto(); BLT = auto(); BGE = auto(); BLTU = auto(); BGEU = auto(); J = auto()
  FENCE = auto(); CALL_KAPI = auto(); TT_PUSH_REG = auto()

_LOADS = {RVOps.LB: rv32.lb, RVOps.LBU: rv32.lbu, RVOps.LH: rv32.lh, RVOps.LHU: rv32.lhu, RVOps.LW: rv32.lw}
_STORES = {RVOps.SB: rv32.sb, RVOps.SH: rv32.sh, RVOps.SW: rv32.sw}
_IMM_OPS = {*_LOADS, *_STORES,RVOps.LI, RVOps.ADDI, RVOps.ANDI, RVOps.ORI, RVOps.XORI, RVOps.SLLI, RVOps.SRLI, RVOps.SRAI,
            RVOps.SLTI, RVOps.SLTIU, RVOps.LW, RVOps.SW, RVOps.LW_ABS, RVOps.SW_ABS}
_BRANCH_OPS = {RVOps.BEQ: rv32.beq, RVOps.BNE: rv32.bne, RVOps.BLT: rv32.blt, RVOps.BGE: rv32.bge,
               RVOps.BLTU: rv32.bltu, RVOps.BGEU: rv32.bgeu}
_INV_BRANCH = {rv32.beq: rv32.bne, rv32.bne: rv32.beq, rv32.blt: rv32.bge, rv32.bge: rv32.blt,
               rv32.bltu: rv32.bgeu, rv32.bgeu: rv32.bltu}
_R_ENC = {RVOps.ADD: rv32.add, RVOps.SUB: rv32.sub, RVOps.MUL: rv32.mul, RVOps.DIV: rv32.div, RVOps.DIVU: rv32.divu,
          RVOps.REM: rv32.rem, RVOps.REMU: rv32.remu, RVOps.AND: rv32.and_, RVOps.OR: rv32.or_, RVOps.XOR: rv32.xor,
          RVOps.SLL: rv32.sll, RVOps.SRL: rv32.srl, RVOps.SRA: rv32.sra, RVOps.SLT: rv32.slt, RVOps.SLTU: rv32.sltu}
_I_ENC = {RVOps.ADDI: rv32.addi, RVOps.ANDI: rv32.andi, RVOps.ORI: rv32.ori, RVOps.XORI: rv32.xori,
          RVOps.SLTI: rv32.slti, RVOps.SLTIU: rv32.sltiu}
_SH_ENC = {RVOps.SLLI: rv32.slli, RVOps.SRLI: rv32.srli, RVOps.SRAI: rv32.srai}

def _strip_cast(x:UOp) -> UOp:
  while x.op in (Ops.CAST, Ops.AFTER): x = x.src[0]
  return x
def _is_imm(x:UOp) -> bool: return _strip_cast(x).op is Ops.CONST
def _imm_val(x:UOp) -> int: return int(_strip_cast(x).arg)
def _fits12(v:int) -> bool: return -2048 <= v <= 2047
def _cc(v:int) -> UOp: return UOp.cconst(v, dtypes.int32)
def _pin(x:UOp, r:UOp) -> UOp:
  dt = dtypes.int32 if x.dtype in dtypes.weaks else x.dtype
  return UOp.ins(RVOps.MOV, (x,), dt, reg_req(dt, (r,)))
def _label(x:UOp) -> UOp: return UOp.ins(RVOps.LABEL, (x,), dtypes.void)

def rv_li_words(rd:int, val:int) -> list[int]:
  """Load arbitrary 32-bit integer into `rd` in 1-2 RV32 instructions."""
  v = val & 0xFFFFFFFF
  sv = v - 0x100000000 if v >= 0x80000000 else v
  if -2048 <= sv <= 2047: return [int(rv32.addi(rd=rd, rs1=0, imm=sv))]
  hi = ((v + 0x800) >> 12) & 0xFFFFF
  lo = (v & 0xFFF) - (0x1000 if v & 0x800 else 0)
  out = [int(rv32.lui(rd=rd, imm=hi))]
  if lo: out.append(int(rv32.addi(rd=rd, rs1=rd, imm=lo)))
  return out

def _split_addr(addr:int) -> tuple[int, int]:
  v = addr & 0xFFFFFFFF
  hi = ((v + 0x800) >> 12) & 0xFFFFF
  lo = (v & 0xFFF) - (0x1000 if v & 0x800 else 0)
  return hi, lo

def _emit_mem_abs(op, reg:int, addr:int, tmp:int=5) -> list[int]:
  # Fast paths: zero-page [0, 2048) via x0, hot control window [CTRL_BASE, CTRL_BASE+4096) via gp
  if 0 <= addr < 2048: return [int(op(rs1=0, imm=addr, **({"rd": reg} if op is rv32.lw else {"rs2": reg})))]
  if hw.CTRL_BASE <= addr < hw.CTRL_BASE + 0x1000:
    return [int(op(rs1=3, imm=addr - GP_BASE, **({"rd": reg} if op is rv32.lw else {"rs2": reg})))]
  hi, lo = _split_addr(addr)
  return [int(rv32.lui(rd=tmp, imm=hi)), int(op(rs1=tmp, imm=lo, **({"rd": reg} if op is rv32.lw else {"rs2": reg})))]

def _mov_imm(s:UOp) -> UOp:
  if s.op is Ops.AFTER: return s.replace(src=(_mov_imm(s.src[0]),) + s.src[1:])
  if _is_imm(s):
    v = _imm_val(s)
    return ZERO if v == 0 else UOp.ins(RVOps.LI, (_cc(v),), dtypes.int32)
  return s

def _label_key(u:UOp):
  # regalloc rewrites a RANGE's runtime bound (e.g. a Variable) in some uses only, so name a loop by its axis, not its UOp
  if u.op is Ops.RANGE: return ("range", u.arg)
  if u.op is Ops.CALL and u.body.arg.code is RVOps.LABEL: return ("label", _label_key(u.src_without_body[0]))
  return u

def _real_srcs(x:UOp) -> tuple[UOp, ...]: return tuple(s for s in x.src_without_body if s.op is not Ops.NOOP)

def _load_consts(x:UOp) -> UOp|None:
  op, all_srcs = x.body.arg.code, x.src_without_body
  if op in (RVOps.LABEL, RVOps.FENCE, RVOps.J): return None
  real = [i for i, s in enumerate(all_srcs) if s.op is not Ops.NOOP]
  if op is RVOps.CALL_KAPI:
    nsrc = tuple(_mov_imm(s) if (i in real and i != real[0]) else s for i, s in enumerate(all_srcs))
    return x.replace(src=(x.body,) + nsrc) if nsrc != all_srcs else None
  keep = {real[-1]} if op in _IMM_OPS else ({real[0]} if op in _BRANCH_OPS else set())
  nsrc = tuple(s if (i not in real or i in keep) else _mov_imm(s) for i, s in enumerate(all_srcs))
  return x.replace(src=(x.body,) + nsrc) if nsrc != all_srcs else None

def _isel_special(grid_2d:bool, s:UOp) -> UOp:
  if s.arg == "gidx0": addr = hw.CORE_X if grid_2d else hw.CORE_ID
  elif s.arg == "gidx1": addr = hw.CORE_Y
  else: raise NotImplementedError(f"unsupported TT SPECIAL {s.arg}")
  return UOp.ins(RVOps.LW_ABS, (_cc(addr),), dtypes.int32)

_INTS = dtypes.ints + (dtypes.weakint,)
_SINTS = dtypes.sints + (dtypes.weakint,)

def _bin_imm(a:UOp, c:UOp, rop:RVOps, iop:RVOps, sh:bool=False) -> UOp:
  v = _imm_val(c)
  dt = dtypes.int32 if a.dtype in dtypes.weaks else a.dtype
  if sh: return UOp.ins(iop, (a, _cc(v & 31)), dt)
  if _fits12(v): return UOp.ins(iop, (a, _cc(v)), dt)
  return UOp.ins(rop, (a, _mov_imm(c)), dt)

def _dt(a:UOp) -> DType: return dtypes.int32 if a.dtype in dtypes.weaks else a.dtype

_RV32_ISEL = PatternMatcher([
  (UPat(Ops.GETADDR, src=(UPat(Ops.BUFFER, name="buf"),)), lambda buf: UOp.ins(RVOps.LI, (_cc(buf.arg.slot),), dtypes.int32)
   if buf.addrspace is AddrSpace.LOCAL else None),
  (UPat(Ops.SPECIAL, name="s"), lambda ctx, s: _isel_special(ctx, s)),
  # runtime scalar (Variable) args: kernargs[slot] is a little-endian u64 at s0 + 8*slot, the low word holds the 32-bit value
  (UPat(Ops.PARAM, name="p"), lambda p: UOp.ins(RVOps.LW, (S0, _cc(8 * p.arg.slot)), _dt(p))
   if p.addrspace is AddrSpace.ALU and p.dtype.itemsize <= 4 else None),
  (UPat(Ops.CAST, dtypes.bool, (UPat.var("a"),)), lambda a: UOp.ins(RVOps.SLTU, (ZERO, a), dtypes.bool)),
  (UPat(Ops.CAST, dtypes.ints, (UPat.var("a"),), name="x"), lambda a,x:
   UOp.ins(RVOps.SRAI if x.dtype in dtypes.sints else RVOps.SRLI,
           (UOp.ins(RVOps.SLLI, (a, _cc(32-x.dtype.bitsize)), x.dtype), _cc(32-x.dtype.bitsize)), x.dtype)
   if x.dtype.itemsize < 4 and not _is_imm(x) else None),
  # RV32 arithmetic produces a full register. Normalize a narrow result before any
  # signed comparison or widening cast can observe its high bits.
  (UPat((Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.SHL, Ops.TRUNCDIV), (dtypes.int8, dtypes.uint8, dtypes.int16, dtypes.uint16), name="x"),
   lambda x: x.src[0].cast(wide:=dtypes.int32 if x.dtype in dtypes.sints else dtypes.uint32)
              .alu(x.op, *(s.cast(wide) for s in x.src[1:])).cast(x.dtype)),
  # arithmetic & bitwise with immediates
  (UPat.var("a", _INTS) + UPat.var("c"), lambda a, c: _bin_imm(a, c, RVOps.ADD, RVOps.ADDI) if _is_imm(c) else None),
  (UPat(Ops.SUB, _INTS, (UPat.var("a"), UPat.var("c"))),
   lambda a, c: _bin_imm(a, _cc(-_imm_val(c)), RVOps.ADD, RVOps.ADDI) if _is_imm(c) and _fits12(-_imm_val(c)) else None),
  (UPat.var("a", _INTS+(dtypes.bool,)) & UPat.var("c"), lambda a, c: _bin_imm(a, c, RVOps.AND, RVOps.ANDI) if _is_imm(c) else None),
  (UPat.var("a", _INTS+(dtypes.bool,)) | UPat.var("c"), lambda a, c: _bin_imm(a, c, RVOps.OR, RVOps.ORI) if _is_imm(c) else None),
  (UPat.var("a", _INTS+(dtypes.bool,)) ^ UPat.var("c"), lambda a, c: _bin_imm(a, c, RVOps.XOR, RVOps.XORI) if _is_imm(c) else None),
  (UPat.var("a", _INTS) << UPat.var("c"), lambda a, c: _bin_imm(a, c, RVOps.SLL, RVOps.SLLI, sh=True) if _is_imm(c) else None),
  (UPat.var("a", dtypes.uints) >> UPat.var("c"), lambda a, c: _bin_imm(a, c, RVOps.SRL, RVOps.SRLI, sh=True) if _is_imm(c) else None),
  (UPat.var("a", _SINTS) >> UPat.var("c"), lambda a, c: _bin_imm(a, c, RVOps.SRA, RVOps.SRAI, sh=True) if _is_imm(c) else None),
  # register-register ALU
  (UPat.var("a", _INTS) + UPat.var("b"), lambda a, b: UOp.ins(RVOps.ADD, (a, b), _dt(a))),
  (UPat(Ops.SUB, _INTS, (UPat.var("a"), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.SUB, (a, b), _dt(a))),
  (UPat.var("a", _INTS) * UPat.var("b"), lambda a, b: UOp.ins(RVOps.MUL, (a, b), _dt(a))),
  (UPat(Ops.TRUNCDIV, dtypes.uints, (UPat.var("a"), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.DIVU, (a, b), _dt(a))),
  (UPat(Ops.TRUNCDIV, _SINTS, (UPat.var("a"), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.DIV, (a, b), _dt(a))),
  (UPat(Ops.TRUNCMOD, dtypes.uints, (UPat.var("a"), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.REMU, (a, b), _dt(a))),
  (UPat(Ops.TRUNCMOD, _SINTS, (UPat.var("a"), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.REM, (a, b), _dt(a))),
  (UPat.var("a", _INTS+(dtypes.bool,)) & UPat.var("b"), lambda a, b: UOp.ins(RVOps.AND, (a, b), _dt(a))),
  (UPat.var("a", _INTS+(dtypes.bool,)) | UPat.var("b"), lambda a, b: UOp.ins(RVOps.OR, (a, b), _dt(a))),
  (UPat.var("a", _INTS+(dtypes.bool,)) ^ UPat.var("b"), lambda a, b: UOp.ins(RVOps.XOR, (a, b), _dt(a))),
  (UPat.var("a", _INTS) << UPat.var("b"), lambda a, b: UOp.ins(RVOps.SLL, (a, b), _dt(a))),
  (UPat.var("a", dtypes.uints) >> UPat.var("b"), lambda a, b: UOp.ins(RVOps.SRL, (a, b), _dt(a))),
  (UPat.var("a", _SINTS) >> UPat.var("b"), lambda a, b: UOp.ins(RVOps.SRA, (a, b), _dt(a))),
  # comparisons -> 0 / 1
  (UPat(Ops.CMPLT, src=(UPat.var("a", dtypes.uints), UPat.var("c"))), lambda a, c: _bin_imm(a, c, RVOps.SLTU, RVOps.SLTIU) if _is_imm(c) else None),
  (UPat(Ops.CMPLT, src=(UPat.var("a", _SINTS), UPat.var("c"))), lambda a, c: _bin_imm(a, c, RVOps.SLT, RVOps.SLTI) if _is_imm(c) else None),
  (UPat(Ops.CMPLT, src=(UPat.var("a", dtypes.uints+(dtypes.bool,)), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.SLTU, (a, b), dtypes.bool)),
  (UPat(Ops.CMPLT, src=(UPat.var("a", _SINTS), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.SLT, (a, b), dtypes.bool)),
  (UPat(Ops.CMPNE, src=(UPat.var("a"), UPat.var("b"))), lambda a, b:
   UOp.ins(RVOps.SLTU, (ZERO, UOp.ins(RVOps.XOR, (a, b), dtypes.int32)), dtypes.bool)),
  (UPat(Ops.CMPEQ, src=(UPat.var("a"), UPat.var("b"))), lambda a, b:
   UOp.ins(RVOps.SLTIU, (UOp.ins(RVOps.XOR, (a, b), dtypes.int32), _cc(1)), dtypes.bool)),
  # scalar WHERE(cond, t, f): f ^ ((t ^ f) & -cond) (branchless RV32)
  (UPat.var("m", dtypes.bool).where(UPat.var("t"), UPat.var("f")), lambda m, t, f:
   UOp.ins(RVOps.XOR, (f, UOp.ins(RVOps.AND, (UOp.ins(RVOps.XOR, (t, f), _dt(t)), UOp.ins(RVOps.SUB, (ZERO, m), dtypes.int32)), _dt(t))), _dt(t))),
  # unary NEG / MAX
  (UPat(Ops.NEG, _INTS, src=(UPat.var("a"),)), lambda a: UOp.ins(RVOps.SUB, (ZERO, a), _dt(a))),
  (UPat(Ops.MAX, _INTS, src=(UPat.var("a"), UPat.var("b"))), lambda a, b: (a < b).where(b, a)),
  # ensure non-immediate operands are in registers
  (UPat(Ops.CALL, name="x"), _load_consts),
])

class RV32LinearContext(LinearContext):
  def assign_spill_slot(self, r:UOp) -> int:
    off = self.stack_size
    self.stack_size += 4
    return off

  def insert_linearized(self, uops:list[UOp]) -> list[UOp]:
    before: list[UOp] = []
    used = {rdef(u, self.ren) for u in uops} | {r for u in uops for s in u.src_without_body if (r:=self.ren.physical_reg(s)) is not None}
    uses_gp = any(u.op is Ops.CALL and u.body.arg.code in (RVOps.LW_ABS, RVOps.SW_ABS) and
                  hw.CTRL_BASE <= _imm_val(_real_srcs(u)[-1]) < hw.CTRL_BASE + 0x1000 for u in uops)
    uses_tp = any(u.op is Ops.CALL and u.body.arg.code is RVOps.TT_PUSH_REG for u in uops)
    if S0 in used: before.append(UOp.ins(RVOps.MOV, (A0,), dtypes.uint32, S0))
    if self.stack_size > 0:
      # The allocator assigns a fresh word to each spilled virtual register. Reuse those words
      # after the final fill, keeping a value live through backedges that may read it again.
      access = {i:_imm_val(u.src_without_body[-1]) for i,u in enumerate(uops)
                if u.op is Ops.CALL and u.body.arg.code in (RVOps.LW,RVOps.SW) and u.src_without_body[0] is SP}
      intervals:dict[int,list[int]] = {}
      for i,slot in access.items(): intervals.setdefault(slot,[i,i])[1] = i
      starts = {r:i for i,r in enumerate(uops) if r.op is Ops.RANGE}
      for i,u in enumerate(uops):
        if u.op in (Ops.END,Ops.BACKEDGE):
          for lr in intervals.values():
            if lr[0] < starts[u.src[1]] <= lr[1] < i: lr[1] = i
      ends:list[int] = []
      offsets:dict[int,int] = {}
      for slot,(first,last) in intervals.items():
        pos = next((j for j,end in enumerate(ends) if end < first),len(ends))
        if pos == len(ends): ends.append(last)
        else: ends[pos] = last
        offsets[slot] = pos*4
      for i,slot in access.items():
        u = uops[i]
        uops[i] = u.replace(src=(*u.src[:-1],_cc(offsets[slot])))
      sz = (4*len(ends) + 15) & ~15
      before.append(UOp.ins(RVOps.ADDI, (SP, _cc(-sz)), dtypes.uint32, SP))
    if uses_gp or GP in used: before.append(UOp.ins(RVOps.LI, (_cc(GP_BASE),), dtypes.uint32, GP))
    if uses_tp or TP in used: before.append(UOp.ins(RVOps.LI, (_cc(hw.INSTRN_BUF),), dtypes.uint32, TP))
    return before + uops

def _alloc_vregs(ctx:LinearContext, x:UOp) -> tuple[UOp, list[UOp]]:
  op = x.body.arg.code
  if op is RVOps.CALL_KAPI:
    # Emit argument pins right before the call (never hoisted out of loops) and declare KAPI clobbers
    all_srcs = x.src_without_body
    real = [s for s in all_srcs if s.op is not Ops.NOOP]
    deps = tuple(s for s in all_srcs if s.op is Ops.NOOP)
    pins = [UOp.ins(RVOps.MOV, (s,), dtypes.uint32, *vreg(next(ctx.vregs), dtypes.uint32, (GPR[10 + i],))) for i, s in enumerate(real[1:])]
    clobs = flatten(vreg(next(ctx.vregs), dtypes.uint32, (r,)) for r in KAPI_CLOBBERS)
    ret = UOp.ins(op, (real[0],) + tuple(pins) + deps, dtypes.void, *clobs)
    return ret, pins + [ret]
  defs = list(regs(x, ctx.ren))
  dt = dtypes.int32 if x.dtype in dtypes.weaks else x.dtype
  if x.dtype is not dtypes.void:
    constraints = tuple(r.src[0] if r.op is Ops.CAST else r for r in defs)
    if constraints and constraints[0].op is Ops.STACK: defs = flatten(vreg(next(ctx.vregs), dt, r.src) for r in constraints)
    elif vdef(x, ctx.ren) is None: defs = list(vreg(next(ctx.vregs), dt, ALLOC_GPR))
  ret = UOp.ins(op, x.src_without_body, dt, *defs)
  return ret, [ret]

def _lower_range(ctx:LinearContext, x:UOp) -> tuple[UOp, list[UOp]]:
  if x.dtype is dtypes.void: return x, [x, _label(x)]
  dt = dtypes.int32 if x.dtype in dtypes.weaks else x.dtype
  bound = _mov_imm(x.src[0].without_after)
  idx = UOp.ins(RVOps.LI, (_cc(0),), dt, *vreg(next(ctx.vregs), dt, ALLOC_GPR))
  # If bound was an imm converted to LI, allocate its vreg too
  bound_ins: list[UOp] = []
  if bound.op is Ops.CALL and vdef(bound, ctx.ren) is None:
    bound = UOp.ins(bound.body.arg.code, bound.src_without_body, bound.dtype, *vreg(next(ctx.vregs), bound.dtype, ALLOC_GPR))
    bound_ins.append(bound)
  start = _label(x)
  return idx.after(x), bound_ins + [idx, x, start, UOp.ins(RVOps.BGE, (start, idx, bound), dtypes.void)]

def _lower_end(ctx:LinearContext, x:UOp, c:UOp) -> tuple[UOp, list[UOp]]:
  inc = UOp.ins(RVOps.ADDI, (c, _cc(1)), c.dtype, *regs(c.src[0], ctx.ren))
  return (end:=x.replace(src=(x.src[0], c.src[1]))), [inc, end]

def _lower_if(ctx:LinearContext, x:UOp) -> tuple[UOp, list[UOp]]:
  cond = _mov_imm(x.src[0].without_after)
  ins: list[UOp] = []
  if cond.op is Ops.CALL and vdef(cond, ctx.ren) is None:
    cond = UOp.ins(cond.body.arg.code, cond.src_without_body, cond.dtype, *vreg(next(ctx.vregs), cond.dtype, ALLOC_GPR))
    ins.append(cond)
  return x, ins + [UOp.ins(RVOps.BEQ, (x, cond, ZERO), dtypes.void)]

_PRE_REGALLOC = PatternMatcher([
  (UPat().backedge(UPat(), UPat.var("m"), name="x"), lambda x,m: (x, [UOp.ins(RVOps.BNE, (x.src[1], m, ZERO), dtypes.void)])),
  (UPat(Ops.CALL, name="x"), _alloc_vregs),
  (UPat(Ops.RANGE, name="x"), _lower_range),
  (UPat(Ops.END, src=(UPat(), UPat(Ops.AFTER, name="c")), name="x"), _lower_end),
  (UPat(Ops.IF, name="x"), _lower_if),
  (UPat(Ops.ENDIF, name="x"), lambda x: (x, [_label(x.src[0])])),
])

_POST_REGALLOC = PatternMatcher([
  (UPat(Ops.END, name="x"), lambda x: (x, [UOp.ins(RVOps.J, (x.src[1],), dtypes.void), _label(_label(x.src[1]))])),
])

class RV32Renderer(ISARenderer):
  device = "TT"
  has_local = False
  pre_isel_matcher = PatternMatcher([])
  isel_matcher = _RV32_ISEL
  pre_regalloc_matcher = _PRE_REGALLOC
  post_regalloc_matcher = _POST_REGALLOC
  linear_ctx_type = RV32LinearContext

  def physical_reg(self, u:UOp) -> UOp|None:
    if u.op not in (Ops.PARAM, Ops.BUFFER) or u.addrspace is not AddrSpace.REG or u.arg.name is None: return None
    r = UOp.placeholder((1,), dtypes.uint32, u.arg.slot, AddrSpace.REG, name=u.arg.name)
    return r if r in _PHYS else None

  def regbuf_reg(self, x:UOp) -> tuple[UOp, ...]:
    if (r:=self.physical_reg(x)) is not None: return (r,)
    return vreg(x.arg.slot, x.dtype, ALLOC_GPR)

  def spill(self, spill_slot:int, x:UOp) -> UOp: return UOp.ins(RVOps.SW, (SP, x, _cc(spill_slot)), dtypes.void)
  def fill(self, spill_slot:int, x:UOp, reg:UOp) -> UOp: return UOp.ins(RVOps.LW, (SP, _cc(spill_slot)), x.dtype, reg)

  def _regno(self, u:UOp) -> int:
    while u.op in (Ops.AFTER, Ops.CAST, Ops.BITCAST): u = u.src[0]
    if u is ZERO: return 0
    if (r:=self.physical_reg(u)) is not None: return r.arg.slot
    if (r:=rdef(u, self)) is not None: return r.arg.slot
    raise RuntimeError(f"unallocated RV32 operand: {u}")

  def prepare_linear(self, lst:list[UOp]) -> list[UOp]:
    from tinygrad.renderer.tt.dst import lower_config
    return lower_config(lst)

  def lower_role(self, sink:UOp, grid_2d:bool) -> list[UOp]:
    selected = graph_rewrite(sink, self.isel_matcher, ctx=grid_2d, name="rv32 isel", bottom_up=True)
    return [u for u in self.linearize(selected) if u.op is Ops.CALL]

  def encode_uops(self, uops:list[UOp]) -> list[int]:
    """Assemble post-regalloc RV32 + inline Tensix UOps to 32-bit machine words with branch relaxation."""
    # Represent each item as either ("label", key), ("br", enc_fn, rs1, rs2, target_key), ("j", target_key), or ("words", list[int])
    items: list[tuple] = []
    for u in uops:
      if u.op is not Ops.CALL: continue
      op, srcs = u.body.arg.code, _real_srcs(u)
      if op is RVOps.LABEL: items.append(("label", _label_key(srcs[0])))
      elif isinstance(op, TensixInsn):
        word = op.encode()
        items.append(("words", [tensix.inline(word)] if u.dtype is dtypes.void else rv_li_words(self._regno(u), word)))
      elif isinstance(op, tensix.Tensix): items.append(("words", [tensix.inline(op)]))
      elif isinstance(op, int) and not isinstance(op, RVOps): items.append(("words", [int(op)]))
      elif op is RVOps.TT_PUSH_REG: items.append(("words", [int(rv32.sw(rs1=4, rs2=self._regno(srcs[0]), imm=0))]))
      elif op is RVOps.FENCE: items.append(("words", [int(rv32.fence())]))
      elif op is RVOps.CALL_KAPI: items.append(("words", [int(rv32.jalr(rd=1, rs1=0, imm=_imm_val(srcs[0])))]))
      elif op is RVOps.LI: items.append(("words", rv_li_words(self._regno(u), _imm_val(srcs[0]))))
      elif op is RVOps.MOV:
        rd, rs1 = self._regno(u), self._regno(srcs[0])
        if rd != rs1: items.append(("words", [int(rv32.addi(rd=rd, rs1=rs1, imm=0))]))
      elif op in _R_ENC: items.append(("words", [int(_R_ENC[op](rd=self._regno(u), rs1=self._regno(srcs[0]), rs2=self._regno(srcs[1])))]))
      elif op is RVOps.ADDI and not _fits12(imm:=_imm_val(srcs[1])):
        items.append(("words",[*rv_li_words(5,imm),rv32.add(rd=self._regno(u),rs1=self._regno(srcs[0]),rs2=5)]))
      elif op in _LOADS|_STORES and not _fits12(imm:=_imm_val(srcs[-1])):
        hi,lo = _split_addr(imm)
        mem = _LOADS[op](rd=self._regno(u),rs1=5,imm=lo) if op in _LOADS else _STORES[op](rs2=self._regno(srcs[1]),rs1=5,imm=lo)
        items.append(("words",[rv32.lui(rd=5,imm=hi),rv32.add(rd=5,rs1=5,rs2=self._regno(srcs[0])),mem]))
      elif op in _I_ENC: items.append(("words", [int(_I_ENC[op](rd=self._regno(u), rs1=self._regno(srcs[0]), imm=_imm_val(srcs[1])))]))
      elif op in _SH_ENC: items.append(("words", [int(_SH_ENC[op](rd=self._regno(u), rs1=self._regno(srcs[0]), shamt=_imm_val(srcs[1])))]))
      elif op in _LOADS: items.append(("words", [int(_LOADS[op](rd=self._regno(u), rs1=self._regno(srcs[0]), imm=_imm_val(srcs[1])))]))
      elif op in _STORES: items.append(("words", [int(_STORES[op](rs1=self._regno(srcs[0]), rs2=self._regno(srcs[1]), imm=_imm_val(srcs[2])))]))
      elif op is RVOps.LW_ABS: items.append(("words", _emit_mem_abs(rv32.lw, self._regno(u), _imm_val(srcs[0]))))
      elif op is RVOps.SW_ABS: items.append(("words", _emit_mem_abs(rv32.sw, self._regno(srcs[0]), _imm_val(srcs[1]))))
      elif op in _BRANCH_OPS: items.append(("br", _BRANCH_OPS[op], self._regno(srcs[1]), self._regno(srcs[2]), _label_key(srcs[0])))
      elif op is RVOps.J: items.append(("j", _label_key(srcs[0])))
      else: raise NotImplementedError(f"RV32 encode {op}")

    # Iterative branch relaxation: start with 1 word per conditional branch, relax to 2 words if offset overflows signed 13-bit
    relaxed: set[int] = set()
    while True:
      pos: dict[UOp, int] = {}
      pc, changed = 0, False
      for idx, it in enumerate(items):
        if it[0] == "label": pos[it[1]] = pc
        elif it[0] == "words": pc += 4 * len(it[1])
        elif it[0] == "j": pc += 4
        elif it[0] == "br": pc += 8 if idx in relaxed else 4
      pc = 0
      for idx, it in enumerate(items):
        if it[0] == "br" and idx not in relaxed:
          off = pos[it[4]] - pc
          if not (-4096 <= off <= 4094): relaxed.add(idx); changed = True
        pc += 0 if it[0] == "label" else 4 * len(it[1]) if it[0] == "words" else 4 if it[0] == "j" else (8 if idx in relaxed else 4)
      if not changed: break

    words: list[int] = []
    for idx, it in enumerate(items):
      pc = 4 * len(words)
      if it[0] == "words": words.extend(it[1])
      elif it[0] == "j": words.append(int(rv32.jal(rd=0, imm=pos[it[1]] - pc)))
      elif it[0] == "br":
        _, fn, rs1, rs2, tgt = it
        off = pos[tgt] - pc
        if idx in relaxed:
          words.append(int(_INV_BRANCH[fn](rs1=rs1, rs2=rs2, imm=8)))
          words.append(int(rv32.jal(rd=0, imm=off - 4)))
        else: words.append(int(fn(rs1=rs1, rs2=rs2, imm=off)))
    return words

def compile_rv32(sink:UOp, grid_2d:bool=False) -> list[int]:
  """Lower one role's UOp sink through isel -> linearize -> LinearScanRegallocContext -> RV32+Tensix machine words."""
  ren = RV32Renderer(Target("TT"))
  return ren.encode_uops(ren.lower_role(sink, grid_2d))
