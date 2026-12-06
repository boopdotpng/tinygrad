# flake8: noqa: E702
# allow semicolons to put multiple fields on one line
from enum import Enum
from functools import partial
from typing import Any, dataclass_transform

# ---- DSL: one Inst subclass per encoding, fields declared as `name: type = bits[hi:lo]` ----

class BitField:
  enum: type[Enum] | None = None
  def __init__(self, hi:int, lo:int): self.hi, self.lo, self.mask = hi, lo, (1 << (hi - lo + 1)) - 1
  def __set_name__(self, owner, name:str): self.name = name
  def encode(self, v:int) -> int:
    if not 0 <= v <= self.mask: raise ValueError(f"{self.name}={v} does not fit {self.hi - self.lo + 1} bits")
    return v << self.lo
  def decode(self, w:int) -> int: return w >> self.lo & self.mask
  def __get__(self, obj, objtype=None):
    if obj is None: return self
    v = self.decode(int(obj))
    try: return self.enum(v) if self.enum is not None else v
    except ValueError: return v

class Imm(BitField):
  # an immediate scattered over (hi, lo, first imm bit) pieces of the word; signed unless it may also be unsigned
  def __init__(self, nbits:int, *pieces:tuple[int, int, int], align:int=1, unsigned:bool=False):
    self.nbits, self.pieces, self.align, self.unsigned = nbits, pieces, align, unsigned
  def encode(self, v:int) -> int:
    if v % self.align or not -(1 << (self.nbits - 1)) <= v < 1 << (self.nbits - (0 if self.unsigned else 1)):
      raise ValueError(f"{self.name}={v} does not fit {'' if self.unsigned else 'signed '}{self.nbits} bits")
    return sum((v >> at & ((1 << (hi - lo + 1)) - 1)) << lo for hi, lo, at in self.pieces)
  def decode(self, w:int) -> int:
    v = sum((w >> lo & ((1 << (hi - lo + 1)) - 1)) << at for hi, lo, at in self.pieces)
    return v if self.unsigned or not v >> (self.nbits - 1) else v - (1 << self.nbits)

def scatter(nbits:int, *pieces:tuple[int, int, int], align:int=1, unsigned:bool=False) -> Any:
  return Imm(nbits, *pieces, align=align, unsigned=unsigned)

class _Bits:
  def __getitem__(self, k:slice | int) -> Any: return BitField(k.start, k.stop) if isinstance(k, slice) else BitField(k, k)
bits = _Bits()

@dataclass_transform()
class Inst(int):
  _fields: tuple[BitField, ...] = ()
  _hidden: tuple[str, ...] = ()
  def __init_subclass__(cls):
    own = [f for f in cls.__dict__.values() if isinstance(f, BitField)]
    for f in own:
      t = cls.__annotations__.get(f.name)
      f.enum = next((a for a in getattr(t, "__args__", (t,)) if isinstance(a, type) and issubclass(a, Enum)), None)
    cls._fields = cls._fields + tuple(own)
  def __new__(cls, *args, **kwargs):
    names = [f.name for f in cls._fields]
    if len(args) > len(names): raise TypeError(f"{cls.__name__} takes at most {len(names)} fields")
    vals = dict(zip(names, args))
    for k, v in kwargs.items():
      if k not in names or k in vals: raise TypeError(f"{cls.__name__}: unexpected or repeated field {k!r}")
      vals[k] = v
    return super().__new__(cls, sum(f.encode(int(vals.get(f.name, 0))) for f in cls._fields))
  def __getnewargs__(self): return tuple(getattr(self, f.name) for f in self._fields)
  def replace(self, **kwargs): return type(self)(**{f.name: getattr(self, f.name) for f in self._fields} | kwargs)
  def fields(self) -> dict[str, Any]: return {f.name: getattr(self, f.name) for f in self._fields}
  def __repr__(self):
    args = ", ".join(f"{k}={v.name if isinstance(v, Enum) and v.name else v}" for k, v in self.fields().items() if v and k not in self._hidden)
    return f"{self.name}({args})"
  @property
  def name(self) -> str: return type(self).__name__

# ---- RISC-V: RV32IM ----

class RV(Inst):
  _hidden = ("opcode", "funct3", "funct7")
  @property
  def name(self) -> str:
    return next(n for n, f in RV32.items() if f.func is type(self) and all(getattr(self, k) == v for k, v in f.keywords.items()))

class R(RV):
  rd: int = bits[11:7]; rs1: int = bits[19:15]; rs2: int = bits[24:20]
  opcode: int = bits[6:0]; funct3: int = bits[14:12]; funct7: int = bits[31:25]
class I(RV):
  rd: int = bits[11:7]; rs1: int = bits[19:15]; imm: int = scatter(12, (31, 20, 0))
  opcode: int = bits[6:0]; funct3: int = bits[14:12]
class Shift(RV):
  rd: int = bits[11:7]; rs1: int = bits[19:15]; shamt: int = bits[24:20]
  opcode: int = bits[6:0]; funct3: int = bits[14:12]; funct7: int = bits[31:25]
class S(RV):
  rs1: int = bits[19:15]; rs2: int = bits[24:20]; imm: int = scatter(12, (31, 25, 5), (11, 7, 0))
  opcode: int = bits[6:0]; funct3: int = bits[14:12]
class B(RV):
  rs1: int = bits[19:15]; rs2: int = bits[24:20]; imm: int = scatter(13, (31, 31, 12), (30, 25, 5), (11, 8, 1), (7, 7, 11), align=2)
  opcode: int = bits[6:0]; funct3: int = bits[14:12]
class U(RV):
  rd: int = bits[11:7]; imm: int = scatter(20, (31, 12, 0), unsigned=True)
  opcode: int = bits[6:0]
class J(RV):
  rd: int = bits[11:7]; imm: int = scatter(21, (31, 31, 20), (30, 21, 1), (20, 20, 11), (19, 12, 12), align=2)
  opcode: int = bits[6:0]

lui, auipc = partial(U, opcode=0x37), partial(U, opcode=0x17)
jal, jalr = partial(J, opcode=0x6F), partial(I, opcode=0x67, funct3=0)
beq, bne = partial(B, opcode=0x63, funct3=0), partial(B, opcode=0x63, funct3=1)
blt, bge = partial(B, opcode=0x63, funct3=4), partial(B, opcode=0x63, funct3=5)
bltu, bgeu = partial(B, opcode=0x63, funct3=6), partial(B, opcode=0x63, funct3=7)
lb, lh, lw = partial(I, opcode=0x03, funct3=0), partial(I, opcode=0x03, funct3=1), partial(I, opcode=0x03, funct3=2)
lbu, lhu = partial(I, opcode=0x03, funct3=4), partial(I, opcode=0x03, funct3=5)
sb, sh, sw = partial(S, opcode=0x23, funct3=0), partial(S, opcode=0x23, funct3=1), partial(S, opcode=0x23, funct3=2)
addi, slti, sltiu = partial(I, opcode=0x13, funct3=0), partial(I, opcode=0x13, funct3=2), partial(I, opcode=0x13, funct3=3)
xori, ori, andi = partial(I, opcode=0x13, funct3=4), partial(I, opcode=0x13, funct3=6), partial(I, opcode=0x13, funct3=7)
slli, srli = partial(Shift, opcode=0x13, funct3=1, funct7=0), partial(Shift, opcode=0x13, funct3=5, funct7=0)
srai = partial(Shift, opcode=0x13, funct3=5, funct7=0x20)
add, sub = partial(R, opcode=0x33, funct3=0, funct7=0), partial(R, opcode=0x33, funct3=0, funct7=0x20)
sll, slt = partial(R, opcode=0x33, funct3=1, funct7=0), partial(R, opcode=0x33, funct3=2, funct7=0)
sltu, xor = partial(R, opcode=0x33, funct3=3, funct7=0), partial(R, opcode=0x33, funct3=4, funct7=0)
srl, sra = partial(R, opcode=0x33, funct3=5, funct7=0), partial(R, opcode=0x33, funct3=5, funct7=0x20)
or_, and_ = partial(R, opcode=0x33, funct3=6, funct7=0), partial(R, opcode=0x33, funct3=7, funct7=0)
mul, mulh = partial(R, opcode=0x33, funct3=0, funct7=1), partial(R, opcode=0x33, funct3=1, funct7=1)
mulhsu, mulhu = partial(R, opcode=0x33, funct3=2, funct7=1), partial(R, opcode=0x33, funct3=3, funct7=1)
div, divu = partial(R, opcode=0x33, funct3=4, funct7=1), partial(R, opcode=0x33, funct3=5, funct7=1)
rem, remu = partial(R, opcode=0x33, funct3=6, funct7=1), partial(R, opcode=0x33, funct3=7, funct7=1)
fence = partial(I, opcode=0x0F, funct3=0, imm=0xFF)  # imm = pred << 4 | succ, default iorw,iorw
amoadd, amoswap = partial(R, opcode=0x2F, funct3=2, funct7=0), partial(R, opcode=0x2F, funct3=2, funct7=4)  # .w, local L1 only

RV32 = {n.rstrip("_"): f for n, f in dict(globals()).items() if isinstance(f, partial) and isinstance(f.func, type) and issubclass(f.func, RV)}
