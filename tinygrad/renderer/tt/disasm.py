"""Annotated per-role disassembler for packed TT programs (see pack_program): RV32IM with inline Tensix words.

The annotations come from the firmware's worker L1 layout and kernel API (autogen/tt/hw.py), the Tensix field encodings
(autogen/tt/tensix.py) and the Tensix config register map (autogen/tt/cfg.py). It is a reader, never used to compile."""
from __future__ import annotations
import struct
from dataclasses import dataclass, field, fields as dc_fields, is_dataclass
from enum import Enum, IntFlag
from tinygrad.runtime.autogen.tt import hw, rv32, tensix, cfg

ROLES = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")
PROG_HDR = 64
CODE_SLOT_BYTES = 0x2000                          # blackhole-py fw hw.h: two code slots right below CTRL_BASE
CODE_SLOT_BASE = hw.CTRL_BASE - 2 * CODE_SLOT_BYTES
RET_WORDS = (0xFFB002B7, 0x7F02A283, 0x00028067) # lui t0, 0xffb00; lw t0, 0x7f0(t0); jr t0: back to the worker firmware
ABI = ("zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", *(f"a{i}" for i in range(8)), *(f"s{i}" for i in range(2, 12)),
       *(f"t{i}" for i in range(3, 7)))
GP, TP = 3, 4
GP_BASE = hw.CTRL_BASE + 0x800 # the TT lowering pins gp here and tp at INSTRN_BUF (renderer/tt/rv32.py)
# the lowering numbers the Tensix semaphores of its Dst channels in order (isel.allocate): sem<k>
SEMAPHORES: dict[int, str] = {}
MOP_CFG_BASE = 0xFFB80000
LOCAL_MEM, RETURN_PC, TRISC_ID, DEBUG_REGS = 0xFFB00000, 0xFFB007F0, 0xFFB007F4, 0xFFB12000
# the zero page of worker L1 (blackhole-py tinybh/fw/hw.h), the part hw.py doesn't carry is here
ZERO_PAGE = {hw.DEVICE_ID: "DEVICE_ID", hw.NUM_DEVICES: "NUM_DEVICES", 0x0C: "ETH_LINK_COUNT", hw.CORE_X: "CORE_X", hw.CORE_Y: "CORE_Y",
             hw.CORE_ID: "CORE_ID", hw.CORE_NOC: "CORE_NOC", hw.GRID_X: "GRID_X", hw.GRID_Y: "GRID_Y", 0x28: "NUM_WORKERS",
             0x2C: "NUM_DRAM_BANKS", 0x30: "NCRISC_GO", 0x34: "WORK_READY", 0x38: "STEP_EPOCH", 0x3C: "TRISC_BOOT", 0x1C0: "COLUMN_DONE"}
KAPI = {v: k for k, v in vars(hw).items() if k.startswith("KAPI_") and k != "KAPI_BASE"}
PC_BUF_NAMES = {0: "PC_BUF (pop BRISC->TRISC)", 4: "PC_BUF+4 (drain)", 8: "PC_BUF+8 (MOP sync)"}

# ***** the Tensix config register map, by (space, word)

def _collect_fields(x, out:list[cfg.Field]):
  if isinstance(x, cfg.Field): out.append(x)
  elif isinstance(x, tuple): [_collect_fields(y, out) for y in x]
  elif is_dataclass(x): [_collect_fields(getattr(x, f.name), out) for f in dc_fields(x)]
  return out

CFG_FIELDS:dict[tuple[cfg.Space, int], list[cfg.Field]] = {}
for _f in _collect_fields((cfg.THREAD, cfg.MATH, cfg.UNPACK, cfg.PACK), []):
  if _f not in (lst:=CFG_FIELDS.setdefault((_f.space, _f.word), [])): lst.append(_f)
for _lst in CFG_FIELDS.values(): _lst.sort(key=lambda f: f.shift)

def fmt_field(f:cfg.Field, v:int) -> str:
  if "fmt" in f.name.split(".")[-1] and f.width == 4 and not f.name.endswith("_en"):
    try: return f"{f.name}={cfg.DataFormat(v).name}"
    except ValueError: pass
  return f"{f.name}={v:#x}" if v > 9 else f"{f.name}={v}"

def decode_cfg_bits(space:cfg.Space, word:int, value:int, mask:int=0xFFFFFFFF) -> list[str]:
  """the fields of config word `word` a masked write of `value` sets, by name (past 3 fields, the zero ones are summarized)"""
  out = _decode_cfg_bits(space, word, value, mask)
  if len(out) <= 3: return out
  nz = [x for x in out if not x.endswith("=0") and not x.endswith("=0x0")]
  return nz + [f"{len(out) - len(nz)} more = 0"] if len(nz) < len(out) else out

def _decode_cfg_bits(space:cfg.Space, word:int, value:int, mask:int) -> list[str]:
  out = []
  for f in CFG_FIELDS.get((space, word), []):
    if not (m:=f.mask & mask & 0xFFFFFFFF): continue
    if m == f.mask & 0xFFFFFFFF: out.append(fmt_field(f, (value & m) >> f.shift))
    else: out.append(f"{f.name}[{(m >> f.shift).bit_length() - 1}:{(m & -m).bit_length() - 1 - f.shift}]={(value & m) >> f.shift:#x}")
  return out

def cfg_word_name(space:cfg.Space, word:int) -> str:
  names = [f.name for f in CFG_FIELDS.get((space, word), [])]
  if not names: return f"{'thread' if space is cfg.T else 'cfg'}[{word}]"
  common = names[0].rsplit(".", 1)[0] if all(n.rsplit(".", 1)[0] == names[0].rsplit(".", 1)[0] for n in names) else None
  return f"{common}.{{{','.join(n.rsplit('.', 1)[1] for n in names)}}}" if common and len(names) > 1 else ",".join(names)

# ***** addresses

def addr_name(a:int) -> str|None:
  a &= 0xFFFFFFFF
  if a in ZERO_PAGE: return ZERO_PAGE[a]
  if a in KAPI: return KAPI[a]
  if hw.CTRL_BASE <= a < hw.CTRL_BASE + hw.CTRL_MAX:
    off = a - hw.CTRL_BASE
    # a CB channel's counters (isel.allocate): 64 bytes each, the full count at +0 and the freed count at +32
    what = {0: "full", 32: "freed"}.get(off % 64, f"+{off % 64:#x}")
    return f"ctrl+{off:#x} (cb{off // 64}.{what})"
  if hw.CTRL_BASE + hw.CTRL_MAX <= a < hw.L1_SIZE: return f"L1 data+{a - hw.CTRL_BASE - hw.CTRL_MAX:#x}"
  if a == hw.INSTRN_BUF: return "INSTRN_BUF"
  if hw.PC_BUF <= a < hw.PC_BUF + 12: return PC_BUF_NAMES.get(a - hw.PC_BUF, f"PC_BUF+{a - hw.PC_BUF}")
  if MOP_CFG_BASE <= a < MOP_CFG_BASE + 4 * tensix.MOP_CFG_WORDS: return f"MOP_CFG[{(a - MOP_CFG_BASE) // 4}]"
  if cfg.TENSIX_CFG <= a < cfg.TENSIX_CFG + 0x10000: return f"TENSIX_CFG {cfg_word_name(cfg.C, (a - cfg.TENSIX_CFG) // 4)}"
  if a == RETURN_PC: return "RETURN_PC"
  if a == TRISC_ID: return "TRISC_ID"
  if DEBUG_REGS <= a < DEBUG_REGS + 0x1000: return f"DEBUG_REGS+{a - DEBUG_REGS:#x}"
  if LOCAL_MEM <= a < LOCAL_MEM + 0x2000: return f"LOCAL_MEM+{a - LOCAL_MEM:#x}"
  if CODE_SLOT_BASE <= a < hw.CTRL_BASE: return f"code slot {(a - CODE_SLOT_BASE) // CODE_SLOT_BYTES}+{(a - CODE_SLOT_BASE) % CODE_SLOT_BYTES:#x}"
  return None

# ***** RV32 decode

_RV_BY_OPCODE:dict[int, list[tuple[str, object]]] = {}
for _n, _f in sorted(rv32.RV32.items(), key=lambda kv: -len(kv[1].keywords)):
  _RV_BY_OPCODE.setdefault(_f.keywords["opcode"], []).append((_n, _f))

def rv_decode(w:int) -> tuple[str, rv32.RV]|None:
  for name, f in _RV_BY_OPCODE.get(w & 0x7F, []):
    inst = int.__new__(f.func, w)
    if all(getattr(inst, k) == v for k, v in f.keywords.items()) and int(f.func(**{x.name: getattr(inst, x.name) for x in f.func._fields})) == w:
      return name, inst
  return None

def tensix_decode(w:int) -> tensix.Tensix|None: return tensix.decode(w) if (w >> 24) in tensix.TENSIX else None

def tensix_args(t:tensix.Tensix) -> list[str]:
  out = []
  for k, v in t.fields().items():
    if k in t._hidden or not v: continue
    if k == "sems" and t.op in (tensix.TensixOp.SEMWAIT, tensix.TensixOp.SEMPOST, tensix.TensixOp.SEMGET, tensix.TensixOp.SEMINIT):
      out.append(f"sems={'|'.join(SEMAPHORES.get(i, f'sem{i}') for i in range(v.bit_length()) if v >> i & 1)}")
    elif isinstance(v, Enum) and v.name: out.append(f"{k}={v.name}")
    elif isinstance(v, int) and v > 9: out.append(f"{k}={v:#x}")
    else: out.append(f"{k}={int(v)}")
  return out

def tensix_comment(t:tensix.Tensix) -> str:
  O = tensix.TensixOp
  if t.op in (O.RMWCIB0, O.RMWCIB1, O.RMWCIB2, O.RMWCIB3):
    byte = t.op - O.RMWCIB0
    if (f:=decode_cfg_bits(cfg.C, t.word, t.data << (8 * byte), t.mask << (8 * byte))): return ", ".join(f)
    return f"cfg[{t.word}] byte{byte} = {t.data:#04x} & {t.mask:#04x}"
  if t.op is O.SETC16:
    return ", ".join(decode_cfg_bits(cfg.T, t.word, t.value, 0xFFFF)) or f"thread[{t.word}] = {t.value:#x}"
  if t.op is O.WRCFG:
    return f"{cfg_word_name(cfg.C, t.word)}{' + ' + cfg_word_name(cfg.C, t.word + 1) if t.wide else ''} <- gpr{t.gpr}"
  if t.op is O.RDCFG: return f"gpr{t.gpr} <- {cfg_word_name(cfg.C, t.word)}"
  if t.op is O.STALLWAIT: return f"stall {_flags(tensix.Stall, t.stall)} until {_flags(tensix.Wait, t.wait)}"
  if t.op is O.SEMWAIT:
    cond = {1: "== 0", 2: "is full"}.get(int(t.cond), f"cond={int(t.cond)}")
    return f"stall {_flags(tensix.Stall, t.stall)} while {_sems(t.sems)} {cond}"
  if t.op is O.SEMPOST: return f"{_sems(t.sems)} += 1"
  if t.op is O.SEMGET: return f"{_sems(t.sems)} -= 1"
  if t.op is O.SEMINIT: return f"{_sems(t.sems)} = {t.init}, max {t.max}"
  if t.op in (O.SFPLOAD, O.SFPSTORE, O.SFPLOADMACRO):
    where = f"Dst[{t.addr:#x}] as {_en(t.format)}"
    if t.op is O.SFPSTORE: return f"{where} <- {_en(t.lreg)}"
    return f"{'macro: ' if t.op is O.SFPLOADMACRO else ''}{_en(t.lreg)} <- {where}"
  if t.op is O.REPLAY:
    return f"{'record' if t.record else 'replay'} {t.length} insns at {t.start}" + (" and execute" if t.record and t.execute else "")
  if t.op is O.MOP: return f"run MOP {'template 1' if t.template else 'template 0'}, {t.loop_count + 1} iterations"
  return ""

def _en(v) -> str: return v.name if isinstance(v, Enum) and v.name else str(int(v))
def _flags(cls:type[IntFlag], v) -> str:
  v = int(v)
  return "|".join(m.name for m in cls if m.name and m.value.bit_count() == 1 and v & m.value) or "none" if v else "none"
def _sems(v:int) -> str: return "|".join(SEMAPHORES.get(i, f"sem{i}") for i in range(int(v).bit_length()) if v >> i & 1) or "none"

# ***** the program

@dataclass
class Insn:
  pc:int              # byte offset in the program
  word:int
  role:str
  op:str              # mnemonic
  args:list[str]      # operands as shown
  regs:list[str]=field(default_factory=list) # register operands, for highlighting
  comment:str=""
  target:int|None=None   # a branch or jump target (pc)
  kind:str="rv"       # rv, tensix, data
  cond:bool=False     # a conditional branch
  ends:bool=False     # ends a basic block with no fallthrough
  @property
  def text(self) -> str: return f"{self.op} {', '.join(self.args)}".rstrip()

@dataclass
class Program:
  ctrl_bytes:int
  size:int
  roles:dict[str, tuple[int, int]] # role -> (offset, bytes)
  insns:dict[str, list[Insn]]
  labels:set[int]

def parse_header(lib:bytes) -> tuple[dict[str, tuple[int, int]], int]:
  if len(lib) < PROG_HDR: raise ValueError(f"a TT program is at least {PROG_HDR} bytes, got {len(lib)}")
  *offs, ctrl = struct.unpack_from("<6I", lib)
  starts = sorted([o for o in offs if o] + [len(lib)])
  roles = {}
  for role, o in zip(ROLES, offs):
    if not o: continue
    end = next(s for s in starts if s > o)
    while end - 4 >= o and lib[end-4:end] == b"\0\0\0\0": end -= 4 # the padding after RET
    roles[role] = (o, end - o)
  return roles, ctrl

def _tensix_op_of(v:int) -> str|None:
  # a constant that is the opcode byte of a Tensix word whose fields the kernel fills in
  return tensix.TensixOp(v >> 24).name if v >= 1 << 24 and (v >> 24) in tensix.TENSIX and not v & 0xFF0000 == 0xFF0000 else None

def _imm(v:int) -> str: return str(v) if -10 < v < 10 else (f"{v:#x}" if v >= 0 else f"-{-v:#x}")

class _Consts:
  # register constants: pinned gp/tp, values defined once in a role (hoisted), and lui/addi pairs within a block
  # hints: a register holding a Tensix word with runtime fields. A branch target forgets values but keeps hints: the lowering
  # builds a word and pushes it in one loop iteration, often across a gate loop's head, and a redefinition clears the hint
  def __init__(self, glob:dict[int, int]): self.glob, self.vals, self.hints = glob, dict(glob), {}
  def reset(self): self.vals = dict(self.glob)
  def get(self, r:int) -> int|None: return 0 if r == 0 else self.vals.get(r)
  def set(self, r:int, v:int|None, hint:str|None=None):
    if r == 0: return
    if v is None: self.vals.pop(r, None)
    else: self.vals[r] = v & 0xFFFFFFFF
    if hint is None: self.hints.pop(r, None)
    else: self.hints[r] = hint

def _rv_insn(pc:int, w:int, role:str, regs:_Consts, defs:dict[int, list[tuple[int, int|None]]]|None=None) -> Insn:
  if (d:=rv_decode(w)) is None: return Insn(pc, w, role, ".word", [f"{w:#010x}"], kind="data")
  name, i = d
  R = lambda r: ABI[r]
  ins = Insn(pc, w, role, name, [])
  val:int|None = None
  hint:str|None = None
  rd = getattr(i, "rd", None)
  if isinstance(i, rv32.U):
    ins.args, ins.regs = [R(i.rd), f"{i.imm:#x}"], [R(i.rd)]
    val = (i.imm << 12) if name == "lui" else ((pc + (i.imm << 12)) if name == "auipc" else None)
  elif isinstance(i, rv32.J):
    ins.target = pc + i.imm
    if i.rd == 0: ins.op, ins.args, ins.ends = "j", [f"L_{ins.target:04x}"], True
    else: ins.args, ins.regs = [R(i.rd), f"L_{ins.target:04x}"], [R(i.rd)]
  elif isinstance(i, rv32.B):
    ins.target, ins.cond = pc + i.imm, True
    ins.args, ins.regs = [R(i.rs1), R(i.rs2), f"L_{ins.target:04x}"], [R(i.rs1), R(i.rs2)]
    if i.rs2 == 0 and name in ("beq", "bne"): ins.op, ins.args = name + "z", [R(i.rs1), f"L_{ins.target:04x}"]
  elif isinstance(i, rv32.S):
    ins.args, ins.regs = [R(i.rs2), f"{_imm(i.imm)}({R(i.rs1)})"], [R(i.rs2), R(i.rs1)]
    if (base:=regs.get(i.rs1)) is not None:
      a = (base + i.imm) & 0xFFFFFFFF
      if a == hw.INSTRN_BUF:
        ins.comment = "push INSTRN_BUF"
        if (v:=regs.get(i.rs2)) is not None:
          t = tensix_decode(v) or tensix_decode(tensix.outline(v))
          ins.comment += f": {t.name} {', '.join(tensix_args(t))}".rstrip() + (f"  # {c}" if (c:=tensix_comment(t)) else "") if t else f": {v:#010x}"
        elif (h:=regs.hints.get(i.rs2)) is not None: ins.comment += f": {h} runtime fields from {R(i.rs2)}"
      elif (n:=addr_name(a)) is not None:
        ins.comment = n
        if (v:=regs.get(i.rs2)) is not None:
          if cfg.TENSIX_CFG <= a < cfg.TENSIX_CFG + 0x10000:
            ins.comment += " = " + (", ".join(decode_cfg_bits(cfg.C, (a - cfg.TENSIX_CFG) // 4, v)) or hex(v))
          elif MOP_CFG_BASE <= a < MOP_CFG_BASE + 0x100 and (t:=tensix_decode(v)): ins.comment += f" = {t.name} {', '.join(tensix_args(t))}".rstrip()
          else: ins.comment += f" = {_imm(v)}"
      else: ins.comment = f"[{a:#x}]"
  elif isinstance(i, (rv32.I, rv32.Shift)) and name in ("lb", "lh", "lw", "lbu", "lhu"):
    ins.args, ins.regs = [R(i.rd), f"{_imm(i.imm)}({R(i.rs1)})"], [R(i.rd), R(i.rs1)]
    if (base:=regs.get(i.rs1)) is not None:
      a = (base + i.imm) & 0xFFFFFFFF
      ins.comment = n if (n:=addr_name(a)) is not None else f"[{a:#x}]"
  elif name == "jalr":
    ins.args, ins.regs = [R(i.rd), f"{_imm(i.imm)}({R(i.rs1)})"], [R(i.rd), R(i.rs1)]
    tgt = None if (b:=regs.get(i.rs1)) is None else (b + i.imm) & 0xFFFFFFFF
    if i.rd == 0 and i.rs1 == 1 and i.imm == 0: ins.op, ins.args, ins.regs, ins.ends = "ret", [], [], True
    elif i.rd == 0: ins.op, ins.args, ins.ends = "jr", [R(i.rs1)] if not i.imm else ins.args[1:], True
    elif i.rd == 1 and i.rs1 == 0: ins.op, ins.args = "call", [f"{i.imm:#x}"]
    if tgt is not None and tgt in KAPI: ins.comment = KAPI[tgt]
    elif tgt is not None and (n:=addr_name(tgt)): ins.comment = n
    if i.rd == 1:
      for r in (1, 5, 6, 7, *range(10, 18)): regs.set(r, None) # a KAPI call clobbers these
  elif name == "fence": ins.args = []
  elif name in ("amoadd", "amoswap"):
    ins.op, ins.args, ins.regs = name + ".w", [R(i.rd), R(i.rs2), f"({R(i.rs1)})"], [R(i.rd), R(i.rs2), R(i.rs1)]
  elif isinstance(i, rv32.Shift):
    ins.args, ins.regs = [R(i.rd), R(i.rs1), str(i.shamt)], [R(i.rd), R(i.rs1)]
    if (a:=regs.get(i.rs1)) is not None: val = {"slli": a << i.shamt, "srli": a >> i.shamt}.get(name)
  elif isinstance(i, rv32.I):
    ins.args, ins.regs = [R(i.rd), R(i.rs1), _imm(i.imm)], [R(i.rd), R(i.rs1)]
    a = regs.get(i.rs1)
    if name == "addi":
      if i.rd == 0 and i.rs1 == 0 and i.imm == 0: ins.op, ins.args, ins.regs = "nop", [], []
      elif i.rs1 == 0: ins.op, ins.args, ins.regs = "li", [R(i.rd), _imm(i.imm)], [R(i.rd)]
      elif i.imm == 0: ins.op, ins.args, ins.regs = "mv", [R(i.rd), R(i.rs1)], [R(i.rd), R(i.rs1)]
      if a is not None: val = a + i.imm
    elif a is not None: val = {"andi": a & i.imm, "ori": a | i.imm, "xori": a ^ i.imm}.get(name)
  elif isinstance(i, rv32.R):
    ins.args, ins.regs = [R(i.rd), R(i.rs1), R(i.rs2)], [R(i.rd), R(i.rs1), R(i.rs2)]
    a, b = regs.get(i.rs1), regs.get(i.rs2)
    if name in ("add", "or", "xor") and a is not None and b is not None: val = {"add": a + b, "or": a | b, "xor": a ^ b}[name]
    elif name in ("add", "or") and (c:=a if a is not None else b) is not None and (op:=_tensix_op_of(c)) is not None:
      static = ", ".join(tensix_args(t)) if (t:=tensix_decode(c)) is not None else ""
      hint = f"{op}{' ' + static if static else ''} |"
  if rd is not None:
    if defs is not None and rd: defs.setdefault(rd, []).append((pc, None if val is None else val & 0xFFFFFFFF))
    regs.set(rd, val, hint)
    # a resolved 32-bit constant: annotate it where nothing else did
    if val is not None and not ins.comment and ins.op != "li" and name in ("lui", "addi", "ori", "xori"):
      v = val & 0xFFFFFFFF
      n = addr_name(v) if v >= hw.CTRL_BASE else None # not small numbers or code offsets
      if rd == GP and v == GP_BASE: ins.comment = "gp = CTRL_BASE+0x800"
      elif n is not None or name == "lui" or not -0x800 <= val < 0x800:
        ins.comment = f"= {v:#x}" + (f" ({n})" if n else f" ({op} word)" if (op:=_tensix_op_of(v)) else "")
  return ins

def _tensix_insn(pc:int, w:int, role:str) -> Insn:
  if (t:=tensix_decode(tensix.outline(w))) is None: return Insn(pc, w, role, ".tensix", [f"{tensix.outline(w):#010x}"], kind="data")
  return Insn(pc, w, role, t.name, tensix_args(t), comment=tensix_comment(t), kind="tensix")

STREAM_FIELDS = {getattr(hw, k): k for k in dir(hw) if k.startswith("S_") and k not in ("S_SINK", "S_OTHER")}
STUB_WORDS = 5   # the BRISC / NCRISC stub: a1 = args, a0 = the table (PC-relative), a2 = engine, call KAPI_STREAMS

def _stream_table(words:tuple[int, ...], off:int, role:str) -> list[Insn]:
  """The stream table after a stub, as labelled data: its header, then each descriptor's S_* fields."""
  out = []
  for k, w in enumerate(words):
    if k < hw.STREAMS_HDR_WORDS: c = ("table flags", "streams", "", "")[k]
    else:
      n, f = divmod(k - hw.STREAMS_HDR_WORDS, hw.STREAM_WORDS)
      name = next((STREAM_FIELDS[i] + (f"[{f - i}]" if i in (hw.S_COUNT, hw.S_STRIDE) else "")
                   for i in sorted(STREAM_FIELDS, reverse=True) if i <= f and (f - i < 4 if i in (hw.S_COUNT, hw.S_STRIDE) else f == i)), "")
      if f == hw.S_FLAGS and name: name += f" ({'write' if w & 1 else 'read'}, arg {w >> 8 & 15})"
      c = f"stream {n} {name}" if name else ""
    out.append(Insn(off + 4 * k, w, role, ".word", [f"{w:#010x}"], comment=c, kind="data"))
  return out

def _decode_role(lib:bytes, role:str, off:int, size:int) -> list[Insn]:
  words = struct.unpack_from(f"<{size // 4}I", lib, off)
  # a stream-engine stub: decode its code and the firmware return after it, the table as data
  if role in ("brisc", "ncrisc") and len(words) > STUB_WORDS + 3 and words[STUB_WORDS:STUB_WORDS+3] == RET_WORDS and \
     words[STUB_WORDS-1] == int(rv32.jalr(rd=1, rs1=0, imm=hw.KAPI_STREAMS)):
    n = STUB_WORDS + 3
    tail = 3 if words[-3:] == RET_WORDS else 0
    return _decode_role(lib, role, off, 4 * n) + _stream_table(words[n:len(words)-tail], off + 4 * n, role) + \
      (_decode_role(lib, role, off + 4 * (len(words) - 3), 12) if tail else [])
  is_tensix = lambda w: role.startswith("trisc") and w & 3 != 3
  # pass 1: the values each register is defined with, to find the constants hoisted out of loops
  targets = {off + 4 * k + i.imm for k, w in enumerate(words) if not is_tensix(w) and (d:=rv_decode(w)) and isinstance(i:=d[1], (rv32.B, rv32.J))}
  defs:dict[int, list[tuple[int, int|None]]] = {}
  regs = _Consts({GP: GP_BASE, TP: hw.INSTRN_BUF})
  for k, w in enumerate(words):
    if off + 4 * k in targets: regs.reset()
    if not is_tensix(w): _rv_insn(off + 4 * k, w, role, regs, defs)
  # a register holds a constant everywhere if every definition is the same value, or if all of them are known and come before
  # the first branch target (a lui/addi pair hoisted into the prologue): the last one
  first = min(targets, default=off + 4 * len(words))
  glob = {GP: GP_BASE, TP: hw.INSTRN_BUF} | {r: vs[-1][1] for r, vs in defs.items() if r not in (GP, TP) and all(v is not None for _, v in vs) and
                                             (len({v for _, v in vs}) == 1 or all(pc < first for pc, _ in vs))}
  # pass 2
  regs, out = _Consts(glob), []
  for k, w in enumerate(words):
    pc = off + 4 * k
    if pc in targets: regs.reset()
    out.append(_tensix_insn(pc, w, role) if is_tensix(w) else _rv_insn(pc, w, role, regs))
  # the firmware return
  if len(words) >= 3 and words[-3:] == RET_WORDS:
    out[-3].comment, out[-2].comment, out[-1].comment = "RET: back to the worker firmware", "RETURN_PC", "RET"
    out[-1].ends = True
  return out

def decode_program(lib:bytes) -> Program:
  roles, ctrl = parse_header(lib)
  insns = {role: _decode_role(lib, role, o, n) for role, (o, n) in roles.items()}
  labels = {i.target for v in insns.values() for i in v if i.target is not None}
  return Program(ctrl, len(lib), roles, insns, labels)

def header_lines(p:Program) -> list[str]:
  out = [f"# TT program: {p.size} bytes, ctrl_bytes={p.ctrl_bytes} ({p.ctrl_bytes:#x}), {len(p.roles)} roles"]
  for role, (o, n) in p.roles.items():
    t = sum(i.kind == "tensix" for i in p.insns[role])
    out.append(f"#   {role:<7} offset {o:#06x}  L1 {CODE_SLOT_BASE + o - PROG_HDR:#07x}/{CODE_SLOT_BASE + CODE_SLOT_BYTES + o - PROG_HDR:#07x}"
               f"  {n:5d} bytes  {n // 4:4d} insns" + (f" ({t} Tensix)" if t else ""))
  return out

def disassemble(lib:bytes, color:bool=False) -> str:
  p = decode_program(lib)
  lines = header_lines(p)
  width = max((len(i.text) for v in p.insns.values() for i in v), default=0) + 2
  for role, v in p.insns.items():
    o, n = p.roles[role]
    lines += ["", f"{role}:  # offset {o:#x}, {n} bytes"]
    for i in v:
      if i.pc in p.labels: lines.append(f"L_{i.pc:04x}:")
      lines.append(f"  {i.pc:04x}:  {i.word:08x}  {i.text:<{width}}" + (f"# {i.comment}" if i.comment else "").rstrip())
  return "\n".join(lines)

# ***** VIZ: the per-pc tokens, the control flow graph and the badges, like AMD's

def viz_asm(lib:bytes) -> dict:
  p = decode_program(lib)
  all_insns = [i for v in p.insns.values() for i in v]
  pc_tokens:dict[int, list[dict]] = {}
  for i in all_insns:
    toks = [{"st": i.op, "keys": [i.op], "kind": 0}]
    for k, a in enumerate(i.args):
      regs = [r for r in i.regs if r in a.replace("(", " ").replace(")", " ").split()] # highlight a register everywhere it's used
      toks.append({"st": a + ("," if k + 1 < len(i.args) else ""), "keys": regs or [a], "kind": 1})
    if i.comment: toks.append({"st": f"# {i.comment}", "keys": [], "kind": 1})
    pc_tokens[i.pc] = toks
  # the control flow graph of each role
  leaders = {v[0].pc for v in p.insns.values() if v} | p.labels
  for i in all_insns:
    if i.target is not None or i.ends: leaders.add(i.pc + 4)
  blocks:dict[int, list[int]] = {}
  paths:dict[int, dict[int, int]] = {}
  COND_TAKEN, COND_NOT_TAKEN, UNCOND = range(3)
  for v in p.insns.values():
    cur:int|None = None
    for k, i in enumerate(v):
      if i.pc in leaders or cur is None: blocks[cur:=i.pc], paths[cur] = [], {}
      blocks[cur].append(i.pc)
      nxt = v[k + 1].pc if k + 1 < len(v) else None
      if i.target is not None and i.cond: paths[cur].update({i.target: COND_TAKEN, **({nxt: COND_NOT_TAKEN} if nxt is not None else {})})
      elif i.target is not None and i.op == "j": paths[cur][i.target] = UNCOND
      elif nxt is not None and nxt in leaders and not i.ends: paths[cur][nxt] = UNCOND
  width = max((len(i.text) for i in all_insns), default=0) + 2
  src = "\n".join(header_lines(p) + [f"{'L_%04x: ' % i.pc if i.pc in p.labels else '':8}{i.text:<{width}}# {i.role} {i.pc:04x}" +
                                     (f"  {i.comment}" if i.comment else "") for i in all_insns])
  metadata = [[{"label": "ctrl_bytes", "value": p.ctrl_bytes}, {"label": "program bytes", "value": p.size}],
              [{"label": f"{role} bytes", "value": n} for role, (_, n) in p.roles.items()],
              [{"label": f"{role} Tensix insns", "value": t} for role in p.roles if (t:=sum(i.kind == "tensix" for i in p.insns[role]))]]
  return {"src": src, "lang": "python", "data": {"pc_tokens": pc_tokens, "blocks": blocks, "paths": paths}, "metadata": [m for m in metadata if m]}
