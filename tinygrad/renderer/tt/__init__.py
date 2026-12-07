import struct
from dataclasses import dataclass
from tinygrad.dtype import DType, dtypes
from tinygrad.helpers import DEBUG
from tinygrad.renderer import Compiler, tc
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher
from tinygrad.renderer.x86 import ISARenderer

# a program is the code of the five RISCs of a Tensix core, each runs its own with the kernel args in its launch slot (16 x u64)
ROLES = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")
ARG_BASE, MAX_ARGS = 0x0, 16 # an arg is 8 bytes
PROG_HDR, MAX_CODE = 64, 0x10000 # the L1 a worker runs a program from
RET = struct.pack("<3I", 0xFFB002B7, 0x7F02A283, 0x00028067) # back to the worker firmware: lui t0, 0xffb00; lw t0, 0x7f0(t0); jr t0

def pack_program(code:dict[str, bytes], ctrl_bytes:int=0) -> bytes:
  # [the offset of each role's code, 0 if it has none][the bytes of L1 ring control the firmware zeroes after the program], then the code
  assert set(code) <= set(ROLES), f"unknown roles {set(code) - set(ROLES)}"
  body, offs = bytearray(), []
  for role in ROLES:
    body += bytes(-len(body) % 16)
    offs.append(PROG_HDR + len(body) if role in code else 0)
    if role in code: body += code[role] + RET
  body += bytes(-len(body) % 64)
  if len(body) > MAX_CODE: raise RuntimeError(f"program of {len(body)} bytes does not fit the {MAX_CODE} bytes of L1 a worker runs programs from")
  return struct.pack(f"<6I{PROG_HDR-24}x", *offs, ctrl_bytes) + bytes(body)

@dataclass(frozen=True)
class Role:
  name: str
  ctrl_bytes: int
  grid_2d: bool = False

def split_threefry(counter:UOp, key:UOp) -> UOp:
  from tinygrad.renderer.tt.sfpu import SFPUOps
  halves = tuple(w.cast(dtypes.uint32) for x in (counter, key) for w in (x, x >> 32))
  lo, hi = (UOp.ins(op, halves, dtypes.uint32).cast(dtypes.uint64) for op in (SFPUOps.THREEFRY_LO, SFPUOps.THREEFRY_HI))
  return lo | (hi << 32)

def _lower_tt_sink(sink:UOp) -> UOp|None:
  if sink.src and all(u.op is Ops.CALL and u.body.op is Ops.NATIVE and isinstance(u.body.arg.code, Role) for u in sink.src): return None
  if all(u.op is Ops.CALL and u.body.op is Ops.NATIVE for u in sink.src): return None
  from tinygrad.renderer.tt.lower import stage_kernel
  grid_2d = any(u.op is Ops.SPECIAL and u.arg == "gidx1" for u in sink.toposort())
  roles, ctrl_bytes = stage_kernel(sink)
  return UOp(Ops.SINK, src=tuple(UOp.ins(Role(role, ctrl_bytes, grid_2d), body.src, dtypes.void) for role, body in roles.items()), arg=sink.arg)

class TTCompiler(Compiler): # TT programs are assembled by the renderer; this only reads them back
  def disassemble(self, lib:bytes):
    from tinygrad.renderer.tt.disasm import disassemble
    print(disassemble(lib))

class TTRenderer(ISARenderer):
  device = "TT"
  tensor_cores = tc.tt_bh
  devectorize = False
  supports_float_index = False
  has_local = False
  global_max = (138, 10, 1)
  code_for_op = {x: lambda: None for x in (
    Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.MAX, Ops.RECIP, Ops.EXP2, Ops.LOG2, Ops.SQRT, Ops.SIN,
    Ops.THREEFRY, Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE, Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR, Ops.TRUNCDIV, Ops.TRUNCMOD,
  )}
  pre_dtype_matcher = PatternMatcher([(UPat(Ops.THREEFRY, src=(UPat.var("counter"), UPat.var("key"))), split_threefry)])
  pre_isel_matcher = PatternMatcher([
    (UPat(Ops.LOAD, src=(UPat.var("ptr"), UPat.var("alt"), UPat.var("gate"))),
     lambda ptr, alt, gate: gate.where(ptr.load(alt.const_like(0), gate), alt) if alt.op is not Ops.CONST and
     not (alt.op is Ops.CAST and alt.src[0].op is Ops.CONST) else None),
  ])
  isel_matcher = PatternMatcher([(UPat(Ops.SINK, name="sink"), _lower_tt_sink)])
  compiler = TTCompiler()

  def supported_dtypes(self) -> set[DType]:
    return super().supported_dtypes() - {dtypes.float64, dtypes.int64, dtypes.uint64, *dtypes.fp8s}

  def check_budget(self, kernel:UOp, lowered:UOp) -> None:
    from tinygrad.renderer.tt.budget import check_budget
    check_budget(kernel, lowered)

  def linearize(self, sink:UOp) -> list[UOp]:
    from tinygrad.renderer.tt.rv32 import RV32Renderer
    if all(u.op is Ops.CALL and u.body.op is Ops.NATIVE and not isinstance(u.body.arg.code, Role) for u in sink.src): return list(sink.src)
    if not all(u.op is Ops.CALL and u.body.op is Ops.NATIVE and isinstance(u.body.arg.code, Role) for u in sink.src):
      if (lowered := _lower_tt_sink(sink)) is not None: sink = lowered
    rv = RV32Renderer(self.target)
    return [ins for u in sink.src for r in (u.body.arg.code,)
            for ins in (UOp.ins(Role(r.name, r.ctrl_bytes), (), dtypes.void), *rv.lower_role(UOp.sink(*u.src_without_body), r.grid_2d))]

  def asm(self, prg:UOp, lin:UOp) -> bytes:
    from tinygrad.renderer.tt.rv32 import RV32Renderer
    streams:dict[str, list[UOp]] = {}
    role, ctrl_bytes = "brisc", 0
    for u in lin.src:
      op = u.body.arg.code
      if isinstance(op, Role): role, ctrl_bytes = op.name, op.ctrl_bytes
      elif isinstance(op, str): role = op
      else: streams.setdefault(role, []).append(u)
    rv = RV32Renderer(self.target)
    lib = pack_program({r: struct.pack(f"<{len(words)}I", *words) for r, stream in streams.items() if (words:=rv.encode_uops(stream))}, ctrl_bytes)
    if DEBUG >= 5: self.compiler.disassemble(lib)
    return lib
