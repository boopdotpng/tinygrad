import struct
from dataclasses import dataclass, replace
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import DEBUG, Target, dedup, getenv
from tinygrad.renderer import Compiler, Estimates
from tinygrad.uop.ops import Ops, UOp, ProgramInfo
from tinygrad.renderer.x86 import ISARenderer

# a program is the code of the five RISCs of a Tensix core, each runs its own with the kernel args in its launch slot (16 x u64):
# the three TRISCs' generated code, and for BRISC / NCRISC a stub calling the firmware's stream engine with the kernel's table
ROLES = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")
ARG_BASE, MAX_ARGS = 0x0, 16 # an arg is 8 bytes
PROG_HDR, MAX_CODE = 64, 0x2000 # a code slot of worker L1 (blackhole-py fw hw.h CODE_SLOT_BYTES)
# What one role of one core may cost per launch: RISC-V instructions it runs (firmware calls count as their usual latency in cycles),
# and bytes of code. The defaults are about a second of RISC work and half of the L1 a worker runs programs from.
MAX_RISCV_WORK, MAX_ROLE_CODE = getenv("TT_MAX_RISCV_WORK", 1 << 30), getenv("TT_MAX_ROLE_CODE", MAX_CODE // 2)
class KernelBudget(RuntimeError):
  """The lowered kernel is refused before launch: a role would run too many RISC-V instructions, or its code is too large."""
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
  raw: bytes = b""   # the role's finished code (a stream-engine stub with its table), instead of a program to select

def program_info_from_logical_sink(sink:UOp, global_size:tuple[int, int, int], target:Target) -> ProgramInfo:
  """Extract ProgramInfo from a logical SINK (before pm_add_loads, where buffer reads are bare Ops.INDEX on PARAM)."""
  topo = sink.toposort()
  params = tuple(sorted((u for u in topo if u.op is Ops.PARAM), key=lambda p: p.arg.slot))
  globs = tuple(sorted(dedup(p.arg.slot for p in params if p.addrspace != AddrSpace.ALU)))
  outs = tuple(sorted(dedup(u.src[0].buf_uop.arg.slot for u in topo if u.op is Ops.STORE and u.src[0].buf_uop.op is Ops.PARAM)))
  read_idxs = {s for u in topo for i, s in enumerate(u.src) if s.op is Ops.INDEX and not (u.op is Ops.STORE and i == 0)}
  ins = tuple(sorted(dedup(u.buf_uop.arg.slot for u in read_idxs if u.buf_uop.op is Ops.PARAM)))
  if not outs and not ins: outs = ins = globs
  return ProgramInfo(global_size, (1, 1, 1), params, globs, outs, ins, target)

# the block sizes tried (`lower.deal_runs`, the cheapest by `cost.estimate` wins): B = 4 amortizes each handoff's fixed cost and
# makes 4 KiB fp32 requests; B = 8 adds 2-13% and overflows a Dst half for exp (boop-docs PIPE.md). A block that doesn't fit L1 /
# Dst, or doesn't divide the tiles, is skipped. TT_BLOCK=B fixes the largest.
BLOCKS = tuple(b for b in (4, 2, 1) if b <= getenv("TT_BLOCK", 4))

def stream_roles(synced:UOp, ctrl_bytes:int) -> tuple[UOp, ...]:
  from tinygrad.renderer.tt.streams import derive, images
  return tuple(UOp.ins(Role(r, ctrl_bytes, raw=code), (), dtypes.void) for r, code in images(derive(synced)).items())

class TTCompiler(Compiler): # TT programs are assembled by the renderer; this only reads them back
  def disassemble(self, lib:bytes):
    from tinygrad.renderer.tt.disasm import disassemble
    print(disassemble(lib))

class TTRenderer(ISARenderer):
  device = "TT"
  has_local = False
  code_for_op = {x: lambda: None for x in (
    Ops.ADD, Ops.SUB, Ops.MUL, Ops.NEG, Ops.MAX, Ops.RECIP, Ops.EXP2, Ops.LOG2, Ops.SQRT, Ops.SIN,
    Ops.TRUNC, Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE, Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR, Ops.TRUNCDIV, Ops.TRUNCMOD,
  )}
  compiler = TTCompiler()

  def supported_dtypes(self) -> set[DType]:
    return super().supported_dtypes() - {dtypes.float64, dtypes.int64, dtypes.uint64, *dtypes.fp8s}

  def lower_logical_sink(self, sink:UOp) -> tuple[UOp, tuple[int, int, int]]:
    """Lower a preprocessed logical SINK (ParamArg.tile, logical RANGE bounds, intact Ops.REDUCE) to (role_sink, global_size)."""
    from tinygrad.codegen.opt import KernelOptError
    from tinygrad.renderer.tt.cost import estimate
    from tinygrad.renderer.tt.lower import is_block, schedule_tiles, stage_tiles
    from tinygrad.renderer.tt.ops import insert_sync, lower_tile_ops, verify_channels
    from tinygrad.renderer.tt.isel import channel_depth, select_roles
    # no 64-bit datums anywhere in Tensix (L1 formats, Src/Dst, the SFPU are 32-bit at most): a kernel that stores, loads or casts
    # one is refused here, not half-lowered
    wide = {dt for u in sink.toposort() if u.op in (Ops.PARAM, Ops.CAST, Ops.BITCAST, Ops.LOAD, Ops.STORE) and u.dtype not in dtypes.weaks
            and (dt:=u.dtype) in (dtypes.int64, dtypes.uint64, dtypes.float64)}
    if wide: raise NotImplementedError(f"TT has no 64-bit datums: {', '.join(sorted(map(str, wide)))} unsupported")
    tried: dict[int, tuple[float, UOp]] = {}
    for block in BLOCKS:
      synced = insert_sync(lower_tile_ops(stage_tiles(schedule_tiles(sink, self, block))))
      if (B:=next((int(r.vmax)+1 for r in synced.toposort() if is_block(r)), 1)) in tried: continue   # it shrank to one tried
      try: tried[B] = (estimate(synced).cycles, synced)
      except KernelOptError:
        if B == 1: raise
    cycles, synced = min(tried.values(), key=lambda t: t[0])
    if DEBUG >= 3: print("TT blocks: " + "  ".join(f"B={B} {c:.0f}" for B, (c, _) in tried.items()))
    verify_channels(synced, iterations=4, depth=channel_depth)
    progs, ctrl_bytes, cores = select_roles(synced)
    roles = tuple(UOp.ins(Role(role, ctrl_bytes), prog.src, dtypes.void) for role, prog in progs.items()) + stream_roles(synced, ctrl_bytes)
    return UOp(Ops.SINK, src=roles, arg=sink.arg), (cores, 1, 1)

  def lower_sink(self, ast:UOp) -> tuple[UOp, ProgramInfo]:
    # programs that are already native role/RV32 code (hand-written or pre-lowered) pass straight through
    if all(u.op is Ops.CALL and u.body.op is Ops.NATIVE for u in ast.src):
      return ast, ProgramInfo.from_sink(ast, self.target)
    from tinygrad.codegen import preprocess_logical_sink
    logical_sink = preprocess_logical_sink(ast)
    role_sink, global_size = self.lower_logical_sink(logical_sink)
    if role_sink.arg is None or role_sink.arg.estimates is None:
      ki = role_sink.arg if role_sink.arg is not None else logical_sink.arg
      role_sink = role_sink.replace(arg=replace(ki, estimates=Estimates()))
    return role_sink, program_info_from_logical_sink(logical_sink, global_size, self.target)

  def linearize(self, sink:UOp) -> list[UOp]:
    from tinygrad.renderer.tt.rv32 import RV32Renderer
    if all(u.op is Ops.CALL and u.body.op is Ops.NATIVE and not isinstance(u.body.arg.code, Role) for u in sink.src): return list(sink.src)
    rv = RV32Renderer(self.target)
    return [ins for u in sink.src for r in (u.body.arg.code,)
            for ins in (UOp.ins(replace(r), (), dtypes.void), *(() if r.raw else rv.lower_role(UOp.sink(*u.src_without_body))))]

  def asm(self, prg:UOp, lin:UOp) -> bytes:
    from tinygrad.renderer.tt.rv32 import RV32Renderer
    streams:dict[str, list[UOp]] = {}
    raw:dict[str, bytes] = {}
    role, ctrl_bytes = "brisc", 0
    for u in lin.src:
      op = u.body.arg.code
      if isinstance(op, Role):
        role, ctrl_bytes = op.name, op.ctrl_bytes
        if op.raw: raw[role] = op.raw
      elif isinstance(op, str): role = op
      else: streams.setdefault(role, []).append(u)
    rv = RV32Renderer(self.target)
    code = {r: struct.pack(f"<{len(words)}I", *words) for r, stream in streams.items() if (words:=rv.encode_uops(stream))}
    code.update(raw)
    if (big:={r:len(c) for r,c in code.items() if len(c) > MAX_ROLE_CODE}): raise KernelBudget(f"TT role code {big} exceeds {MAX_ROLE_CODE} bytes")
    lib = pack_program(code, ctrl_bytes)
    if DEBUG >= 5: self.compiler.disassemble(lib)
    return lib
