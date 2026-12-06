import struct
from dataclasses import replace
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, ProgramInfo
from tinygrad.helpers import panic
from tinygrad.renderer.x86 import ISARenderer
from tinygrad.renderer.tt import isa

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

class TTRenderer(ISARenderer):
  device = "TT"

  def supported_dtypes(self) -> set[DType]:
    from tinygrad.renderer.tt.layout import storage_dtype
    return {d for d in super().supported_dtypes() if storage_dtype(d) is not None}

  def lower_kernel(self, ast:UOp) -> UOp|None:
    """the scheduled kernel through the TT compiler: cut, tiled for every worker against its buffers' layouts (each PARAM's, from
    the schedule's layout pass), lowered to the five RISCs' images"""
    from tinygrad.renderer.tt import lower, tile, uir
    from tinygrad.renderer.tt.dtype import dtypes as bh_dtypes
    from tinygrad.renderer.tt.layout import of_tuple
    params = sorted({u.arg.slot: u for u in ast.toposort() if u.op is Ops.PARAM}.values(), key=lambda p: p.arg.slot)
    if [p.arg.slot for p in params] != list(range(len(params))):
      raise RuntimeError(f"TT kernel params aren't slots 0..n-1: {[p.arg.slot for p in params]}")
    def arg(p:UOp) -> uir.Arg:
      if p.addrspace is AddrSpace.ALU: return uir.Arg(f"b{p.arg.slot}", p.arg.slot, bh_dtypes.u32, (), None)
      if p.arg.layout is None: raise NotImplementedError(f"b{p.arg.slot}: a {p.dtype} buffer with no TT layout (no storage format for it)")
      lay, pitch = of_tuple(p.arg.layout)
      if p.arg.layout[3] == 8: pitch *= 2
      n = p.src[0].arg if p.src else 1
      return uir.Arg(f"b{p.arg.slot}", p.arg.slot, lower.storage(p.dtype), (-(-n // pitch), pitch), lay)
    k = uir.from_tinygrad(ast)
    if any(u.dtype in (dtypes.int64, dtypes.uint64) for u in k.toposort()): k = uir.split_long_words(k)
    args = [arg(p) for p in sorted((x for x in k.toposort() if x.op is Ops.PARAM), key=lambda p: p.arg.slot)]
    cols = int(self.target.get("cols", 14))
    workers = 10 * cols - 2   # every worker: the CP and the DMA core end the last column
    out = next((tile.buffer_param(u.src[0]) for u in k.toposort() if u.op is Ops.STORE), None)
    pitch = args[out.arg.slot].shape[-1] if out is not None else None
    # For clean matmuls, try blocked Dst (Mt x Nt) + K-blocking (kb) + optional column multicast first.
    attempts: list[tuple[int, int, int, int, tuple[int, int] | None, int]] = []
    for Mt, Nt, kb, mgrid, nw in tile.matmul_plan(k, args, cols):
      attempts.append((2, 8 * Mt, Nt, kb, mgrid, nw))
    # For contiguous elementwise kernels where all buffers share the same tile height (T(8) or T(16)), burst multiple
    # contiguous column tiles per DMA/unpack/SFPU/pack (up to 8 faces = 2-4 KiB per transfer) while keeping all cores busy.
    buf_args = [a for a in args if a.layout is not None]
    th = buf_args[0].layout.rows if buf_args and all(a.layout.rows == buf_args[0].layout.rows for a in buf_args) and buf_args[0].layout.rows in (8, 16) else 8
    has_red = any(u.op is Ops.REDUCE for u in k.toposort())
    col_w = 1
    if not has_red and pitch is not None and out is not None and pitch >= 32:
      out_rows = args[out.arg.slot].shape[0]
      max_w = 8 // (th // 8)
      for w in (8, 4, 2):
        if w <= max_w and pitch % (16 * w) == 0 and (out_rows // th) * (pitch // (16 * w)) >= workers:
          col_w = w; break
    if th != 8 or col_w != 1: attempts.append((2, th, col_w, 1, None, workers))
    attempts += [(2, 8, 1, 1, None, workers), (1, 8, 1, 1, None, workers), (0, 8, 1, 1, None, workers)]
    launched = workers
    for dims, tr_rows, cw, kt, mgrid, nw in attempts:
      try:
        try: images, layout, _, _ = lower.lower(tile.tile(k, nw, pitch, tile_rows=tr_rows, vector_dims=dims, col_tiles=cw, k_tiles=kt, mcast_grid=mgrid), args)
        except lower.alloc.RingCapacityError:
          # Duplicating a store under per-tile branches can exhaust the control window. Share its pipeline with a lane select.
          images, layout, _, _ = lower.lower(tile.tile(k, nw, pitch, tile_rows=tr_rows, vector_dims=dims, col_tiles=cw, k_tiles=kt, mcast_grid=mgrid, split_selects=False), args)
        launched = nw
        break
      except (tile.UnsupportedTile, ValueError, NotImplementedError):
        if (dims, tr_rows, cw, kt, mgrid) == (0, 8, 1, 1, None): raise
    info = ProgramInfo.from_sink(ast, self.target)
    outs = tuple(sorted({u.src[0].buf_uop.arg.slot for u in ast.toposort() if u.op is Ops.STORE}))
    info = replace(info, global_size=(launched, 1, 1), outs=outs, ins=tuple(s for s in info.globals if s not in outs))
    image = pack_program(images, layout.ctrl_bytes)
    return UOp(Ops.PROGRAM, src=(ast, UOp(Ops.LINEAR), UOp(Ops.SOURCE, arg=""), UOp(Ops.BINARY, arg=image)), arg=info)
  # TODO: lower uops to the RV32 and Tensix instructions of the five RISCs
  pre_isel_matcher = PatternMatcher([(UPat(Ops.SINK), lambda: panic(NotImplementedError, "TT can't lower kernels yet, only run assembled programs"))])
  isel_matcher = pre_regalloc_matcher = post_regalloc_matcher = PatternMatcher([])

  def asm(self, prg:UOp, lin:UOp) -> bytes:
    # the instructions are isa words, a str switches the role the next ones are for
    code:dict[str, list[int]] = {}
    role = ROLES[0]
    for ins in (u.body.arg.code for u in lin.src):
      if isinstance(ins, str): role = ins
      else: code.setdefault(role, []).append(isa.inline(ins) if isinstance(ins, isa.Tensix) else int(ins))
    return pack_program({r: struct.pack(f"<{len(words)}I", *words) for r, words in code.items()})
