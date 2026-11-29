"""helpers for hand-written TT UIR. they declare buffers and structured TT/TPU-style control/sync: everything else is plain UOps.

a kernel is one SPMD graph run by every core. memory spaces mirror TPU Pallas:
  AddrSpace.GLOBAL   DRAM (HBM): explicit NoC reads/writes only
  AddrSpace.HOST     pinned host memory over PCIe: explicit reads/writes only
  AddrSpace.LOCAL    Tensix L1 (VMEM): unpacked/packed by Tensix, multi-buffered CBs (`depth > 1`), `l1_arg`, `l1_grid`
  AddrSpace.SCALAR   RISC-V scalar L1 (SMEM): control flow, step tables, indirect indices, scalar RISC code
  AddrSpace.REG      Dst (32-bit FP32/INT32): MVMUL accumulators, SFPU values, outputs waiting to be packed

stores between GLOBAL/HOST and LOCAL/SCALAR are the NoC traffic:
  l1.after(l1.store(global))  NoC read: readers use the buffer after the store
  global_region.store(l1)     NoC write
  grid_buf[y, x].store(...)   a store to another core's copy of an l1_grid buffer; over a range of cores it's a multicast

rules every kernel follows (the verifier will check them):
  1. a global buffer only appears in a store whose other side is L1 (a NoC read or write). compute only touches L1 and Dst
  2. those stores are only inside stream ranges (ranges that enclose NoC traffic, always the outermost), or outside every range
  3. each moves one contiguous region of 2 KiB or more, unless it's a core's whole share of a small tensor

layout, the same for every device tensor (probed on card 0/1, see the "Blackhole Unpacker Elementwise Multiply" notes):
  - stored face-tiled, never row-major: the last two dims [R, C] become [R/h][C/16][h][16]. faces are 16 wide; h is 16, or R itself
    when R < 16 (decode activations: h = tokens, which for one token is row-major). tilizing in a kernel costs a whole extra
    unpack + move + pack per tile on the units the kernel needs, so tensors arrive tiled
  - C pads to 16 and R to h, with zeros. padding is only needed in memory, nothing pads a loop
  - zeros keep themselves: matmul, add, sub and mul of zero-padded inputs give zero padding. after an op with f(0) != 0 (exp,
    recip, bias) the padding has to be zeroed again before it reaches a K dimension
  - block floats: C % 16 == 0 is a format rule (16 values share an exponent). a bfp4 run that starts inside a 256-value exponent
    group must not cross into the next one, so bfp4 faces stay 256-aligned

what the FPU needs, and only at the edges:
  - MVMUL is Dst[8x16] += SrcB[8x16] @ SrcA[16x16]. rows past M and columns past N are junk that's never packed. columns k >= K of
    SrcB or rows k >= K of SrcA must be zero, one of the two is enough: zero-padded storage gives that for free
  - ELWADD/ELWSUB/ELWMUL need no padding: each lane only reads its own inputs
  - MVMUL and ELWMUL always accumulate (Dst +=), so a fresh accumulator is zeroed first: ZEROACC, ~1 cycle. the SFPU reading a
    ZEROACC'd row is undefined, so a Dst value the SFPU reads first is zeroed with real stores
  - unpack and pack counts are per datum. a run starts 16-byte aligned: 8 bf16, 4 f32, 16 bfp8 values
  - a pack (minimum 1 datum) zero-fills after its data to the next 16 bytes, and with a format conversion (f32 -> bf16) out to 32-64
    bytes. the zeros overwrite what's there, so every packed output row needs its own slot padded that far
  - pack can untilize for free: a strided PACR reads Dst rows r, r+8, r+16, r+24 and writes them densely, so if MVMUL puts column
    block j of an output strip at Dst rows 8j..8j+7, packing a row-major row costs the same as a tilized pack (probed: 64-wide,
    16-bit Dst only; f32 Dst needs swizzle_32b and isn't probed). the unpacker can't do the reverse, so inputs stay tiled
  - fidelity: per phase SrcA keeps 5 mantissa bits and SrcB 7. bfp4 is exact in one phase either side, bfp8 only in SrcB
"""
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop import Ops
from tinygrad.uop.ops import UOp, PatternMatcher, UPat, graph_rewrite

WORKERS = 140   # Tensix workers, numbered column-major: worker i is at NoC (x, y) = (i // 10, i % 10)

def dram_arg(slot:int, shape:tuple, dtype:DType, tiles:tuple[int, ...]|None=None) -> UOp:
  """a device DRAM parameter, optionally carrying XLA-style tiled layout metadata (e.g. (16, 16) faces, (32, 32) tiles, (1, 16) row-major)"""
  return UOp.param(slot, dtype, shape, addrspace=AddrSpace.GLOBAL, tiles=tiles)

def host_arg(slot:int, shape:tuple, dtype:DType, tiles:tuple[int, ...]|None=None) -> UOp:
  """a pinned host-memory parameter accessed over PCIe"""
  return UOp.param(slot, dtype, shape, addrspace=AddrSpace.HOST, tiles=tiles)

def l1_arg(slot:int, shape:tuple, dtype:DType, tiles:tuple[int, ...]|None=None) -> UOp:
  """an L1 buffer that outlives the kernel: the same address on every worker, as [worker][*shape]. kernels pass activations
  through these instead of DRAM. [my id] is this core's copy, any other worker's is a NoC access"""
  return UOp.param(slot, dtype, (WORKERS, *shape), addrspace=AddrSpace.LOCAL, tiles=tiles)

def faces(x:UOp, rows:int, cols:int, h:int=16) -> UOp:
  """the logical [..., rows, cols] view of a face-tiled buffer stored as [..., rows/h, cols/16, h, 16]"""
  lead = x.shape[:-4]
  assert x.shape[-4:] == (rows // h, cols // 16, h, 16), f"{x.shape} is not a face-tiled [{rows}, {cols}]"
  n = len(lead)
  return x.permute(tuple(range(n)) + (n, n + 2, n + 1, n + 3)).reshape((*lead, rows, cols))

def if_(cond:UOp, *effects:UOp) -> UOp:
  """structured conditional guard over void effects (early exit, merger-only path, inactive batch-slot skip)"""
  return UOp.if_(cond, *effects)

def wait(send:UOp, count:UOp|int|None=None) -> UOp:
  """cross-core synchronization barrier after a remote store/send, with optional runtime arrival count"""
  if count is None: return send.barrier()
  return send.barrier(UOp.const(count) if isinstance(count, int) else count)

def iota(n:int, slot:int) -> UOp:
  """1-D [0..n-1] index vector in 2 UOps (RANGE + STAGE), avoiding Tensor.arange's pad-and-sum expansion"""
  r = UOp.range(n, slot)
  return r.stage(r)

def abs_(x:UOp) -> UOp:
  """elementwise |x| in 2 UOps (NEG + MAX), avoiding x * sign(x)'s 10-UOp expansion"""
  return x.maximum(UOp(Ops.NEG, (x,)))

def tt_wmma(a:UOp, b:UOp, acc:UOp, dims:tuple[int, int, int], fidelity:int|None=None) -> UOp:
  """Tenstorrent MVMUL with optional math fidelity (1=LoFi, 2=HiFi2, 4=HiFi4)"""
  return UOp.wmma(a, b, acc, dims, 1, fidelity=fidelity)

_pm_uir_clean = PatternMatcher([
  # fold trivial int identities created by index builders (e.g. col - 0 -> mul 0 -1 -> add col 0)
  (UPat(Ops.MUL, src=(UPat.cvar("a", dtypes.weakint), UPat.cvar("b", dtypes.weakint))), lambda a, b: UOp.const(a.val * b.val)),
  (UPat(Ops.ADD, src=(UPat.cvar("a", dtypes.weakint), UPat.cvar("b", dtypes.weakint))), lambda a, b: UOp.const(a.val + b.val)),
  (UPat(Ops.ADD, src=(UPat.var("x"), UPat.const(0, dtypes.weakint))), lambda x: x),
  (UPat(Ops.ADD, src=(UPat.const(0, dtypes.weakint), UPat.var("x"))), lambda x: x),
  (UPat(Ops.MUL, src=(UPat.var("x"), UPat.const(1, dtypes.weakint))), lambda x: x),
  (UPat(Ops.MUL, src=(UPat.const(1, dtypes.weakint), UPat.var("x"))), lambda x: x),
  (UPat(Ops.MUL, src=(UPat.var("x"), UPat.const(0, dtypes.weakint))), lambda x: x.const_like(0)),
  (UPat(Ops.MUL, src=(UPat.const(0, dtypes.weakint), UPat.var("x"))), lambda x: x.const_like(0)),
])

def simplify_uir(root:UOp) -> UOp:
  """fold trivial index-arithmetic identities without altering STORE/AFTER/END/IF/BUFFER/WMMA structure"""
  return graph_rewrite(root, _pm_uir_clean, name="simplify_uir")

class TTBuffers:
  """declares a kernel's L1 (VMEM), SMEM (SCALAR), and Dst (REG) buffers. slots are numbered per addrspace in declaration order"""
  def __init__(self, grid:tuple[int, ...]|None=None):
    self.grid, self._next = grid, {AddrSpace.LOCAL: 0, AddrSpace.SCALAR: 0, AddrSpace.REG: 0}
  def _decl(self, shape:tuple, dtype:DType, addrspace:AddrSpace, tiles:tuple[int, ...]|None=None, depth:int=1) -> UOp:
    slot, self._next[addrspace] = self._next[addrspace], self._next[addrspace] + 1
    return UOp.placeholder(shape, dtype, slot, addrspace, tiles=tiles, depth=depth)
  def l1(self, shape:tuple, dtype:DType, tiles:tuple[int, ...]|None=None, depth:int=1) -> UOp:
    """a Tensix L1 (VMEM) buffer. filled inside a stream range, `depth` sets multi-buffered CB page count"""
    return self._decl(shape, dtype, AddrSpace.LOCAL, tiles=tiles, depth=depth)
  def smem(self, shape:tuple, dtype:DType) -> UOp:
    """a RISC-V scalar L1 (SMEM) buffer for control flow, step tables, indirect indices, and scalar RISC loops"""
    return self._decl(shape, dtype, AddrSpace.SCALAR)
  def dst(self, shape:tuple, dtype:DType=dtypes.float32) -> UOp:
    """a region of Dst: MVMUL accumulators, SFPU values, outputs waiting to be packed"""
    return self._decl(shape, dtype, AddrSpace.REG)
  def l1_grid(self, shape:tuple, dtype:DType, tiles:tuple[int, ...]|None=None, depth:int=1) -> UOp:
    """every core's copy of an L1 buffer, as [*grid, *shape]. [my_core] is local, anything else is remote/multicast"""
    assert self.grid is not None, "l1_grid needs the kernel's grid"
    return self.l1((*self.grid, *shape), dtype, tiles=tiles, depth=depth)
