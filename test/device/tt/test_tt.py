import functools, unittest, numpy as np
from tinygrad import Tensor, Device, TinyJit, Variable, dtypes
from tinygrad.device import Buffer
from tinygrad.uop.ops import UOp, Ops, KernelInfo, ProgramInfo
from tinygrad.renderer.tt import pack_program
from tinygrad.runtime.ops_tt import RING_DEPTH

@functools.cache
def plus_one(n:int) -> tuple[bytes, int]:
  """x + 1 on n float32s, the kernel tinygrad schedules for it lowered by the TT compiler against the layout a realized [n]
  buffer gets (dense rows of 16 in T(8) tiles) -> the packed program and the workers it runs on"""
  from tinygrad.renderer.tt import lower, tile, uir
  from tinygrad.renderer.tt.dtype import dtypes as tt_dtypes
  from tinygrad.renderer.tt.layout import default_layout, of_tuple
  lay, pitch = of_tuple(default_layout((n,), dtypes.float32))
  ((k, _),) = uir.tinygrad_calls((Tensor.empty(n, dtype=dtypes.float32, device="CPU") + 1).contiguous())
  args = [uir.Arg(f"b{i}", i, tt_dtypes.fp32, (-(-n // pitch), pitch), lay) for i in range(2)]
  workers = 10 * int(Device[Device.DEFAULT].renderer.target.get("cols", 14)) - 2
  images, layout, _, _ = lower.lower(tile.tile(k, workers, pitch), args)
  return pack_program(images, layout.ctrl_bytes), workers

def add_one(out:UOp, inp:UOp) -> UOp:
  assert out.numel() % 128 == 0, "whole 8 x 16 tiles"
  image, workers = plus_one(out.numel())
  sink = UOp.sink(out.base, inp.base, arg=KernelInfo(f"plus_one_{out.numel()}"))
  info = ProgramInfo.from_sink(sink, Device[Device.DEFAULT].renderer.target)
  info = ProgramInfo((workers, 1, 1), (1, 1, 1), info.params, info.globals, (0,), (1,), info.target)
  return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR), UOp(Ops.SOURCE, arg=""), UOp(Ops.BINARY, arg=image)), arg=info)

def tt(x, dtype=np.float32) -> Tensor: return Tensor(np.array(x, dtype=dtype), device=Device.DEFAULT).realize()
def empty(n:int) -> Tensor: return Tensor.empty(n, dtype=dtypes.float32, device=Device.DEFAULT).contiguous().realize()
def add(x:Tensor) -> Tensor: return Tensor.custom_kernel(empty(x.numel()), x, fxn=add_one)[0]

@unittest.skipUnless(Device.DEFAULT.split(":")[0] == "TT", "requires a TT device")
class TestTT(unittest.TestCase):
  def test_copy(self): # two buffers of a size share a staging buffer, so a copy that didn't happen reads the other's data
    for n in (1, 64, 4097, 1 << 20, (16 << 20) + 3):
      a, b = (np.random.randint(0, 255, n, dtype=np.uint8) for _ in range(2))
      ta, tb = tt(a, np.uint8), tt(b, np.uint8)
      for t, data in ((ta, a), (tb, b), (ta, a)): self.assertTrue(np.array_equal(t.numpy(), data))

  def test_copy_views(self): # an end that isn't 64 byte aligned goes through L1 a chunk at a time
    dram, host = Buffer(Device.DEFAULT, n:=1 << 18, preallocate=True), Buffer("CPU", n, preallocate=True)
    host.host[:] = bytes(np.random.randint(0, 255, n, dtype=np.uint8))
    dram.copy_from(host)
    for off, sz in ((0, 4096), (4, 100), (13, 4099), (64, 64), (1, 1), (4097, 30000), (3, 200000)):
      view, new = dram.view(sz, off).ensure_allocated(), Buffer("CPU", sz, initial_value=bytes((i * 7 + off) & 0xff for i in range(sz)))
      self.assertEqual(bytes(view.as_memoryview()), bytes(host.host[off:off+sz]))
      view.copy_from(new)
      host.host[off:off+sz] = new.host[:]
    self.assertEqual(bytes(dram.as_memoryview()), bytes(host.host[:]))

  def test_copy_dram_to_dram(self):
    a, data = Buffer(Device.DEFAULT, 1 << 16, preallocate=True), bytes(np.random.randint(0, 255, 1 << 16, dtype=np.uint8))
    b = Buffer(Device.DEFAULT, 1 << 16, initial_value=data)
    a.copy_from(b)
    self.assertEqual(bytes(a.as_memoryview()), data)
    a.view(1000, 77).ensure_allocated().copy_from(b.view(1000, 5).ensure_allocated())
    self.assertEqual(bytes(a.as_memoryview())[77:1077], data[5:1005])

  def test_many_host_buffers(self): # more than tt-kmd can pin at once
    for n in range(1, 40): self.assertEqual(tt(range(n * 1000)).tolist(), list(range(n * 1000)))

  def test_free_reuses_dram(self):
    alloc = Device[Device.DEFAULT].allocator
    alloc.free_cache()  # compare free lists with the reuse cache empty on both sides
    for _ in range(4):
      free = [sum(len(v) for v in lv.values()) for lv in alloc.dram.storage]
      for _ in range(8): tt(np.arange(1 << 16)).numpy()
      alloc.free_cache()
      self.assertEqual([sum(len(v) for v in lv.values()) for lv in alloc.dram.storage], free)

  def test_program(self): self.assertEqual(add(tt(range(128))).tolist(), list(range(1, 129)))

  @unittest.skip("the TT compiler doesn't take runtime scalars in tile math yet")
  def test_program_variable(self):
    a = tt(range(16))
    for i in (0, 1, 100):
      self.assertEqual(add(a, Tensor(Variable("n", 0, 1000, dtypes.int).bind(i))).tolist(), [x + i for x in range(16)])

  def test_fp32_matmul_cancellation(self):
    # The second product cancels the TF32-representable part of the first.
    a = np.tile(np.array([1 + 2**-18, -1], np.float32), (8, 8))
    b = np.ones((16, 16), np.float32)
    np.testing.assert_array_equal((tt(a) @ tt(b)).numpy(), a @ b)

  def test_jit_tiled_matmul(self):
    @TinyJit
    def mm(a, b): return (a @ b).realize()
    b = np.arange(17*6, dtype=np.float32).reshape(17, 6)
    for i in range(3):
      a = np.arange(9*17, dtype=np.float32).reshape(9, 17) + i
      np.testing.assert_array_equal(mm(tt(a), tt(b)).numpy(), a @ b)

  def test_sfpu_fp32_edges(self):
    bits = np.array([1, 0x007fffff, 0x00800000, 0x3f7fffff, 0x3f800001, 0x7f800000, 0x7fc00001], np.uint32)
    x = bits.view(np.float32)
    np.testing.assert_allclose(tt(x).log2().numpy(), np.log2(x), rtol=2e-6)
    i = np.array([-2**31, -16777217, -1, 0, 1, 16777217, 2**31-1], np.int32)
    np.testing.assert_array_equal(tt(i, np.int32).float().numpy(), i.astype(np.float32))

  def test_integer_lane_width(self):
    for dtype in (np.uint8, np.int8, np.uint16, np.int16):
      with self.subTest(dtype=dtype):
        lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
        a = np.array([lo, 1, hi, hi-1], dtype)
        x = tt(a, dtype)
        # An intermediate sum must wrap before widening, even in a fused kernel.
        np.testing.assert_array_equal(((x+x).int() < x.int()).numpy(), (a+a).astype(np.int32) < a.astype(np.int32))

  def test_long_words(self):
    a = np.resize(np.array([0, 2**32-1, 2**53+1, -(2**62), -1], np.int64), (11, 17))
    b = np.roll(a, 1, axis=1)
    x, y = tt(a, np.int64), tt(b, np.int64)
    np.testing.assert_array_equal((x+y).numpy(), a+b)
    np.testing.assert_array_equal((x*y).numpy(), a*b)
    np.testing.assert_array_equal((x<y).numpy(), a<b)

  def test_program_chain(self): # one batch: the copy in, three launches that depend on each other, the copy out
    x = Tensor(np.arange(128, dtype=np.float32), device=Device.DEFAULT)
    self.assertEqual(add(add(add(x))).tolist(), list(range(3, 131)))

  def test_program_cache(self): # many programs, each run twice: the CP fetches each into its L1 before it launches
    for _ in range(2):
      for n in range(128, 128 * 40, 128): self.assertEqual(add(tt(range(n))).tolist(), list(range(1, n + 1)))

  def test_jit(self):
    @TinyJit
    def f(a): return add(add(a)).realize()
    for i in range(6): self.assertEqual(f(tt(range(i, i + 128))).tolist(), list(range(i + 2, i + 130)))

  @unittest.skip("the TT compiler doesn't take runtime scalars in tile math yet")
  def test_jit_variable(self):
    @TinyJit
    def f(a, n): return add(a, Tensor(n)).realize()
    a = tt(range(16))
    for i in range(1, 6): self.assertEqual(f(a, Variable("n", 0, 1000, dtypes.int).bind(i)).tolist(), list(range(i, i + 16)))

  def test_ring_wraps(self): # a queue is RING_DEPTH entries: submit past it without synchronizing
    a = tt(range(128))
    for _ in range(RING_DEPTH * 3): a = add(a).realize()
    self.assertEqual(a.tolist(), list(range(RING_DEPTH * 3, RING_DEPTH * 3 + 128)))

  def test_ring_full(self): # the dram copies take longer than their submits: the host has to wait for a free ring entry
    a, b = (Buffer(Device.DEFAULT, n:=64 << 20, preallocate=True) for _ in range(2))
    host = Buffer("CPU", n, initial_value=np.random.randint(0, 255, n, dtype=np.uint8).data)
    a.copy_from(host)
    for i in range(RING_DEPTH * 2): (a, b)[(i + 1) % 2].copy_from((a, b)[i % 2])
    self.assertEqual(bytes(a.as_memoryview()), bytes(host.host[:]))

  def test_embedding(self):
    from tinygrad import nn
    ids = np.array([[0, 7, 7], [32767, -1, 32768]], dtype=np.int32)
    for width in (1, 17):
      with self.subTest(width=width):
        w = np.arange(32768 * width, dtype=np.float32).reshape(-1, width)
        emb = nn.Embedding(len(w), width)
        emb.weight = tt(w)
        expected = np.where(((0 <= ids) & (ids < len(w)))[..., None], w[ids.clip(0, len(w)-1)], 0)
        np.testing.assert_array_equal(emb(tt(ids, np.int32)).numpy(), expected)

  def test_embedding_gradient(self):
    from tinygrad import nn
    ids = np.array([18, 4, 4, -1, 19, 4, 0], dtype=np.int32)
    for width in (1, 17, 32):
      with self.subTest(width=width):
        emb = nn.Embedding(19, width)
        emb.weight = tt(np.zeros((19, width)))
        grad = np.arange(ids.size * width, dtype=np.float32).reshape(-1, width)
        valid = (ids >= 0) & (ids < 19)
        expected = np.zeros((19, width), dtype=np.float32)
        np.add.at(expected, ids[valid], grad[valid])
        result = emb(tt(ids, np.int32)).gradient(emb.weight, gradient=tt(grad))[0]
        np.testing.assert_array_equal(result.numpy(), expected)

  def test_two_input_row_reductions(self):
    a = np.arange(170, dtype=np.float32).reshape(10, 17) - 80
    b = a[::-1].copy()
    x, y = tt(a), tt(b)
    np.testing.assert_array_equal((x + y).sum(-1).numpy(), (a + b).sum(-1))
    np.testing.assert_array_equal((x * y).sum(-1).numpy(), (a * b).sum(-1))

  def test_fp32_broadcast_precision(self):
    # Every operand carries bits below TF32 precision. Subtraction makes their loss observable at each output position.
    x = np.ones((19, 37), dtype=np.float32)
    for shape in ((1, 37), (19, 1), (1, 1)):
      with self.subTest(shape=shape):
        b = 1 + (1 + np.arange(np.prod(shape), dtype=np.float32).reshape(shape)) * np.float32(2**-20)
        np.testing.assert_array_equal((tt(b) - tt(x)).numpy(), b - x)

  def test_tile_predicates(self):
    a = np.resize(np.array([-0., 0., -3., 2., -np.inf, np.inf, np.nan], dtype=np.float32), (10, 17))
    x = tt(a)
    np.testing.assert_array_equal((x == 0).numpy(), a == 0)
    np.testing.assert_array_equal(((x == 0) | (x < -1)).numpy(), (a == 0) | (a < -1))
    np.testing.assert_array_equal(((x == 0) & (x < 1)).numpy(), (a == 0) & (a < 1))

  def test_lowering(self): # a tinygrad kernel, lowered by the TT renderer
    self.assertEqual((tt(range(300)) + 1).tolist(), list(range(1, 301)))

if __name__ == "__main__":
  unittest.main()
