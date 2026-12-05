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

  def test_lowering(self): # a tinygrad kernel, lowered by the TT renderer
    self.assertEqual((tt(range(300)) + 1).tolist(), list(range(1, 301)))

if __name__ == "__main__":
  unittest.main()
