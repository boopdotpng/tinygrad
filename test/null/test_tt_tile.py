import unittest
from tinygrad import Tensor, Variable, dtypes
from tinygrad.helpers import Target, prod
from tinygrad.uop.ops import Ops, UOp, AxisType
from tinygrad.codegen import full_rewrite_to_sink
from tinygrad.renderer.tt import TTRenderer

REN = TTRenderer(Target("TT", arch="p150a"))
def E(*shape, dtype=dtypes.bfloat16) -> Tensor: return Tensor.empty(*shape, dtype=dtype, device="TT")
def tiled(t:Tensor) -> list[UOp]: # the uops of the kernels of t as the renderer lowers them, scheduling doesn't open the device
  asts = [c.src[0] for c in t.schedule_linear().toposort() if c.op is Ops.CALL and c.src[0].op is Ops.SINK]
  return [u for ast in asts for u in full_rewrite_to_sink(ast, REN).toposort()]
def wmmas(t:Tensor) -> list[UOp]: return [u for u in tiled(t) if u.op is Ops.WMMA]
def lanes(u:UOp) -> int: return prod(int(r.vmax + 1) for r in u.ranges if r.axis_type is AxisType.UPCAST)

class TestTTTile(unittest.TestCase):
  def test_mvmul(self):
    w = wmmas(E(16, 128) @ E(128, 256))
    self.assertEqual([lanes(u) for u in w], [8 * 16 * 16])
    self.assertEqual(w[0].shape, ()) # made before the expander, its operands are scalars

  def test_int_matmul_is_not_mvmul(self): self.assertEqual(wmmas(E(16, 128, dtype=dtypes.int32) @ E(128, 256, dtype=dtypes.int32)), [])

  def test_gate(self): # a gate keeps a sum of products only if it selects 0
    a, b = E(16, 128, 1, dtype=dtypes.float32), E(1, 128, 256, dtype=dtypes.float32)
    mask = Tensor.empty(16, 128, 256, dtype=dtypes.bool, device="TT")
    uops = tiled(mask.where(a * b, 5).sum(1))
    self.assertFalse(any(u.op is Ops.WMMA for u in uops))
    self.assertTrue(any(u.op is Ops.CONST and u.arg == 5 for u in uops))
    self.assertEqual(wmmas(mask.where(a * b, 0).sum(1)), []) # it depends on M and N, neither operand can take it
    self.assertEqual(len(wmmas(mask[:1, :, :1].where(a * b, 0).sum(1))), 1)

  def test_many_k_ranges(self): # the K ranges a WMMA is still summed over are loops
    for u in wmmas(E(2, 16, 32, 32).conv2d(E(32, 16, 3, 3))): self.assertLessEqual(lanes(u), 8 * 16 * 16)

  def test_symbolic(self):
    v = Variable("s", 1, 64).bind(5)
    self.assertTrue(any(u.op is Ops.REDUCE for u in tiled((E(64, 128)[:v] * 2).sum(0))))
    self.assertEqual(len(wmmas(E(16, 128) @ E(64, 128)[:v].T)), 1)

if __name__ == "__main__":
  unittest.main()
