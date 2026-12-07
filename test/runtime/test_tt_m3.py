import unittest
import numpy as np
from tinygrad import Device, Tensor, dtypes

@unittest.skipUnless(Device.DEFAULT.split(":")[0]=="TT", "requires a Blackhole device")
class TestTTMatmul(unittest.TestCase):
  def test_native_precision(self):
    rng = np.random.default_rng(17)
    for dt,atol,rtol in ((dtypes.float32,3.5e-3,2e-3),(dtypes.float16,5e-3,5e-3),(dtypes.bfloat16,.025,.01)):
      with self.subTest(dtype=dt):
        a,b = [Tensor(rng.uniform(-1,1,(64,64)).astype(np.float32)).cast(dt).realize() for _ in range(2)]
        ref = a.float().numpy() @ b.float().numpy()
        np.testing.assert_allclose((a@b).float().numpy(),ref,atol=atol,rtol=rtol)

  def test_transposed_weight_and_fused_bias_silu(self):
    rng = np.random.default_rng(123)
    a = rng.integers(-3,4,(64,96)).astype(np.float32)/8
    w = rng.integers(-3,4,(128,96)).astype(np.float32)/8
    b = rng.integers(-8,9,128).astype(np.float32)/8
    def run(device):
      x,weight,bias = [Tensor(v,device=device).cast(dtypes.bfloat16).realize() for v in (a,w,b)]
      return ((x@weight.T)+bias).silu().float().numpy()
    np.testing.assert_allclose(run(Device.DEFAULT),run("CPU"),atol=.02,rtol=.01)

  def test_split_k(self):
    rng = np.random.default_rng(812)
    a,b = [rng.integers(-1,2,shape,dtype=np.int8).astype(np.float32) for shape in ((16,4096),(4096,4096))]
    x,y = [Tensor(v).cast(dtypes.bfloat16).realize() for v in (a,b)]
    got = (x@y).float().numpy()
    expected = Tensor(a@b,device="CPU").cast(dtypes.bfloat16).float().numpy()
    np.testing.assert_array_equal(got,expected)

if __name__ == "__main__": unittest.main()
