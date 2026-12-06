import unittest
import numpy as np
import torch
from tinygrad import Device, Tensor, dtypes

@unittest.skipUnless(Device.DEFAULT.split(":")[0] == "TT", "requires a Blackhole device")
class TestTTElementwise(unittest.TestCase):
  def test_half_precision_and_ring_wrap(self):
    for dt in (dtypes.bfloat16,dtypes.float16):
      for size in (256,2**21):
        with self.subTest(dtype=dt,size=size):
          a = (np.arange(size,dtype=np.float32)%127)-64
          x = Tensor(a).cast(dt).realize()
          y = Tensor(a+.5).realize()
          scalar = Tensor([3.]).realize()
          for result,expected in ((-x,-a),(x+x,2*a),(x+y,2*a+.5),(x+scalar,a+3)):
            np.testing.assert_array_equal(result.float().numpy(),expected)

  def test_half_rounding(self):
    a = np.linspace(-30.0, 30.0, 4096, dtype=np.float32)
    a = np.where(np.abs(a) < 1e-3, 1.0, a)
    for dt, ref_dt, tol in ((dtypes.float16, torch.float16, 2e-2), (dtypes.bfloat16, torch.bfloat16, 2e-1)):
      ref = torch.from_numpy(a).to(ref_dt).float().numpy()
      for store in (False, True):
        x = Tensor(a).cast(dt)
        got = (x.realize() if store else x).float().numpy()
        np.testing.assert_allclose(got, ref, atol=tol, rtol=2e-2)
        # Verify narrowing actually rounded FP32 mantissa bits rather than acting as a no-op
        self.assertGreater(np.max(np.abs(got - a)), 1e-4)

  def test_integer_cast_and_bit_patterns(self):
    values = np.resize(np.array([0.,-.9,.9,12345.9,-12345.9,2**24,-2**24,2147483520.,-2147483648.],np.float32),256)
    np.testing.assert_array_equal(Tensor(values).cast(dtypes.int32).numpy(),values.astype(np.int32))
    words = np.arange(256,dtype=np.uint32)
    x = Tensor(words.view(np.float32)).bitcast(dtypes.uint32) ^ 1
    np.testing.assert_array_equal(x.bitcast(dtypes.float32).numpy().view(np.uint32),words ^ 1)
    # Normal non-subnormal 16-bit float patterns survive bitcast round-trip natively
    for dt, base in ((dtypes.float16, 0x0400), (dtypes.bfloat16, 0x0080)):
      words16 = (base + np.arange(256, dtype=np.uint16) * 37).astype(np.uint16)
      x = Tensor(words16).bitcast(dt).contiguous().realize()
      np.testing.assert_array_equal(x.bitcast(dtypes.uint16).numpy(), words16)

  def test_rand_bits(self):
    Tensor.manual_seed(7)
    actual = Tensor.rand((64,64)).numpy()
    Tensor.manual_seed(7)
    np.testing.assert_array_equal(actual,Tensor.rand((64,64),device="CPU").numpy())

if __name__ == "__main__": unittest.main()
