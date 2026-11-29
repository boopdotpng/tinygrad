import unittest
from tinygrad import dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import UOp
from tinygrad.uop.uir import render_uir, parse_uir
from tinygrad.renderer.tt.build import TTBuffers, dram_arg, host_arg, if_, wait, iota, abs_, tt_wmma
from tinygrad.renderer.tt.verify import verify_tt_uir
from extra.tt.qwen38_batch import KERNELS as QWEN38_B32, make_kernels

class TestTTUIR(unittest.TestCase):
  def test_qwen38_batch32_round_trip_and_verify(self):
    for name, fxn in QWEN38_B32.items():
      with self.subTest(name):
        sink = fxn()
        self.assertIs(parse_uir(render_uir(sink, color=False)), sink)
        vr = verify_tt_uir(sink, name)
        self.assertTrue(vr.ok, "\n".join(vr.errors))

  def test_qwen38_batch64_round_trip_and_verify(self):
    for name, fxn in make_kernels(batch=64, slots=64).items():
      with self.subTest(name):
        sink = fxn()
        self.assertIs(parse_uir(render_uir(sink, color=False)), sink)
        vr = verify_tt_uir(sink, name)
        self.assertTrue(vr.ok, "\n".join(vr.errors))

  def test_block_float_dtypes(self):
    # an element is one value; bytes only exist for whole 16-value exponent groups. a 32x32 tile keeps its archive size
    self.assertEqual((dtypes.bfp4_b.nbytes(1024), dtypes.bfp8_b.nbytes(1024), dtypes.bfp4_b.nbytes(16 * 1024)), (576, 1088, 9216))
    self.assertEqual(dtypes.bfp4_b.numel(9216), 16 * 1024)
    with self.assertRaises(TypeError): _ = dtypes.bfp4_b.itemsize
    with self.assertRaises(AssertionError): dtypes.bfp4_b.nbytes(1000)
    w = UOp.param(1, dtypes.bfp4_b, (14, 1377, 16, 32, 32), tiles=(32, 32))
    self.assertIs(parse_uir(render_uir(w.sink(), color=False)), w.sink())

  def test_block_float_buffer(self):
    buf = UOp.new_buffer("NULL", 16 * 1024, dtypes.bfp4_b)
    self.assertEqual(buf.buffer.nbytes, 9216)

  def test_slots_in_declaration_order(self):
    b = TTBuffers(grid=(2, 3))
    bufs = [b.l1((4,), dtypes.bfloat16, depth=2), b.dst((4,)), b.smem((4,), dtypes.uint32),
            b.l1((4,), dtypes.bfloat16), b.l1_grid((4,), dtypes.bfloat16, tiles=(16, 16), depth=2)]
    self.assertEqual([(u.base.arg.addrspace, u.base.arg.slot) for u in bufs],
                     [(AddrSpace.LOCAL, 0), (AddrSpace.REG, 0), (AddrSpace.SCALAR, 0),
                      (AddrSpace.LOCAL, 1), (AddrSpace.LOCAL, 2)])
    self.assertIsNot(bufs[0], bufs[3])
    self.assertEqual(bufs[0].base.arg.depth, 2)
    self.assertEqual(bufs[4].shape, (2, 3, 4))
    self.assertEqual(bufs[4].base.arg.tiles, (16, 16))

  def test_tpu_uir_constructs_round_trip(self):
    x = dram_arg(0, (32, 32), dtypes.bfloat16, tiles=(16, 16))
    h = host_arg(1, (4,), dtypes.uint32)
    b = TTBuffers(grid=(4,))
    c = UOp.special(4, "gidx0")
    sm = b.smem((4,), dtypes.uint32)
    l1 = b.l1((32, 32), dtypes.bfloat16, tiles=(16, 16), depth=2)
    g = b.l1_grid((32,), dtypes.float32)
    sm = sm.after(sm.store(h))
    l1 = l1.after(l1.store(x))
    idx = iota(32, 0)
    vals = abs_(l1[0].cast(dtypes.float32)) + idx.cast(dtypes.float32)
    send = if_(c < sm[0].cast(dtypes.int), g[0].store(vals))
    ready = wait(send, sm[0])
    sink = g[c].store(g.after(ready)[0]).sink()
    text = render_uir(sink, color=False)
    self.assertIn("addrspace=HOST", text)
    self.assertIn("addrspace=SCALAR", text)
    self.assertIn("tiles=[16 16]", text)
    self.assertIn("depth=2", text)
    self.assertIn(" = if ", text)
    self.assertIn(" = barrier ", text)
    self.assertIs(parse_uir(text), sink)

  def test_verifier_catches_bugs(self):
    # Rule 1: direct ALU read of GLOBAL param
    x, y = dram_arg(0, (32,), dtypes.float32), dram_arg(1, (32,), dtypes.float32)
    vr = verify_tt_uir(y.store(x + 1.0).sink(), "direct_global")
    self.assertFalse(vr.ok)
    self.assertTrue(any("Rule 1" in e for e in vr.errors))

    # Rule 3: small transfer is a lint, NOT an error
    b = TTBuffers()
    lx = b.l1((32,), dtypes.float32)
    lx = lx.after(lx.store(x))
    vr3 = verify_tt_uir(y.store(lx).sink(), "small_xfer")
    self.assertTrue(vr3.ok, vr3.errors)
    self.assertTrue(any("Rule 3 lint" in l for l in vr3.lints))

    # Rule 4: loop-carried REG buffer read without .after(range)
    b4 = TTBuffers()
    acc = b4.dst((32,))
    acc = acc.after(acc.store(0.0))
    r = UOp.range(4, 0)
    vr4 = verify_tt_uir(acc.store(acc + 1.0).end(r).sink(), "missing_after")
    self.assertFalse(vr4.ok)
    self.assertTrue(any("Rule 4" in e for e in vr4.errors))
    # adding .after(r) fixes it
    vr4_ok = verify_tt_uir(acc.store(acc.after(r) + 1.0).end(r).sink(), "with_after")
    self.assertTrue(vr4_ok.ok, vr4_ok.errors)

    # Rule 5: possibly negative RANGE bound
    v = UOp.variable("n", 0, 10)
    rn = UOp.range(v - 5, 0)
    b5 = TTBuffers()
    t5 = b5.dst((1,))
    vr5 = verify_tt_uir(t5.store(0.0).end(rn).sink(), "neg_bound")
    self.assertFalse(vr5.ok)
    self.assertTrue(any("Rule 5" in e for e in vr5.errors))

    # Rule 7: Dst capacity overflow (> 8192 elements)
    b7 = TTBuffers()
    big = b7.dst((9, 1024))
    vr7 = verify_tt_uir(big.store(0.0).sink(), "dst_overflow")
    self.assertFalse(vr7.ok)
    self.assertTrue(any("Rule 7" in e for e in vr7.errors))

    # Rule 8: SCALAR (SMEM) cannot feed WMMA data directly
    b8 = TTBuffers()
    sa = b8.smem((1, 32), dtypes.bfloat16)
    sb = b8.l1((1, 1024), dtypes.bfloat16)
    sc = b8.dst((1, 32))
    vr8 = verify_tt_uir(sc.store(tt_wmma(sa, sb, sc, (32, 1, 32), fidelity=4)).sink(), "smem_wmma")
    self.assertFalse(vr8.ok)
    self.assertTrue(any("Rule 8" in e for e in vr8.errors))

if __name__ == "__main__":
  unittest.main()
