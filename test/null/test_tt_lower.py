import unittest
from dataclasses import replace
from tinygrad import Context, Tensor, dtypes, nn
from tinygrad.codegen import full_rewrite_to_sink
from tinygrad.codegen.late.linearizer import linearize
from tinygrad.device import Device
from tinygrad.helpers import Target
from tinygrad.renderer import Estimates
from tinygrad.renderer.tt import TTRenderer
from tinygrad.renderer.tt.access import AccessKind, analyze_access
from tinygrad.renderer.tt.rv32 import _cc
from tinygrad.runtime.ops_null import NullDevice
from tinygrad.uop.ops import AxisType, Ops, UOp

class _OfflineTT(TTRenderer):
  on_asm = None
  def __init__(self, target): super().__init__(replace(target, device="TT"))
  def asm(self, prg, lin):
    b = super().asm(prg, lin)
    if _OfflineTT.on_asm is not None: _OfflineTT.on_asm(prg, b)
    return b

class TestTTAccessPattern(unittest.TestCase):
  def test_conv2d_truncmod_hits_l1_window_hoisted(self):
    r5, r6 = UOp.range(2, 5, AxisType.LOOP, dtype=dtypes.int32), UOp.range(2, 6, AxisType.LOOP, dtype=dtypes.int32)
    r0 = UOp.range(32, 0, AxisType.LOOP, dtype=dtypes.int32)
    r1, r2 = UOp.range(5, 1, AxisType.LOOP, dtype=dtypes.int32), UOp.range(5, 2, AxisType.LOOP, dtype=dtypes.int32)
    r9, r10 = UOp.range(16, 9, AxisType.UPCAST, dtype=dtypes.int32), UOp.range(16, 10, AxisType.UPCAST, dtype=dtypes.int32)
    g1 = UOp(Ops.SPECIAL, src=(_cc(2),), arg="gidx1")
    mem = UOp.param(1, dtypes.float32, 2 * 393216)
    idx = ((((r5 << _cc(4)) + r10 + r1).alu(Ops.TRUNCMOD, _cc(24))) << _cc(9)) + \
          ((((r6 << _cc(4)) + r9 + r2).alu(Ops.TRUNCMOD, _cc(24))) << _cc(4)) + \
          r0 * _cc(12288) + g1 * _cc(393216)
    pat = analyze_access(mem.index(idx).load(), [r9, r10], loops=[r5, r6, r0, r1, r2])
    self.assertIs(pat.kind, AccessKind.L1_WINDOW)
    self.assertEqual(pat.window_bytes, 48640)
    self.assertEqual(pat.hoist_loops, (r1, r2))

  def test_wmma_transpose_and_row_bcast_bias(self):
    k_b, n_b = UOp.range(16, 20, AxisType.UPCAST, dtype=dtypes.int32), UOp.range(16, 21, AxisType.UPCAST, dtype=dtypes.int32)
    pm = UOp.param(2, dtypes.bfloat16, 12288)
    pat_bt = analyze_access(pm.index(n_b * _cc(16) + k_b).load(), [n_b, k_b], canonical_order=[n_b, k_b], allow_transpose=True)
    self.assertIs(pat_bt.kind, AccessKind.CONTIG)
    self.assertTrue(pat_bt.transpose)

    m_c, n_c = UOp.range(8, 22, AxisType.UPCAST, dtype=dtypes.int32), UOp.range(16, 23, AxisType.UPCAST, dtype=dtypes.int32)
    pb = UOp.param(3, dtypes.bfloat16, 256)
    pat_bias = analyze_access(pb.index(n_c).load(), [n_c, m_c], canonical_order=[n_c, m_c])
    self.assertIs(pat_bias.kind, AccessKind.ROW_BCAST)
    self.assertEqual((pat_bias.chunk_elems, pat_bias.strided_rows), (16, 8))

  def test_tile_uniform_gated_bulk_store(self):
    lane = UOp.range(256, 0, AxisType.UPCAST, dtype=dtypes.int32)
    g0 = UOp(Ops.SPECIAL, src=(_cc(138),), arg="gidx0")
    out = UOp.param(0, dtypes.float32, 138 * 256)
    st = out.index(g0 * _cc(256) + lane).store(UOp.const(1.0, dtypes.float32), g0 < _cc(100))
    pat = analyze_access(st, [lane])
    self.assertIs(pat.kind, AccessKind.CONTIG)
    self.assertIsNotNone(pat.tile_gate)

class TestTTUnifiedLowering(unittest.TestCase):
  def _with_offline_tt(self, on_asm=None):
    from tinygrad.device import select_renderer
    orig_tile, orig_rens = NullDevice.tile_shape, NullDevice.renderers
    NullDevice.tile_shape = (16, 16)
    NullDevice.renderers = [_OfflineTT]
    _OfflineTT.on_asm = on_asm
    select_renderer.cache_clear()
    Device["NULL"]
    def restore():
      _OfflineTT.on_asm = None
      NullDevice.tile_shape, NullDevice.renderers = orig_tile, orig_rens
      select_renderer.cache_clear()
    return restore

  def test_no_tt_import_in_codegen_init(self):
    import inspect, tinygrad.codegen as cg
    self.assertNotIn("renderer.tt", inspect.getsource(cg))

  def test_matmul_and_conv2d_wmma_compile_offline(self):
    blobs = []
    restore = self._with_offline_tt(lambda prg, b: blobs.append((prg.src[0].arg.name, len(b))))
    try:
      with Context(DEV="NULL", PARALLEL=0, SPEC=0):
        # bf16 transposed matmul + bias + silu
        a = Tensor.empty(64, 96, dtype=dtypes.bfloat16).realize()
        w = Tensor.empty(128, 96, dtype=dtypes.bfloat16).realize()
        b = Tensor.empty(128, dtype=dtypes.bfloat16).realize()
        ((a @ w.T) + b).silu().realize()
        # standalone K=16 matmul + bias
        a16 = Tensor.empty(64, 16, dtype=dtypes.bfloat16).realize()
        b16 = Tensor.empty(16, 64, dtype=dtypes.bfloat16).realize()
        bias16 = Tensor.empty(64, dtype=dtypes.bfloat16).realize()
        ((a16 @ b16) + bias16).realize()
        # Conv2d 32->32 (5x5) multi-reduce WMMA + hoisted L1_WINDOW
        x = Tensor.empty(2, 32, 24, 24, dtype=dtypes.float32).realize()
        cw = Tensor.empty(32, 32, 5, 5, dtype=dtypes.float32).realize()
        x.conv2d(cw).realize()
      self.assertEqual(len(blobs), 3)
      self.assertTrue(all(sz > 64 for _, sz in blobs))
    finally:
      restore()

  def test_beautiful_mnist_offline_compiles_with_l1_windows(self):
    import os
    os.environ.setdefault("BS", "2")
    import examples.beautiful_mnist as bm
    compiled, l1_windows, bcast_gathers = [], [], []
    orig_analyze = __import__("tinygrad.renderer.tt.access", fromlist=["analyze_access"]).analyze_access
    def checked_analyze(u, upcasts, **kwargs):
      pat = orig_analyze(u, upcasts, **kwargs)
      if pat.kind is AccessKind.L1_WINDOW: l1_windows.append((pat.window_bytes, len(pat.hoist_loops)))
      if pat.kind is AccessKind.GATHER and u.op is Ops.LOAD and not any(r in u.src[0].src[1].ranges for r in upcasts):
        bcast_gathers.append(u.src[0].src[1].render()[:80])
      return pat
    import tinygrad.renderer.tt.lower as tt_lower
    tt_lower.analyze_access = checked_analyze
    restore = self._with_offline_tt(lambda prg, b: compiled.append((prg.src[0].arg.name, len(b))))
    try:
      with Context(DEV="NULL", PARALLEL=0, SPEC=0):
        model = bm.Model()
        bm.opt = nn.optim.Adam(nn.state.get_parameters(model))
        x = Tensor.empty(2, 1, 28, 28, dtype=dtypes.float32).realize()
        y = Tensor.empty(2, dtype=dtypes.int32).realize()
        bm.Model.__dict__["train_step"].reset()
        model.train_step(x, y)
      self.assertGreaterEqual(len(compiled), 100)
      # Conv2d forward/backward activation loads must hit L1_WINDOW (including hoisted windows)
      self.assertGreaterEqual(len(l1_windows), 10)
      self.assertTrue(any(hoist >= 2 for _, hoist in l1_windows))
      # Zero scalar-broadcast loads should ever fall back to multi-lane GATHER
      self.assertEqual(bcast_gathers, [])
    finally:
      tt_lower.analyze_access = orig_analyze
      restore()

if __name__ == "__main__":
  unittest.main()
