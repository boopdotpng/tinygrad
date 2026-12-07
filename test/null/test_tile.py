import unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes, nn
from tinygrad.codegen.opt.postrange import apply_opts
from tinygrad.codegen.simplify import pm_flatten_range, pm_simplify_ranges, pm_split_ranges, pm_load_collapse
from tinygrad.codegen.tile import default_tile_layout, tiled_dims, apply_tile_layout
from tinygrad.helpers import Context, Target
from tinygrad.renderer.tt import TTRenderer
from tinygrad.runtime import ops_python
from tinygrad.uop.ops import AxisType, Ops, graph_rewrite
from tinygrad.uop.symbolic import sym

def _read_tiled(t:Tensor, ts:tuple[int, int]=(8, 16)) -> np.ndarray:
  shape = t.shape
  tl = t.uop.storage_base.arg.tile if t.uop.storage_base.op in (Ops.BUFFER, Ops.ALLOC, Ops.PARAM) else default_tile_layout(shape, ts)
  raw = np.frombuffer(t.uop.storage_base.buffer.as_memoryview(), dtype=np.float32)
  if tl is None: return raw.reshape(shape).copy()
  nb = len(tl.phys_shape) - 4
  perm = (*range(nb), nb, nb + 2, nb + 1, nb + 3)
  valid = tuple(slice(n) for n in tl.view_shape)
  arr = raw.reshape(tl.phys_shape).transpose(perm).reshape(tl.padded_view)[valid]
  if tl.perm:
    pshape = tuple(tl.logical_shape[i] for i in tl.perm)
    arr = arr.reshape(pshape).transpose(tuple(np.argsort(tl.perm)))
  return arr.reshape(shape).copy()

class TestTiledStorage(unittest.TestCase):
  def test_kernel_structure_null(self):
    NullDev = Device.get_class("NULL")
    def lower_sink(s):
      s = apply_tile_layout(s, pad=True)
      s = graph_rewrite(s, pm_split_ranges+pm_flatten_range, init_ctx=dict)
      return graph_rewrite(s, sym+pm_flatten_range)
    with patch.object(NullDev, "tile_shape", (8, 16)):
      a = Tensor.empty(77, 1000, device="NULL").realize()
      b = Tensor.empty(77, 1000, device="NULL").realize()
      self.assertEqual(a.uop.storage_base.storage_numel(), 10 * 63 * 8 * 16)

      # Elementwise add on odd shape [77, 1000]: zero masks, zero div/mod, identical to [80, 1008]
      lin = (a + b).schedule_linear()
      sinks = [lower_sink(c.src[0]) for c in lin.src if c.src[0].op is Ops.SINK]
      self.assertEqual(len(sinks), 1)
      self.assertEqual(sum(1 for u in sinks[0].toposort() if u.op is Ops.WHERE), 0)
      self.assertEqual(sum(1 for u in sinks[0].toposort() if u.op in (Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD)), 0)

      # Matmul [77, 300] @ [300, 200]: zero M/N masks, only K-tail mask (300 < 304)
      x = Tensor.empty(77, 300, device="NULL").realize()
      w = Tensor.empty(300, 200, device="NULL").realize()
      lin = (x @ w).schedule_linear()
      sinks = [lower_sink(c.src[0]) for c in lin.src if c.src[0].op is Ops.SINK]
      self.assertEqual(len(sinks), 1)
      cmps = [u for u in sinks[0].toposort() if u.op is Ops.CMPLT]
      self.assertEqual(len(cmps), 1)
      self.assertEqual(cmps[0].src[1].arg, 300)

      # Softmax [77, 1000]: final normalize kernel has zero masks and zero div/mod
      lin = a.softmax(-1).schedule_linear()
      sinks = [lower_sink(c.src[0]) for c in lin.src if c.src[0].op is Ops.SINK]
      self.assertEqual(len(sinks), 3)
      self.assertEqual(sum(1 for u in sinks[-1].toposort() if u.op is Ops.WHERE), 0)
      self.assertEqual(sum(1 for u in sinks[-1].toposort() if u.op in (Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD)), 0)

      # Decode [2, 4, 1, 77]: H=1 uses r=1 (zero 8x row bloat)
      d = Tensor.empty(2, 4, 1, 77, device="NULL").realize()
      self.assertEqual(d.uop.storage_base.storage_numel(), 2 * 4 * 1 * 5 * 1 * 16)

  def test_layout_policy(self):
    ts = (16, 16)
    self.assertEqual(tiled_dims((2, 3), ts)[1], (1, 1, 16, 16))  # keep the compute tile for multi-axis reductions
    self.assertEqual(tiled_dims((77, 1, 1), ts)[1], (1, 5, 1, 16))
    self.assertEqual(tiled_dims((2, 4, 1, 77), ts)[1], (2, 4, 1, 5, 1, 16))
    self.assertEqual(tiled_dims((4, 50, 300), ts), ((4, 64, 304), (4, 4, 19, 16, 16)))
    self.assertEqual(tiled_dims((4, 77, 300), ts), ((4, 80, 304), (4, 5, 19, 16, 16)))
    self.assertEqual(tiled_dims((32, 2, 64), ts)[0], (64, 64))
    self.assertEqual(tiled_dims((512, 1, 32, 20, 20, 5, 5), ts)[1], (512, 2, 625, 16, 16))
    # Conv weights & small-spatial activations use channels-last TileLayout.perm with 1.00x padding
    for sh, exp_view, exp_perm in [
      ((64, 64, 3, 3), (3, 3, 64, 64), (2, 3, 0, 1)),
      ((32, 1, 5, 5), (5, 5, 1, 32), (2, 3, 1, 0)),
      ((1, 64, 64, 3, 3), (3, 3, 64, 64), (0, 3, 4, 1, 2)),
      ((8, 64, 14, 14), (14, 112, 64), (2, 3, 0, 1)),
    ]:
      tl = default_tile_layout(sh, ts)
      self.assertEqual((tl.view_shape, tl.perm), (exp_view, exp_perm))
      self.assertEqual(tl.phys_numel, tl.logical_numel)

  def test_channels_last_conv_layout(self):
    # Graph-level spatial layout pass gives large-spatial Conv2d/BatchNorm/MaxPool2d 1.00x padding, 0 div/mod, and WMMA
    NullDev = Device.get_class("NULL")
    ren = TTRenderer(Target("TT", arch="p150a"))
    with patch.object(NullDev, "tile_shape", (16, 16)), Context(DEV="NULL", TRAINING=1):
      x = Tensor.empty(32, 32, 24, 24).realize()
      w = Tensor.empty(32, 32, 5, 5).realize()
      b = Tensor.empty(32).realize()
      bn = nn.BatchNorm(32)
      for p in nn.state.get_parameters(bn): p.replace(Tensor.empty(*p.shape)).realize()
      y = bn(x.conv2d(w, b)).relu().max_pool2d((2, 2))
      lin = y.schedule_linear()
    sinks = [c.src[0] for c in lin.src if c.src[0].op is Ops.SINK]
    # Intermediate (32, 32, 20, 20) ALLOCs must get channels-last HWBC (20, 20, 32, 32) = 1.00x padding (not 2.56x!)
    p20 = [p.arg.tile for s in sinks for p in s.toposort() if p.op is Ops.PARAM and p.arg.tile and p.arg.tile.logical_shape == (32, 32, 20, 20)]
    self.assertTrue(len(p20) > 0 and all(tl.view_shape == (20, 20, 32, 32) and tl.perm == (2, 3, 0, 1) for tl in p20))
    # First kernel (Conv2d) must hit WMMA with 0 div/mod
    ast = apply_tile_layout(graph_rewrite(sinks[0], pm_load_collapse), pad=True)
    ast = graph_rewrite(ast, pm_split_ranges+pm_flatten_range, init_ctx=dict)
    ast = graph_rewrite(ast, sym+pm_flatten_range)
    ast = graph_rewrite(ast, pm_flatten_range+pm_simplify_ranges, init_ctx=dict)
    opt = apply_opts(ast, ren)
    self.assertTrue(any(u.op is Ops.WMMA for u in opt.toposort()))
    # Every kernel after Conv2d (BatchNorm + ReLU + MaxPool2d) must have 0 div/mod
    for s in sinks[1:]:
      a = apply_tile_layout(graph_rewrite(s, pm_load_collapse), pad=True)
      a = graph_rewrite(a, pm_split_ranges+pm_flatten_range, init_ctx=dict)
      a = graph_rewrite(a, sym+pm_flatten_range)
      a = graph_rewrite(a, pm_flatten_range+pm_simplify_ranges, init_ctx=dict)
      o = apply_opts(a, ren)
      self.assertEqual(sum(1 for u in o.toposort() if u.op in (Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD)), 0)

    # NaN-poisoned execution of odd-shaped (19, 19, 20, 20) Conv2d + BatchNorm + MaxPool2d + backward
    rng = np.random.default_rng(99)
    arrs = [rng.standard_normal(sh).astype(np.float32) for sh in ((19, 19, 20, 20), (19, 19, 3, 3), (19,), (19, 19, 10, 10))]
    def run(ts):
      with patch.object(Device.get_class("CPU"), "tile_shape", ts), Context(DEV="CPU", TRAINING=1):
        x_t, w_t, b_t, dy_t = [Tensor(a.copy()).realize() for a in arrs]
        if ts is not None:
          for t in (x_t, w_t, b_t, dy_t):
            tl = t.uop.storage_base.arg.tile
            nb = len(tl.phys_shape) - 4
            p = (*range(nb), nb, nb + 2, nb + 1, nb + 3)
            buf = np.frombuffer(t.uop.storage_base.buffer.as_memoryview(), dtype=np.float32).reshape(tl.phys_shape)
            unp = buf.transpose(p).reshape(tl.padded_view).copy()
            mask = np.zeros(tl.padded_view, dtype=bool); mask[tuple(slice(0, d) for d in tl.view_shape)] = True
            unp[~mask] = np.nan
            *bs, rt, ct, r, tc = tl.phys_shape
            buf[:] = unp.reshape((*bs, rt, r, ct, tc)).transpose(p)
        x_t.requires_grad = w_t.requires_grad = True
        bn_t = nn.BatchNorm(19)
        y_t = bn_t(x_t.conv2d(w_t, b_t, padding=1)).relu().max_pool2d((2, 2))
        (y_t * dy_t).sum().backward()
        outs = [y_t, x_t.grad, w_t.grad, bn_t.weight.grad, bn_t.bias.grad]
        Tensor.realize(*outs)
        return [o.numpy().copy() for o in outs]
    for g, r in zip(run((16, 16)), run(None)):
      np.testing.assert_allclose(g, r, atol=2e-3, rtol=2e-3)

  def test_grouped_matmul_poisoned_padding(self):
    rng = np.random.default_rng(5)
    a, b = [rng.standard_normal(shape).astype(np.float32) for shape in ((4, 77, 300), (4, 300, 33))]
    with patch.object(Device.get_class("CPU"), "tile_shape", (16, 16)):
      args = [Tensor(x, device="CPU").realize() for x in (a, b)]
      for t, arr in zip(args, (a, b)):
        batches, rows, cols = arr.shape
        # Decode raw storage independently of the layout helper, including the inter-batch gaps.
        tiles = np.frombuffer(t.uop.storage_base.buffer.as_memoryview(), np.float32).reshape(batches, (rows+15)//16, (cols+15)//16, 16, 16)
        mask = np.ones((batches, tiles.shape[1]*16, tiles.shape[2]*16), dtype=bool)
        mask[:, :rows, :cols] = False
        padding = mask.reshape(batches, (rows+15)//16, 16, (cols+15)//16, 16).transpose(0, 1, 3, 2, 4)
        np.testing.assert_array_equal(tiles.transpose(0, 1, 3, 2, 4).reshape(mask.shape)[:, :rows, :cols], arr)
        tiles[padding] = np.nan
      np.testing.assert_allclose((args[0] @ args[1]).numpy(), a @ b, atol=1e-4, rtol=1e-4)

  def test_conv_batchnorm_backward(self):
    rng = np.random.default_rng(123)
    x_np, w_np, dy_np = (rng.standard_normal(s).astype(np.float32) for s in ((2, 3, 7, 17), (5, 3, 3, 3), (2, 5, 7, 17)))
    def run(ts):
      with patch.object(Device.get_class("CPU"), "tile_shape", ts), Context(DEV="CPU", TRAINING=1):
        x, w, dy = (Tensor(arr).realize() for arr in (x_np, w_np, dy_np))
        bn = nn.BatchNorm(5)
        y = bn(x.conv2d(w, padding=1)).relu()
        (y * dy).sum().backward()
        vals = [y, x.grad, w.grad, bn.weight.grad, bn.bias.grad, bn.running_mean, bn.running_var]
        Tensor.realize(*vals)
        return [v.numpy().copy() for v in vals]
    for got, expected in zip(run((16, 16)), run(None)):
      np.testing.assert_allclose(got, expected, atol=1e-4, rtol=1e-4)

  def test_execution_and_nan_padding(self):
    rng = np.random.default_rng(42)
    CpuDev = Device.get_class("CPU")

    def check(fn, *arrs, atol=1e-4, rtol=1e-4):
      ref = fn(*[Tensor(a, device="CPU").realize() for a in arrs]).numpy()
      with patch.object(CpuDev, "tile_shape", (8, 16)):
        out = fn(*[Tensor(a, device="CPU").realize() for a in arrs]).realize()
        got = _read_tiled(out)
      np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol)

    a = rng.standard_normal((77, 1000)).astype(np.float32)
    b = rng.standard_normal((77, 1000)).astype(np.float32)
    bias = rng.standard_normal((1000,)).astype(np.float32)
    x = rng.standard_normal((77, 300)).astype(np.float32)
    w = rng.standard_normal((300, 200)).astype(np.float32)
    wt = rng.standard_normal((200, 300)).astype(np.float32)
    xt = rng.standard_normal((300, 77)).astype(np.float32)
    b200 = rng.standard_normal((200,)).astype(np.float32)
    q = rng.standard_normal((2, 4, 77, 64)).astype(np.float32)
    k = rng.standard_normal((2, 4, 64, 77)).astype(np.float32)
    q1 = rng.standard_normal((2, 4, 1, 64)).astype(np.float32)
    img = rng.standard_normal((4, 3, 13, 15)).astype(np.float32)
    kern = rng.standard_normal((8, 3, 5, 5)).astype(np.float32)

    check(lambda a, b: a + b, a, b)
    check(lambda a, bias: a + bias, a, bias)
    check(lambda a: a.sum(-1), a)
    check(lambda a: a.sum(0), a)
    check(lambda a: a.max(-1), a)
    check(lambda a: a.softmax(-1), a)
    check(lambda x, w: x @ w, x, w)
    check(lambda x, wt, b: (x @ wt.T + b).relu(), x, wt, b200)
    check(lambda xt, w: xt.T @ w, xt, w)
    check(lambda x, w, wt: (x @ w).relu() @ wt, x, w, wt)
    check(lambda q, k: (q @ k).softmax(-1), q, k)
    check(lambda q1, k: (q1 @ k).softmax(-1), q1, k)
    check(lambda a: a[3:50, 5:700].T.contiguous() + 1.0, a)
    check(lambda img, kern: img.conv2d(kern), img, kern)

    with patch.object(CpuDev, "tile_shape", (8, 16)):
      # Cross-device .numpy() untile copy on 1D & 2D
      v1 = rng.standard_normal((77,)).astype(np.float32)
      np.testing.assert_allclose((Tensor(v1, device="CPU").realize() + 1.0).numpy(), v1 + 1.0, atol=1e-5)
      np.testing.assert_allclose((Tensor(x[:13, :25], device="CPU").realize() * 2.0).numpy(), x[:13, :25] * 2.0, atol=1e-5)

      # Full assign + partial slice assign
      buf = Tensor(a.copy(), device="CPU").realize()
      buf.assign(buf + 1.0).realize()
      np.testing.assert_allclose(_read_tiled(buf), a + 1.0, atol=1e-5)
      buf[:10, :20].assign(Tensor(np.zeros((10, 20), np.float32), device="CPU")).realize()
      ref_a = a + 1.0; ref_a[:10, :20] = 0.0
      np.testing.assert_allclose(_read_tiled(buf), ref_a, atol=1e-5)

      # TinyJit works unmodified on tiled buffers
      @TinyJit
      def step(p, q): return (p @ q).softmax(-1).realize()
      for _ in range(4):
        pi = rng.standard_normal((77, 300)).astype(np.float32)
        qi = rng.standard_normal((300, 200)).astype(np.float32)
        got = _read_tiled(step(Tensor(pi, device="CPU").realize(), Tensor(qi, device="CPU").realize()))
        ref_mm = pi @ qi
        ref_sm = np.exp(ref_mm - ref_mm.max(-1, keepdims=True)); ref_sm /= ref_sm.sum(-1, keepdims=True)
        np.testing.assert_allclose(got, ref_sm, atol=1e-4, rtol=1e-4)

      # Poison physical tile padding with NaN: add/sum/max/softmax/matmul must never leak NaN
      p_x = Tensor(x, device="CPU").realize()
      raw = np.frombuffer(p_x.uop.storage_base.buffer.as_memoryview(), dtype=np.float32).reshape(10, 19, 8, 16)
      raw[9, :, 5:, :] = np.nan; raw[:, 18, :, 12:] = np.nan
      p_w = Tensor(w, device="CPU").realize()
      raw_w = np.frombuffer(p_w.uop.storage_base.buffer.as_memoryview(), dtype=np.float32).reshape(38, 13, 8, 16)
      raw_w[37, :, 4:, :] = np.nan; raw_w[:, 12, :, 8:] = np.nan
      np.testing.assert_allclose(_read_tiled((p_x + p_x).realize()), x + x, atol=1e-5)
      np.testing.assert_allclose(_read_tiled(p_x.sum(-1).realize()), x.sum(-1), atol=1e-4)
      np.testing.assert_allclose(_read_tiled(p_x.max(-1).realize()), x.max(-1), atol=1e-5)
      ref_xsm = np.exp(x - x.max(-1, keepdims=True)); ref_xsm /= ref_xsm.sum(-1, keepdims=True)
      np.testing.assert_allclose(_read_tiled(p_x.softmax(-1).realize()), ref_xsm, atol=1e-4)
      np.testing.assert_allclose(_read_tiled((p_x @ p_w).realize()), x @ w, atol=1e-4, rtol=1e-4)

  def test_native_tt_wmma(self):
    from tinygrad.codegen import full_rewrite_to_sink
    from tinygrad.renderer.tt.lower import stage_kernel
    from tinygrad.renderer.tt.rv32 import RVOps, _imm_val
    from tinygrad.runtime.autogen.tt import hw, tensix
    from tinygrad.renderer.tt.isa import TensixInsn
    with patch.object(Device.get_class("NULL"), "tile_shape", (16,16)), Context(DEV="NULL"):
      for dt in (dtypes.bfloat16,dtypes.float16,dtypes.float32):
        with self.subTest(dtype=dt):
          a,b = [Tensor.empty(512,512,dtype=dt).realize() for _ in range(2)]
          result = a@b
          if dt is dtypes.bfloat16: result = (result+Tensor.empty(512,dtype=dt).realize()).silu()
          sink, = [c.body for c in result.schedule_linear().src if c.body.op is Ops.SINK]
          sink = full_rewrite_to_sink(sink,TTRenderer(Target("TT")))
          self.assertEqual([(u.arg,u.vmax+1) for u in sink.toposort() if u.op is Ops.SPECIAL],[("gidx0",128)])
          roles,_ = stage_kernel(sink)
          def words(role):
            return [u.body.arg.code for u in roles[role].toposort() if u.op is Ops.CALL and isinstance(u.body.arg.code,TensixInsn)]
          ops = tensix.TensixOp
          reads = [w for w in words("trisc0") if w.op is ops.UNPACR and w.field("set_dvalid")]
          self.assertEqual({w.field("unpacker") for w in reads},{0,1})
          math = words("trisc1")
          block = [w for w in math if w.op is ops.MVMUL]
          self.assertGreaterEqual(len({w.field("dst") for w in block}),6)
          self.assertEqual([w.field("addr_mod") for w in block].count(4),1)  # only the last face advances the phase
          self.assertEqual(block[-1].field("addr_mod"),4)
          if dt is not dtypes.bfloat16: self.assertFalse(any(w.op in (ops.SFPLOAD,ops.SFPSTORE) for w in math))
          self.assertTrue(any(w.op is ops.REPLAY and w.field("length")==len(block) for w in math))
          self.assertIn(ops.MOP,[w.op for w in math])
          self.assertIn(ops.PACR,[w.op for w in words("trisc2")])
          if dt is dtypes.bfloat16: self.assertTrue(any(w.op in (ops.SFPMAD,ops.SFPMUL) for w in math))
          kapi = [u.src_without_body for u in roles["brisc"].toposort() if u.op is Ops.CALL and u.body.arg.code is RVOps.CALL_KAPI]
          dma = [args for args in kapi if _imm_val(args[0])==hw.KAPI_DMA]
          bursts = [_imm_val(args[4]) for args in dma]
          bursts += [_imm_val(args[4]) & 0xffffff for args in kapi if _imm_val(args[0])==hw.KAPI_STREAM_FILL]
          self.assertGreaterEqual(max(bursts),4096)
          if dt is dtypes.bfloat16: self.assertTrue(any(_imm_val(args[0])==hw.KAPI_L1_COPY for args in kapi))
          self.assertTrue(any(u.op is Ops.CALL and u.body.arg.code is RVOps.LW_ABS and _imm_val(u.src_without_body[0])==hw.PC_BUF+4
                              for u in roles["trisc0"].toposort()))

  def test_tt_wmma(self):
    NullDev = Device.get_class("NULL")
    from tinygrad.renderer import tc
    ren = TTRenderer(Target("TT", arch="p150a"))
    self.assertEqual(ren.tensor_cores, tc.tt_bh)
    def opt_sink(fn):
      with patch.object(NullDev, "tile_shape", (16, 16)):
        result = fn()
        lin = result.schedule_linear()
        sinks = [c.src[0] for c in lin.src if c.src[0].op is Ops.SINK]
        self.assertEqual(len(sinks), 1)
        ast = graph_rewrite(sinks[0], pm_load_collapse)
        ast = apply_tile_layout(ast, pad=True)
        ast = graph_rewrite(ast, pm_split_ranges+pm_flatten_range, init_ctx=dict)
        ast = graph_rewrite(ast, sym+pm_flatten_range)
        ast = graph_rewrite(ast, pm_flatten_range+pm_simplify_ranges, init_ctx=dict)
        return apply_opts(ast, ren), result.ndim

    for fn, dt, _, expect in [
      (lambda: Tensor.empty(77, 300, dtype=dtypes.bfloat16, device="NULL").realize() @
               Tensor.empty(300, 200, dtype=dtypes.bfloat16, device="NULL").realize(), dtypes.bfloat16, 0, True),
      (lambda: Tensor.empty(77, 300, dtype=dtypes.bfloat16, device="NULL").realize() @
               Tensor.empty(200, 300, dtype=dtypes.bfloat16, device="NULL").realize().T +
               Tensor.empty(200, dtype=dtypes.bfloat16, device="NULL").realize(), dtypes.bfloat16, 0, True),
      (lambda: Tensor.empty(300, 77, dtype=dtypes.bfloat16, device="NULL").realize().T @
               Tensor.empty(300, 200, dtype=dtypes.bfloat16, device="NULL").realize(), dtypes.bfloat16, 0, True),
      (lambda: Tensor.empty(4, 77, 300, dtype=dtypes.bfloat16, device="NULL").realize() @
               Tensor.empty(4, 300, 200, dtype=dtypes.bfloat16, device="NULL").realize(), dtypes.bfloat16, 0, True),
      (lambda: Tensor.empty(4, 50, 300, dtype=dtypes.bfloat16, device="NULL").realize() @
               Tensor.empty(4, 300, 200, dtype=dtypes.bfloat16, device="NULL").realize(), dtypes.bfloat16, 0, True),
      (lambda: Tensor.empty(4, 19, 64, dtype=dtypes.bfloat16, device="NULL").realize() @
               Tensor.empty(4, 64, 64, dtype=dtypes.bfloat16, device="NULL").realize(), dtypes.bfloat16, 0, True),
      (lambda: Tensor.empty(2, 8, 19, 64, dtype=dtypes.bfloat16, device="NULL").realize() @
               Tensor.empty(2, 8, 64, 19, dtype=dtypes.bfloat16, device="NULL").realize(), dtypes.bfloat16, 0, True),
      (lambda: Tensor.empty(77, 300, dtype=dtypes.half, device="NULL").realize() @
               Tensor.empty(300, 200, dtype=dtypes.half, device="NULL").realize(), dtypes.half, 0, True),
      (lambda: Tensor.empty(77, 300, dtype=dtypes.float, device="NULL").realize() @
               Tensor.empty(300, 200, dtype=dtypes.float, device="NULL").realize(), dtypes.float, 0, True),
    ]:
      opt, ndim = opt_sink(fn)
      wmmas = [u for u in opt.toposort() if u.op is Ops.WMMA]
      self.assertEqual(len(wmmas), 1 if expect else 0)
      if expect:
        self.assertEqual(wmmas[0].arg[:3], ((16, 8, 16), dt, 1))
        self.assertEqual(sum(1 for u in opt.toposort() if u.op in (Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD)), 0)

    # End-to-end execution of tiled WMMA on PYTHON::TT including NaN-poisoned K-tail padding
    PyDev = Device.get_class("PYTHON")
    rng = np.random.default_rng(7)
    a_np = rng.standard_normal((23, 35)).astype(np.float16)
    b_np = rng.standard_normal((35, 29)).astype(np.float16)
    w_np = rng.standard_normal((29, 35)).astype(np.float16)
    bias_np = rng.standard_normal((29,)).astype(np.float16)
    orig_wmma, calls = ops_python.wmma, [0]
    def counted(*a, **kw):
      calls[0] += 1
      return orig_wmma(*a, **kw)
    with patch.object(PyDev, "tile_shape", (16, 16)), patch.object(ops_python, "wmma", counted), Context(DEV="PYTHON::TT"):
      a_t = Tensor(a_np, device="PYTHON").realize()
      b_t = Tensor(b_np, device="PYTHON").realize()
      raw_a = np.frombuffer(a_t.uop.storage_base.buffer.as_memoryview(), dtype=np.float16).reshape(2, 3, 16, 16)
      raw_a[1, :, 7:, :] = np.nan; raw_a[:, 2, :, 3:] = np.nan
      raw_b = np.frombuffer(b_t.uop.storage_base.buffer.as_memoryview(), dtype=np.float16).reshape(3, 2, 16, 16)
      raw_b[2, :, 3:, :] = np.nan; raw_b[:, 1, :, 13:] = np.nan
      got = (a_t @ b_t).numpy()
      self.assertEqual(calls[0], 24)
      np.testing.assert_allclose(got.astype(np.float32), a_np.astype(np.float32) @ b_np.astype(np.float32), atol=2e-2)
      calls[0] = 0
      got_wt = (a_t @ Tensor(w_np, device="PYTHON").realize().T + Tensor(bias_np, device="PYTHON").realize()).numpy()
      self.assertEqual(calls[0], 24)
      np.testing.assert_allclose(got_wt.astype(np.float32),
        a_np.astype(np.float32) @ w_np.astype(np.float32).T + bias_np.astype(np.float32), atol=2e-2)

if __name__ == "__main__":
  unittest.main()
