import unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Device, Tensor, TinyJit, nn
from tinygrad.codegen.simplify import pm_flatten_range, pm_split_ranges
from tinygrad.codegen.tile import default_tile_layout, tiled_dims, apply_tile_layout
from tinygrad.helpers import Context
from tinygrad.uop.ops import Ops, graph_rewrite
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

      # Softmax [77, 1000]: zero div/mod in every kernel, masks only on reduction K tails
      lin = a.softmax(-1).schedule_linear()
      sinks = [lower_sink(c.src[0]) for c in lin.src if c.src[0].op is Ops.SINK]
      self.assertGreaterEqual(len(sinks), 1)
      for s in sinks:
        self.assertLessEqual(sum(1 for u in s.toposort() if u.op is Ops.WHERE), 1)
        self.assertEqual(sum(1 for u in s.toposort() if u.op in (Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD)), 0)

      # Decode [2, 4, 1, 77]: H=1 uses r=1 (zero 8x row bloat)
      d = Tensor.empty(2, 4, 1, 77, device="NULL").realize()
      self.assertEqual(d.uop.storage_base.storage_numel(), 2 * 4 * 1 * 5 * 1 * 16)

  def test_layout_policy(self):
    ts = (16, 16)
    self.assertEqual(tiled_dims((2, 3), ts)[1], (1, 1, 2, 16))
    # small-batch rows use the smallest power-of-two row tile (r in {1, 2, 4, 8, 16}), not a full 16-row tile
    self.assertEqual(tiled_dims((2, 4096), ts)[1], (1, 256, 2, 16))
    self.assertEqual(tiled_dims((3, 77), ts)[1], (1, 5, 4, 16))
    self.assertEqual(tiled_dims((8, 4096), ts)[1], (1, 256, 8, 16))
    self.assertEqual(tiled_dims((15, 300), ts)[1], (1, 19, 16, 16))
    self.assertEqual(tiled_dims((77, 1, 1), ts)[1], (1, 5, 1, 16))
    # a tile covers exactly two logical dims: batches are never merged into tile rows
    self.assertEqual(tiled_dims((2, 4, 1, 77), ts)[1], (2, 1, 5, 4, 16))
    self.assertEqual(tiled_dims((32, 2, 64), ts)[1], (32, 1, 4, 2, 16))
    # size-1 dims never change the layout, so reshapes that only add/remove 1s are free
    for a, b in [((77, 1, 300), (77, 300)), ((77, 300, 1), (77, 300)), ((4, 77, 1), (4, 77)), ((2, 8, 1, 64), (2, 8, 64)),
                 ((1, 77, 512), (77, 512))]:
      self.assertEqual(default_tile_layout(a, ts).view_shape, default_tile_layout(b, ts).view_shape)
      self.assertEqual(default_tile_layout(a, ts).tile, default_tile_layout(b, ts).tile)
    self.assertEqual(tiled_dims((4, 50, 300), ts), ((4, 64, 304), (4, 4, 19, 16, 16)))
    self.assertEqual(tiled_dims((4, 77, 300), ts), ((4, 80, 304), (4, 5, 19, 16, 16)))
    # narrow last dim (< 16 wide): the tile takes the byte-minimal pair of dims, the rest become outer dims in order
    for sh, view, perm in [((8, 16, 14, 14), (14, 14, 8, 16), (2, 3, 0, 1)), ((64, 64, 3, 3), (3, 3, 64, 64), (2, 3, 0, 1)),
                           ((512, 1, 32, 20, 20, 5, 5), (20, 20, 5, 5, 512, 32), (1, 3, 4, 5, 6, 0, 2))]:
      tl = default_tile_layout(sh, ts)
      self.assertEqual((tl.view_shape, tl.perm), (view, perm))
      self.assertEqual(tl.phys_numel, tl.logical_numel)
    # full-width last dim stays row-major even when another pair would pad less: (4, 50, 300) must not put batch in rows
    self.assertEqual(default_tile_layout((4, 50, 300), ts).perm, ())

  def test_int_div_no_trap_on_padding(self):
    # padded lanes load 0: integer division must not run on them (SIGFPE on CPU)
    a = np.random.default_rng(0).integers(1, 9, (19, 21)).astype(np.int32)
    with patch.object(Device.get_class("CPU"), "tile_shape", (16, 16)), Context(DEV="CPU"):
      np.testing.assert_equal(((Tensor(7) // Tensor(a)) + Tensor(a) % 3).numpy(), 7 // a + a % 3)

  def test_conv_batchnorm_pool_backward_poisoned(self):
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

  def test_precompile_function_call_layouts(self):
    from tinygrad import function
    a = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
    with patch.object(Device.get_class("CPU"), "tile_shape", (16, 16)), Context(DEV="CPU"):
      for pre in (True, False):
        @function(precompile=pre, precompile_backward=pre)
        def f(x): return (x + 1.0) * 2.0
        t = Tensor(a.copy()).realize()
        cases = [("same", t, a), ("unsq", t.reshape(1, 32, 32), a.reshape(1, 32, 32)),
                 ("reshape", t.reshape(16, 64), a.reshape(16, 64)), ("transpose", t.T, a.T),
                 ("slice", t[:, 1:], a[:, 1:]), ("lazy", t * 2.0, a * 2.0)]
        for name, v, ref in cases:
          np.testing.assert_allclose(f(v).numpy(), (ref + 1.0) * 2.0, err_msg=f"{pre=} {name=}")
        # backward through precompile_backward on reshaped tiled input
        x = Tensor(a.copy()).realize()
        x.requires_grad = True
        f(x.reshape(16, 64)).sum().backward()
        np.testing.assert_allclose(x.grad.numpy(), np.full_like(a, 2.0), err_msg=f"{pre=} bwd")

  def test_custom_kernel_tile_layouts(self):
    from tinygrad.uop.ops import KernelInfo, UOp
    from tinygrad.codegen import preprocess_logical_sink
    def transpose_kernel(dst, src):
      r, c = UOp.range(src.shape[0], 0), UOp.range(src.shape[1], 1)
      return dst[c, r].store(src[r, c]).end(r, c).sink(arg=KernelInfo(name="custom_transpose"))
    a = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
    with patch.object(Device.get_class("NULL"), "tile_shape", (16, 16)), Context(DEV="NULL"):
      dst, src = Tensor.empty(32, 32).realize(), Tensor.empty(32, 32).realize()
      sinks = [c.body for c in Tensor.custom_kernel(dst, src, fxn=transpose_kernel)[0].schedule_linear().src if c.body.op is Ops.SINK]
      self.assertEqual(len(sinks), 1)
      params = [p for p in preprocess_logical_sink(sinks[0]).toposort() if p.op is Ops.PARAM]
      self.assertTrue(all(p.arg.tile is not None and p.arg.tile.view_shape == (32, 32) for p in params))
    with patch.object(Device.get_class("CPU"), "tile_shape", (16, 16)), Context(DEV="CPU"):
      src = Tensor(a.copy()).realize()
      # Direct, reshaped, and lazy inputs to custom_kernel all agree on tile layout
      for inp, ref in ((src, a), (src.reshape(16, 64), a.reshape(16, 64)), (src * 2.0, a * 2.0)):
        dst = Tensor.empty(inp.shape[1], inp.shape[0]).realize()
        out = Tensor.custom_kernel(dst, inp, fxn=transpose_kernel)[0]
        np.testing.assert_allclose(out.numpy(), ref.T)

if __name__ == "__main__":
  unittest.main()
