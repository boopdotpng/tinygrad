import unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Device, Tensor, Variable, dtypes, nn
from tinygrad.dtype import _from_np_dtype
from tinygrad.helpers import Context, Target, prod
from tinygrad.uop.ops import Ops, GroupOp, UOp, AxisType
from tinygrad.codegen import preprocess_logical_sink, create_linear, schedule_cache
from tinygrad.codegen.opt import OptOps
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.hcq2 import unwrap_view
from tinygrad.codegen.tile import apply_tile_layout, default_tile_layout
from tinygrad.renderer.tt import TTRenderer
from tinygrad.renderer.tt.lower import dram_b_per_cyc, choose_grid, grid_cycles, grid_size, tt_stage1, tt_stage2, tt_stage3_grid
from tinygrad.renderer.tt.ops import tt_lower_to_ops, tt_plan_stats
from tinygrad.renderer.tt.sim import eval_uop_sink, pack_tiled, unpack_tiled, sim_tt_sink, _np_dtype

def _run_tt_sim(fn, *arrs, training:int=0, poison:bool=True) -> tuple[list[np.ndarray], list[dict[str, int]]]:
  """Export + schedule `fn` on tiled NULL (16, 16), pack inputs into NaN-poisoned physically tiled buffers,
  lower every kernel via `preprocess_logical_sink` -> `tt_lower_to_ops`, execute via `sim_tt_sink`,
  and return (unpacked outputs, per-kernel tt_plan_stats)."""
  schedule_cache.clear()
  with patch.object(Device.get_class("NULL"), "tile_shape", (16, 16)), Context(DEV="NULL", TRAINING=training, NO_MEMORY_PLANNER=1):
    in_tensors = [Tensor.empty(*a.shape, dtype=_from_np_dtype(a.dtype), device="NULL").realize() for a in arrs]
    out = fn(*in_tensors)
    outs = [o.contiguous() for o in (out if isinstance(out, (list, tuple)) else [out])]
    exp_fn, externs = outs[0].export(*outs[1:])
    lin = create_linear(exp_fn)

    # Map realized BUFFER UOp -> physical 1D NumPy array
    storage: dict[object, np.ndarray] = {}
    for t, a in zip(in_tensors, arrs):
      base = t.uop.storage_base
      storage[base] = pack_tiled(a, base.arg.tile, poison=poison)

    def get_buf(u, target_dt=None, target_tl=None) -> np.ndarray:
      base, byte_off = unwrap_view(u)
      if base.op is Ops.EXTERN:
        base = externs[base.arg.slot]
      if base not in storage:
        tl = base.arg.tile if base.op in GroupOp.Defines else None
        n = tl.phys_numel if tl is not None else max(base.max_numel(), 1)
        npdt = _np_dtype(base.dtype)
        fill = np.nan if (poison and np.issubdtype(npdt, np.floating)) else 0
        storage[base] = np.full((n,), fill, dtype=npdt)
      arr = storage[base]
      if byte_off != 0 or (target_dt is not None and arr.dtype != _np_dtype(target_dt)):
        npdt = _np_dtype(target_dt or u.dtype)
        n = target_tl.phys_numel if target_tl is not None else max(u.storage_numel(), 1)
        return arr.view(np.uint8)[byte_off:byte_off + n * npdt().itemsize].view(npdt)
      return arr

    all_stats: list[dict[str, int]] = []
    for c in lin.src:
      if c.op is not Ops.CALL or c.body.op is not Ops.SINK: continue
      logical_sink = preprocess_logical_sink(c.body)
      tt_sink = tt_lower_to_ops(logical_sink)
      all_stats.append(tt_plan_stats(tt_sink))
      call_bufs: dict[int, np.ndarray] = {}
      scalar_args: dict[int, int] = {}
      for p in logical_sink.toposort():
        if p.op is not Ops.PARAM: continue
        a = c.src[1 + p.arg.slot]
        if p.arg.addrspace.name == "ALU":
          if a.op is Ops.EXTERN: a = externs[a.arg.slot]
          scalar_args[p.arg.slot] = int(a.arg.val) if a.is_bound_var else int(a.arg)
        else:
          call_bufs[p.arg.slot] = get_buf(a, p.dtype, p.arg.tile)
      sim_tt_sink(tt_sink, call_bufs, scalar_args)

    res: list[np.ndarray] = []
    for o in outs:
      base = o.uop.storage_base
      tl = base.arg.tile if base.op in GroupOp.Defines else None
      raw = unpack_tiled(get_buf(base), tl, tl.logical_shape if tl is not None else base.shape)
      # Handle outputs that are views (e.g. shrink/reshape of a realized buffer)
      if raw.shape != o.shape:
        if prod(raw.shape) == prod(o.shape): raw = raw.reshape(o.shape)
      res.append(raw)
    return res, all_stats

def _run_uop_sim(fn, *arrs, stage=lambda sink: sink, physical:bool, training:int=0, poison:bool=True) -> list[np.ndarray]:
  """Run each staged kernel against logical row-major or physical tiled storage."""
  schedule_cache.clear()
  with patch.object(Device.get_class("NULL"), "tile_shape", (16, 16)), Context(DEV="NULL", TRAINING=training, NO_MEMORY_PLANNER=1):
    in_tensors = [Tensor.empty(*a.shape, dtype=_from_np_dtype(a.dtype), device="NULL").realize() for a in arrs]
    out = fn(*in_tensors)
    outs = [o.contiguous() for o in (out if isinstance(out, (list, tuple)) else [out])]
    exp_fn, externs = outs[0].export(*outs[1:])
    lin = create_linear(exp_fn)

    storage: dict[object, np.ndarray] = {}
    for t, a in zip(in_tensors, arrs):
      base = t.uop.storage_base
      storage[base] = pack_tiled(a, base.arg.tile, poison=poison) if physical else a.flatten()

    def get_buf(u, target_dt=None, target_tl=None) -> np.ndarray:
      base, byte_off = unwrap_view(u)
      if base.op is Ops.EXTERN:
        base = externs[base.arg.slot]
      tl = base.arg.tile if base.op in GroupOp.Defines else None
      if base not in storage:
        n = (tl.phys_numel if physical else tl.logical_numel) if tl is not None else max(base.max_numel(), 1)
        npdt = _np_dtype(base.dtype)
        fill = np.nan if (poison and np.issubdtype(npdt, np.floating)) else 0
        storage[base] = np.full((n,), fill, dtype=npdt)
      arr = storage[base]
      if byte_off != 0 or (target_dt is not None and arr.dtype != _np_dtype(target_dt)):
        if not physical and tl is not None and (byte_off or arr.itemsize != np.dtype(_np_dtype(target_dt)).itemsize):
          raise unittest.SkipTest(f"physical byte view of a tiled buffer (offset {byte_off}, {arr.dtype} to {target_dt})")
        npdt = _np_dtype(target_dt or u.dtype)
        n = (target_tl.phys_numel if physical else target_tl.logical_numel) if target_tl is not None else max(u.storage_numel(), 1)
        return arr.view(np.uint8)[byte_off:byte_off + n * npdt().itemsize].view(npdt)
      return arr

    for c in lin.src:
      if c.op is not Ops.CALL or c.body.op is not Ops.SINK: continue
      sink = stage(preprocess_logical_sink(c.body))
      call_bufs: dict[int, np.ndarray] = {}
      scalar_args: dict[int, int] = {}
      for p in sink.toposort():
        if p.op is not Ops.PARAM: continue
        a = c.src[1 + p.arg.slot]
        if p.arg.addrspace.name == "ALU":
          if a.op is Ops.EXTERN: a = externs[a.arg.slot]
          scalar_args[p.arg.slot] = int(a.arg.val) if a.is_bound_var else int(a.arg)
        else:
          call_bufs[p.arg.slot] = get_buf(a, p.dtype, p.arg.tile)
      eval_uop_sink(sink, call_bufs, scalar_args)

    res: list[np.ndarray] = []
    for o in outs:
      base = o.uop.storage_base
      tl = base.arg.tile if base.op in GroupOp.Defines else None
      if physical:
        raw = unpack_tiled(get_buf(base), tl, tl.logical_shape if tl is not None else base.shape)
        if raw.shape != o.shape and prod(raw.shape) == prod(o.shape): raw = raw.reshape(o.shape)
      else: raw = get_buf(base).reshape(o.shape).copy()
      res.append(raw)
    return res

def _run_cpu_ref(fn, *arrs, training:int=0) -> list[np.ndarray]:
  with Context(DEV="CPU", TRAINING=training):
    in_tensors = [Tensor(a.copy(), device="CPU").realize() for a in arrs]
    out = fn(*in_tensors)
    outs = list(out) if isinstance(out, (list, tuple)) else [out]
    Tensor.realize(*outs)
    return [o.numpy().copy() for o in outs]

def _elementwise_and_broadcast(check):
  rng = np.random.default_rng(0)
  a = rng.standard_normal((77, 100)).astype(np.float32)
  b = rng.standard_normal((77, 100)).astype(np.float32)
  bias = rng.standard_normal((100,)).astype(np.float32)
  return check(lambda x, y, c: (x + y).relu() + c, a, b, bias)

def _int_div_mod_no_trap(check):
  a = np.random.default_rng(1).integers(1, 9, (19, 21)).astype(np.int32)
  check(lambda x: (Tensor(7, dtype=dtypes.int32) // x) + (x % 3), a, atol=0, rtol=0)

def _reductions_and_softmax(check):
  rng = np.random.default_rng(2)
  a = rng.standard_normal((37, 50)).astype(np.float32)
  check(lambda x: x.sum(-1), a)
  check(lambda x: x.sum(0), a)
  check(lambda x: x.max(-1), a)
  check(lambda x: x.sum(), a)
  check(lambda x: x.softmax(-1), a)

def _matmuls_and_decode_matvec(check):
  rng = np.random.default_rng(3)
  x = rng.standard_normal((37, 50)).astype(np.float32)
  w = rng.standard_normal((50, 35)).astype(np.float32)
  wt = rng.standard_normal((35, 50)).astype(np.float32)
  xt = rng.standard_normal((50, 37)).astype(np.float32)
  # Odd M, K, N matmul
  st = check(lambda a, b: a @ b, x, w)
  # Transposed matmuls
  check(lambda a, b: a @ b.T, x, wt)
  check(lambda a, b: a.T @ b, xt, w)
  # Batched matmul
  ba = rng.standard_normal((3, 19, 37)).astype(np.float32)
  bb = rng.standard_normal((3, 37, 21)).astype(np.float32)
  check(lambda a, b: a @ b, ba, bb)
  # Decode matvec (M=1 -> MATMUL with m_lane=None, ROW_LOAD + TILE_LOAD -> ROW_STORE)
  v = rng.standard_normal((1, 64)).astype(np.float32)
  wm = rng.standard_normal((64, 48)).astype(np.float32)
  st_mv = check(lambda a, b: a @ b, v, wm)
  return st, st_mv

def _swiglu_dual_contraction_and_rmsnorm(check):
  rng = np.random.default_rng(4)
  x = rng.standard_normal((19, 48)).astype(np.float32)
  nw = rng.standard_normal((48,)).astype(np.float32)
  w1 = rng.standard_normal((48, 35)).astype(np.float32)
  w3 = rng.standard_normal((48, 35)).astype(np.float32)
  def swiglu(x, nw, w1, w3):
    h = x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * nw
    return (h @ w1).silu() * (h @ w3)
  return check(swiglu, x, nw, w1, w3)

def _rope_attention(check):
  rng = np.random.default_rng(5)
  q = rng.standard_normal((1, 20, 4, 32)).astype(np.float32)
  k = rng.standard_normal((1, 20, 4, 32)).astype(np.float32)
  v = rng.standard_normal((1, 20, 4, 32)).astype(np.float32)
  cos = rng.standard_normal((1, 20, 1, 16)).astype(np.float32)
  sin = rng.standard_normal((1, 20, 1, 16)).astype(np.float32)
  def attn(q, k, v, cos, sin):
    def rope(t):
      t1, t2 = t[..., :16], t[..., 16:]
      return (t1 * cos - t2 * sin).cat(t2 * cos + t1 * sin, dim=-1)
    qr, kr = rope(q).transpose(1, 2), rope(k).transpose(1, 2)
    vr = v.transpose(1, 2)
    return ((qr @ kr.transpose(-1, -2) * (32 ** -0.5)).softmax(-1) @ vr).transpose(1, 2)
  check(attn, q, k, v, cos, sin)

def _slice_assign_rmw_scatter_and_kv_cache(check):
  rng = np.random.default_rng(6)
  a = rng.standard_normal((37, 50)).astype(np.float32)
  p = rng.standard_normal((10, 20)).astype(np.float32)
  # 1. Partial tile-aligned slice -> RMW_STORE preserving live neighbors
  def assign_partial(x, y): x[:10, :20].assign(y); return x
  st1 = check(assign_partial, a, p)
  # 2. Unaligned slice -> SCATTER_STORE
  def assign_unaligned(x): x[:, 3:19].assign(5.0); return x
  st2 = check(assign_unaligned, a)
  # 3. Strided slice -> SCALAR_STORE or SCATTER_STORE
  def assign_strided(x): x[::2, 1::3].assign(5.0); return x
  st3 = check(assign_strided, a)
  # 4. x[ids] = 5.0 -> dense TILE_STORE
  x = rng.standard_normal((32, 32)).astype(np.float32)
  ids = rng.integers(0, 32, (6,), dtype=np.int32)
  def scatter_set(buf, idx):
    buf[idx] = 5.0
    return buf
  st4 = check(scatter_set, x, ids)
  # 5. KV-cache symbolic Variable row update -> ROW_STORE
  cache = rng.standard_normal((2, 32, 32)).astype(np.float32)
  k = rng.standard_normal((2, 1, 32)).astype(np.float32)
  def kv_update(c, kv):
    pos = Variable("pos", 0, 31).bind(7)
    c[:, pos:pos+1, :].assign(kv)
    return c
  st5 = check(kv_update, cache, k)
  return st1, st2, st3, st4, st5

def _embedding_lookup_gather(check):
  rng = np.random.default_rng(7)
  emb = rng.standard_normal((64, 32)).astype(np.float32)
  ids = rng.integers(0, 64, (1, 19), dtype=np.int32)
  return check(lambda e, i: e[i], emb, ids)

def _conv_bn_pool_backward(check):
  rng = np.random.default_rng(8)
  x = rng.standard_normal((4, 8, 10, 10)).astype(np.float32)
  w = rng.standard_normal((16, 8, 3, 3)).astype(np.float32)
  b = rng.standard_normal((16,)).astype(np.float32)
  dy = rng.standard_normal((4, 16, 5, 5)).astype(np.float32)
  def conv_step(xt, wt, bt, dyt):
    xt.requires_grad = wt.requires_grad = bt.requires_grad = True
    y = xt.conv2d(wt, bt, padding=1).relu().max_pool2d((2, 2))
    (y * dyt).sum().backward()
    return [y, xt.grad, wt.grad, bt.grad]
  check(conv_step, x, w, b, dy, atol=2e-3, rtol=2e-3, training=1)

def _mini_llama3_prefill_and_decode(check):
  rng = np.random.default_rng(9)
  D, H, Hkv, HD, FF = 64, 4, 2, 16, 96
  weights = [
    rng.standard_normal((D,)).astype(np.float32) * 0.2,
    rng.standard_normal((D,)).astype(np.float32) * 0.2,
    rng.standard_normal((D, H * HD)).astype(np.float32) * 0.2,
    rng.standard_normal((D, Hkv * HD)).astype(np.float32) * 0.2,
    rng.standard_normal((D, Hkv * HD)).astype(np.float32) * 0.2,
    rng.standard_normal((H * HD, D)).astype(np.float32) * 0.2,
    rng.standard_normal((D, FF)).astype(np.float32) * 0.2,
    rng.standard_normal((FF, D)).astype(np.float32) * 0.2,
    rng.standard_normal((D, FF)).astype(np.float32) * 0.2,
  ]
  def llama_block(x, nw1, nw2, wq, wk, wv, wo, w1, w2, w3, cos, sin, kc=None, vc=None):
    S = x.shape[1]
    def rms(t, w): return t * (t.pow(2).mean(-1, keepdim=True) + 1e-5).rsqrt() * w
    def rope(t):
      t1, t2 = t[..., :HD//2], t[..., HD//2:]
      return (t1 * cos - t2 * sin).cat(t1 * sin + t2 * cos, dim=-1)
    h = rms(x, nw1)
    q = rope((h @ wq).reshape(1, S, H, HD)).transpose(1, 2)
    k = rope((h @ wk).reshape(1, S, Hkv, HD)).transpose(1, 2)
    v = (h @ wv).reshape(1, S, Hkv, HD).transpose(1, 2)
    if kc is not None:
      pos = Variable("pos", 0, kc.shape[2] - 1).bind(5)
      kc[:, :, pos:pos+1, :].assign(k)
      vc[:, :, pos:pos+1, :].assign(v)
      k, v = kc, vc
    k = k.unsqueeze(2).expand(1, Hkv, H // Hkv, -1, HD).reshape(1, H, -1, HD)
    v = v.unsqueeze(2).expand(1, Hkv, H // Hkv, -1, HD).reshape(1, H, -1, HD)
    att = (q @ k.transpose(-2, -1)) * (HD ** -0.5)
    y = (att.softmax(-1) @ v).transpose(1, 2).reshape(1, S, D) @ wo
    x = x + y
    h2 = rms(x, nw2)
    ff = ((h2 @ w1).silu() * (h2 @ w3)) @ w2
    return [x + ff, kc, vc] if kc is not None else [x + ff]

  # Prefill with non-multiple-of-16 sequence length (S=19)
  x_pf = rng.standard_normal((1, 19, D)).astype(np.float32) * 0.2
  cos_pf = rng.standard_normal((1, 19, 1, HD // 2)).astype(np.float32)
  sin_pf = rng.standard_normal((1, 19, 1, HD // 2)).astype(np.float32)
  check(llama_block, x_pf, *weights, cos_pf, sin_pf, atol=2e-3, rtol=2e-3)

  # Decode (S=1) with symbolic KV-cache update (cache_len=24)
  x_dc = rng.standard_normal((1, 1, D)).astype(np.float32) * 0.2
  cos_dc = rng.standard_normal((1, 1, 1, HD // 2)).astype(np.float32)
  sin_dc = rng.standard_normal((1, 1, 1, HD // 2)).astype(np.float32)
  kc = rng.standard_normal((1, Hkv, 24, HD)).astype(np.float32) * 0.2
  vc = rng.standard_normal((1, Hkv, 24, HD)).astype(np.float32) * 0.2
  check(llama_block, x_dc, *weights, cos_dc, sin_dc, kc, vc, atol=2e-3, rtol=2e-3)

def _mini_mnist_train_step(check):
  rng = np.random.default_rng(10)
  # Non-multiple-of-16 batch/channel/class dims: BS=20, C1=16, C2=20, classes=10
  x = rng.standard_normal((20, 1, 14, 14)).astype(np.float32) * 0.5
  y = rng.integers(0, 10, (20,), dtype=np.int32)
  w1 = rng.standard_normal((16, 1, 3, 3)).astype(np.float32) * 0.2
  b1 = rng.standard_normal((16,)).astype(np.float32) * 0.1
  w2 = rng.standard_normal((20, 16, 3, 3)).astype(np.float32) * 0.2
  b2 = rng.standard_normal((20,)).astype(np.float32) * 0.1
  w3 = rng.standard_normal((10, 20 * 2 * 2)).astype(np.float32) * 0.2
  b3 = rng.standard_normal((10,)).astype(np.float32) * 0.1
  def train_step(xt, yt, w1t, b1t, w2t, b2t, w3t, b3t):
    params = [w1t, b1t, w2t, b2t, w3t, b3t]
    for p in params: p.requires_grad = True
    h = xt.conv2d(w1t, b1t).relu().max_pool2d((2, 2))
    h = h.conv2d(w2t, b2t).relu().max_pool2d((2, 2)).flatten(1)
    logits = h.linear(w3t.T, b3t)
    loss = logits.sparse_categorical_crossentropy(yt)
    loss.backward()
    # SGD update step + grads + loss
    lr = 0.01
    return [loss, *(p - p.grad * lr for p in params)]
  check(train_step, x, y, w1, b1, w2, b2, w3, b3, atol=2e-3, rtol=2e-3, training=1)

class TestTTOps(unittest.TestCase):
  def check(self, fn, *arrs, atol=1e-4, rtol=1e-4, training:int=0) -> list[dict[str, int]]:
    refs = _run_cpu_ref(fn, *arrs, training=training)
    gots, stats = _run_tt_sim(fn, *arrs, training=training, poison=True)
    self.assertEqual(len(gots), len(refs))
    for g, r in zip(gots, refs):
      np.testing.assert_allclose(g, r, atol=atol, rtol=rtol)
    return stats

  def test_elementwise_and_broadcast_poisoned(self):
    stats = _elementwise_and_broadcast(self.check)
    self.assertEqual(len(stats), 1)
    self.assertEqual(stats[0].get("TILE_LOAD"), 2)
    self.assertEqual(stats[0].get("ROW_LOAD"), 1)
    self.assertEqual(stats[0].get("TILE_STORE"), 1)
    self.assertEqual(stats[0].get("GATHER_LOAD", 0), 0)

  def test_int_div_mod_no_trap(self):
    _int_div_mod_no_trap(self.check)

  def test_reductions_and_softmax_poisoned(self):
    _reductions_and_softmax(self.check)

  def test_matmuls_and_decode_matvec_poisoned(self):
    st, st_mv = _matmuls_and_decode_matvec(self.check)
    self.assertEqual(st[0].get("MATMUL"), 1)
    self.assertEqual(st[0].get("TILE_LOAD"), 2)
    self.assertEqual(st[0].get("TILE_STORE"), 1)
    self.assertEqual(st_mv[0].get("MATMUL"), 1)
    self.assertEqual(st_mv[0].get("ROW_LOAD"), 1)
    self.assertEqual(st_mv[0].get("TILE_LOAD"), 1)
    self.assertEqual(st_mv[0].get("ROW_STORE"), 1)

  def test_swiglu_dual_contraction_and_rmsnorm(self):
    st = _swiglu_dual_contraction_and_rmsnorm(self.check)
    self.assertTrue(any(s.get("MATMUL", 0) == 2 for s in st))

  def test_rope_attention_poisoned(self):
    _rope_attention(self.check)

  def test_slice_assign_rmw_scatter_and_kv_cache(self):
    st1, st2, st3, st4, st5 = _slice_assign_rmw_scatter_and_kv_cache(self.check)
    self.assertEqual(st1[0].get("RMW_STORE"), 1)
    self.assertEqual(st2[0].get("SCATTER_STORE"), 1)
    self.assertTrue(st3[0].get("SCATTER_STORE") == 1 or st3[0].get("SCALAR_STORE") == 1)
    self.assertEqual(st4[0].get("TILE_STORE"), 1)
    self.assertEqual(st5[0].get("ROW_STORE"), 1)

  def test_embedding_lookup_gather(self):
    st = _embedding_lookup_gather(self.check)
    self.assertGreaterEqual(st[0].get("GATHER_LOAD", 0), 1)

  def test_conv_bn_pool_backward_poisoned(self):
    _conv_bn_pool_backward(self.check)

  def test_mini_llama3_prefill_and_decode_poisoned(self):
    _mini_llama3_prefill_and_decode(self.check)

  def test_mini_mnist_train_step_poisoned(self):
    _mini_mnist_train_step(self.check)

  def test_full_llama3_and_mnist_lowering_coverage(self):
    def lower_totals(build_fn, training=0):
      schedule_cache.clear()
      with patch.object(Device.get_class("NULL"), "tile_shape", (16, 16)), Context(DEV="NULL", TRAINING=training, NO_MEMORY_PLANNER=1):
        outs = build_fn()
        outs = [o.contiguous() for o in (outs if isinstance(outs, (list, tuple)) else [outs])]
        exp_fn, _ = outs[0].export(*outs[1:])
        lin = create_linear(exp_fn)
        tot: dict[str, int] = {}
        for c in lin.src:
          if c.op is not Ops.CALL or c.body.op is not Ops.SINK: continue
          st = tt_plan_stats(tt_lower_to_ops(preprocess_logical_sink(c.body)))
          for k, v in st.items(): tot[k] = tot.get(k, 0) + v
        return tot

    def full_llama(S, cache_len=None):
      D, H, Hkv, HD, FF = 2048, 32, 8, 64, 8192
      x = Tensor.empty(1, S, D, dtype=dtypes.bfloat16, device="NULL").realize()
      nw1, nw2 = [Tensor.empty(D, dtype=dtypes.bfloat16, device="NULL").realize() for _ in range(2)]
      wq = Tensor.empty(D, H * HD, dtype=dtypes.bfloat16, device="NULL").realize()
      wk = Tensor.empty(D, Hkv * HD, dtype=dtypes.bfloat16, device="NULL").realize()
      wv = Tensor.empty(D, Hkv * HD, dtype=dtypes.bfloat16, device="NULL").realize()
      wo = Tensor.empty(H * HD, D, dtype=dtypes.bfloat16, device="NULL").realize()
      w1 = Tensor.empty(D, FF, dtype=dtypes.bfloat16, device="NULL").realize()
      w2 = Tensor.empty(FF, D, dtype=dtypes.bfloat16, device="NULL").realize()
      w3 = Tensor.empty(D, FF, dtype=dtypes.bfloat16, device="NULL").realize()
      cos = Tensor.empty(1, S, 1, HD // 2, dtype=dtypes.bfloat16, device="NULL").realize()
      sin = Tensor.empty(1, S, 1, HD // 2, dtype=dtypes.bfloat16, device="NULL").realize()
      def rms(t, w): return t * (t.cast(dtypes.float32).pow(2).mean(-1, keepdim=True) + 1e-5).rsqrt().cast(t.dtype) * w
      def rope(t):
        t1, t2 = t[..., :HD//2], t[..., HD//2:]
        return (t1 * cos - t2 * sin).cat(t1 * sin + t2 * cos, dim=-1)
      h = rms(x, nw1)
      q = rope((h @ wq).reshape(1, S, H, HD)).transpose(1, 2)
      k = rope((h @ wk).reshape(1, S, Hkv, HD)).transpose(1, 2)
      v = (h @ wv).reshape(1, S, Hkv, HD).transpose(1, 2)
      if cache_len is not None:
        kc = Tensor.empty(1, Hkv, cache_len, HD, dtype=dtypes.bfloat16, device="NULL").realize()
        vc = Tensor.empty(1, Hkv, cache_len, HD, dtype=dtypes.bfloat16, device="NULL").realize()
        pos = Variable("pos", 0, cache_len - 1).bind(5)
        kc[:, :, pos:pos+1, :].assign(k)
        vc[:, :, pos:pos+1, :].assign(v)
        k, v = kc, vc
      k = k.unsqueeze(2).expand(1, Hkv, H // Hkv, -1, HD).reshape(1, H, -1, HD)
      v = v.unsqueeze(2).expand(1, Hkv, H // Hkv, -1, HD).reshape(1, H, -1, HD)
      att = (q @ k.transpose(-2, -1)) * (HD ** -0.5)
      y = (att.softmax(-1, dtype=dtypes.float32).cast(q.dtype) @ v).transpose(1, 2).reshape(1, S, D) @ wo
      x = x + y
      h2 = rms(x, nw2)
      ff = ((h2 @ w1).silu() * (h2 @ w3)) @ w2
      return [x + ff, kc, vc] if cache_len is not None else [x + ff]

    pf = lower_totals(lambda: full_llama(77))
    self.assertEqual(pf.get("MATMUL"), 9)
    self.assertEqual(pf.get("GATHER_LOAD", 0), 0)
    self.assertEqual(pf.get("SCATTER_STORE", 0), 0)
    self.assertEqual(pf.get("RMW_STORE", 0), 0)

    dc = lower_totals(lambda: full_llama(1, cache_len=128))
    self.assertEqual(dc.get("MATMUL"), 9)
    self.assertEqual(dc.get("GATHER_LOAD", 0), 0)
    self.assertEqual(dc.get("SCATTER_STORE", 0), 0)
    self.assertEqual(dc.get("RMW_STORE", 0), 0)

    def full_mnist():
      c1, bn1 = nn.Conv2d(1, 32, 5), nn.BatchNorm(32)
      c2, bn2 = nn.Conv2d(32, 64, 5), nn.BatchNorm(64)
      l1 = nn.Linear(64 * 4 * 4, 10)
      for p in nn.state.get_parameters([c1, bn1, c2, bn2, l1]):
        p.replace(Tensor.empty(*p.shape, dtype=p.dtype, device="NULL").realize()).requires_grad = True
      opt = nn.optim.Adam(nn.state.get_parameters([c1, bn1, c2, bn2, l1]))
      x = Tensor.empty(512, 1, 28, 28, dtype=dtypes.float32, device="NULL").realize()
      y = Tensor.empty(512, dtype=dtypes.int32, device="NULL").realize()
      loss = l1(bn2(c2(bn1(c1(x)).relu().max_pool2d())).relu().max_pool2d().flatten(1)).sparse_categorical_crossentropy(y)
      opt.zero_grad()
      loss.backward()
      return [loss, *opt.schedule_step()]

    mn = lower_totals(full_mnist, training=1)
    self.assertEqual(mn.get("MATMUL"), 8)
    self.assertEqual(mn.get("SCATTER_STORE", 0), 0)
    self.assertEqual(mn.get("RMW_STORE", 0), 0)

class TestUopSim(unittest.TestCase):
  def check(self, fn, *arrs, atol=1e-4, rtol=1e-4, training:int=0):
    refs = _run_cpu_ref(fn, *arrs, training=training)
    ren = TTRenderer(Target("TT"))
    for name, stage, physical in [("logical", lambda s: s, False), ("stage1", tt_stage1, False),
                                  ("stage2", lambda s: tt_stage2(tt_stage1(s), ren), True),
                                  ("stage3", lambda s: tt_stage3_grid(tt_stage2(tt_stage1(s), ren), ren), True)]:
      with self.subTest(stage=name):
        gots = _run_uop_sim(fn, *arrs, stage=stage, physical=physical, training=training, poison=True)
        self.assertEqual(len(gots), len(refs))
        for g, r in zip(gots, refs): np.testing.assert_allclose(g, r, atol=atol, rtol=rtol)

  def test_elementwise_and_broadcast_poisoned(self):
    _elementwise_and_broadcast(self.check)

  def test_int_div_mod_no_trap(self):
    _int_div_mod_no_trap(self.check)

  def test_reductions_and_softmax_poisoned(self):
    _reductions_and_softmax(self.check)

  def test_matmuls_and_decode_matvec_poisoned(self):
    _matmuls_and_decode_matvec(self.check)

  def test_swiglu_dual_contraction_and_rmsnorm(self):
    _swiglu_dual_contraction_and_rmsnorm(self.check)

  def test_rope_attention_poisoned(self):
    _rope_attention(self.check)

  def test_slice_assign_rmw_scatter_and_kv_cache(self):
    _slice_assign_rmw_scatter_and_kv_cache(self.check)

  def test_embedding_lookup_gather(self):
    _embedding_lookup_gather(self.check)

  def test_conv_bn_pool_backward_poisoned(self):
    _conv_bn_pool_backward(self.check)

  def test_mini_llama3_prefill_and_decode_poisoned(self):
    _mini_llama3_prefill_and_decode(self.check)

  def test_mini_mnist_train_step_poisoned(self):
    _mini_mnist_train_step(self.check)

  def test_masked_access_and_bounds(self):
    r = UOp.range(4, 0, AxisType.UPCAST)
    src, dst = UOp.param(0, dtypes.int, 2), UOp.param(1, dtypes.int, 4)
    bufs = {0: np.array([5, 9], np.int32), 1: np.full(4, -1, np.int32)}
    off = (r - 1).valid((r > 0) & (r < 3))
    eval_uop_sink(dst.index(r).store(src.index(off)).end(r).sink(), bufs, {})
    np.testing.assert_array_equal(bufs[1], [0, 5, 9, 0])
    eval_uop_sink(dst.index(off).store(7).end(r).sink(), bufs, {})
    np.testing.assert_array_equal(bufs[1], [7, 7, 9, 0])
    for off in (-1, 2):
      with self.assertRaisesRegex(AssertionError, "PARAM 0 OOB"):
        eval_uop_sink(dst.index(0).store(src.index(off)).sink(), bufs, {})
      with self.assertRaisesRegex(AssertionError, "PARAM 0 OOB"):
        eval_uop_sink(src.index(off).store(0).sink(), bufs, {})

  def test_racing_writes_and_store_order(self):
    r = UOp.range(4, 0, AxisType.GLOBAL)
    p, q = UOp.param(0, dtypes.int, 1), UOp.param(1, dtypes.int, 1)
    bufs = {0: np.zeros(1, np.int32), 1: np.zeros(1, np.int32)}
    dest = p.index(0)
    with self.assertRaisesRegex(AssertionError, "racing writes"):
      eval_uop_sink(dest.store(r.cast(dtypes.int)).end(r).sink(), bufs, {})
    first = dest.store(dest + 1)
    eval_uop_sink(first.sink(dest.store(2)), bufs, {})
    np.testing.assert_array_equal(bufs[0], [2])
    with self.assertRaisesRegex(NotImplementedError, "after STORE"):
      eval_uop_sink(first.sink(q.index(0).store(dest)), bufs, {})

  def test_empty_and_broadcast_reductions(self):
    dst, out = UOp.param(0, dtypes.int, 3), np.empty(3, np.int32)
    i, j = UOp.range(3, 0, AxisType.GLOBAL), UOp.range(2, 1, AxisType.UPCAST)
    for n in (0, 3):
      k = UOp.range(n, 2)
      for op, expected in [(Ops.ADD, [0, 6, 12]), (Ops.MUL, [0, 1, 64]), (Ops.MAX, [0, 1, 2])]:
        val = i.cast(dtypes.int).reduce(j, k, arg=op)
        eval_uop_sink(dst.index(i).store(val).end(i).sink(), {0: out}, {})
        identity = {Ops.ADD: 0, Ops.MUL: 1, Ops.MAX: np.iinfo(np.int32).min}[op]
        np.testing.assert_array_equal(out, expected if n else [identity] * 3)

    eval_uop_sink(dst.index(0).store(-1).end(UOp.range(0, 0)).sink(), {0: out}, {})
    np.testing.assert_array_equal(out, [0, 1, 2])

  def test_unsupported_uops(self):
    for u in (UOp.range(Variable("n", 1, 5), 0), UOp.stack(UOp.const(1), UOp.const(2)), UOp(Ops.BACKEDGE)):
      with self.subTest(op=u.op), self.assertRaisesRegex(NotImplementedError, f"eval_uop_sink: {u.op}"):
        eval_uop_sink(u.sink(), {}, {})

class TestTTStages(unittest.TestCase):
  def setUp(self):
    self.i, self.j = UOp.range(3, 0), UOp.range(5, 1)
    self.x = UOp.param(0, dtypes.float32, 15).index(self.i * 5 + self.j)

  def test_nested_sum(self):
    inner = self.x.reduce(self.j, arg=Ops.ADD)
    self.assertIs(tt_stage1(inner.reduce(self.i, arg=Ops.ADD).sink()).src[0], self.x.reduce(self.j, self.i, arg=Ops.ADD))
    cast_sum = inner.cast(dtypes.float16).reduce(self.i, arg=Ops.ADD)
    self.assertIs(tt_stage1(cast_sum.sink()).src[0], cast_sum)

  def test_gated_nested_sum(self):
    inner = self.x.reduce(self.j, arg=Ops.ADD)
    for g, dependent in [(self.i < 2, False), (self.j < 2, True)]:
      outer = g.where(inner, 0).reduce(self.i, arg=Ops.ADD)
      self.assertIs(tt_stage1(outer.sink()).src[0], outer if dependent else g.where(self.x, 0).reduce(self.j, self.i, arg=Ops.ADD))

  def test_tile_step_conflict(self):
    i, j = UOp.range(7, 0, AxisType.WEAK), UOp.range(32, 1, AxisType.WEAK)
    dst, src = (UOp.param(slot, dtypes.float32, 224, tile=default_tile_layout(shape, (16, 16))) for slot, shape in enumerate(((7, 32), (32, 7))))
    sink = dst.index(i * 32 + j).store(src.index(j * 7 + i)).end(i, j).sink()
    steps = {}
    physical = apply_tile_layout(sink, tile_steps=steps)
    self.assertIs(physical, apply_tile_layout(sink))
    self.assertEqual(steps, {UOp.range(8, 0, AxisType.WEAK):8, j:16})
    self.assertTrue(steps.keys() <= physical.toposort().keys())

  def lane_coefficients(self, idx):
    offset = idx.src[1].get_idx()
    lanes = {r for r in offset.ranges if r.axis_type is AxisType.UPCAST}
    for u in offset.toposort():
      if u.op in (Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD): self.assertTrue(lanes.isdisjoint(u.ranges), offset.render(simplify=False))
    coeffs = {}
    for term in offset.split_uop(Ops.ADD):
      if lanes.isdisjoint(term.ranges): continue
      lane, coef = (term.src[0], term.src[1].arg) if term.op is Ops.MUL and term.src[1].op is Ops.CONST else (term, 1)
      self.assertIn(lane, lanes)
      coeffs[lane] = coeffs.get(lane, 0) + coef
    return coeffs

  def tile_lanes(self, idx, tc):
    coeffs = self.lane_coefficients(idx)
    self.assertCountEqual(coeffs.values(), (tc, 1))
    return tuple(sorted(coeffs, key=coeffs.__getitem__, reverse=True))

  def test_stage2_tile_indices(self):
    for matmul, shapes in [(False, ((77, 1000), (77, 1000))), (True, ((77, 300), (300, 200)))]:
      with self.subTest(matmul=matmul), patch.object(Device.get_class("NULL"), "tile_shape", (16, 16)), Context(DEV="NULL", NO_MEMORY_PLANNER=1):
        schedule_cache.clear()
        a, b = (Tensor.empty(*shape, dtype=dtypes.float32, device="NULL").realize() for shape in shapes)
        out = a @ b if matmul else a + b
        lin = create_linear(out.export()[0])
        (logical,) = (preprocess_logical_sink(c.body) for c in lin.src if c.op is Ops.CALL and c.body.op is Ops.SINK)
        tiles = {p.arg.slot:p.arg.tile for p in logical.toposort() if p.op is Ops.PARAM}
        staged = tt_stage2(tt_stage1(logical), TTRenderer(Target("TT")))
        indices = [u for u in staged.toposort() if u.op is Ops.INDEX]
        self.assertCountEqual([idx.src[0].arg.slot for idx in indices], (0, 1, 2))
        lanes = {idx.src[0].arg.slot:self.tile_lanes(idx, tiles[idx.src[0].arg.slot].tile[1]) for idx in indices}
        row, col = lanes[0]
        if matmul:
          self.assertEqual((lanes[1][0], lanes[2][1]), (row, col))
          self.assertIs(lanes[1][1], lanes[2][0])
        else: self.assertEqual((lanes[1], lanes[2]), ((row, col), (row, col)))

  def test_choose_grid_matmul(self):
    model = (((4, (0,), 16*1024), (4, (1,), 16*1024)), 4*1024**2, 16*16*1024, True)
    x,y = choose_grid((64, 64), *model)
    assert x is not None and y is not None
    self.assertEqual({x[0], y[0]}, {0, 1})
    def dram_bytes(parts): return grid_cycles(tuple((64+g-1)//g for g in parts), parts, *model)[1] * dram_b_per_cyc(max(1, min(parts[0]*parts[1], (3*4*1024**2) // 2048)))
    chosen = tuple(dict((x, y))[i] for i in (0, 1))
    self.assertAlmostEqual(dram_bytes(chosen), 3*4*1024**2)
    # An exact N split multicasts all of A. Padding N to 65 tiles adds one panel of B.
    self.assertAlmostEqual(dram_bytes((1, 8)), 3*4*1024**2)
    self.assertAlmostEqual(dram_bytes((1, 13)), 3*4*1024**2 + 4*16*1024)

  def test_choose_grid_decode(self):
    # DRAM-bound: the read rate grows with the number of readers (research.md reader scaling), so decode spreads wide
    model = (((4, (1,), 16*4096), (4, (), 4096)), 4*4096, 16*4096, True)
    x,y = choose_grid((1, 256), *model)
    self.assertGreaterEqual(x[1] * (y[1] if y else 1), 64)  # 64 readers already reach 503 of 506 GB/s
    self.assertEqual({x[0], *([y[0]] if y else [])}, {1})
    compute,dram,inbound = grid_cycles((1, 256 // (x[1] * (y[1] if y else 1))), (1, x[1] * (y[1] if y else 1)), *model)
    self.assertGreater(dram, max(compute, inbound))

  def test_choose_grid_empty(self):
    self.assertEqual(choose_grid((), (), 4, 1, False), (None, None))

  def test_stage3_matmul_grid(self):
    ren = TTRenderer(Target("TT"))
    for m,k,n in ((1,4096,4096), (1024,1024,1024)):
      with self.subTest(m=m), patch.object(Device.get_class("NULL"), "tile_shape", (16, 16)), Context(DEV="NULL", NO_MEMORY_PLANNER=1):
        schedule_cache.clear()
        a,b = (Tensor.empty(*s, dtype=dtypes.float32, device="NULL").realize() for s in ((m,k), (k,n)))
        lin = create_linear((a @ b).export()[0])
        (tiles,) = (tt_stage2(tt_stage1(preprocess_logical_sink(c.body)), ren) for c in lin.src if c.op is Ops.CALL and c.body.op is Ops.SINK)
        grid = tt_stage3_grid(tiles, ren)
        row = min(m, 16)
        loads = ((4, (0,) if m > 1 else (), row*k), (4, (1,), 16*k))
        axes = choose_grid(((m+15)//16, n//16), loads, 4*m*n, row*16*k, True)
        self.assertEqual(grid_size(grid), (*[a[1] if a else 1 for a in axes], 1))
        self.assertEqual(sum(r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL for r in grid.backward_slice), sum(a is not None for a in axes))
        opts = grid.arg.applied_opts
        self.assertEqual([o.arg for o in opts if o.op is OptOps.PADTO], [])
        self.assertEqual([o.arg for o in opts if o.op is OptOps.SPLIT], [(a[1], AxisType.GLOBAL, True) for a in reversed(axes) if a])
        replay = Scheduler(tiles, ren)
        for opt in opts: replay.apply_opt(opt)
        self.assertIs(replay.ast, grid)
        def lanes(s): return {u.src[0].arg.slot:self.lane_coefficients(u) for u in s.toposort() if u.op is Ops.INDEX}
        self.assertEqual(lanes(tiles), lanes(grid))
        if m > 1:
          axes_by_param = {u.src[0].arg.slot:{r for r in u.ranges if r.axis_type is AxisType.GLOBAL} for u in grid.toposort() if u.op is Ops.INDEX}
          self.assertEqual([len(axes_by_param[i]) for i in (1, 2)], [1, 1])
          self.assertTrue(axes_by_param[1].isdisjoint(axes_by_param[2]))

  def test_stage3_common_store_ranges(self):
    ren = TTRenderer(Target("TT"))
    J = 4096  # enough traffic that splitting pays off
    i,j = UOp.range(3, 0, AxisType.WEAK), UOp.range(J, 1, AxisType.WEAK)
    p,q = UOp.param(0, dtypes.int, 3*J), UOp.param(1, dtypes.int, J)
    store = q.index(j).store(2).end(j)
    idx = p.index(i*J+j)
    grid = tt_stage3_grid(store.sink(idx.store(idx + 1).end(i, j)), ren)
    self.assertGreater(prod(grid_size(grid)), 1)
    # only j is common to both stores, so every GLOBAL axis was split off j
    self.assertTrue(all(u.axis_id[0] != 0 for u in grid.backward_slice if u.op is Ops.RANGE and u.axis_type is AxisType.GLOBAL))
    self.assertTrue(any(u.op is Ops.RANGE and u.axis_id == (0,) and u.src[0].arg == 3 for u in grid.backward_slice))
    tiny = store.sink(p.index(i*J+j).store(1).end(i, j)).substitute({j: UOp.range(5, 1, AxisType.WEAK)})
    self.assertEqual(grid_size(tt_stage3_grid(tiny, ren)), (1, 1, 1))  # less than a DRAM page: one core
    disjoint = store.sink(p.index(i).store(1).end(i))
    self.assertIs(tt_stage3_grid(disjoint, ren), disjoint)
    self.assertEqual(grid_size(disjoint), (1, 1, 1))

  def test_stage3_padded_store(self):
    n = 100003  # prime, so any multi-core split pads
    i = UOp.range(n, 0, AxisType.WEAK)
    dst, src = UOp.param(0, dtypes.int, n+130), UOp.param(1, dtypes.int, n)
    grid = tt_stage3_grid(dst.index(i).store(src.index(i)).end(i).sink(), TTRenderer(Target("TT")))
    self.assertTrue(any(o.op is OptOps.PADTO for o in grid.arg.applied_opts))
    buf = np.full(n+130, -1, np.int32)
    eval_uop_sink(grid, {0: buf, 1: np.arange(n, dtype=np.int32)}, {})
    np.testing.assert_array_equal(buf[:n], np.arange(n))
    np.testing.assert_array_equal(buf[n:], -1)

if __name__ == "__main__":
  unittest.main()
