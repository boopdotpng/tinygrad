import itertools, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Device, Tensor, Variable, dtypes
from tinygrad.dtype import AddrSpace, _from_np_dtype
from tinygrad.helpers import Context, Target, prod
from tinygrad.uop.ops import Ops, GroupOp, UOp, AxisType, StageOpts, graph_rewrite
from tinygrad.codegen import preprocess_logical_sink, create_linear, do_to_program, schedule_cache, pm_add_local_buffers
from tinygrad.codegen.opt import OptOps
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.hcq2 import unwrap_view
from tinygrad.codegen.tile import apply_tile_layout, default_tile_layout, tile_layout_for
from tinygrad.renderer.tt import TTRenderer, KernelBudget
from tinygrad.renderer.tt.lower import Access, dram_b_per_cyc, choose_grid, grid_axes, grid_choices, grid_size
from tinygrad.renderer.tt.lower import mcast_axes, stage_bytes
from tinygrad.renderer.tt.lower import tt_stage1, tt_stage2, tt_stage3_grid, tt_stage4_stage
from tinygrad.renderer.tt.roles import tt_stage5_dst, tt_stage6_materialize, lower_roles, riscv_work
from tinygrad.renderer.tt.rv32 import RVOps
from tinygrad.runtime.autogen.tt import hw
from tinygrad.renderer.tt.sim import eval_uop_sink, pack_tiled, unpack_tiled, _np_dtype

def _run_uop_sim(fn, *arrs, stage=lambda sink: sink, physical:bool, training:int=0, poison:bool=True, role_seed:int|None=None) -> list[np.ndarray]:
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
      eval_uop_sink(sink, call_bufs, scalar_args, role_seed=role_seed)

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

class TestUopSim(unittest.TestCase):
  def check(self, fn, *arrs, atol=1e-4, rtol=1e-4, training:int=0):
    refs = _run_cpu_ref(fn, *arrs, training=training)
    ren = TTRenderer(Target("TT"))
    for name, stage, physical in [("logical", lambda s: s, False), ("stage1", tt_stage1, False),
                                  ("stage2", lambda s: tt_stage2(tt_stage1(s), ren), True),
                                  ("stage3", lambda s: tt_stage3_grid(tt_stage2(tt_stage1(s), ren), ren), True),
                                  ("stage4", lambda s: tt_stage4_stage(tt_stage3_grid(tt_stage2(tt_stage1(s), ren), ren), ren), True)]:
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

  def test_stage_identity(self):
    i,j = UOp.range(3, 0), UOp.range(2, 1)
    dst = UOp.param(0, dtypes.int, 6)
    for rs in ((i,j), ()):
      x = (i*2+j).cast(dtypes.int)
      out = np.full(6, -1, np.int32)
      eval_uop_sink(dst.index(i*2+j).store(x.stage(*rs, arg=StageOpts(None, AddrSpace.LOCAL)).index(*rs)).end(i,j).sink(), {0:out}, {})
      np.testing.assert_array_equal(out, np.arange(6))

  def test_unsupported_stage(self):
    i,j = UOp.range(2, 0), UOp.range(2, 1)
    stage = (i+j).stage(i, j, arg=StageOpts(None, AddrSpace.LOCAL))
    for u in (stage, stage.index(i), stage.index(j, i), stage.index(i, j+1)):
      with self.subTest(u=u), self.assertRaisesRegex(NotImplementedError, "STAGE"): eval_uop_sink(u.sink(), {}, {})

class TestTTStages(unittest.TestCase):
  def setUp(self):
    self.i, self.j = UOp.range(3, 0), UOp.range(5, 1)
    self.x = UOp.param(0, dtypes.float32, 15).index(self.i * 5 + self.j)

  def test_flat_sum_lanes(self):
    a = np.arange(37*50, dtype=np.float32).reshape(37, 50)
    tl = default_tile_layout(a.shape, (16, 16))
    k = UOp.range(a.size, 0, AxisType.WEAK)
    ld = UOp.param(0, dtypes.float, a.size, tile=tl).index(k)
    out = np.empty(1, np.float32)
    sink = UOp.param(1, dtypes.float, 1).index(0).store(ld.reduce(k, arg=Ops.ADD)).sink()
    ast = tt_stage2(sink, TTRenderer(Target("TT")))
    eval_uop_sink(ast, {0:pack_tiled(a, tl), 1:out}, {})
    self.assertEqual(out[0], a.sum())
    self.assertEqual([r.vmax+1 for r in ast.toposort() if r.op is Ops.RANGE and r.axis_type is AxisType.UPCAST], [16, 16])

  def test_materialized_matmul(self):
    ren = TTRenderer(Target("TT"))
    rng = np.random.default_rng(43)
    for m,k,n,dt in [(77,300,200,dtypes.float), (1024,1024,1024,dtypes.float), (1024,1024,1024,dtypes.bfloat16), (1,4096,4096,dtypes.float)]:
      with self.subTest(m=m, k=k, n=n, dtype=dt):
        i,j,r = [UOp.range(size, axis, AxisType.WEAK) for axis,size in enumerate((m,n,k))]
        a,b = [rng.integers(-4, 5, size=shape, dtype=np.int8).astype(np.float32) for shape in ((m,k),(k,n))]
        tls = [default_tile_layout(shape,(16,16)) for shape in (a.shape,b.shape,(m,n))]
        x,y,o = [UOp.param(s, dtype, tl.logical_numel, tile=tl) for s,(tl,dtype) in enumerate(zip(tls,(dt,dt,dtypes.float)))]
        val = (x.index(i*k+r)*y.index(r*n+j)).cast(dtypes.float).reduce(r, arg=Ops.ADD)
        logical = o.index(i*n+j).store(val).end(i,j).sink()
        staged = tt_stage5_dst(tt_stage4_stage(tt_stage2(tt_stage1(logical), ren), ren))
        ast = tt_stage6_materialize(staged)
        self.assertFalse(any(u.op is Ops.STAGE for u in ast.toposort()))
        self.assertEqual({b.arg.name for b in ast.toposort() if b.op is Ops.BUFFER and b.addrspace is AddrSpace.REG}, {"SrcA","SrcB","Dst"})
        out = np.full(tls[2].phys_numel, np.nan, np.float32)
        inputs = {0:pack_tiled(a,tls[0]), 1:pack_tiled(b,tls[1]), 2:out}
        expected = a@b
        for seed in (None, 31):
          out.fill(np.nan)
          eval_uop_sink(ast, inputs, {}, role_seed=seed)
          np.testing.assert_array_equal(unpack_tiled(out,tls[2],(m,n)), expected)
        programs, _ = lower_roles(ast)
        reads = [u for u in programs["brisc"].toposort() if u.op is Ops.CALL and u.body.arg.code is RVOps.CALL_KAPI
                 and u.src[1].vmin == u.src[1].vmax == hw.KAPI_DMA]
        self.assertGreaterEqual(len(reads), 1)
        # A slab is read by whole strided rows, never tile by tile: the RISC work stays far below one instruction per element.
        self.assertLessEqual(len(reads), 4)
        self.assertLess(max(map(riscv_work, programs.values())), m*k+k*n)
        with patch("tinygrad.renderer.tt.MAX_RISCV_WORK", 100), self.assertRaises(KernelBudget): lower_roles(ast)

  def test_materialized_row_sum(self):
    ren = TTRenderer(Target("TT"))
    x = np.arange(77*300, dtype=np.float32).reshape(77,300)%37
    def stage(s): return tt_stage6_materialize(tt_stage5_dst(tt_stage4_stage(tt_stage2(tt_stage1(s), ren), ren)))
    for seed in (None, 17, 31):
      (got,) = _run_uop_sim(lambda a:a.sum(-1), x, stage=stage, physical=True, role_seed=seed)
      np.testing.assert_array_equal(got, x.sum(-1))
    def check(fn, *arrays):
      (got,) = _run_uop_sim(fn, *arrays, stage=stage, physical=True, role_seed=17)
      np.testing.assert_allclose(got, _run_cpu_ref(fn,*arrays)[0], rtol=1e-5, atol=1e-6)
    _elementwise_and_broadcast(check)

  def test_matrix_faces(self):
    # Contractions whose storage tiles are not matrix faces (vectors, short K, batches, convolutions) plan an M x 16 x 16 face, lower to
    # the matrix emitter, and keep their values through every stage.
    ren = TTRenderer(Target("TT"))
    def stage(s): return tt_stage6_materialize(tt_stage5_dst(tt_stage4_stage(tt_stage3_grid(tt_stage2(tt_stage1(s), ren), ren), ren)))
    rng = np.random.default_rng(9)
    cases = [((65,), (65,), lambda x,y: x@y), ((4,), (4,4), lambda x,y: x@y), ((45,65), (65,), lambda x,y: x@y),
             ((3,), (1,3,3,5), lambda x,y: x@y), ((10,45,65), (65,45), lambda x,y: x@y),
             ((9,9), (9,9), lambda x,y: x.pad(((0,7),(0,7)))@y.pad(((0,7),(0,7)))),
             ((1,4,9,9), (4,4,3,3), lambda x,w: x.conv2d(w)), ((2,4,6,5), (4,4,3,3), lambda x,w: x.conv_transpose2d(w, stride=(2,3)))]
    for sa, sb, fn in cases:
      with self.subTest(shapes=(sa, sb)):
        a, b = rng.standard_normal(sa).astype(np.float32), rng.standard_normal(sb).astype(np.float32)
        (got,) = _run_uop_sim(fn, a, b, stage=stage, physical=True, role_seed=17)
        np.testing.assert_allclose(got, _run_cpu_ref(fn, a, b)[0], rtol=1e-5, atol=1e-5)
        def lower(s):
          ast = tt_stage6_materialize(tt_stage5_dst(tt_stage4_stage(tt_stage3_grid(tt_stage2(tt_stage1(s), ren), ren), ren)))
          self.assertTrue(any(u.op is Ops.BUFFER and u.arg.name == "SrcA" for u in ast.toposort()))
          lower_roles(ast)
          return s
        _run_uop_sim(fn, a, b, stage=lower, physical=False)

  def test_mixed_precision_padded_matmul(self):
    m,k,n = 5,19,17
    i,j,r = [UOp.range(size, axis, AxisType.WEAK) for axis,size in enumerate((m,n,k))]
    a,b = np.arange(m*k, dtype=np.float32).reshape(m,k)%5, np.arange(k*n, dtype=np.float32).reshape(k,n)%7
    tls = [default_tile_layout(x.shape, (16,16)) for x in (a,b)]
    x,y = [UOp.param(s, dtypes.bfloat16, arr.size, tile=tl) for s,(arr,tl) in enumerate(zip((a,b), tls))]
    out = np.empty(m*n, np.float32)
    acc = (x.index(i*k+r)*y.index(r*n+j)).cast(dtypes.float).reduce(r, arg=Ops.ADD)
    sink = UOp.param(2, dtypes.float, out.size).index(i*n+j).store(acc).end(i,j).sink()
    ren = TTRenderer(Target("TT"))
    physical = tt_stage2(tt_stage1(sink), ren)
    for ast in (physical, tt_stage4_stage(tt_stage3_grid(physical, ren), ren)):
      eval_uop_sink(ast, {0:pack_tiled(a, tls[0]), 1:pack_tiled(b, tls[1]), 2:out}, {})
      np.testing.assert_array_equal(out.reshape(m,n), a@b)

  def test_shared_tile_step_order(self):
    i,j = UOp.range(7, 0, AxisType.WEAK), UOp.range(32, 1, AxisType.WEAK)
    arrays = [np.full(shape, np.nan, np.float32) for shape in ((32,7), (7,32))]
    tls = [tile_layout_for(a.shape, 0, 1, (16,16)) for a in arrays]
    p,q = [UOp.param(s, dtypes.float, a.size, tile=tl) for s,(a,tl) in enumerate(zip(arrays,tls))]
    x,y = p.index(j*7+i).store(2).end(i,j), q.index(i*32+j).store(3).end(i,j)
    for sink in (x.sink(y), y.sink(x)):
      steps = {}
      ast = apply_tile_layout(sink, tile_steps=steps)
      bufs = {s:pack_tiled(a, tl) for s,(a,tl) in enumerate(zip(arrays,tls))}
      eval_uop_sink(ast, bufs, {})
      for s,(a,tl) in enumerate(zip(arrays,tls)): np.testing.assert_array_equal(unpack_tiled(bufs[s], tl, a.shape), 2+s)
      self.assertEqual(steps.get(UOp.range(8, 0, AxisType.WEAK)), 8)

  def test_prime_grid_division(self):
    n = 100003
    i = UOp.range(n, 0, AxisType.WEAK)
    dst,src = [UOp.param(s, dtypes.int, n).index(i) for s in (0,1)]
    ren = TTRenderer(Target("TT"))
    for op in (Ops.DIV, Ops.MOD):
      sink = dst.store(UOp.const(-23, dtypes.int).alu(op, src)).end(i).sink()
      ast = tt_stage4_stage(tt_stage3_grid(tt_stage2(sink, ren), ren), ren)
      x,out = 1 + np.arange(n, dtype=np.int32)%11, np.empty(n, np.int32)
      eval_uop_sink(ast, {0:out, 1:x}, {})
      np.testing.assert_array_equal(out, -23//x if op is Ops.DIV else -23%x)
      self.assertFalse(any(o.op is OptOps.PADTO for o in ast.arg.applied_opts))
      self.assertFalse(any(u.op in (Ops.DIV, Ops.MOD) and u.dtype == dtypes.int for u in ast.toposort()))

  def test_prime_k_and_multi_axis_l1(self):
    for other in (1,7):
      k,j,lane = UOp.range(503, 0, AxisType.WEAK), UOp.range(other, 1, AxisType.WEAK), UOp.range(256, 2, AxisType.UPCAST)
      n = 503*other*256
      x = UOp.param(0, dtypes.float, n).index((k*other+j)*256+lane)
      sink = UOp.param(1, dtypes.float, 1).index(0).store(x.reduce(k,j,lane, arg=Ops.ADD)).sink()
      ren = TTRenderer(Target("TT"))
      ast = tt_stage4_stage(tt_stage3_grid(sink, ren), ren)
      out = np.empty(1, np.float32)
      eval_uop_sink(ast, {0:np.ones(n, np.float32), 1:out}, {})
      self.assertEqual(out[0], n)
      self.assertLessEqual(4*sum(stage_bytes(u) for u in ast.toposort() if u.op is Ops.STAGE), 0x15d000)
      self.assertTrue(any(o.op is OptOps.PADTO for o in ast.arg.applied_opts))

  def test_symbolic_k_budget(self):
    n = Variable("k_tiles", 1, 503)
    k,lane = UOp.range(n,0,AxisType.WEAK), UOp.range(256,1,AxisType.UPCAST)
    x = UOp.param(0,dtypes.float,503*256).index(k*256+lane)
    out = np.empty(1,np.float32)
    sink = UOp.param(1,dtypes.float,1).index(0).store(x.reduce(k,lane,arg=Ops.MAX)).sink()
    ren = TTRenderer(Target("TT"))
    staged = tt_stage4_stage(tt_stage3_grid(sink,ren),ren)
    eval_uop_sink(staged.substitute({n:UOp.const(503)}), {0:np.full(503*256,-1,np.float32), 1:out}, {})
    self.assertEqual(out[0], -1)

  def test_nested_max_prod(self):
    for op in (Ops.MAX, Ops.MUL):
      sink = UOp.param(1, dtypes.float, 1).index(0).store(self.x.reduce(self.j, arg=op).reduce(self.i, arg=op)).sink()
      ast = tt_stage1(sink)
      arr,out = np.arange(1,16,dtype=np.float32), np.empty(1,np.float32)
      eval_uop_sink(ast, {0:arr, 1:out}, {})
      np.testing.assert_allclose(out[0], arr.max() if op is Ops.MAX else arr.prod())
      self.assertEqual(sum(u.op is Ops.REDUCE for u in ast.toposort()), 1)

  def test_nested_sum(self):
    inner = self.x.reduce(self.j, arg=Ops.ADD)
    self.assertIs(tt_stage1(inner.reduce(self.i, arg=Ops.ADD).sink()).src[0], self.x.reduce(self.j, self.i, arg=Ops.ADD))
    cast_sum = inner.cast(dtypes.float16).reduce(self.i, arg=Ops.ADD)
    self.assertIs(tt_stage1(cast_sum.sink()).src[0], cast_sum)

  def test_gated_nested_reductions(self):
    for op, identity in ((Ops.ADD,0), (Ops.MUL,1), (Ops.MAX,-float("inf"))):
      inner = self.x.reduce(self.j, arg=op)
      for g,dependent in ((self.i < 2, False), (self.j < 2, True)):
        outer = g.where(inner, identity).reduce(self.i, arg=op)
        want = outer if dependent else g.where(self.x, identity).reduce(self.j, self.i, arg=op)
        self.assertIs(tt_stage1(outer.sink()).src[0], want)

  def test_stage4_scalar_read_modify_write(self):
    idx = UOp.param(0, dtypes.int, 1).index(0)
    ren = TTRenderer(Target("TT"))
    staged = tt_stage4_stage(idx.store(idx+1).sink(), ren)
    (stage,) = (s for s in staged.toposort() if s.op is Ops.STAGE)
    self.assertEqual(stage.src, (idx,))
    self.assertEqual(stage_bytes(stage), dtypes.int.itemsize)
    self.assertIs(staged.src[0], idx.store(stage.index()+UOp.const(1, dtypes.int)))
    self.assertIs(tt_stage4_stage(staged, ren), staged)

  def test_stage4_resident_reductions(self):
    ren = TTRenderer(Target("TT"))
    for tiles in (1,7,11,18,24):
      with self.subTest(tiles=tiles):
        k = UOp.range(tiles, 0, AxisType.WEAK)
        ld = UOp.param(0, dtypes.int, tiles).index(k)
        sink = UOp.param(1, dtypes.int, 1).index(0).store((ld+1).reduce(k, arg=Ops.MUL)).sink()
        ast = tt_stage4_stage(sink, ren)
        out = np.empty(1, np.int32)
        eval_uop_sink(ast, {0:np.ones(tiles, np.int32), 1:out}, {})
        self.assertEqual(out[0], 2**tiles)
        self.assertFalse(any(o.op is OptOps.PADTO for o in ast.arg.applied_opts))  # the whole input fits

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

  def test_value_decompositions(self):
    ren = TTRenderer(Target("TT"))
    i = UOp.range(32,0,AxisType.WEAK)
    # The same weakint expression is an address and a value. Only its value use commits to a machine width.
    off = (i*5)%32
    x,y,z = [UOp.param(slot, dtypes.float, 32).index(off) for slot in range(3)]
    a = np.linspace(1,3,32,dtype=np.float32)
    b = np.linspace(2,4,32,dtype=np.float32)
    val = (x.alu(Ops.FDIV,y) + x.alu(Ops.POW,y)).trunc() + off.cast(dtypes.float)
    logical = z.store(val).end(i).sink()
    ast = tt_stage2(tt_stage1(logical), ren)
    topo = ast.toposort()
    self.assertTrue(all(u.src[1].dtype is dtypes.weakint for u in topo if u.op is Ops.INDEX))
    self.assertFalse(any(u.op in (Ops.FDIV,Ops.POW) for u in topo))
    self.assertIn(Ops.TRUNC, ren.code_for_op)
    self.assertNotIn(Ops.THREEFRY, ren.code_for_op)
    out = np.empty_like(a)
    eval_uop_sink(ast, {0:a, 1:b, 2:out}, {})
    np.testing.assert_array_equal(out, np.trunc(a/b+a**b) + np.arange(32))

  def test_integer_immediate_width(self):
    ren = TTRenderer(Target("TT"))
    i = UOp.range(32,0,AxisType.WEAK)
    x,y = (UOp.param(s,dtypes.int,32).index(i) for s in (0,1))
    sink = tt_stage2(tt_stage1(y.store(x+3).end(i).sink()), ren)
    arr = np.arange(32,dtype=np.int32)
    for ast in (sink, tt_stage4_stage(tt_stage3_grid(sink,ren),ren)):
      out = np.empty_like(arr)
      eval_uop_sink(ast, {0:arr, 1:out}, {})
      np.testing.assert_array_equal(out, arr+3)
      value = next(st.src[1] for st in ast.toposort() if st.op is Ops.STORE)
      self.assertIs(value.src[1].dtype, dtypes.int)  # the SFPU encodes integer and float immediates differently

  def test_wide_storage_and_threefry(self):
    ren = TTRenderer(Target("TT"))
    i = UOp.range(4,0,AxisType.WEAK)
    for dt,op in ((dtypes.long, Ops.ADD), (dtypes.ulong, Ops.THREEFRY)):
      x,y = [UOp.param(slot, dt, 4).index(i) for slot in (0,1)]
      logical = y.store(x.alu(op,x)).end(i).sink()
      physical = tt_stage2(tt_stage1(logical), ren)
      self.assertTrue(all(u.dtype not in (dtypes.long, dtypes.ulong) and u.op is not Ops.THREEFRY for u in physical.toposort()))
      data = np.array([1, 2**32, 2**34+1, -8 if dt is dtypes.long else 2**63], dtype=np.int64 if dt is dtypes.long else np.uint64)
      ref,out = np.empty_like(data), np.empty_like(data)
      eval_uop_sink(logical, {0:data, 1:ref}, {})
      word = np.int32 if dt is dtypes.long else np.uint32
      for ast in (physical, tt_stage4_stage(tt_stage3_grid(physical, ren), ren)):
        eval_uop_sink(ast, {0:data.view(word), 1:out.view(word)}, {})
        np.testing.assert_array_equal(out, ref)

  def test_independent_reduction_cost(self):
    i,k,l = [UOp.range(n, axis, AxisType.WEAK) for axis,n in enumerate((8,17,31))]
    a,b = [UOp.param(slot,dtypes.float,8*(r.vmax+1)).index(i*(r.vmax+1)+r) for slot,r in enumerate((k,l))]
    val = (a*a).reduce(k,arg=Ops.ADD) + b.reduce(l,arg=Ops.ADD)
    dst = UOp.param(2,dtypes.float,8).index(i)
    ren = TTRenderer(Target("TT"))
    with patch("tinygrad.renderer.tt.lower.choose_grid", wraps=choose_grid) as search:
      grid = tt_stage3_grid(dst.store(val).end(i).sink(), ren)
    sizes,_,_,_,work,blockable,*_ = search.call_args.args
    self.assertFalse(blockable)
    self.assertEqual(sum(w.size(sizes)*w.outer for w in work), 8*8*(17+31+1))
    out = np.empty(8,np.float32)
    eval_uop_sink(tt_stage4_stage(grid,ren), {0:np.full(8*17,2,np.float32), 1:np.ones(8*31,np.float32), 2:out}, {})
    np.testing.assert_array_equal(out, 4*17+31)

  def test_window_cost(self):
    self.assertAlmostEqual(dram_b_per_cyc(1), 63.2)
    self.assertAlmostEqual(dram_b_per_cyc(14,7), 426.7/1.35*7/8)
    # Eight M tiles, four N blocks. A fits once at the smaller K, streams four times at the larger K.
    panel = Access(1024, (0,2), 1)
    self.assertEqual(panel.read_bytes((8,4,8), (1,4,1)), 8*8*1024)
    self.assertEqual(panel.read_bytes((8,4,8), (1,4,64)), 4*8*512*1024)
    self.assertEqual(choose_grid((), 0, (), (), (), frozenset(), frozenset(), ((),), 8), ((), ()))

  def test_store_traffic_and_launch_cost(self):
    ren = TTRenderer(Target("TT"))
    for n, broadcast in ((512, False), (65536, True)):
      i = UOp.range(n,0,AxisType.WEAK)
      x = UOp.param(0,dtypes.int,n).index(0 if broadcast else i)
      y = UOp.param(1,dtypes.int,n).index(i)
      with patch("tinygrad.renderer.tt.lower.dram_b_per_cyc", wraps=dram_b_per_cyc) as bw:
        ast = tt_stage3_grid(y.store(x).end(i).sink(), ren)
      if broadcast:
        reads,writes = bw.call_args_list[::2],bw.call_args_list[1::2]
        self.assertTrue(all(call.args[0] <= 1 for call in reads))
        self.assertGreater(max(call.args[0] for call in writes), 1)
      else: self.assertEqual(grid_size(ast), (1,1,1))
      arr,out = np.arange(n,dtype=np.int32), np.empty(n,np.int32)
      eval_uop_sink(tt_stage4_stage(ast,ren), {0:arr, 1:out}, {})
      np.testing.assert_array_equal(out, arr[0] if broadcast else arr)

  def test_card_grid_limits(self):
    n,k = 138,32768
    i,j = UOp.range(n, 0, AxisType.WEAK), UOp.range(k, 1, AxisType.WEAK)
    x = UOp.param(0, dtypes.int, n).index(i)
    y = UOp.param(1, dtypes.int, n).index(i)
    sink = y.store((x+(j.cast(dtypes.int)&1)).reduce(j, arg=Ops.ADD)).end(i).sink()
    arr = np.arange(n, dtype=np.int32)
    for cols,banks in ((12,7), (14,8)):
      ren = TTRenderer(Target("TT", props=f"cols={cols},banks={banks}"))
      choices = list(grid_choices((256,256), cols))
      flat = [c[0][1] for c in choices if len(c) == 1]
      rect = [c for c in choices if len(c) == 2]
      self.assertEqual(max(flat), cols*10-2)
      self.assertTrue(all(i != j and gx <= cols-1 and gy <= 10 for (i,gx),(j,gy) in rect))
      ast = tt_stage4_stage(tt_stage3_grid(sink, ren), ren)
      gx,gy,_ = grid_size(ast)
      self.assertEqual(gy, 1)
      self.assertLessEqual(gx, cols*10-2)
      if cols == 14: self.assertGreater(gx, 118)
      out = np.empty_like(arr)
      eval_uop_sink(ast, {0:arr, 1:out}, {})
      np.testing.assert_array_equal(out, k*arr + k//2)

  def test_custom_grid(self):
    i,j = UOp.range(8,9,AxisType.GLOBAL), UOp.range(4,2,AxisType.GLOBAL)
    p,q = (UOp.param(s,dtypes.float,32).index(4*i+j) for s in (0,1))
    ren = TTRenderer(Target("TT"))
    _roles, grid = ren.lower_logical_sink(p.store(q+1).end(i,j).sink())
    self.assertEqual(grid, (8,4,1))

  def test_elementwise_program_grid(self):
    ren = TTRenderer(Target("TT", props="cols=12,banks=7"))
    with patch.object(Device.get_class("NULL"), "tile_shape", (16,16)), Context(DEV="NULL", NO_MEMORY_PLANNER=1):
      for shape,rect in (((128,2048), False), ((512,512), True)):
        a,b = (Tensor.empty(*shape, device="NULL").realize() for _ in range(2))
        program = do_to_program((a+b).schedule_linear().src[0].body, ren)
        gx,gy,_ = program.arg.global_size
        self.assertEqual(gy > 1, rect)
        self.assertLessEqual(gx*gy, 118)
        self.assertTrue(program.src[3].arg)

  def test_stage3_matmul_grid(self):
    ren = TTRenderer(Target("TT"))
    for m,k,n in ((1,4096,4096), (1024,1024,1024)):
      with self.subTest(m=m), patch.object(Device.get_class("NULL"), "tile_shape", (16, 16)), Context(DEV="NULL", NO_MEMORY_PLANNER=1):
        schedule_cache.clear()
        a,b = (Tensor.empty(*s, dtype=dtypes.float32, device="NULL").realize() for s in ((m,k), (k,n)))
        lin = create_linear((a @ b).export()[0])
        (tiles,) = (tt_stage2(tt_stage1(preprocess_logical_sink(c.body)), ren) for c in lin.src if c.op is Ops.CALL and c.body.op is Ops.SINK)
        grid = tt_stage3_grid(tiles, ren)
        axes = grid_axes(grid)
        self.assertEqual(len(axes), 2 if m > 1 else 1)
        self.assertEqual(grid_size(grid)[:len(axes)], tuple(r.vmax+1 for r in axes))
        if m == 1: self.assertGreaterEqual(grid_size(grid)[0], 64)
        opts = grid.arg.applied_opts
        self.assertEqual([o.arg for o in opts if o.op is OptOps.SPLIT], [(r.vmax+1, AxisType.GLOBAL, True) for r in axes])
        replay = Scheduler(tiles, ren)
        for opt in opts: replay.apply_opt(opt)
        self.assertEqual(replay.ast.src, grid.src)
        def lanes(s): return {u.src[0].arg.slot:self.lane_coefficients(u) for u in s.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM}
        self.assertEqual(lanes(tiles), lanes(grid))
        if m > 1:
          axes_by_param = {u.src[0].arg.slot:{r for r in u.ranges if r.axis_type is AxisType.GLOBAL} for u in grid.toposort() if u.op is Ops.INDEX}
          self.assertEqual([len(axes_by_param[i]) for i in (1, 2)], [1, 1])
          self.assertTrue(axes_by_param[1].isdisjoint(axes_by_param[2]))

        staged = tt_stage4_stage(grid, ren)
        topo = staged.toposort()
        (red,) = (r for r in topo if r.op is Ops.REDUCE)
        loops = [r for r in red.src[1:] if r.axis_type is AxisType.LOOP]  # the K slab loop (output tile loops are LOOPs too)
        slab = prod(r.vmax+1 for r in red.src[1:] if r.axis_type is AxisType.WEAK)
        self.assertEqual(slab * prod(r.vmax+1 for r in loops), k//16)
        stages = [s for s in topo if s.op is Ops.STAGE]
        self.assertCountEqual([s.src[0].src[0].arg.slot for s in stages], [1, 2])
        for s in stages:
          self.assertIs(s.arg.addrspace, AddrSpace.LOCAL)
          rs = sorted((r for r in s.src[0].ranges if r.axis_type not in (AxisType.GLOBAL, AxisType.LOOP)), key=lambda r:r.axis_id)
          self.assertEqual(s.src[1:], tuple(rs))
          self.assertIn(s.index(*rs), topo)
        a_axes,b_axes = [mcast_axes(s, staged) for s in sorted(stages, key=lambda s:s.src[0].src[0].arg.slot)]
        if m > 1:
          self.assertEqual((len(a_axes), len(b_axes)), (1,1))
          self.assertNotEqual(a_axes, b_axes)
        else:
          self.assertCountEqual(a_axes, [r for r in topo if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL])
          self.assertEqual(b_axes, ())
        self.assertTrue(all(st.src[0].src[0].op is Ops.PARAM for st in topo if st.op is Ops.STORE))
        self.assertEqual(lanes(staged), lanes(grid))
        self.assertTrue(any(r.op is Ops.RANGE and r.axis_type is AxisType.WEAK and r not in red.src[1:] for r in topo))
        for opt in staged.arg.applied_opts[len(opts):]: replay.apply_opt(opt)
        from tinygrad.codegen.simplify import pm_flatten_range
        from tinygrad.uop.symbolic import sym
        plain = staged.substitute({s.index(*s.src[1:]):s.src[0] for s in stages})
        self.assertEqual(graph_rewrite(replay.ast, sym + pm_flatten_range).src, plain.src)
        lowered = graph_rewrite(staged, pm_add_local_buffers, ctx=itertools.count(1+max(p.arg.slot for p in topo if p.op is Ops.PARAM)))
        bufs = [b for b in lowered.toposort() if b.op is Ops.BUFFER and b.arg.addrspace is AddrSpace.LOCAL]
        self.assertCountEqual([b.max_numel() for b in bufs], [stage_bytes(s)//s.dtype.itemsize for s in stages])

  def test_stage3_common_store_ranges(self):
    ren = TTRenderer(Target("TT"))
    J = 4096  # enough traffic that splitting pays off
    i,j = UOp.range(3, 0, AxisType.WEAK), UOp.range(J, 1, AxisType.WEAK)
    p,q = UOp.param(0, dtypes.int, 3*J), UOp.param(1, dtypes.int, J)
    store = q.index(j).store(2).end(j)
    idx = p.index(i*J+j)
    grid = tt_stage3_grid(store.sink(idx.store(idx + 1).end(i, j)), ren)
    self.assertGreater(prod(grid_size(grid)), 1)
    a,b = np.zeros(3*J, np.int32), np.empty(J, np.int32)
    eval_uop_sink(tt_stage4_stage(grid, ren), {0:a, 1:b}, {})
    np.testing.assert_array_equal(a, 1)
    np.testing.assert_array_equal(b, 2)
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
