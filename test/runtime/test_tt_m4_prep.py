import os, math, unittest, contextlib
os.environ.setdefault("BS", "2")  # beautiful_mnist reads its batch size from the environment
import numpy as np
from tinygrad import Device, Tensor, TinyJit, Variable, Context, dtypes, nn
from tinygrad.device import Compiled
from tinygrad.nn.state import get_state_dict, get_parameters

def on_cpu(cpu:bool): return Context(DEV="CPU") if cpu else contextlib.nullcontext()

@unittest.skipUnless(Device.DEFAULT.split(":")[0]=="TT", "requires a Blackhole device")
class TestTTSymbolic(unittest.TestCase):
  VALS = (1, 2, 5, 17)

  def test_rv32_shrink(self):
    xn = np.arange(64*32, dtype=np.float32).reshape(64, 32)
    x = Tensor(xn).realize()
    f = lambda x, v: x.shrink(((v, v+1), None)).contiguous().realize()
    for fn in (f, TinyJit(f)):
      for val in self.VALS:
        np.testing.assert_equal(fn(x, Variable("v", 0, 62).bind(val)).numpy(), xn[val:val+1])

  def test_rv32_kv_assign(self):
    cache = Tensor.zeros(64, 32).contiguous().realize()
    @TinyJit
    def step(row, v):
      cache.shrink(((v, v+1), None)).assign(row).realize()
      return cache.sum(0).realize()
    ref = np.zeros((64, 32), np.float32)
    for val in self.VALS:
      ref[val] = val
      np.testing.assert_equal(step(Tensor(np.full((1, 32), val, np.float32)).realize(), Variable("v", 0, 62).bind(val)).numpy(), ref.sum(0))
    np.testing.assert_equal(cache.numpy(), ref)

  def test_sfpu_scalar_add(self):
    xn = np.random.default_rng(0).standard_normal((64, 32)).astype(np.float32)
    x = Tensor(xn).realize()
    f = lambda x, v: (x + v).contiguous().realize()
    for fn in (f, TinyJit(f)):
      for val in self.VALS:
        np.testing.assert_allclose(fn(x, Variable("v", 0, 62).bind(val)).numpy(), xn + val, atol=1e-6)

  def test_sfpu_scalar_wide_int(self):
    # both 16-bit halves of the runtime scalar are pushed to SFPLOADI
    z = Tensor(np.zeros(16, np.int32)).realize()
    for val in (5, 70000, 123456):
      np.testing.assert_equal((z + Variable("w", 0, 200000).bind(val)).numpy(), np.full(16, val))

  def test_sfpu_mask(self):
    xn = np.random.default_rng(1).standard_normal(64).astype(np.float32)
    x = Tensor(xn).realize()
    f = lambda x, v: (Tensor.arange(64) <= v).where(x, -1e9).contiguous().realize()
    for fn in (f, TinyJit(f)):
      for val in self.VALS:
        np.testing.assert_equal(fn(x, Variable("v", 0, 62).bind(val)).numpy(), np.where(np.arange(64) <= val, xn, -1e9).astype(np.float32))

@unittest.skipUnless(Device.DEFAULT.split(":")[0]=="TT", "requires a Blackhole device")
class TestTTModels(unittest.TestCase):
  def test_gpt2_one_layer_decode(self):
    import examples.gpt2 as g
    kw = dict(n_layers=1, n_heads=4, dim=128, norm_eps=1e-5, vocab_size=512)
    def logits(m, tokens, start_pos):
      if not hasattr(m, "allpos"): m.allpos = Tensor.arange(0, g.MAX_CONTEXT).reshape(1, -1).realize()
      seqlen = tokens.shape[1]
      h = m.wte(tokens) + m.wpe(m.allpos.shrink((None, (start_pos, start_pos+seqlen))))
      mask = Tensor.full((1, 1, seqlen, start_pos+seqlen), float("-inf")).triu(start_pos+1) if seqlen > 1 else None
      for hi in m.h: h = hi(h, start_pos, mask)
      return m.lm_head(m.ln_f(h))[:, -1, :].realize()
    with on_cpu(True):
      Tensor.manual_seed(0)
      init = {k: v.numpy() for k, v in get_state_dict(g.Transformer(**kw)).items()}
    toks = np.random.default_rng(0).integers(0, 512, (1, 5))
    def run(cpu):
      with on_cpu(cpu), Context(ALLOW_TF32=1):
        m = g.Transformer(**kw)
        for k, v in get_state_dict(m).items(): v.assign(Tensor(init[k])).realize()
        out = [logits(m, Tensor(toks[:, :1]), 0).numpy()]
        jit = TinyJit(lambda t, sp: logits(m, t, sp))
        for sp in range(1, 5): out.append(jit(Tensor(toks[:, sp:sp+1]), Variable("start_pos", 1, g.MAX_CONTEXT-1).bind(sp)).numpy())
        return out
    for ref, got in zip(run(True), run(False)):
      np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)
      self.assertEqual(got.argmax(), ref.argmax())

  def test_llama3_one_layer_bf16_decode(self):
    from extra.models.llama import Transformer
    kw = dict(dim=128, hidden_dim=256, n_heads=4, n_kv_heads=2, n_layers=1, norm_eps=1e-5, vocab_size=512, max_context=64, rope_theta=500000)
    with on_cpu(True):
      Tensor.manual_seed(0)
      init = {k: v.numpy() for k, v in get_state_dict(Transformer(**kw)).items()}
    toks = np.random.default_rng(0).integers(0, 512, (1, 19))
    def run(cpu):
      with on_cpu(cpu):
        m = Transformer(**kw)
        for k, v in get_state_dict(m).items(): v.replace(Tensor(init[k]).cast(dtypes.bfloat16)).realize()
        out = [m(Tensor(toks[:, :16]), 0, math.nan).float().numpy()[:, -1]]  # prefill, then TinyJit decode
        for sp in (16, 17, 18): out.append(m(Tensor(toks[:, sp:sp+1]), sp, math.nan).float().numpy()[:, -1])
        return out
    for ref, got in zip(run(True), run(False)):
      np.testing.assert_allclose(got, ref, atol=0.05, rtol=0.02)
      self.assertEqual(got.argmax(), ref.argmax())

  def test_beautiful_mnist_train(self):
    import examples.beautiful_mnist as bm
    bs = int(os.environ["BS"])
    rng = np.random.default_rng(0)
    X, Y = rng.integers(0, 256, (bs, 1, 28, 28), dtype=np.uint8), rng.integers(0, 10, (bs,), dtype=np.int32)
    with on_cpu(True):
      Tensor.manual_seed(1)
      init = {k: v.numpy() for k, v in get_state_dict(bm.Model()).items()}
    def run(cpu):
      for jit in ("train_step", "get_test_acc"): bm.Model.__dict__[jit].reset()
      with on_cpu(cpu), Context(ALLOW_TF32=1):
        model = bm.Model()
        for k, v in get_state_dict(model).items(): v.assign(Tensor(init[k])).realize()
        bm.opt = nn.optim.Adam(get_parameters(model))
        x, y = Tensor(X).float().realize(), Tensor(Y).realize()
        Tensor.manual_seed(42)
        losses = [model.train_step(x, y).item() for _ in range(3)]  # step 3 replays the captured TinyJit
        return losses, model.get_test_acc(x, y).item()
    # M3: the conv/BatchNorm backward reductions run on few cores, so a train step takes longer than the default 30 s timeout
    timeout, Compiled.wait_timeout_ms = Compiled.wait_timeout_ms, 180000.0
    try: (ref, ref_acc), (got, acc) = run(True), run(False)
    finally: Compiled.wait_timeout_ms = timeout
    np.testing.assert_allclose(got[0], ref[0], rtol=1e-3)
    self.assertTrue(all(math.isfinite(l) for l in got))
    self.assertTrue(0 <= acc <= 100)

if __name__ == "__main__": unittest.main()
