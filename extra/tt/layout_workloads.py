# Workloads for extra/tt/layout_eval.py. Each runs inside Context(DEV="NULL") on a tiled NULL device: nothing executes,
# every kernel is scheduled and classified. Shapes are deliberately realistic (odd sequence lengths, non-multiple-of-16
# spatial dims, small kernels) because the layout rule is a function of the shape.
import math, os
from tinygrad import Tensor, dtypes, nn, Context
bf = dtypes.bfloat16

def _init(*objs):
  for p in nn.state.get_parameters(list(objs)): p.replace(Tensor.empty(*p.shape, dtype=p.dtype)).realize()

def mnist():
  import examples.beautiful_mnist as bm
  bs = int(os.environ.get("BS", "512"))
  m = bm.Model(); bm.opt = nn.optim.Adam(nn.state.get_parameters(m))
  x, y = Tensor.empty(bs, 1, 28, 28).realize(), Tensor.empty(bs, dtype=dtypes.int32).realize()
  bm.Model.__dict__["train_step"].reset(); m.train_step(x, y)

def mlp_train():
  l1, l2 = nn.Linear(784, 500), nn.Linear(500, 10)
  _init(l1, l2)
  opt = nn.optim.SGD(nn.state.get_parameters([l1, l2]), lr=0.01, momentum=0.9)
  x, y = Tensor.empty(100, 784).realize(), Tensor.empty(100, dtype=dtypes.int32).realize()
  with Context(TRAINING=1):
    opt.zero_grad()
    loss = l2(l1(x).relu()).sparse_categorical_crossentropy(y).backward()
    loss.realize(*opt.schedule_step())

def conv_bn():  # resnet-style 3x3 conv + BN + relu, forward and backward, NCHW
  x = Tensor.empty(32, 64, 14, 14).realize()
  c, bn = nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm(64)
  _init(c, bn)
  with Context(TRAINING=1):
    y = bn(c(x)).relu().sum(); y.backward()
    Tensor.realize(y, c.weight.grad, bn.weight.grad, bn.bias.grad)

def conv_variants():  # stride 2, 1x1, depthwise, 7x7 stem, transposed, 1d
  x = Tensor.empty(8, 32, 28, 28).realize()
  convs = [nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.Conv2d(32, 48, 1), nn.Conv2d(32, 32, 3, padding=1, groups=32),
           nn.ConvTranspose2d(32, 16, 2, stride=2)]
  stem, c1d = nn.Conv2d(3, 64, 7, stride=2, padding=3), nn.Conv1d(40, 80, 5, padding=2)
  _init(*convs, stem, c1d)
  for c in convs: c(x).realize()
  stem(Tensor.empty(4, 3, 224, 224).realize()).realize()
  c1d(Tensor.empty(8, 40, 300).realize()).realize()

def conv_nhwc():  # the same 3x3 conv written channels-last: sum over taps of (B*H*W, Cin) @ (Cin, Cout)
  B, H, W, Ci, Co = 32, 14, 14, 64, 64
  x, w = Tensor.empty(B, H, W, Ci).realize(), Tensor.empty(3, 3, Ci, Co).realize()
  xp = x.pad((None, (1, 1), (1, 1), None))
  out = None
  for ky in range(3):
    for kx in range(3):
      t = xp[:, ky:ky+H, kx:kx+W, :] @ w[ky, kx]
      out = t if out is None else out + t
  out.relu().realize()

def pool():
  x = Tensor.empty(32, 64, 28, 28).realize()
  x.max_pool2d().realize(); x.avg_pool2d().realize(); x.mean((2, 3)).realize()
  x.max_pool2d(3, 2, padding=1).realize()
  with Context(TRAINING=1):
    w = Tensor.empty(32, 64, 28, 28).realize(); w.requires_grad = True
    w.max_pool2d().sum().backward(); w.grad.realize()

def norms():
  x4, x3 = Tensor.empty(16, 64, 20, 20).realize(), Tensor.empty(4, 77, 768).realize()
  ln, gn, inn, bn, rms = nn.LayerNorm(768), nn.GroupNorm(8, 64), nn.InstanceNorm(64), nn.BatchNorm(64), nn.RMSNorm(768)
  _init(ln, gn, inn, bn, rms)
  ln(x3).realize(); rms(x3).realize(); gn(x4).realize(); inn(x4).realize(); bn(x4).realize()
  with Context(TRAINING=1):
    g = Tensor.empty(4, 77, 768).realize(); g.requires_grad = True
    ln(g).square().sum().backward(); Tensor.realize(g.grad, ln.weight.grad)

def embedding():
  emb, pos = nn.Embedding(1000, 768), nn.Embedding(128, 768)
  _init(emb, pos)
  tok = Tensor.empty(4, 77, dtype=dtypes.int32).realize()
  (emb(tok) + pos(Tensor.arange(77).reshape(1, 77))).realize()
  logits = Tensor.empty(4, 77, 1000).realize()
  logits.log_softmax(-1).realize(); logits.argmax(-1).realize()
  logits.sparse_categorical_crossentropy(tok).realize()

def bmm():  # batched matmul with M, K, N that aren't multiples of 16
  a, b = Tensor.empty(4, 77, 300).realize(), Tensor.empty(4, 300, 33).realize()
  (a @ b).realize()
  q, k, v = Tensor.empty(2, 12, 77, 64).realize(), Tensor.empty(2, 12, 77, 64).realize(), Tensor.empty(2, 12, 77, 64).realize()
  ((q @ k.transpose(-1, -2)) * 0.125).softmax(-1).matmul(v).realize()
  q1 = Tensor.empty(2, 12, 1, 64).realize()                                 # decode: one query row per head
  ((q1 @ k.transpose(-1, -2)) * 0.125).softmax(-1).matmul(v).realize()
  x, w = Tensor.empty(32, 77, 768).realize(), Tensor.empty(3072, 768).realize()
  x.linear(w.T).realize()                                                    # (B,T,D) @ (D,4D)

def attention():  # a standard pre-norm transformer block, (B, T, D) with heads split by reshape/transpose
  B, T, D, H = 4, 77, 768, 12
  x = Tensor.empty(B, T, D).realize()
  qkv, proj, fc1, fc2, ln1, ln2 = nn.Linear(D, 3 * D), nn.Linear(D, D), nn.Linear(D, 4 * D), nn.Linear(4 * D, D), nn.LayerNorm(D), nn.LayerNorm(D)
  _init(qkv, proj, fc1, fc2, ln1, ln2)
  q, k, v = [t.reshape(B, T, H, D // H).transpose(1, 2) for t in qkv(ln1(x)).chunk(3, dim=-1)]
  a = q.scaled_dot_product_attention(k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
  x = x + proj(a)
  (x + fc2(fc1(ln2(x)).gelu())).realize()

def llama():  # one llama layer, bf16: prefill 77 tokens, then decode one token
  from extra.models.llama import Transformer
  m = Transformer(dim=256, hidden_dim=512, n_heads=8, n_kv_heads=4, n_layers=1, norm_eps=1e-5, vocab_size=1024, max_context=128, rope_theta=500000)
  for p in nn.state.get_parameters(m): p.replace(Tensor.empty(*p.shape, dtype=bf)).realize()
  m(Tensor.empty(1, 77, dtype=dtypes.int32), 0, math.nan).realize()
  m(Tensor.empty(1, 1, dtype=dtypes.int32), 77, math.nan).realize()

def moe():  # mixtral/olmoe-style top-k router + gathered expert FFN (decode, 4 tokens)
  T, D, H, E, K = 4, 256, 512, 8, 2
  x, gate = Tensor.empty(T, D, dtype=bf).realize(), Tensor.empty(E, D, dtype=bf).realize()
  w1, w3, w2 = Tensor.empty(E, H, D, dtype=bf).realize(), Tensor.empty(E, H, D, dtype=bf).realize(), Tensor.empty(E, D, H, dtype=bf).realize()
  vals, idx = (x @ gate.T).float().topk(K)
  probs = vals.softmax(-1)
  g1, g3, g2 = w1[idx], w3[idx], w2[idx]
  h = (g1 @ x.reshape(T, 1, D, 1)).squeeze(-1).silu() * (g3 @ x.reshape(T, 1, D, 1)).squeeze(-1)
  out = (g2 @ h.unsqueeze(-1)).squeeze(-1)
  (out.float() * probs.unsqueeze(-1)).sum(1).realize()

def gdn():  # Qwen3-Next gated delta rule, recurrent form, a few tokens
  B, NH, DK, DV, L = 1, 4, 128, 128, 4
  q, k, v = Tensor.empty(B, NH, L, DK).realize(), Tensor.empty(B, NH, L, DK).realize(), Tensor.empty(B, NH, L, DV).realize()
  g, beta, S = Tensor.empty(B, NH, L).realize(), Tensor.empty(B, NH, L).realize(), Tensor.empty(B, NH, DV, DK).realize()
  k = k / (k.square().sum(-1, keepdim=True).sqrt() + 1e-6)
  outs = []
  for t in range(L):
    S = S * g[:, :, t].exp().reshape(B, NH, 1, 1)
    kt, vt, qt = k[:, :, t], v[:, :, t], q[:, :, t]
    kv = (S * kt.reshape(B, NH, 1, DK)).sum(-1)
    S = S + (beta[:, :, t].reshape(B, NH, 1) * (vt - kv)).reshape(B, NH, DV, 1) * kt.reshape(B, NH, 1, DK)
    outs.append((S * qt.reshape(B, NH, 1, DK)).sum(-1))
  Tensor.stack(*outs, dim=2).realize(); S.realize()

def swa():  # gpt-oss banded sliding-window attention with sinks, bf16
  bsz, seqlen, KV, R, hd, Wn = 1, 256, 2, 4, 64, 128
  H, nb = KV * R, seqlen // Wn
  xq = Tensor.empty(bsz, seqlen, H, hd, dtype=bf).realize()
  xk, xv = Tensor.empty(bsz, seqlen, KV, hd, dtype=bf).realize(), Tensor.empty(bsz, seqlen, KV, hd, dtype=bf).realize()
  sinks = Tensor.empty(H).realize()
  q = xq.reshape(bsz, seqlen, KV, R, hd).permute(0, 2, 3, 1, 4).reshape(bsz, KV, R, nb, Wn, hd).float()
  k, v = (t.permute(0, 2, 1, 3).reshape(bsz, KV, 1, nb, Wn, hd).float() for t in (xk, xv))
  kk, vv = (t.pad((None, None, None, (1, 0), None, None))[:, :, :, :nb].cat(t, dim=-2) for t in (k, v))
  sc = (q @ kk.transpose(-1, -2)) * (hd ** -0.5)
  i, j, pv = Tensor.arange(Wn).reshape(Wn, 1), Tensor.arange(2 * Wn).reshape(1, 2 * Wn), Tensor.arange(nb).reshape(nb, 1, 1) >= 1
  sc = ((j > i) & (j <= i + Wn) & (pv | (j >= Wn))).where(sc, -float("inf"))
  sink = sinks.reshape(1, KV, R, 1, 1, 1).float()
  mx = sc.max(-1, keepdim=True).maximum(sink)
  e = (sc - mx).exp()
  p = (e / (e.sum(-1, keepdim=True) + (sink - mx).exp())).cast(bf)
  (p @ vv.cast(bf)).reshape(bsz, KV, R, seqlen, hd).permute(0, 3, 1, 2, 4).reshape(bsz, seqlen, H * hd).realize()

def movement():  # layout-changing ops that have to become relayout kernels
  a = Tensor.empty(77, 300).realize(); b = Tensor.empty(77, 300).realize(); c = Tensor.empty(4, 12, 77, 64).realize()
  a.cat(b, dim=0).realize(); a.cat(b, dim=1).realize()
  a.T.contiguous().realize(); c.permute(0, 2, 1, 3).contiguous().realize()
  a[3:50, 5:205].contiguous().realize(); a[::2, ::3].contiguous().realize()
  a.flip(0).contiguous().realize(); a.flip(1).contiguous().realize()
  a.pad(((1, 2), (3, 4))).realize()
  c.reshape(4, 12, 77 * 64).contiguous().realize(); c.reshape(48, 77, 64).contiguous().realize()
  a.reshape(77, 1, 300).expand(77, 5, 300).contiguous().realize()
  Tensor.stack(a, b).realize()

def reduce_ops():
  a, c = Tensor.empty(77, 300).realize(), Tensor.empty(4, 12, 77, 64).realize()
  for t in (a, c):
    t.sum().realize(); t.sum(-1).realize(); t.sum(0).realize(); t.max(-1).realize(); t.mean(-2).realize()
    t.softmax(-1).realize(); t.softmax(-2).realize(); t.argmax(-1).realize(); t.std(-1).realize()
  c.sum((1, 3)).realize(); a.cumsum(1).realize()

def index_ops():
  a, i = Tensor.empty(1000, 768).realize(), Tensor.empty(64, dtype=dtypes.int32).realize()
  a[i].realize(); a[:, 5].realize(); a[7].realize()
  Tensor.arange(300).realize(); i.one_hot(1000).realize()
  Tensor.eye(77).realize(); Tensor.rand(77, 300).realize()
  a.gather(1, Tensor.empty(1000, 4, dtype=dtypes.int32).realize()).realize()
  (a > 0).where(a, 0).realize(); a.triu().realize()

def vit():  # patch embedding (stride = kernel), cls token, positional embedding
  x = Tensor.empty(4, 3, 224, 224).realize()
  pe, cls, pos = nn.Conv2d(3, 768, 16, stride=16), Tensor.empty(1, 1, 768).realize(), Tensor.empty(1, 197, 768).realize()
  _init(pe)
  t = pe(x).flatten(2).transpose(1, 2)
  (cls.expand(4, 1, 768).cat(t, dim=1) + pos).realize()

def resnet18():
  from extra.models.resnet import ResNet18
  m = ResNet18(); _init(m)
  m(Tensor.empty(4, 3, 224, 224).realize()).realize()

WORKLOADS = {f.__name__: f for f in (mnist, mlp_train, conv_bn, conv_variants, conv_nhwc, pool, norms, embedding, bmm, attention, llama, moe, gdn,
                                     swa, movement, reduce_ops, index_ops, vit, resnet18)}
