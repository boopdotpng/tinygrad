"""Qwen3.8-27B batched decode (batch-N, default B=32 panel-tiled, plus templated B=1..8 L1-sharded projection).

  PYTHONPATH=. python3 extra/tt/qwen38_batch.py    # writes extra/tt/qwen38_batch/<name>.uir

Two batch regimes on Blackhole:
  1. Small batch (B = 1..8, templated): MVMUL is 8x16 @ 16x16, so 1..8 tokens ride the same weight reads and MVMULs for free,
     with activations face-tiled h = B in L1 shards (`small_batch_projection`).
  2. Large batch (B = 32 / 64, multiples of 32-row panels, matching blackhole-py-archive's examples/qwen38_batch.py):
     - Activations live in DRAM as 32-row panels [PANELS, C/32, 32, 32] with tiles=(16, 16).
     - Projections use 2D SUMMA with row-multicast activation CBs (depth=2) and L1 FP32 accumulation (Pack_L1_Acc).
     - Projection epilogues feeding GDN / attention use tiles=(1, 16) (free strided-PACR untilize) to avoid standalone unpack launches.
     - Per-sequence kernels (embedding, gdn_conv, gdn_state, gdn_out, attention) follow TPU Pallas `PrefetchScalar`: prefetch the
       step table `table[row] = (pos, active, slot, token)` into RISC SMEM (AddrSpace.SCALAR), skip inactive rows via `if_`, and
       index each sequence's own paged/slotted state and KV cache.
"""
import math, pathlib
from tinygrad import dtypes
from tinygrad.dtype import DType
from tinygrad.uop import Ops
from tinygrad.uop.ops import UOp
from tinygrad.uop.uir import render_uir
from tinygrad.renderer.tt.build import (TTBuffers, dram_arg, host_arg, l1_arg, if_, wait, iota, abs_, tt_wmma,
                                        simplify_uir)

DIM, MLP, VOCAB, EPS, MAX_TOKENS = 5120, 17408, 248320, 1e-6, 4096
CHANNELS, VH, KH, HD = 10240, 48, 16, 128
QH, KVH, AD, GROUP = 24, 4, 256, 6
SHARD = 1024
LOG2E = math.log2(math.e)
GROUPS = {dtypes.bfp4_b: 16, dtypes.bfp8_b: 8, dtypes.bfloat16: 4}
FIDELITY = {dtypes.bfp4_b: 1, dtypes.bfp8_b: 2, dtypes.bfloat16: 4}

def silu(v:UOp) -> UOp: return v * ((v * -LOG2E).exp2() + 1.0).reciprocal()

# ***** step table staging (HOST -> DRAM, read into RISC SMEM by per-sequence kernels) *****

def stage_table(batch:int=32) -> UOp:
  """copy pinned HOST step table [batch, 16] (pos, active, slot, token, ...) to DRAM for multi-worker kernels"""
  src = host_arg(0, (batch, 16), dtypes.uint32)
  dst = dram_arg(1, (batch, 16), dtypes.uint32)
  b = TTBuffers()
  tmp = b.smem((batch, 16), dtypes.uint32)
  tmp = tmp.after(tmp.store(src))
  return simplify_uir(dst.store(tmp).sink())

# ***** batched embedding: prefetch step table into SMEM, gather token rows into panel-tiled activations *****

def batch_embedding(batch:int=32) -> UOp:
  """each worker serves one row (or strides over rows): skips inactive slots, gathers embed[token] into panel-tiled x"""
  assert batch % 32 == 0
  panels = batch // 32
  table = host_arg(0, (batch, 16), dtypes.uint32)
  embed = dram_arg(1, (VOCAB, DIM), dtypes.bfloat16, tiles=(1, 16))
  x_panels = dram_arg(2, (panels, 32, DIM), dtypes.bfloat16, tiles=(16, 16))
  core = UOp.special(batch, "gidx0")
  b = TTBuffers()
  meta = b.smem((16,), dtypes.uint32)
  row = b.l1((DIM,), dtypes.bfloat16, tiles=(1, 16))
  meta = meta.after(meta.store(table[core]))
  active, token = meta[1], meta[3]
  row = row.after(row.store(embed[token]))
  write = x_panels[core // 32, core % 32].store(row)
  return simplify_uir(if_(active.ne(0), write).sink())

# ***** panel vector kernels: operate directly on [PANELS, dim/32, 32, 32] face-tiled activations *****

def panel_rms_norm(batch:int=32, dim:int=DIM, peers:int=16) -> UOp:
  """RMSNorm on panel tiles: `peers` workers per 32-row panel stream their column tiles, reduce sum(x^2) on peer 0,
  multicast the 32 row scales back, then normalize and multiply by gamma"""
  assert batch % 32 == 0 and (dim // 32) % peers == 0
  panels, kt = batch // 32, dim // 32
  per = kt // peers
  x = dram_arg(0, (panels, kt, 32, 32), dtypes.bfloat16, tiles=(16, 16))
  gamma = dram_arg(1, (kt, 32), dtypes.bfloat16, tiles=(1, 16))
  out = dram_arg(2, (panels, kt, 32, 32), dtypes.bfloat16, tiles=(16, 16))
  p, c = UOp.special(panels, "gidx1"), UOp.special(peers, "gidx0")
  b = TTBuffers(grid=(panels, peers))
  lx = b.l1((32, 32), dtypes.bfloat16, tiles=(16, 16), depth=2)
  lg = b.l1((32,), dtypes.bfloat16)
  partials = b.l1_grid((peers, 32), dtypes.float32)
  scales = b.l1_grid((32,), dtypes.float32)
  ss = b.dst((32,))

  # pass 1: partial sum of squares per row across this peer's `per` column tiles
  ss = ss.after(ss.store(0.0))
  t = UOp.range(per, 0)
  col = c * per + t
  lx1 = lx.after(lx.store(x[p, col]))
  xf1 = lx1.cast(dtypes.float32)
  acc_ss = ss.store(ss.after(t) + (xf1 * xf1).sum(1)).end(t)
  send_p = partials[p, 0, c].store(ss.after(acc_ss))
  ready_p = wait(send_p, peers)

  # peer 0 reduces the `peers` partials, computes rsqrt(mean + eps), and multicasts scale[32] to the panel row
  pp = UOp.range(peers, 1)
  total = partials.after(ready_p)[p, 0, pp].reduce(pp, arg=Ops.ADD)
  sc = (total * (1.0 / dim) + EPS).sqrt().reciprocal()
  dst_c = UOp.range(peers, 2)
  send_s = if_(c.eq(0), scales[p, dst_c].store(sc).end(dst_c))
  ready_s = wait(send_s, 1)

  # pass 2: normalize and scale each tile
  my_sc = scales.after(ready_s)[p, c].reshape((32, 1))
  t2 = UOp.range(per, 3)
  col2 = c * per + t2
  lx2 = lx.after(lx.store(x[p, col2]))
  lg2 = lg.after(lg.store(gamma[col2]))
  y = (lx2.cast(dtypes.float32) * my_sc * lg2.cast(dtypes.float32).reshape((1, 32))).cast(dtypes.bfloat16)
  return simplify_uir(UOp.group(send_p, send_s, out[p, col2].store(y).end(t2)).sink())

def panel_residual_add(batch:int=32, dim:int=DIM, workers:int=80) -> UOp:
  """in-place panel tile residual add: x += y on [PANELS, dim/32, 32, 32]"""
  assert batch % 32 == 0
  total_tiles = (batch // 32) * (dim // 32)
  W = min(workers, total_tiles)
  y = dram_arg(0, (total_tiles, 32, 32), dtypes.bfloat16, tiles=(16, 16))
  x = dram_arg(1, (total_tiles, 32, 32), dtypes.bfloat16, tiles=(16, 16))
  core = UOp.special(W, "gidx0")
  b = TTBuffers()
  lx = b.l1((32, 32), dtypes.bfloat16, tiles=(16, 16), depth=2)
  ly = b.l1((32, 32), dtypes.bfloat16, tiles=(16, 16), depth=2)
  k = UOp.range((total_tiles + W - 1 - core) // W, 0)
  idx = core + k * W
  lx_k = lx.after(lx.store(x[idx]))
  ly_k = ly.after(ly.store(y[idx]))
  return simplify_uir(x[idx].store(lx_k + ly_k).end(k).sink())

# ***** 2D SUMMA panel projection: row-multicast activations (depth=2 CB) + Pack_L1_Acc + optional SwiGLU / row-major out *****

def summa_projection(batch:int, k:int, outs:tuple[int, ...], fmt:DType, *, swiglu:bool=False,
                     row_major_out:bool=False, host_out:bool=False, rows:int=8, cols:int=14, chunk_units:int=8) -> UOp:
  """2D SUMMA matmul on 32-row panel activations [PANELS, KT, 32, 32] x W[KT/G, NT, G, 32, 32]:
    - each worker handles its output column units in chunks of up to `chunk_units` so `pacc` stays small in L1.
    - per K slab (SG tiles), one rotating worker per grid row reads the activation slab ONCE from DRAM and multicasts
      it along the row into a double-buffered `abuf` (depth=2 -> ring buffer with receiver->sender credit semaphores),
      serving all output units in the chunk.
    - each worker streams its chunk's weight pages (depth=2 CB) and accumulates FP32 partials in L1 (`Pack_L1_Acc`).
    - epilogue: fused SwiGLU (`silu(gate) * up`), multi-output column split, or single output; `row_major_out=True`
      sets `tiles=(1, 16)` so the packer untilizes directly (strided PACR), eliminating standalone unpack kernels."""
  assert batch % 32 == 0
  panels = batch // 32
  n = sum(outs)
  KT, NT, G = k // 32, n // 32, GROUPS[fmt]
  SG = G                                                              # 1 weight DRAM page per K slab
  slabs = KT // SG
  halves = 2 if swiglu else 1
  n_units = NT // halves                                              # output units (1 col tile, or gate+up pair)
  grid_w = min(rows * cols, n_units)
  gr = min(rows, grid_w)
  gc = max(1, grid_w // gr)
  lc = gr * gc                                                        # logical worker count
  max_per_core = (n_units + lc - 1) // lc
  ub = min(chunk_units, max_per_core)                                 # units accumulated simultaneously in L1
  n_chunks = (max_per_core + ub - 1) // ub
  out_tiles = (1, 16) if row_major_out else (16, 16)

  x = dram_arg(0, (panels, slabs, SG, 32, 32), dtypes.bfloat16, tiles=(16, 16))
  w = dram_arg(1, (slabs, NT, SG, 32, 32), fmt, tiles=(32, 32))
  out_fn = host_arg if host_out else dram_arg
  if swiglu:
    assert len(outs) == 2 and outs[0] == outs[1]
    outputs = [out_fn(2, (panels, outs[0] // 32, 32, 32), dtypes.bfloat16, tiles=out_tiles)]
  else:
    outputs = [out_fn(2 + i, (panels, o // 32, 32, 32), dtypes.bfloat16, tiles=out_tiles) for i, o in enumerate(outs)]

  cy, cx = UOp.special(gr, "gidx1"), UOp.special(gc, "gidx0")
  lcol = cy * gc + cx
  my_units = (n_units + lc - 1 - lcol) // lc
  b = TTBuffers(grid=(gr, gc))
  aloc = b.l1((panels, SG, 32, 32), dtypes.bfloat16, tiles=(16, 16))
  abuf = b.l1_grid((panels, SG, 32, 32), dtypes.bfloat16, tiles=(16, 16), depth=2)  # double-buffered row multicast CB
  lw = b.l1((SG, 32, 32), fmt, tiles=(32, 32), depth=2)
  pacc = b.l1((ub, halves, panels, 32, 32), dtypes.float32)           # FP32 L1 accumulator (Pack_L1_Acc)
  acc = b.dst((32, 32))                                               # single-tile Dst accumulator (1024 f32)

  # outer chunk loop only when a worker owns more units than fit simultaneously in L1 (e.g. lm_head)
  ch = UOp.range(n_chunks, 0) if n_chunks > 1 else None
  ch_deps = (ch,) if ch is not None else ()
  pacc = pacc.after(pacc.after(*ch_deps).store(0.0)) if ch_deps else pacc.after(pacc.store(0.0))

  # stream K slabs ONCE per chunk: rotate activation DRAM reader along each grid row and multicast to the row
  s = UOp.range(slabs, 1)
  aloc_s = aloc.after(aloc.after(*ch_deps, s).store(x[:, s]))
  dst_x = UOp.range(gc, 2)
  send_a = if_(cx.eq(s % gc), abuf.after(*ch_deps, s)[cy, dst_x].store(aloc_s).end(dst_x))
  ready_a = wait(send_a, 1)
  a_slab = abuf.after(ready_a)[cy, cx]

  # accumulate all valid units in this chunk against the shared activation slab
  u_lim = (my_units - ch * ub).maximum(0).minimum(ub) if ch is not None else my_units
  u_base = ch * ub if ch is not None else 0
  u = UOp.range(u_lim, 3)
  unit = lcol + (u_base + u) * lc
  h = UOp.range(halves, 4)
  w_col = unit + h * n_units
  lw_s = lw.after(lw.after(*ch_deps, s, u, h).store(w[s, w_col]))
  p = UOp.range(panels, 5)
  acc_p = acc.after(acc.after(*ch_deps, s, u, h, p).store(0.0))
  t = UOp.range(SG, 6)
  mm = acc_p.store(tt_wmma(a_slab[p, t], lw_s[t].cast(dtypes.bfloat16).reshape((1, 1024)), acc_p.after(t),
                           (32, 32, 32), fidelity=FIDELITY[fmt])).end(t)
  l1_acc = pacc[u, h, p].store(pacc.after(s)[u, h, p] + acc_p.after(mm)).end(p, h, u)
  k_done = UOp.group(send_a, l1_acc).end(s)

  # epilogue over the chunk's valid units
  res_l1 = pacc.after(k_done)
  ue = UOp.range(u_lim, 7)
  e_unit = lcol + (u_base + ue) * lc
  if swiglu:
    out_val = (silu(res_l1[ue, 0]) * res_l1[ue, 1]).cast(dtypes.bfloat16)
    stores = [outputs[0][:, e_unit].store(out_val)]
  elif len(outputs) == 1:
    stores = [outputs[0][:, e_unit].store(res_l1[ue, 0].cast(dtypes.bfloat16))]
  else:
    val = res_l1[ue, 0].cast(dtypes.bfloat16)
    stores, start = [], 0
    for out, width in zip(outputs, outs):
      lo, hi = start // 32, (start + width) // 32
      cond = (e_unit < hi) if lo == 0 else ((e_unit >= lo) & (e_unit < hi))
      c_idx = e_unit if lo == 0 else (e_unit - lo)
      stores.append(if_(cond, out[:, c_idx].store(val)))
      start += width
  return simplify_uir(UOp.group(*stores).end(ue, *ch_deps).sink())

# ***** batched GDN kernels: PrefetchScalar step table in SMEM + inactive-row skip via IF + per-slot state *****

def batch_gdn_conv(batch:int=32, slots:int=32, lanes:int=13) -> UOp:
  """batched depthwise causal conv + silu: lanes x 10 workers stride rows, reading (pos, active, slot) from SMEM"""
  pages = CHANNELS // SHARD                                           # 10 channel chunks per row
  L = min(lanes, batch)
  qkv = dram_arg(0, (batch, pages, SHARD), dtypes.bfloat16, tiles=(1, 16))
  taps = dram_arg(1, (4, pages, SHARD), dtypes.bfloat16, tiles=(1, 16))
  history = dram_arg(2, (slots, 4, pages, SHARD), dtypes.bfloat16, tiles=(1, 16))
  out = dram_arg(3, (batch, pages, SHARD), dtypes.bfloat16, tiles=(1, 16))
  table = dram_arg(4, (batch, 16), dtypes.uint32)
  core = UOp.special(L * pages, "gidx0")
  lane, chunk = core // pages, core % pages
  b = TTBuffers()
  meta = b.smem((batch, 16), dtypes.uint32)                           # PrefetchScalar step table
  raw = b.l1((SHARD,), dtypes.bfloat16, depth=2)
  hist = b.l1((3, SHARD), dtypes.bfloat16, depth=2)
  lt = b.l1((4, SHARD), dtypes.bfloat16)
  meta = meta.after(meta.store(table))
  lt = lt.after(lt.store(taps[:, chunk]))
  k = UOp.range((batch + L - 1 - lane) // L, 0)
  row = lane + k * L
  pos, active, slot = meta[row, 0], meta[row, 1], meta[row, 2]
  raw_r = raw.after(raw.store(qkv[row, chunk]))
  hist_r = hist.after(*[hist[i].store((pos + i >= 3).where(history[slot, (pos + 1 + i) % 4, chunk], 0.0)) for i in range(3)])
  ring = history[slot, pos % 4, chunk].store(raw_r)
  t_f, h_f = lt.cast(dtypes.float32), hist_r.cast(dtypes.float32)
  x = t_f[3] * raw_r.cast(dtypes.float32) + t_f[0] * h_f[0] + t_f[1] * h_f[1] + t_f[2] * h_f[2]
  body = if_(active.ne(0), ring, out[row, chunk].store(silu(x).cast(dtypes.bfloat16)))
  return simplify_uir(body.end(k).sink())

def batch_gdn_state(batch:int=32, slots:int=32, workers:int=128) -> UOp:
  """batched delta-rule recurrence: 128 workers stride (row, head_half) jobs, prefetching step table into SMEM"""
  units = VH * 2                                                      # 96 jobs per row (64 value channels each)
  total_jobs = batch * units
  conv = dram_arg(0, (batch, CHANNELS), dtypes.bfloat16, tiles=(1, 16))
  ab = dram_arg(1, (batch, 128), dtypes.bfloat16, tiles=(1, 16))
  dyn = dram_arg(2, (2, VH), dtypes.bfloat16, tiles=(1, 16))
  state = dram_arg(3, (slots, units, 2, HD, 32), dtypes.float32)      # [slot][worker_unit][stripe][key][val]
  out = dram_arg(4, (batch, units, 64), dtypes.bfloat16, tiles=(1, 16))
  table = dram_arg(5, (batch, 16), dtypes.uint32)
  core = UOp.special(workers, "gidx0")
  b = TTBuffers()
  meta = b.smem((batch, 16), dtypes.uint32)                           # PrefetchScalar step table
  lq, lk, lv = b.l1((HD,), dtypes.bfloat16), b.l1((HD,), dtypes.bfloat16), b.l1((64,), dtypes.bfloat16)
  lab, ldyn = b.l1((128,), dtypes.bfloat16), b.l1((2, VH), dtypes.bfloat16)
  ls = b.l1((HD, 32), dtypes.float32, depth=2)                        # double-buffered state stripe CB
  o = b.dst((2, 32))
  meta = meta.after(meta.store(table))
  ldyn = ldyn.after(ldyn.store(dyn))

  k = UOp.range((total_jobs + workers - 1 - core) // workers, 0)
  job = core + k * workers
  row, u = job // units, job % units
  h = u // 2
  pos, active, slot = meta[row, 0], meta[row, 1], meta[row, 2]
  heads = conv.reshape((batch, CHANNELS // HD, HD))
  lq_j = lq.after(lq.store(heads[row, h // 3]))
  lk_j = lk.after(lk.store(heads[row, KH + h // 3]))
  lv_j = lv.after(lv.store(conv.reshape((batch, CHANNELS // 64, 64))[row, (2 * KH * HD) // 64 + u]))
  lab_j = lab.after(lab.store(ab[row]))
  qf, kf = lq_j.cast(dtypes.float32), lk_j.cast(dtypes.float32)
  qn = qf * ((qf * qf).sum() + 1e-6).sqrt().reciprocal() * (1.0 / math.sqrt(HD))
  kn = kf * ((kf * kf).sum() + 1e-6).sqrt().reciprocal()
  a, bb = lab_j[h].cast(dtypes.float32), lab_j[64 + h].cast(dtypes.float32)
  x = a + ldyn[1, h].cast(dtypes.float32)
  softplus = x.maximum(0.0) + ((abs_(x) * -LOG2E).exp2() + 1.0).log2() * (1.0 / LOG2E)
  decay = (ldyn[0, h].cast(dtypes.float32) * softplus * -LOG2E).exp2()
  beta = ((bb * -LOG2E).exp2() + 1.0).reciprocal()
  s = UOp.range(2, 1)
  ls_s = ls.after(ls.store((pos > 0).where(state[slot, u, s], 0.0)))
  delta = beta * (lv_j.reshape((2, 32))[s].cast(dtypes.float32) - decay * (kn.reshape((HD, 1)) * ls_s).sum(0))
  new = decay * ls_s + kn.reshape((HD, 1)) * delta.reshape((1, 32))
  upd = UOp.group(state[slot, u, s].store(new), o[s].store((qn.reshape((HD, 1)) * new).sum(0))).end(s)
  body = if_(active.ne(0), out[row, u].store(o.after(upd).reshape((64,)).cast(dtypes.bfloat16)))
  return simplify_uir(body.end(k).sink())

def batch_gdn_out(batch:int=32, workers:int=128) -> UOp:
  """batched gated RMSNorm: writes directly to panel-tiled ctx [PANELS, 32, VH*HD] (tiles=(16, 16)) for proj_o"""
  assert batch % 32 == 0
  chunks = VH * HD // SHARD                                           # 6 chunks of 8 heads per row
  total = batch * chunks
  W = min(workers, total)
  x = dram_arg(0, (batch, chunks, 8, HD), dtypes.bfloat16, tiles=(1, 16))
  z = dram_arg(1, (batch, chunks, 8, HD), dtypes.bfloat16, tiles=(1, 16))
  gamma = dram_arg(2, (HD,), dtypes.bfloat16, tiles=(1, 16))
  out = dram_arg(3, (batch // 32, 32, chunks, 8, HD), dtypes.bfloat16, tiles=(16, 16))
  table = dram_arg(4, (batch, 16), dtypes.uint32)
  core = UOp.special(W, "gidx0")
  b = TTBuffers()
  meta = b.smem((batch, 16), dtypes.uint32)
  lx, lz = b.l1((8, HD), dtypes.bfloat16, depth=2), b.l1((8, HD), dtypes.bfloat16, depth=2)
  lg = b.l1((HD,), dtypes.bfloat16)
  meta = meta.after(meta.store(table))
  lg = lg.after(lg.store(gamma))
  k = UOp.range((total + W - 1 - core) // W, 0)
  job = core + k * W
  row, ch = job // chunks, job % chunks
  active = meta[row, 1]
  lx_j, lz_j = lx.after(lx.store(x[row, ch])), lz.after(lz.store(z[row, ch]))
  of = lx_j.cast(dtypes.float32)
  scale = ((of * of).sum(1) * (1.0 / HD) + EPS).sqrt().reciprocal()
  y = of * scale.reshape((8, 1)) * lg.cast(dtypes.float32).reshape((1, HD)) * silu(lz_j.cast(dtypes.float32))
  body = if_(active.ne(0), out[row // 32, row % 32, ch].store(y.cast(dtypes.bfloat16)))
  return simplify_uir(body.end(k).sink())

# ***** batched full attention: per-sequence (pos, active, slot) in SMEM + paged KV cache + HiFi4 flash-decode *****

def batch_attention(batch:int=32, slots:int=32, group_rows:int=8, parts:int=2) -> UOp:
  """batched flash-decode attention: `group_rows * KVH * 2 * parts` workers (128 for 8 rows x 2 partitions).
  each row reads its (pos, active, slot) from SMEM, skips inactive rows/partitions via IF, appends to its own
  KV cache slot, merges live partitions on phase 0 with explicit runtime barrier count, and writes panel-tiled ctx"""
  assert batch % 32 == 0 and parts in (1, 2, 4, 8)
  grid_w = group_rows * KVH * 2 * parts
  q_in = dram_arg(0, (batch, QH, 2, AD), dtypes.bfloat16, tiles=(1, 16))
  k_in = dram_arg(1, (batch, KVH, AD), dtypes.bfloat16, tiles=(1, 16))
  v_in = dram_arg(2, (batch, KVH, AD), dtypes.bfloat16, tiles=(1, 16))
  qnorm = dram_arg(3, (AD,), dtypes.bfloat16, tiles=(1, 16))
  knorm = dram_arg(4, (AD,), dtypes.bfloat16, tiles=(1, 16))
  cos = dram_arg(5, (MAX_TOKENS, AD), dtypes.bfloat16, tiles=(1, 16))
  sin = dram_arg(6, (MAX_TOKENS, AD), dtypes.bfloat16, tiles=(1, 16))
  kc = dram_arg(7, (slots, KVH, MAX_TOKENS // 32, 32, AD), dtypes.bfloat16, tiles=(16, 16))
  vc = dram_arg(8, (slots, KVH, MAX_TOKENS // 32, 32, AD), dtypes.bfloat16, tiles=(16, 16))
  context = dram_arg(9, (batch // 32, 32, QH, AD), dtypes.bfloat16, tiles=(16, 16))
  table = dram_arg(10, (batch, 16), dtypes.uint32)
  row_base = UOp.variable("row_base", 0, max(0, batch - group_rows))

  core = UOp.special(grid_w, "gidx0")
  row = row_base + core // (KVH * 2 * parts)
  head, half, phase = (core // (2 * parts)) % KVH, (core // parts) % 2, core % parts
  merger = core - phase
  b = TTBuffers(grid=(grid_w,))
  meta = b.smem((16,), dtypes.uint32)                                 # this row's [pos, active, slot, token, ...]
  lq, lk, lv = b.l1((GROUP, AD), dtypes.bfloat16), b.l1((AD,), dtypes.bfloat16), b.l1((AD,), dtypes.bfloat16)
  lg, lgate = b.l1((2, AD), dtypes.bfloat16), b.l1((GROUP, AD // 2), dtypes.bfloat16)
  ltrig = b.l1((2, AD), dtypes.bfloat16)
  rows, swapped, lrot = b.l1((GROUP + 1, AD), dtypes.bfloat16), b.l1((GROUP + 1, AD), dtypes.bfloat16), b.l1((GROUP + 1, AD), dtypes.bfloat16)
  lkb = b.l1((32, AD), dtypes.bfloat16, tiles=(16, 16), depth=2)
  lvb = b.l1((32, AD // 2), dtypes.bfloat16, tiles=(16, 16), depth=2)
  states = b.l1_grid((parts, GROUP, AD // 2 + 2), dtypes.float32)
  m, l, o = b.dst((GROUP,)), b.dst((GROUP,)), b.dst((GROUP, AD // 2))
  sacc = b.dst((GROUP, 32))
  mo, ml = b.dst((GROUP, AD // 2)), b.dst((GROUP,))

  meta = meta.after(meta.store(table[row]))
  pos, active_u, slot = meta[0].cast(dtypes.int), meta[1], meta[2]
  blocks = pos // 32 + 1
  live = UOp.const(1, dtypes.int)
  if parts >= 2: live = live + (parts - 1 if parts <= 4 else 3) * (blocks > 4).cast(dtypes.int)
  if parts == 8: live = live + 4 * (blocks > 80).cast(dtypes.int)
  row_live = active_u.ne(0)
  run = row_live & (phase < live)
  tok_row = pos % 32

  # 1. RMSNorm + partial RoPE
  lq = lq.after(lq.store(q_in.reshape((batch, KVH, GROUP, 2, AD))[row, head, :, 0]))
  lk, lv = lk.after(lk.store(k_in[row, head])), lv.after(lv.store(v_in[row, head]))
  lg = lg.after(lg[0].store(qnorm), lg[1].store(knorm))
  ltrig = ltrig.after(ltrig[0].store(cos[pos]), ltrig[1].store(sin[pos]))
  def norm(v:UOp, gamma:UOp) -> UOp:
    vf = v.cast(dtypes.float32)
    sc = ((vf * vf).sum(-1) * (1.0 / AD) + EPS).sqrt().reciprocal()
    return (vf * sc.reshape((*sc.shape, 1)) * gamma.cast(dtypes.float32)).cast(dtypes.bfloat16)
  rows = rows.after(rows[:GROUP].store(norm(lq, lg[0])), rows[GROUP].store(norm(lk, lg[1])))
  r, d = UOp.range(GROUP + 1, 0), UOp.range(AD, 1)
  swapped = swapped.after(swapped[r, d].store(rows[r, (d < 64).where(d ^ 32, d)]).end(d, r))
  rot = (rows.cast(dtypes.float32) * ltrig[0].cast(dtypes.float32) +
         swapped.cast(dtypes.float32) * ltrig[1].cast(dtypes.float32)).cast(dtypes.bfloat16)
  lrot = lrot.after(lrot.store(rot))
  q, k_new = lrot[:GROUP], lrot[GROUP]

  # 2. stream this partition's KV blocks for this sequence's `slot`
  m = m.after(m.store(float("-inf"))); l = l.after(l.store(0.0)); o = o.after(o.store(0.0))
  nblks = ((blocks + live - 1 - phase) // live).maximum(0)
  i = UOp.range(nblks, 2)
  blk = phase + i * live
  tail = blk.eq(blocks - 1)
  lkb = lkb.after(lkb.store(kc[slot, head, blk]))
  lvb = lvb.after(lvb.store(vc[slot, head, blk].reshape((32, 2, AD // 2))[:, half]))
  lkb = lkb.after(if_(tail, lkb[tok_row].store(k_new)))
  lvb = lvb.after(if_(tail, lvb[tok_row].store(lv.reshape((2, AD // 2))[half])))
  append = if_(tail,
               kc[slot, head, blk, tok_row].reshape((2, AD // 2))[half].store(k_new.reshape((2, AD // 2))[half]),
               vc[slot, head, blk, tok_row].reshape((2, AD // 2))[half].store(lv.reshape((2, AD // 2))[half]))
  f = UOp.range(AD // 32, 3)
  sacc_i = sacc.after(sacc.after(i).store(0.0))
  qa = q.reshape((GROUP, AD // 32, 32)).permute((1, 0, 2))[f]
  kt = lkb.reshape((32, AD // 32, 32)).permute((1, 2, 0))[f].reshape((1, 1024))
  sc = sacc_i.after(sacc_i.store(tt_wmma(qa, kt, sacc_i.after(f), (32, GROUP, 32), fidelity=4)).end(f))
  s = (tail & (iota(32, 4).reshape((1, 32)) > tok_row)).where(float("-inf"), sc * (1.0 / 16))
  mi, li, oi = m.after(i), l.after(i), o.after(i)
  mnew = mi.maximum(s.max(1))
  alpha = ((mi - mnew) * LOG2E).exp2()
  p = ((s - mnew.reshape((GROUP, 1))) * LOG2E).exp2()
  v = UOp.range(AD // 2 // 32, 5)
  otiles = oi.reshape((GROUP, AD // 2 // 32, 32)).permute((1, 0, 2))[v]
  vtiles = lvb.reshape((32, AD // 2 // 32, 32)).permute((1, 0, 2))[v].reshape((1, 1024))
  pv = tt_wmma(p.cast(dtypes.bfloat16), vtiles, alpha.reshape((GROUP, 1)) * otiles, (32, GROUP, 32), fidelity=4)
  o_upd = o.reshape((GROUP, AD // 2 // 32, 32)).permute((1, 0, 2))[v].store(pv).end(v)
  step = UOp.group(m.store(mnew), l.store(alpha * li + p.sum(1)), o_upd, append).end(i)

  # 3. active partitions send (O, m, l) to partition 0; inactive rows/partitions exit early
  m_out, l_out, o_out = m.after(step), l.after(step), o.after(step)
  send = if_(run,
             states[merger, phase, :, :AD // 2].store(o_out),
             states[merger, phase, :, AD // 2].store(m_out),
             states[merger, phase, :, AD // 2 + 1].store(l_out))
  ready = wait(send, live)

  # 4. partition 0 of active rows merges live partitions, gates, and writes panel-tiled context
  st = states.after(ready)[core]
  pp = UOp.range(live, 6)
  big = st[pp, :, AD // 2].reduce(pp, arg=Ops.MAX)
  mo = mo.after(mo.store(0.0)); ml = ml.after(ml.store(0.0))
  pp2 = UOp.range(live, 7)
  wgt = ((st[pp2, :, AD // 2] - big) * LOG2E).exp2()
  mstep = UOp.group(mo.store(mo.after(pp2) + wgt.reshape((GROUP, 1)) * st[pp2, :, :AD // 2]),
                    ml.store(ml.after(pp2) + wgt * st[pp2, :, AD // 2 + 1])).end(pp2)
  lgate = lgate.after(lgate.store(q_in.reshape((batch, KVH, GROUP, 2, 2, AD // 2))[row, head, :, 1, half]))
  gate = lgate.cast(dtypes.float32)
  ctx = mo.after(mstep) * ml.after(mstep).reciprocal().reshape((GROUP, 1)) * ((gate * -LOG2E).exp2() + 1.0).reciprocal()
  merge = if_(row_live & phase.eq(0),
              context.reshape((batch // 32, 32, KVH, GROUP, 2, AD // 2))[row // 32, row % 32, head, :, half].store(ctx.cast(dtypes.bfloat16)))
  return simplify_uir(UOp.group(send, merge).sink())

# ***** Regime 1: small-batch templated B = 1..8 L1-sharded projection (rides the same MVMULs as B=1 for free) *****

def small_batch_projection(k:int, outs:tuple[int, ...], fmt:DType, workers:int=112) -> UOp:
  """templated B in [1..8] decode projection: activations stay in L1 shards face-tiled with h = B ([k/16, B, 16])"""
  n = sum(outs)
  KT, KF, NT, G = k // 32, k // 16, n // 32, GROUPS[fmt]
  W = min(workers, NT)
  B = UOp.template("batch", (1, 8))
  w = dram_arg(1, (KT // G, NT, G, 32, 32), fmt, tiles=(32, 32))
  outputs = [dram_arg(2 + i, (o // 16, B, 16), dtypes.bfloat16) for i, o in enumerate(outs)]
  shard = l1_arg(5, (SHARD // 16, B, 16), dtypes.bfloat16)
  core = UOp.special(W, "gidx0")
  b = TTBuffers()
  lx = b.l1((KF, B, 16), dtypes.bfloat16)
  lw = b.l1((G, 32, 32), fmt, tiles=(32, 32), depth=2)
  acc = b.dst((B, 32))
  o = UOp.range(k // SHARD, 0)
  lx = lx.after(lx.reshape((k // SHARD, SHARD // 16, B, 16))[o].store(shard[o]).end(o))
  j = UOp.range((NT + W - 1 - core) // W, 1)
  col = core + j * W
  acc = acc.after(acc.after(j).store(0.0))
  g = UOp.range(KT // G, 2)
  lw = lw.after(lw.store(w[g, col]))
  t = UOp.range(G, 3)
  a = lx.reshape((KT, 2, B, 16))[g * G + t].permute((1, 0, 2)).reshape((B, 32))
  mm = acc.store(tt_wmma(a, lw[t].cast(dtypes.bfloat16).reshape((1, 1024)), acc.after(g, t), (32, B, 32),
                         fidelity=FIDELITY[fmt])).end(t, g)
  res = acc.after(mm).reshape((B, 2, 16)).permute((1, 0, 2)).cast(dtypes.bfloat16)
  if len(outputs) == 1:
    stores = [outputs[0].reshape((outs[0] // 32, 2, B, 16))[col].store(res)]
  else:
    stores, start = [], 0
    for out, width in zip(outputs, outs):
      lo, hi = start // 32, (start + width) // 32
      cond = (col < hi) if lo == 0 else ((col >= lo) & (col < hi))
      c = col if lo == 0 else (col - lo)
      stores.append(if_(cond, out.reshape((width // 32, 2, B, 16))[c].store(res)))
      start += width
  return simplify_uir(UOp.group(*stores).end(j).sink())

def make_kernels(batch:int=32, slots:int=32) -> dict:
  """build the full Qwen3.8-27B batched decode kernel set for any panel-multiple batch size (e.g. 32 or 64)"""
  return {
    "stage_table": lambda: stage_table(batch),
    "embedding": lambda: batch_embedding(batch),
    "rms_norm": lambda: panel_rms_norm(batch, DIM),
    "residual_add": lambda: panel_residual_add(batch, DIM),
    # linear attention projections: emit row-major (tiles=(1, 16)) directly into gdn_conv / gdn_state
    "proj_qkvz": lambda: summa_projection(batch, DIM, (12288, 6144), dtypes.bfp8_b, row_major_out=True),
    "proj_ab": lambda: summa_projection(batch, DIM, (128,), dtypes.bfloat16, row_major_out=True),
    # full attention projections: emit row-major (tiles=(1, 16)) directly into batch_attention
    "proj_qkv": lambda: summa_projection(batch, DIM, (12288, 1024, 1024), dtypes.bfp8_b, row_major_out=True),
    "proj_o": lambda: summa_projection(batch, 6144, (DIM,), dtypes.bfp8_b),
    # MLP: fused gate/up + SwiGLU epilogue, then down projection
    "proj_gate_up_swiglu": lambda: summa_projection(batch, DIM, (MLP, MLP), dtypes.bfp4_b, swiglu=True),
    "proj_down": lambda: summa_projection(batch, MLP, (DIM,), dtypes.bfp8_b),
    # per-sequence linear & full attention
    "gdn_conv": lambda: batch_gdn_conv(batch, slots),
    "gdn_state": lambda: batch_gdn_state(batch, slots),
    "gdn_out": lambda: batch_gdn_out(batch),
    "attention": lambda: batch_attention(batch, slots),
    # LM head -> pinned HOST memory logits, row-major
    "lm_head_host": lambda: summa_projection(batch, DIM, (VOCAB,), dtypes.bfloat16, row_major_out=True, host_out=True),
    # Regime 1 (B = 1..8 templated L1-sharded projection)
    "proj_qkv_b1_8": lambda: small_batch_projection(DIM, (12288, 1024, 1024), dtypes.bfp8_b),
  }

KERNELS = make_kernels(batch=32, slots=32)

if __name__ == "__main__":
  from tinygrad.renderer.tt.verify import verify_tt_uir
  (out_dir:=pathlib.Path(__file__).parent / "qwen38_batch").mkdir(exist_ok=True)
  for name, fxn in KERNELS.items():
    sink = fxn()
    vr = verify_tt_uir(sink, name)
    assert vr.ok, "\n".join(vr.errors)
    (path:=out_dir / f"{name}.uir").write_text(render_uir(sink, color=False) + "\n")
    print(f"{name:20s} {len(path.read_text().splitlines()):4d} lines  lints={len(vr.lints)}  {path}")
