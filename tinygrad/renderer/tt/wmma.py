# flake8: noqa: E702
"""Lower post-codegen Ops.WMMA into Blackhole FPU MVMUL + unified AccessPattern DMA + SFPU/direct pack."""
from __future__ import annotations
import itertools
from dataclasses import replace
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import prod
from tinygrad.uop.ops import AxisType, Ops, UOp
from tinygrad.renderer.tt import ROLES
from tinygrad.renderer.tt import lower as tt
from tinygrad.renderer.tt.access import AccessKind, AccessPattern, analyze_access, const_int, linear_step
from tinygrad.renderer.tt.dst import ByteRings, config
from tinygrad.renderer.tt.isa import immediate, ins
from tinygrad.renderer.tt.rv32 import _cc, S0
from tinygrad.runtime.autogen.tt import cfg, hw, tensix

def configure_unpack(unit:int, n:int, dtype:DType, transpose:bool, dep:UOp) -> UOp:
  up, wait = cfg.UNPACK[unit], (tensix.Wait.UNPACK0, tensix.Wait.UNPACK1)[unit]
  fmt = tt._storage_fmt(dtype)
  src_fmt = cfg.DataFormat.TF32 if dtype is dtypes.float32 else fmt
  fields = [up.in_fmt(fmt), up.out_fmt(src_fmt), up.x_dim(n), up.y_dim(1), up.z_dim(1), up.override_fmt(1),
            up.transpose(int(transpose)), up.lf8_e4m3(0), up.row_stride(16 * dtype.itemsize), up.face_stride(n * dtype.itemsize),
            up.context_in_fmt[0](fmt), up.context_out_fmt[0](src_fmt), up.disable_zero_compress[0](1), up.unpack_to_dst[0](0)]
  if not unit: fields += [up.add_dst_addr_cntr(1), up.tile_x_dim[0](n), up.dst_addr[0](64), cfg.MATH.srca_fmt(src_fmt)]
  else: fields.append(cfg.MATH.srcb_fmt(src_fmt))
  dep = tt._tt_word(config(*fields, pre_stall=(tensix.Stall.SYNC, wait)), dep)
  if not unit: dep = tt._tt_word(config(cfg.THREAD.srca_override_addr(1)), dep)
  return dep

def unpack_words(unit:int, n:int) -> list[UOp]:
  up, wait = cfg.UNPACK[unit], (tensix.Wait.UNPACK0, tensix.Wait.UNPACK1)[unit]
  return [ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON | wait),
          ins(tensix.WRCFG, gpr=4 + unit, word=up.base_addr[0].word), ins(tensix.NOP), ins(tensix.NOP),
          ins(tensix.SETADCXX, counters=1 << unit, x_end=n - 1), ins(tensix.SETADCZW, counters=1 << unit, mask=15),
          ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG),
          ins(tensix.UNPACR, unpacker=unit, per_ctx=1, set_dvalid=1, last=1)]

def _unwrap_wmma_operand(x:UOp) -> tuple[UOp, UOp|None]:
  """Unwrap optional fp32->half/bf16 CAST and zero-masked WHERE around a WMMA operand LOAD."""
  mask = None
  while True:
    if x.op is Ops.CAST and x.src[0].dtype is dtypes.float32 and x.dtype in (dtypes.float16, dtypes.bfloat16): x = x.src[0]
    elif x.op is Ops.WHERE and x.src[2].vmin == x.src[2].vmax == 0:
      mask = x.src[0] if mask is None else (mask & x.src[0])
      x = x.src[1]
    else: break
  assert x.op is Ops.LOAD, f"expected LOAD in WMMA operand, got {x.op}"
  return x, mask

def matrix_kernel(sink:UOp) -> tuple[dict[str, UOp], int]:
  """Lower a post-codegen Ops.WMMA kernel (matmul, split-K, fused epilogue, or multi-reduce Conv2d) to 5 roles."""
  from tinygrad.codegen.late.linearizer import linearize
  ordered = linearize(sink)
  clean = {r: r.replace(src=(r.src[0].without_after,)) for r in ordered if r.op is Ops.RANGE}
  sink = sink.substitute(clean)
  nodes = list(sink.toposort())
  wmmas = [u for u in nodes if u.op is Ops.WMMA]
  assert len(wmmas) == 1, f"expected 1 WMMA, got {len(wmmas)}"
  w = wmmas[0]
  stores = [u for u in nodes if u.op is Ops.STORE]
  out_sts = [st for st in stores if tt._dst_key(st) is st]
  assert len(out_sts) == 1, f"expected 1 global STORE in WMMA kernel, got {len(out_sts)}"
  st = out_sts[0]

  # Identify accumulator BUFFER(REG) + k_loops (0 loops for K==16, 1 loop for matmul, N loops for Conv2d)
  dt: DType = w.arg[1]
  acc_st = next((s for s in stores if tt._dst_key(s) is not s and w in s.src[1].toposort()), None)
  acc = UOp.placeholder((1,), w.dtype, 0, AddrSpace.REG).index(0).load()
  if acc_st is not None:
    acc_buf = tt._dst_key(acc_st)
    acc_init = next(s for s in stores if tt._dst_key(s) is acc_buf and s is not acc_st)
    k_set = {r for r in acc_st.ranges if r not in acc_init.ranges and r.axis_type not in (AxisType.UPCAST, AxisType.GLOBAL)}
    k_loops = [clean[r] for r in ordered if r.op is Ops.RANGE and clean[r] in k_set]
    acc_loads = [u for u in st.src[1].toposort() if u.op is Ops.LOAD and tt._dst_key(u) is acc_buf]
    epilogue_st = st.substitute({u: acc for u in acc_loads})
  else:
    k_loops = []
    c_src = w.src[2].without_after
    c_zero = c_src.vmin == c_src.vmax == 0
    epilogue_st = st.substitute({w: acc if c_zero else (acc + w.src[2])})

  # Extract 2D UPCAST ranges (m_a, k_a), (k_b, n_b), (m_c, n_c) from WMMA arg[3]
  rng_by_arg = {r.arg: r for r in nodes if r.op is Ops.RANGE}
  af, bf, cf = w.arg[3]
  a_canon = [rng_by_arg[af[1][0]], rng_by_arg[af[0][0]]]  # [k_a (16), m_a (8)]
  b_canon = [rng_by_arg[bf[1][0]], rng_by_arg[bf[0][0]]]  # [n_b (16), k_b (16)]
  c_canon = [rng_by_arg[cf[1][0]], rng_by_arg[cf[0][0]]]  # [n_c (16), m_c (8)]

  a_ld, a_mask = _unwrap_wmma_operand(w.src[0])
  b_ld, b_mask = _unwrap_wmma_operand(w.src[1])
  pat_a = analyze_access(a_ld, a_canon, canonical_order=a_canon, loops=k_loops)
  pat_b = analyze_access(b_ld, b_canon, canonical_order=b_canon, loops=k_loops, allow_transpose=True)

  # Plan epilogue & output tiles using the shared lower.py planner (handles ROW_BCAST 1D bias, etc.)
  rings, uid = ByteRings(), itertools.count(9000)
  gate = epilogue_st.src[2] if len(epilogue_st.src) == 3 and all(r.axis_type is not AxisType.UPCAST for r in epilogue_st.src[2].ranges) else None
  if gate is not None: epilogue_st = epilogue_st.replace(src=epilogue_st.src[:2])
  outer_set = {r for r in epilogue_st.ranges if r.axis_type not in (AxisType.UPCAST, AxisType.GLOBAL)}
  outer_ordered = [clean[r] for r in ordered if r.op is Ops.RANGE and clean[r] in outer_set]
  l = tt.plan_tiles(epilogue_st, rings, uid, lanes=c_canon, loops_override=outer_ordered)
  l.store_gate = gate
  assert l.tile_elems == 128
  l.batch, l.dst_alloc = 1, replace(l.dst_alloc, double_buf=False)
  graph = tt.tile_graph(l, enclosed=True)

  # Check if fast contiguous M3.5 GEMM path applies
  total_k_steps = prod(int(r.vmax) + 1 for r in k_loops) if k_loops else 1
  k0 = k_loops[0] if len(k_loops) == 1 else None
  stride_a = linear_step(pat_a.base_elem, k0) if k0 is not None else (0 if not k_loops else None)
  stride_b = linear_step(pat_b.base_elem, k0) if k0 is not None else (0 if not k_loops else None)
  fast_ab = (len(k_loops) <= 1 and pat_a.kind is AccessKind.CONTIG and pat_b.kind is AccessKind.CONTIG
             and a_ld.dtype == dt and b_ld.dtype == dt and a_mask is None and b_mask is None
             and stride_a is not None and stride_b is not None
             and (stride_a * dt.itemsize) % 64 == 0 and (stride_b * dt.itemsize) % 64 == 0)

  # Allocate static L1 windows for non-fast L1_WINDOW operands (e.g. Conv2d activations!)
  ab_windows: list[int|None] = [None, None]
  if not fast_ab:
    for u_i, pat in enumerate((pat_a, pat_b)):
      if pat.kind is AccessKind.L1_WINDOW and rings.data + pat.window_bytes + 131072 <= hw.L1_SIZE:
        ab_windows[u_i] = rings.alloc_raw(pat.window_bytes)

  # M x N x groups_m Dst face blocking (up to 32 FP32 faces = 64 physical slots = 1 Dst half)
  k0_zero = {k0: _cc(0)} if k0 is not None else {}
  a_base, b_base = pat_a.base_elem.substitute(k0_zero), pat_b.base_elem.substitute(k0_zero)
  a_rngs, b_rngs = set(a_ld.ranges), set(b_ld.ranges)
  factors = []
  for left_base, left_r, right_r, limit, face_sz in ((a_base, a_rngs, b_rngs, 2, 128), (b_base, b_rngs, a_rngs, 4, 256)):
    cands = [(nv, r) for r in l.loops if r in left_r and r not in right_r for nv in range(2, limit + 1) if (int(r.vmax) + 1) % nv == 0]
    factors.append(max(cands, key=lambda item: (item[0], linear_step(left_base, item[1]) == face_sz), default=(1, None)))
  (m, mr), (n, nr) = factors if fast_ab else ((1, None), (1, None))
  ar = next((r for r in l.loops if fast_ab and r is not mr and r in a_rngs and r not in b_rngs and (int(r.vmax) + 1) % 2 == 0), None)
  groups_m = next(v for v in (4, 2, 1) if ar is not None and (int(ar.vmax) + 1) % v == 0 or v == 1)
  block_faces = m * n
  faces = groups_m * block_faces

  direct_store = epilogue_st.src[1] is acc or (epilogue_st.src[1].op is Ops.CAST and epilogue_st.src[1].src[0] is acc and epilogue_st.src[1].dtype in dtypes.floats)
  matrix_row = 0 if direct_store else 256
  step_bytes = (128 * m * groups_m + 256 * n) * dt.itemsize
  kb = next(v for v in ((32, 16, 8, 4, 2, 1) if fast_ab else (1,))
            if total_k_steps % v == 0 and rings.data + tt.RING_DEPTH * v * step_bytes + 256 <= hw.L1_SIZE)
  slots = total_k_steps // kb
  outer_ranges = {r for r in l.loops if int(r.vmax) + 1 > (groups_m if r is ar else m if r is mr else n if r is nr else 1)}
  resident = fast_ab and bool(outer_ranges) and outer_ranges.isdisjoint(b_rngs) and slots > 1
  a_bytes, b_bytes = kb * m * groups_m * 128 * dt.itemsize, kb * n * 256 * dt.itemsize
  resident = resident and rings.data + tt.RING_DEPTH * a_bytes + max(2, slots) * b_bytes + 128 <= hw.L1_SIZE
  inputs = [rings.alloc(a_bytes), rings.alloc(b_bytes, depth=max(2, slots) if resident else tt.RING_DEPTH)]

  # Plan NoC multicast (`KAPI_STREAM_FILL`) for 2D grid B-broadcast and 1D column A-sharing
  grid = {s.arg: int(s.vmax) + 1 for s in epilogue_st.toposort() if s.op is Ops.SPECIAL}
  a_param, b_param = a_ld.src[0].src[0], b_ld.src[0].src[0]
  transfers = []
  if fast_ab:
    assert stride_a is not None and stride_b is not None
    for unit, (param, base_e, count, r, face_size, k_stride) in enumerate((
        (a_param, a_base, m, mr, 128, stride_a), (b_param, b_base, n, nr, 256, stride_b))):
      axes = {s.arg for s in base_e.toposort() if s.op is Ops.SPECIAL}
      axis = next((ax for ax in grid if ax not in axes), None)
      pitch = linear_step(base_e, r) if r is not None else 0
      contiguous = count if pitch == face_size else 1
      size = contiguous * face_size * dt.itemsize
      rows = kb if contiguous == count and 0 < k_stride * dt.itemsize < 65536 * 64 else 1
      merged = rows if k_stride * dt.itemsize == size else 1
      use_stream = unit == 1 and rows == kb and contiguous == count and len(grid) == 2 and axis is not None
      state = rings.alloc_ctrl(16 * (2 + tt.RING_DEPTH)) if use_stream else None
      transfers.append((param, base_e, r, count, contiguous, k_stride, size, rows, merged, axis, state))

  shared_a = None
  core = next((u for u in a_base.toposort() if u.op is Ops.SPECIAL), None)
  if fast_ab and len(grid) == 1 and core is not None and ar is not None and transfers[0][8] == kb:
    uses = [u for u in a_base.toposort() if core in u.src]
    if uses and all(u.op is Ops.SHR and u.src[0] is core and const_int(u.src[1]) is not None for u in uses):
      span = 1 << min(int(u.src[1].vmax) for u in uses)
      pitch = linear_step(a_base, ar)
      if span >= 4 and pitch is not None and 0 < pitch * dt.itemsize < 65536 * 64 and (pitch * dt.itemsize) % 64 == 0:
        ident = tt._lw_abs(hw.CORE_ID)
        col = ident - ident.alu(Ops.TRUNCMOD, _cc(10))
        lo = (ident & -span).maximum(col)
        hi = (col + 10).minimum((ident & -span) + span).minimum(grid[core.arg])
        leader = tt._lw_abs(hw.CORE_NOC) - ((ident - lo) << 6)
        shared_a = (leader, (leader << 12) | (leader + ((hi - lo - 1) << 6)), hi - lo, pitch * dt.itemsize // 64,
                    rings.alloc_ctrl(16 * (2 + tt.RING_DEPTH)))

  unpack = [unpack_words(0, 256 * n), unpack_words(1, 128 * m)]
  l.resident_inputs = bool(l.loads) and tt.RING_DEPTH % n == 0 and (nr is None or int(nr.vmax) + 1 == n) and all(
    ld.op is Ops.LOAD and ld.src[0].src[0] is not st.src[0].src[0] and not set(ld.ranges).intersection(set(l.loops) - {nr}) for ld in l.loads)
  ready, free, math_done, done = [rings.alloc_ctrl(4) for _ in range(4)]

  roles: dict[str, UOp] = {}
  for role in ROLES:
    dep = tt.start_enclosed_role(role)
    if role == "trisc1":
      dep = tt._tt_seq([config(cfg.MATH.fp32_dst_acc(1), cfg.MATH.sfpu_fp32_acc(1), cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32)),
                        config(cfg.THREAD.dst_offset(0))], dep)
    if role == "trisc2": dep = tt._pack_setup(l, dep, from_fp32=direct_store)
    if role == "trisc0":
      for unit, words in enumerate(unpack): dep = tt._record_replay(words, dep, unit * 16)
    if role == "brisc" and l.resident_inputs:
      slot = UOp.range(_cc(tt.RING_DEPTH).after(dep), next(uid), AxisType.LOOP, dtype=dtypes.int32)
      smap = {r: slot.alu(Ops.TRUNCMOD, _cc(n)) if r is nr else _cc(0) for r in l.loops}
      projected = tt.project(graph, l, role, slot, smap, batch_index=slot)
      assert projected is not None
      dep = tt.select_role(role, projected, l).end(slot)

    indices, flat, outer = {}, _cc(0), []
    for r in l.loops:
      factor = groups_m if r is ar else m if r is mr else n if r is nr else 1
      size = (int(r.vmax) + 1) // factor
      if size == 1: indices[r] = _cc(0)
      else:
        dep = UOp.range(_cc(size).after(dep), next(uid), AxisType.LOOP, dtype=r.dtype)
        outer.append(dep)
        indices[r] = dep * factor
        flat = flat * size + dep
    half = flat & 1

    if direct_store and role == "trisc1":
      dep = tt._wait_ring(l.out_ring.wr_ptr, (flat - 1) * faces, dep, uid)
      dep = tt._push_tt_reg(immediate(ins(tensix.SETC16, word=cfg.THREAD.dst_offset.word)) + (half << 8), dep)

    if role in ("brisc", "trisc0", "trisc1"):
      if role == "trisc0":
        dep = configure_unpack(0, 256 * n, dt, pat_b.transpose, dep)
        dep = configure_unpack(1, 128 * m, dt, False, dep)
      if role == "trisc1":
        dep = tt._tt_word(ins(tensix.SETRWC, mask=15), dep)
        if direct_store: dep = tt._push_tt_reg(immediate(ins(tensix.ZEROACC, mode=2, fp32=1)) + half, dep)
        else: dep = tt._tt_word(ins(tensix.ZEROACC, mode=2, fp32=1, where=1), dep)
        mods = cfg.ADDR_MOD
        dep = tt._tt_word(config(mods[2].srca_incr(16), mods[3].srca_clear(1), mods[3].srcb_incr(8),
                                 mods[4].srca_clear(1), mods[4].srcb_clear(1), mods[4].fidelity_incr(1)), dep)
        block = [ins(tensix.MVMUL, addr_mod=4 if face + 1 == block_faces else 3 if face % n == n - 1 else 2,
                     dst=matrix_row + face * 8) for face in range(block_faces)]
        dep = tt._record_replay(block, dep)
        replay, nop = ins(tensix.REPLAY, length=block_faces), ins(tensix.NOP)
        dep = tt._write_mop_cfg((1, 2 if dt is dtypes.bfloat16 else 4, nop, nop, nop, replay, nop, replay, replay), dep)

      if role == "brisc" and not fast_ab:
        # General FPU BRISC path: supports 0, 1, or N k_loops + hoisted L1_WINDOW + per-operand CONTIG/STRIDED/GATHER!
        k_smap = dict(indices)
        k_stack: list[UOp] = []
        k_flat = _cc(0)
        hoist_at: dict[int, list[tuple[UOp, AccessPattern, int]]] = {}
        hoisted = [False, False]
        for u_i, (ld_u, pat_u) in enumerate(((a_ld, pat_a), (b_ld, pat_b))):
          if ab_windows[u_i] is not None and pat_u.hoist_loops:
            hoist_at.setdefault(len(k_loops) - len(pat_u.hoist_loops), []).append((ld_u, pat_u, ab_windows[u_i]))  # type: ignore[arg-type]
            hoisted[u_i] = True
        for depth, kr in enumerate(k_loops):
          for ld_u, pat_u, win_l1 in hoist_at.get(depth, ()):
            dep = tt.emit_window_dma(ld_u.src[0].src[0], pat_u, win_l1, k_smap, dep)
          dep = UOp.range(kr.src[0].substitute(k_smap).after(dep), next(uid), AxisType.LOOP, dtype=kr.dtype)
          k_stack.append(dep)
          k_smap[kr] = dep
          k_flat = k_flat * (int(kr.vmax) + 1) + dep
        seq = flat * slots + k_flat
        dep = tt._wait_ring_space(free, seq, tt.RING_DEPTH, dep, uid)
        local = [r.address + (seq & (tt.RING_DEPTH - 1)) * r.slot_bytes for r in inputs]
        for u_i, (ld_u, pat_u, m_u, sz_u) in enumerate(((a_ld, pat_a, a_mask, 128), (b_ld, pat_b, b_mask, 256))):
          dep = tt.stage_tile_load(ld_u, pat_u, local[u_i], dep, k_smap, uid, rings.data, sz_u, list(pat_u.canon_ups),
                                   win_l1=ab_windows[u_i], win_hoisted=hoisted[u_i], dst_dtype=dt, extra_mask=m_u)
        dep = tt._fence(tt._sw_abs(seq + 1, ready, dep))
        for kr in reversed(k_stack): dep = dep.end(kr)
      else:
        # Fast M3.5 GEMM path (brisc) + shared flat-slot loop (trisc0, trisc1)
        k = UOp.range(_cc(slots).after(dep), next(uid), AxisType.LOOP, dtype=dtypes.int32)
        seq = flat * slots + k
        kk = (k + (tt._lw_abs(hw.CORE_ID) >> 2)) & (slots - 1) if fast_ab and shared_a is None and len(grid) == 1 and slots > 1 and slots & (slots - 1) == 0 else k
        local = [r.address + (kk if resident and j == 1 else seq & (tt.RING_DEPTH - 1)) * r.slot_bytes for j, r in enumerate(inputs)]
        dep = k
        if role == "brisc":
          dep = tt._wait_ring_space(free, seq, tt.RING_DEPTH, dep, uid)
          for unit, (addr, (param, base_e, r, count, chunk, stride, size, rows, merged, axis, state)) in enumerate(zip(local, transfers)):
            ext = S0 + 8 * param.arg.slot
            if unit == 0 and shared_a is not None:
              leader, rect, members, pitch, a_state = shared_a
              dep = tt._kapi(hw.KAPI_STREAM_FILL, (ext, (base_e.substitute(indices) + kk * kb * stride) * dt.itemsize, addr,
                             _cc(groups_m << 24 | kb * size), _cc(a_state), rect, leader, (members << 24) | _cc(tt.RING_DEPTH << 16 | pitch)), dep)
              continue
            first = UOp.range(flat.eq(0).cast(dtypes.int32).after(dep), next(uid), AxisType.LOOP) if resident and unit == 1 else None
            if first is not None: dep = first
            for g, j in itertools.product(range(groups_m if unit == 0 else 1), range(0, count, chunk)):
              offsets = indices if r is None else {**indices, r: indices[r] + j}
              if ar is not None and unit == 0: offsets = {**offsets, ar: indices[ar] + g}
              base = base_e.substitute(offsets) + kk * kb * stride
              groups = kb // (rows if state is not None else merged)
              q = UOp.range(_cc(groups).after(dep), next(uid), AxisType.LOOP, dtype=dtypes.int32) if groups > 1 else _cc(0)
              if groups > 1: dep = q
              step = q * (kb // groups)
              offset = (base + step * stride) * dt.itemsize
              dst = addr + ((g * kb + step) * count + j) * (size // chunk)
              if state is None:
                dep = tt._kapi(hw.KAPI_DMA, (offset, ext, dst, _cc(size * merged), tt._async_tid(seq), _cc(0), _cc(0)), dep)
              else:
                dep = tt._stream_fill(ext, offset, dst, size * merged, rows // merged, stride * dt.itemsize // 64 if rows > merged else 0,
                                      axis == "gidx0", grid[axis], state, dep)
              if groups > 1: dep = dep.end(q)
            if first is not None: dep = dep.end(first)
          private = [t[-1] is None for t in transfers]
          lag = min(slots, tt.RING_DEPTH) - 1 if all(private) and shared_a is None else 0
          def publish(sl, d):
            if any(private): d = tt._kapi(hw.KAPI_DMA_WAIT, (tt._async_tid(sl), _cc(0), _cc(0)), d)
            return tt._fence(tt._sw_abs(sl + 1, ready, d))
          if lag:
            pred = UOp.range((k >= lag).cast(dtypes.int32).after(dep), next(uid), AxisType.LOOP)
            dep = publish(seq - lag, pred).end(pred)
          else: dep = publish(seq, dep)
        else:
          if role == "trisc0": dep = tt._wait_ring(ready, seq + 1, dep, uid)
          q = UOp.range(_cc(kb).after(dep), next(uid), AxisType.LOOP, dtype=dtypes.int32)
          dep = q
          for g in range(groups_m):
            if role == "trisc0":
              if g == 0:
                dep = tt._runtime_dma_addr(local[1] + q * 256 * n * dt.itemsize, 4, dep)
                dep = tt._tt_word(ins(tensix.REPLAY, length=len(unpack[0])), dep)
              dep = tt._runtime_dma_addr(local[0] + (g * kb + q) * 128 * m * dt.itemsize, 5, dep)
              dep = tt._tt_word(ins(tensix.REPLAY, start=16, length=len(unpack[1])), dep)
            else:
              if groups_m > 1:
                offset = (half << 8 if direct_store else _cc(0)) + g * block_faces * 8
                dep = tt._push_tt_reg(immediate(ins(tensix.SETC16, word=cfg.THREAD.dst_offset.word)) + offset, dep)
              dep = tt._tt_seq([ins(tensix.SETRWC, mask=15), ins(tensix.MOP, template=1), ins(tensix.CLEARDVALID, release=3 if g == groups_m - 1 else 2)], dep)
          dep = dep.end(q)
          if role == "trisc0":
            dep = tt._tt_word(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.UNPACK0 | tensix.Wait.UNPACK1), dep)
            dep = tt._consume(tt._lw_abs(hw.PC_BUF + 4, dep))
            dep = tt._fence(tt._sw_abs(seq + 1, free, dep))
        dep = dep.end(k)
        if role == "brisc":
          for slot in range(slots - lag, slots): dep = publish(flat * slots + slot, dep)
      if role == "trisc1":
        dep = tt._tt_word(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC | tensix.Stall.SFPU, wait=tensix.Wait.MATH), dep)
        dep = tt._consume(tt._lw_abs(hw.PC_BUF + 4, dep))
        dep = tt._fence(tt._sw_abs(flat + 1, math_done, dep))
      if role == "trisc0" and l.loads: dep = tt._wait_ring(math_done, flat + 1, dep, uid)

    if (not l.loads and role in ("brisc", "trisc0")) or (role == "trisc1" and direct_store) or (role == "brisc" and l.resident_inputs):
      for r in reversed(outer): dep = dep.end(r)
      roles[role] = dep.sink()
      continue
    if not direct_store and role == "trisc1": dep = tt._math_setup(l, dep, l.sfpu_store, False)
    if not direct_store and role == "trisc0": dep = tt._unpack_setup(tt.Selection(l, dep, flat, _cc(0), indices), False)
    if direct_store and role == "trisc2": dep = tt._wait_ring(math_done, flat + 1, dep, uid)
    face = UOp.range(_cc(faces).after(dep), next(uid), AxisType.LOOP, dtype=dtypes.int32) if faces > 1 else _cc(0)
    index = flat * faces + face
    if faces > 1: dep = face
    if not direct_store and role in ("trisc0", "trisc1"):
      dep = tt._wait_ring(l.out_ring.wr_ptr, index * l.out_tile_bytes, dep, uid)
    if ar is not None: indices[ar] += face.alu(Ops.TRUNCDIV, _cc(block_faces))
    if mr is not None: indices[mr] += face.alu(Ops.TRUNCDIV, _cc(n)).alu(Ops.TRUNCMOD, _cc(m))
    if nr is not None: indices[nr] += face.alu(Ops.TRUNCMOD, _cc(n))
    if role == "trisc1":
      dep = tt._tt_word(ins(tensix.SETRWC, mask=15), dep)
      if groups_m > 1: dep = tt._tt_word(ins(tensix.SETC16, word=cfg.THREAD.dst_offset.word, value=0), dep)
      for reg in range(4):
        load = immediate(ins(tensix.SFPLOAD, lreg=reg, format=tensix.SfpuFormat.FP32, addr=matrix_row + 2 * reg))
        dep = tt._push_tt_reg(load + (face << 3), dep)
      for reg in range(4):
        dep = tt._tt_word(ins(tensix.SFPSTORE, lreg=reg, format=tensix.SfpuFormat.FP32, addr=l.dst_alloc.row(acc) + 2 * reg), dep)
      dep = tt._tt_word(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.SFPU), dep)
    if direct_store:
      if role == "trisc2":
        dep = tt._wait_ring_space(done, index, tt.RING_DEPTH, dep, uid)
        dep = tt._pack(tt.Selection(l, dep, index, _cc(0), indices), (half << 8) + (face << 3))
        dep = tt._fence(tt._sw_abs(index + 1, l.out_ring.wr_ptr, tt._consume(tt._lw_abs(hw.PC_BUF + 4, dep))))
      else:
        dep = tt._wait_ring(l.out_ring.wr_ptr, index + 1, dep, uid)
        store = UOp.ins(tt.TTOps.DMA_STORE, (st.src[0].src[0], l.out_acc.base_elem.substitute(indices) * l.out_acc.dtype.itemsize), dtypes.void)
        dep = tt._dma_store(tt.Selection(l, dep, index, _cc(0), indices), store)
    else:
      projected = tt.project(graph, l, role, dep, indices, batch_index=index)
      if projected is not None: dep = tt.select_role(role, projected, l)
    if direct_store and role == "ncrisc": dep = tt._fence(tt._sw_abs(index + 1, done, dep))
    if faces > 1: dep = dep.end(face)
    for r in reversed(outer): dep = dep.end(r)
    if role == "ncrisc":
      for slot in range(tt.RING_DEPTH): dep = tt._kapi(hw.KAPI_DMA_WAIT, (tt._async_tid(_cc(slot)), _cc(2), _cc(1)), dep)
    roles[role] = dep.sink()
  return roles, rings.ctrl_bytes
