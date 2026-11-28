import struct
from functools import reduce
from dataclasses import replace
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, AxisType, GroupOp, graph_rewrite, identity_element
from tinygrad.uop.symbolic import sym, pm_move_where_on_load
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.codegen.simplify import pm_flatten_range, pm_reduce_unparented
from tinygrad.helpers import panic, prod, round_up, ceildiv, all_same, unwrap
from tinygrad.renderer.x86 import ISARenderer
from tinygrad.renderer.tt import isa

# a program is the code of the five RISCs of a Tensix core, each runs its own with the kernel args at ARG_BASE in L1
ROLES = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")
ARG_BASE, MAX_ARGS = 0x80, 16 # an arg is 8 bytes
PROG_HDR, MAX_CODE = 64, 0x1ac00 # the L1 a worker caches programs in
RET = struct.pack("<2I", isa.lw(rd=5, rs1=3, imm=-16), isa.jalr(rd=0, rs1=5)) # back to the worker firmware: lw t0, -16(gp); jr t0

# tile geometry: MVMUL operates on (8x16) x (16x16) -> (8x16) faces; 1D elementwise packs 128 elements per face
TILE_M, TILE_N, TILE_K, FACE_ELEMS = 8, 16, 16, 128
TILE_ELEMS = 32 * 32
TT_MAX_LOCAL_STAGE_BYTES = 512 << 10 # per-worker L1 budget for fused intra-kernel STAGE(LOCAL) intermediates
PACKED_TILE_BYTES = {"bfp8": 1088, "bfp4": 576} # 1024-elem tile: 64B shared exponents + mantissas

def _is_tt_device(d) -> bool:
  return (isinstance(d, str) and d.split(":")[0] == "TT") or (isinstance(d, tuple) and bool(d) and all(_is_tt_device(x) for x in d))

def _has_compute(u:UOp) -> bool:
  return any(x.op in GroupOp.ALU or x.op is Ops.REDUCE for x in u.toposort(gate=lambda n: n.op is not Ops.STAGE))

def tt_keep_mvmul_operands(tsink:UOp) -> UOp:
  # Blackhole FPU MVMUL unpacks SrcA/SrcB directly from L1 and cannot consume an inlined SFPU expression.
  # Before upstream remove_stage runs, mark computed TT STAGEs feeding an MVMUL operand non-removable so matmuls get plain loads.
  keep: dict[UOp, UOp] = {}
  for u in tsink.toposort():
    if u.op is Ops.REDUCE and (m:=_match_mvmul(u)) is not None:
      for opnd in m[:2]:
        for x in opnd.toposort(gate=lambda n: n.op is not Ops.STAGE):
          if x.op is Ops.STAGE and x.arg.removable and x.arg.addrspace is AddrSpace.GLOBAL and _is_tt_device(x.arg.device):
            if _has_compute(x.src[0]): keep[x] = x.replace(arg=replace(x.arg, removable=False))
  return tsink.substitute(keep) if keep else tsink

def tt_fuse_stages(tsink:UOp) -> UOp:
  # Promote row-local TT STAGE(GLOBAL) nodes to STAGE(LOCAL) before pm_add_buffers/split_kernels so kernels stay fused in L1/Dst.
  # Runs top-down from outputs toward inputs so downstream shared ranges propagate back into upstream stages (e.g. scores -> max -> sum -> out).
  def stage_l1_bytes(st:UOp) -> int:
    elems = prod(int(r.vmax + 1) for r in st.src[1:] if r.op is Ops.RANGE and r.src[0].op is Ops.CONST)
    return TILE_M * round_up(elems, TILE_N) * st.dtype.itemsize

  while True:
    topo = list(tsink.toposort())
    consumers: dict[UOp, list[UOp]] = {u: [] for u in topo}
    reduce_rngs: set[UOp] = set()
    mvmul_loads: set[UOp] = set()
    for u in topo:
      for s in u.src:
        if s in consumers: consumers[s].append(u)
      if u.op is Ops.REDUCE:
        reduce_rngs.update(u.src[1:])
        if _match_mvmul(u) is not None:
          mul, _ = unwrap(_peel_mvmul(u.src[0]))
          for opnd in mul.src:
            for x in opnd.toposort(gate=lambda n: n.op is not Ops.STAGE):
              if x.op is Ops.INDEX: mvmul_loads.add(x)

    promoted = False
    for st in reversed(topo):
      if st.op is not Ops.STAGE or st.arg.addrspace is not AddrSpace.GLOBAL or not st.arg.removable: continue
      if not _is_tt_device(st.arg.device) or st.src[0].op is Ops.AFTER: continue
      uses = consumers[st]
      srngs = st.src[1:]
      if not uses or not all(u.op is Ops.INDEX and len(u.src) - 1 == len(srngs) for u in uses): continue
      body_nodes = list(st.src[0].toposort(gate=lambda n: n.op is not Ops.STAGE))
      st_has_reduce = any(x.op is Ops.REDUCE for x in body_nodes)
      st_has_mvmul = any(x.op is Ops.REDUCE and _match_mvmul(x) is not None for x in body_nodes)
      # don't fuse a reduction/matmul stage into a downstream MVMUL (cross-core matmul barrier)
      if st_has_reduce and any(u in mvmul_loads for u in uses): continue

      # partition stage ranges into shared outer parallel axes vs. core-local stage axes
      shared: dict[UOp, UOp] = {}
      local_idxs: list[int] = []
      for i, sr in enumerate(srngs):
        args_i = [u.src[1 + i] for u in uses]
        if (sr.op is Ops.RANGE and all_same(args_i) and args_i[0].op is Ops.RANGE
            and args_i[0].src[0] == sr.src[0] and args_i[0] not in reduce_rngs):
          shared[sr] = args_i[0]
        else:
          local_idxs.append(i)

      # never copy a multi-element stage with zero shared axes into every consumer (collapses GLOBAL parallelism to 1 core)
      if not shared and prod(int(r.vmax + 1) for r in srngs if r.op is Ops.RANGE and r.src[0].op is Ops.CONST) > 1: continue
      local_rngs = [srngs[i] for i in local_idxs]
      if any(r.op is Ops.RANGE and r.src[0].op is not Ops.CONST for r in local_rngs): continue
      local_elems = prod(int(r.vmax + 1) for r in local_rngs if r.op is Ops.RANGE)
      # don't shatter an MVMUL output into a tiny (<16) local stage (e.g. RoPE's size-2 real/imag view)
      if st_has_mvmul and local_rngs and local_elems < TILE_N: continue
      # total per-worker L1 footprint across this stage and any existing local stages it depends on
      existing_local = sum(stage_l1_bytes(x) for x in st.src[0].toposort() if x.op is Ops.STAGE and x.arg.addrspace is AddrSpace.LOCAL)
      if existing_local + TILE_M * round_up(local_elems, TILE_N) * st.dtype.itemsize > TT_MAX_LOCAL_STAGE_BYTES: continue

      new_body = st.src[0].substitute(shared) if shared else st.src[0]
      new_srngs = tuple(local_rngs) if local_rngs else (UOp.const(0),)
      new_st = new_body.stage(*new_srngs, arg=replace(st.arg, addrspace=AddrSpace.LOCAL, removable=False))
      subs = {u: new_st.index(*(u.src[1 + i] for i in local_idxs)) if local_idxs else new_st.index(UOp.const(0)) for u in uses}
      tsink = tsink.substitute(subs)
      promoted = True
      break
    if not promoted: return tsink

def tile_nbytes(dtype:DType|str) -> int:
  if isinstance(dtype, str): return PACKED_TILE_BYTES[dtype]
  return PACKED_TILE_BYTES.get(dtype.name, TILE_ELEMS * dtype.itemsize)

def face_nbytes(dtype:DType|str, face_rows:int=TILE_M) -> int:
  # packed block-float faces share one 16B exponent header across 16x16 elements (4 faces per 32x32 tile)
  if isinstance(dtype, str) or dtype.name in PACKED_TILE_BYTES: return tile_nbytes(dtype) // (TILE_ELEMS // (face_rows * TILE_N))
  return face_rows * TILE_N * dtype.itemsize

def pack_program(code:dict[str, bytes], cb_mask:int=0xffffffff) -> bytes:
  # [the offset of each role's code, 0 if it has none][the circular buffers to reset before a launch], then the code
  assert set(code) <= set(ROLES), f"unknown roles {set(code) - set(ROLES)}"
  body, offs = bytearray(), []
  for role in ROLES:
    body += bytes(-len(body) % 16)
    offs.append(PROG_HDR + len(body) if role in code else 0)
    if role in code: body += code[role] + RET
  body += bytes(-len(body) % 64)
  if len(body) > MAX_CODE: raise RuntimeError(f"program of {len(body)} bytes does not fit the {MAX_CODE} bytes of L1 a worker caches programs in")
  return struct.pack(f"<6I{PROG_HDR-24}x", *offs, cb_mask) + bytes(body)

def _pad_and_upcast(k:Scheduler, rng:UOp, q:int) -> tuple[UOp, UOp]:
  # coarse pad + split into (outer, inner=UPCAST(q)); allows padding small dims (e.g. 4 -> 128) without GPU PADTO's 4x cap
  # a symbolic size pads to its next multiple of q
  if (sz:=rng.src[0]).op is not Ops.CONST or sz.arg % q != 0:
    new_rng = rng.replace(src=(sz.const_like(round_up(sz.arg, q)) if sz.op is Ops.CONST else (sz + (q - 1)) // q * q,))
    valid = new_rng < sz
    def gate(b:UOp) -> UOp: return b.replace(src=(b.src[0], b.src[1].get_idx().valid(valid & b.src[1].get_valid())))
    replaces: dict[UOp, UOp] = {rng: new_rng}
    for b in k.bufs:
      if rng in b.src[1].ranges: replaces[b] = gate(b)
    for u in k.ast.backward_slice:
      if u.op is Ops.STORE and u.src[0].op is Ops.INDEX and rng in u.ranges: replaces[u] = u.replace(src=(gate(u.src[0]),) + u.src[1:])
    for r in k.reduceops:
      if rng in r.src[1:]: replaces[r] = r.replace(src=(valid.where(r.src[0], UOp.const(identity_element(r.arg[0], r.dtype), r.dtype)),) + r.src[1:])
    k.ast = k.ast.substitute(replaces, f"tt_padto {rng.axis_id} {q}")
    rng = new_rng
  return k.shift_to(rng, q, AxisType.UPCAST)

def _is_zero(u:UOp) -> bool: return _is_zero(u.src[0]) if u.op is Ops.CAST else u.op is Ops.CONST and u.arg == 0
def _in_ranges(g:UOp, x:UOp) -> bool: return all(r in x.ranges for r in g.ranges)

def _peel_mvmul(body:UOp) -> tuple[UOp, list[UOp]]|None:
  # the float MUL a reduce sums and the gates it is under. a gate that selects anything but 0, or a cast to an int, isn't a sum of products
  gates: list[UOp] = []
  while body.op in {Ops.WHERE, Ops.CAST}:
    if body.op is Ops.WHERE:
      if not _is_zero(body.src[2]): return None
      gates.append(body.src[0])
    elif not dtypes.is_float(body.dtype): return None
    body = body.src[1 if body.op is Ops.WHERE else 0]
  return (body, gates) if body.op is Ops.MUL and all(dtypes.is_float(x.dtype) for x in body.src) else None

def _only_under_div(u:UOp, rng:UOp, q:int) -> bool:
  # True iff rng only appears in u inside integer divisions (rng // d) with d >= q and d % q == 0 (e.g. GQA kv_head = flat // 256)
  if rng not in u.ranges: return True
  if u is rng: return False
  if u.op is Ops.DIV and u.src[0] is rng and u.src[1].op is Ops.CONST and u.src[1].arg >= q and u.src[1].arg % q == 0: return True
  return all(_only_under_div(s, rng, q) for s in u.src if rng in s.ranges)

def _linear_stride(u:UOp, rng:UOp) -> int|None:
  if rng not in u.ranges: return 0
  if u is rng: return 1
  if u.op is Ops.WHERE: return _linear_stride(u.src[1], rng)
  if u.op is Ops.CAST: return _linear_stride(u.src[0], rng)
  if u.op is Ops.ADD:
    s0, s1 = _linear_stride(u.src[0], rng), _linear_stride(u.src[1], rng)
    return None if s0 is None or s1 is None else s0 + s1
  if u.op is Ops.MUL:
    if u.src[1].op is Ops.CONST and isinstance(u.src[1].arg, int):
      return None if (s:=_linear_stride(u.src[0], rng)) is None else s * u.src[1].arg
    if u.src[0].op is Ops.CONST and isinstance(u.src[0].arg, int):
      return None if (s:=_linear_stride(u.src[1], rng)) is None else s * u.src[0].arg
  return None

def _min_stride(expr:UOp, rng:UOp) -> int:
  # smallest positive linear stride of rng in any INDEX inside expr (prefers memory-contiguous axes)
  best = 1 << 60
  for x in expr.toposort(gate=lambda n: n.op is not Ops.STAGE):
    if x.op is Ops.INDEX and len(x.src) >= 2 and rng in x.src[1].ranges:
      st = _linear_stride(x.src[1], rng)
      if st is not None and st > 0: best = min(best, st)
  return best

def _pick_axis(cands:list[UOp], expr:UOp, q:int) -> UOp:
  # prefer exact multiples of q, then >= q with smallest stride, then largest size (never pick size 2/3 when a >= q axis exists)
  def key(r:UOp) -> tuple[int, int, int]:
    sz = int(r.vmax + 1) if r.src[0].op is Ops.CONST else q
    tier = 0 if (sz >= q and sz % q == 0) else (1 if sz >= q else 2)
    return (tier, _min_stride(expr, r), -sz)
  return min(cands, key=key)

def _match_mvmul(r:UOp) -> tuple[UOp, UOp, list[UOp], list[UOp], list[UOp]]|None:
  if r.arg[0] is not Ops.ADD or not dtypes.is_float(r.dtype) or (peeled:=_peel_mvmul(r.src[0])) is None: return None
  a, b = peeled[0].src
  # a gate zeroes one operand, so it can't depend on both an M and an N range
  if not all(_in_ranges(g, a) or _in_ranges(g, b) for g in peeled[1]): return None
  rk = sorted([u for u in r.src[1:] if u in a.ranges and u in b.ranges], key=lambda x: x.arg)
  rm = sorted([u for u in a.ranges if u not in b.ranges and u not in r.src[1:]], key=lambda x: x.arg)
  rn = sorted([u for u in b.ranges if u not in a.ranges and u not in r.src[1:]], key=lambda x: x.arg)
  # GQA: if a merged batch*M range only appears in b as (r // d) with d % 8 == 0, splitting r by 8 makes im M-only
  if not rm:
    rm = sorted([u for u in a.ranges if u in b.ranges and u not in r.src[1:] and u.src[0].op is Ops.CONST
                 and int(u.vmax + 1) >= TILE_M and _only_under_div(b, u, TILE_M)], key=lambda x: x.arg)
  return (a, b, rm, rn, rk) if rk and (rm or rn) else None

def _upcast_lanes(u:UOp, exclude:set[UOp]) -> int:
  return prod(int(r.vmax + 1) for r in u.ranges if r.axis_type is AxisType.UPCAST and r not in exclude)

def _tt_tile(sink:UOp, ren:"TTRenderer") -> UOp:
  k = Scheduler(sink, ren)
  k.convert_weak_to_global()

  # 1. FPU contractions (MVMUL): 2D face rule (M=8, N=16, K=16), supports M=1 GEMV and multiple contractions (e.g. SwiGLU)
  upcasted: dict[UOp, tuple[UOp, UOp]] = {}
  tile_outers: set[UOp] = set()
  def ensure_upcast(rng:UOp, q:int) -> tuple[UOp, UOp]:
    if rng not in upcasted:
      outer, inner = _pad_and_upcast(k, rng, q)
      upcasted[rng] = (outer, inner)
      tile_outers.add(outer)
    return upcasted[rng]

  wmma_ks: set[UOp] = set()
  mvmuls = [(r, m) for r in k.reduceops if (m:=_match_mvmul(r)) is not None]
  if mvmuls:
    ik_by_red: list[UOp] = []
    for _, (a, b, rm, rn, rk) in mvmuls:
      if rm: ensure_upcast(_pick_axis(rm, a, TILE_M), TILE_M)
      if rn: ensure_upcast(_pick_axis(rn, b, TILE_N), TILE_N)
      ik = ensure_upcast(_pick_axis(rk, b, TILE_K), TILE_K)[1]
      wmma_ks.add(ik)
      ik_by_red.append(ik)
    for ik in ik_by_red:
      r_now = next(u for u in k.reduceops if ik in u.src[1:])
      mul, gates = unwrap(_peel_mvmul(r_now.src[0]))
      ins = [reduce(lambda x, g: g.where(x, UOp.const(0, x.dtype)), [g for g in gates if _in_ranges(g, x)], x) for x in mul.src]
      assert all(any(_in_ranges(g, x) for x in mul.src) for g in gates), "a gate of an MVMUL has to zero one of its operands"
      wmma = UOp.wmma(ins[0], ins[1], UOp.const(0.0, r_now.dtype), (TILE_N, TILE_M, TILE_K), 1)
      outer_reds = tuple(u for u in r_now.src[1:] if u is not ik)
      k.ast = k.ast.substitute({r_now: UOp(Ops.REDUCE, src=(wmma,) + outer_reds, arg=(Ops.ADD, 0)) if outer_reds else wmma})

  def _can_upcast(rng:UOp, q:int) -> bool:
    for w in (u for u in k.ast.toposort() if u.op is Ops.WMMA):
      a, b = w.src[:2]
      if rng in a.ranges and _upcast_lanes(a, set()) * q > FACE_ELEMS: return False
      if rng in b.ranges and _upcast_lanes(b, set()) * q > TILE_K * TILE_N: return False
    return True

  # 2. Horizontal / row reductions (standalone, nested like argmax, or fused after MVMUL like Softmax)
  has_reduce = False
  for r in list(k.reduceops):
    if any(x.op is Ops.WMMA for x in r.src[0].toposort(gate=lambda n: n.op not in {Ops.STAGE, Ops.REDUCE})): continue
    if any(u.op is Ops.RANGE and u.axis_type is AxisType.UPCAST for u in r.src[1:]): continue
    # respect the 128-lane face bound: only upcast this reduction by 16 if the body has room (<= 8 existing lanes)
    if _upcast_lanes(r.src[0], wmma_ks) * TILE_K > FACE_ELEMS: continue
    weak_reds = [u for u in r.src[1:] if u.op is Ops.RANGE and u.axis_type is AxisType.WEAK and u not in tile_outers and u not in upcasted
                 and _can_upcast(u, TILE_K)]
    if weak_reds:
      ensure_upcast(_pick_axis(weak_reds, r.src[0], TILE_K), TILE_K)
      has_reduce = True

  # 3. Output tiling: every STORE gets at most 128 lanes; leftover loops stay plain loops (never blindly upcast all WEAKs)
  stores = [u for u in k.ast.toposort() if u.op is Ops.STORE and u.src[0].op is Ops.INDEX]
  if mvmuls or has_reduce:
    for st in stores:
      cur = _upcast_lanes(st.src[0], wmma_ks)
      cands = [r for r in st.src[0].ranges if r.op is Ops.RANGE and r.axis_type in (AxisType.GLOBAL, AxisType.WEAK)
               and r not in upcasted and r not in tile_outers]
      if cur == 1:
        if (m_cands:=[r for r in cands if _can_upcast(r, TILE_M)]): ensure_upcast(_pick_axis(m_cands, st.src[0], TILE_M), TILE_M)
      elif cur * TILE_N <= FACE_ELEMS:
        # e.g. fused RMSNorm/Softmax where M is already UPCAST(8) and output col N is WEAK
        col_cands = [r for r in cands if r.axis_type is AxisType.WEAK and _can_upcast(r, TILE_N)] or [r for r in cands if _can_upcast(r, TILE_N)]
        if col_cands: ensure_upcast(_pick_axis(col_cands, st.src[0], TILE_N), TILE_N)
  else:
    out_rngs = [k.rngs[i] for i in k.axes_of(AxisType.GLOBAL)]
    if len(out_rngs) == 1:
      # 3a. 1D elementwise (non-MVMUL): N % 128 == 0
      ensure_upcast(out_rngs[0], FACE_ELEMS)
    elif len(out_rngs) >= 2:
      # 3b. Unmerged multi-axis elementwise (e.g. 2D broadcast / RoPE): (8, 16) face
      expr = stores[0].src[0] if stores else k.ast
      col = _pick_axis(out_rngs, expr, TILE_N)
      ensure_upcast(col, TILE_N)
      row = _pick_axis([r for r in out_rngs if r is not col], expr, TILE_M)
      ensure_upcast(row, TILE_M)

  return graph_rewrite(k.ast, sym + pm_move_where_on_load + pm_flatten_range + pm_reduce_unparented, name="tt tile simplify")

def _apply_sharding(sink:UOp, gset:set[UOp], rng_subs:dict[UOp, UOp], added_loops:tuple[UOp, ...], valid:UOp|None) -> UOp:
  end_gate: dict[UOp, UOp] = {}
  for u in sink.toposort():
    if u.op is Ops.END:
      kept = tuple(r for r in u.src[1:] if r not in gset) + added_loops
      end_gate[u] = u.replace(src=(u.src[0],) + kept) if kept else u.src[0]
    elif valid is not None and u.op is Ops.INDEX and any(r in gset for r in u.src[1].ranges):
      end_gate[u] = u.replace(src=(u.src[0], u.src[1].get_idx().valid(valid & u.src[1].get_valid())))
    elif valid is not None and u.op is Ops.STORE and u.src[0].op is Ops.INDEX and any(r in gset for r in u.ranges):
      idx = u.src[0]
      end_gate[u] = u.replace(src=(idx.replace(src=(idx.src[0], idx.src[1].get_idx().valid(valid & idx.src[1].get_valid()))),) + u.src[1:])
  sink = sink.substitute(end_gate).substitute(rng_subs, walk=True)
  return graph_rewrite(sink, sym + pm_move_where_on_load + pm_flatten_range, name="tt shard cores")

def _tt_shard_cores(sink:UOp, cols:int) -> UOp:
  global_rngs = sorted([u for u in sink.toposort() if u.op is Ops.RANGE and u.axis_type is AxisType.GLOBAL], key=lambda x: x.arg)
  if not global_rngs or any(g.src[0].op is not Ops.CONST for g in global_rngs): return sink
  next_slot = max((u.axis_id[0] for u in sink.toposort() if u.op is Ops.RANGE), default=-1) + 1

  # 2D (gx, gy) grid for WMMAs that have both M-only (mf >= 2) and N-only (nf >= 2) GLOBAL axes -> enables row/col multicast
  wmmas = [u for u in sink.toposort() if u.op is Ops.WMMA]
  if wmmas:
    a, b = wmmas[0].src[:2]
    gms = [g for g in global_rngs if g in a.ranges and g not in b.ranges and int(g.vmax + 1) >= 2]
    gns = [g for g in global_rngs if g in b.ranges and g not in a.ranges and int(g.vmax + 1) >= 2]
    if gms and gns:
      gm, gn = gms[-1], gns[-1]
      mf, nf = int(gm.vmax + 1), int(gn.vmax + 1)
      chunk_n = ceildiv(nf, min(nf, cols - 1)) # cols - 1 full 10-row columns (avoids CP/DMA cutout)
      gx = ceildiv(nf, chunk_n)
      chunk_m = ceildiv(mf, min(mf, 10))
      gy = ceildiv(mf, chunk_m)
      if gx > 1 and gy > 1:
        outer_n = UOp.range(chunk_n, next_slot, AxisType.LOOP, dtype=gn.dtype) if chunk_n > 1 else None
        outer_m = UOp.range(chunk_m, next_slot + (outer_n is not None), AxisType.LOOP, dtype=gm.dtype) if chunk_m > 1 else None
        coord_n = UOp.special(gx, "gidx0") * chunk_n + outer_n if outer_n is not None else UOp.special(gx, "gidx0")
        coord_m = UOp.special(gy, "gidx1") * chunk_m + outer_m if outer_m is not None else UOp.special(gy, "gidx1")
        valids = ([coord_n < nf] if gx * chunk_n > nf else []) + ([coord_m < mf] if gy * chunk_m > mf else [])
        valid = valids[0] & valids[1] if len(valids) == 2 else (valids[0] if valids else None)
        batch_loops = {g: g.replace(arg=(AxisType.LOOP,) + g.axis_id) for g in global_rngs if g not in (gm, gn)}
        added = tuple(batch_loops.values()) + tuple(r for r in (outer_m, outer_n) if r is not None)
        return _apply_sharding(sink, set(global_rngs), {gn: coord_n, gm: coord_m} | batch_loops, added, valid)

  # 1D contiguous sharding across up to (cols * 10 - 2) Tensix workers (enables CB-page NoC coalescing)
  dims = [int(g.vmax + 1) for g in global_rngs]
  total = prod(dims)
  has_compute = bool(wmmas) or any(u.op is Ops.REDUCE for u in sink.toposort())
  min_faces = 1 if has_compute else 8 # 1 full 32x32 tile (8 faces = 1024 elems) per core for pure elementwise
  cores = min(cols * 10 - 2, max(1, ceildiv(total, min_faces)))
  chunk = ceildiv(total, cores)
  cores = ceildiv(total, chunk) # trim idle trailing cores when chunking leaves them with zero work
  if cores == 1 and total == 1: return sink

  core_id = UOp.special(cores, "gidx0") if cores > 1 else UOp.const(0, global_rngs[0].dtype)
  outer = UOp.range(chunk, next_slot, AxisType.LOOP, dtype=global_rngs[0].dtype) if chunk > 1 else None
  flat = core_id * chunk + outer if outer is not None else core_id
  valid = flat < total if cores * chunk > total else None

  rng_subs: dict[UOp, UOp] = {}
  stride = total
  for g, d in zip(global_rngs, dims):
    stride //= d
    coord = flat // stride if stride > 1 else flat
    if d < total // stride or stride < total: coord = coord % d
    rng_subs[g] = coord
  return _apply_sharding(sink, set(global_rngs), rng_subs, (outer,) if outer is not None else (), valid)

class TTRenderer(ISARenderer):
  device = "TT"
  has_local = True
  has_shared = False
  # keep transcendentals and SFPU/FPU ops undecomposed; RV32 index math still gets integer decomps later
  code_for_op = {op: lambda *_: "" for op in (*GroupOp.ALU, Ops.EXP2, Ops.LOG2, Ops.SQRT, Ops.RECIP, Ops.SIN)}
  # TODO: lower tiled uops to space transfers and RV32/Tensix instructions of the five RISCs
  pre_isel_matcher = PatternMatcher([(UPat(Ops.SINK), lambda: panic(NotImplementedError, "TT can't lower kernels yet, only run assembled programs"))])
  isel_matcher = pre_regalloc_matcher = post_regalloc_matcher = PatternMatcher([])

  @property
  def cols(self) -> int: return self.target.get("cols", 14)
  @property
  def max_cores(self) -> int: return self.cols * 10 - 2

  def supported_dtypes(self) -> set[DType]: return {dtypes.float32, dtypes.bfloat16, dtypes.int32, dtypes.uint32, dtypes.bool}

  def rewrite_to_sink(self, ast:UOp, optimize:bool=True) -> UOp:
    if not optimize: return ast
    return _tt_shard_cores(_tt_tile(ast, self), self.cols)

  def asm(self, prg:UOp, lin:UOp) -> bytes:
    # the instructions are isa words, a str switches the role the next ones are for
    code:dict[str, list[int]] = {}
    role = ROLES[0]
    for ins in (u.body.arg.code for u in lin.src):
      if isinstance(ins, str): role = ins
      else: code.setdefault(role, []).append(isa.inline(ins) if isinstance(ins, isa.Tensix) else int(ins))
    return pack_program({r: struct.pack(f"<{len(words)}I", *words) for r, words in code.items()})
