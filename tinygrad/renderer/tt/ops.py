"""Tinygrad-native TTOps IR and logical-to-tile UOp rewrite passes (Stages 1-3).

Pipeline (all pure UOp -> UOp transforms, VIZ-inspectable):
  Stage 1 (`tt_logical_rewrite`):
    - Decompose unsupported ops/dtypes (e.g. THREEFRY -> THREEFRY_LO/HI, float ALU casts) while preserving
      ParamArg.tile, logical RANGE bounds, and Ops.REDUCE.
    - Merge nested spatial ADD reductions wrapping a contraction (e.g. Conv2d dx backward).
    - Recognize contractions -> `TTOps.MATMUL` (2D/batched matmul, decode matvec with M=empty, SwiGLU dual
      contractions, fused prologues like RMSNorm/RoPE/Softmax, and (N, C) convolutions).
  Stage 2 (`tt_tile_axes`):
    - Unravel every tiled INDEX into logical `view_shape` coords *before* padding/splitting ranges.
    - Choose tile steps for row/col/reduce ranges (16 for tile cols & matmul K; power-of-two r in {2,4,8,16}
      for tile rows) and split each tiled RANGE(L) into `(tile_rng, lane_rng: AxisType.UPCAST)`.
    - Insert exact NaN-safe reduction masks (`k < L`) on both MATMUL operands and on REDUCE inputs.
  Stage 3 (`tt_lower_transfers`):
    - Lower every PARAM INDEX into an explicit typed transfer op (`TILE_LOAD`, `ROW_LOAD`, `SCALAR_LOAD`,
      `GATHER_LOAD`) and every STORE into (`TILE_STORE`, `ROW_STORE`, `SCALAR_STORE`, `RMW_STORE`,
      `SCATTER_STORE`) with exact lane tuples and physical byte/element offsets.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import ceildiv, dedup, prod
from tinygrad.uop import FastEnum, Ops, GroupOp, auto
from tinygrad.uop.ops import UOp, UPat, PatternMatcher, graph_rewrite, identity_element
from tinygrad.uop.symbolic import sym
from tinygrad.codegen.tile import TileLayout, _ravel, row_tile, view_coords

class TTOps(FastEnum):
  def __reduce_ex__(self, protocol): return getattr, (type(self), self.name)
  # Memory transfers (loads)
  TILE_LOAD = auto()     # contiguous (tr, tc) 2D tile read from DRAM/L1
  ROW_LOAD = auto()      # contiguous (1, tc) 1D row read from DRAM/L1
  SCALAR_LOAD = auto()   # single-element broadcast read
  GATHER_LOAD = auto()   # general per-lane physical offset gather fallback
  # Memory transfers (stores)
  TILE_STORE = auto()    # unmasked contiguous (tr, tc) 2D tile write (overshoot proven storage-padding-only)
  ROW_STORE = auto()     # unmasked contiguous (1, tc) 1D row write (overshoot proven row-padding-only)
  SCALAR_STORE = auto()  # single-element write (0-D untiled or 1x1)
  RMW_STORE = auto()     # tile-aligned read-modify-write preserving live neighbors (e.g. partial slice assign)
  SCATTER_STORE = auto() # general per-lane physical offset masked write (unaligned/strided slice)
  # Compute ops
  MATMUL = auto()        # contraction over K (MVMUL): src=(lhs, rhs, outer_gate, *k_outer_rngs)
  REDUCE = auto()        # non-contraction tile/outer reduce: src=(val, *outer_red_rngs)

@dataclass(frozen=True)
class TTLoad:
  op: TTOps
  slot: int
  shape: tuple[int, int]             # (tr, tc) for TILE_LOAD, (1, tc) for ROW_LOAD, (1, 1) for SCALAR_LOAD
  lanes: tuple[UOp, ...]             # ordered UPCAST lane UOps matching the transfer's active dims
  tile: TileLayout|None = None
  def __repr__(self): return f"{self.op.name}(p{self.slot}, {self.shape}, lanes={len(self.lanes)})"

@dataclass(frozen=True)
class TTStore:
  op: TTOps
  slot: int
  shape: tuple[int, int]
  lanes: tuple[UOp, ...]
  tile: TileLayout|None = None
  def __repr__(self): return f"{self.op.name}(p{self.slot}, {self.shape}, lanes={len(self.lanes)})"

@dataclass(frozen=True)
class TTMatmul:
  k_lane: UOp|None                   # UPCAST lane contracted by MVMUL (size 16)
  m_lane: UOp|None                   # output row lane (or None for M=1 decode matvec)
  n_lane: UOp|None                   # output col lane (or None for N=1)
  k_size: int                        # logical K extent (for stats/cost)
  def __repr__(self): return f"MATMUL(k={self.k_size}, m={self.m_lane.vmax+1 if self.m_lane is not None else 1}, n={self.n_lane.vmax+1 if self.n_lane is not None else 1})"

@dataclass(frozen=True)
class TTReduce:
  reduce_op: Ops
  lane_axes: tuple[UOp, ...]         # UPCAST lanes reduced inside a tile (0, 1, or 2 axes)
  def __repr__(self): return f"REDUCE({self.reduce_op.name}, lanes={len(self.lane_axes)})"

# ---- Helpers ----

def _is_upcast(u:UOp) -> bool: return u.op is Ops.RANGE and u.axis_type is AxisType.UPCAST

from tinygrad.uop.ops import AxisType

def _is_const_true(u:UOp|bool) -> bool:
  return u is True or (isinstance(u, UOp) and u.op is Ops.CONST and bool(u.arg) is True)

def _and_all(conds:list[UOp]) -> UOp|bool:
  conds = [c for c in conds if not _is_const_true(c)]
  if not conds: return True
  out = conds[0]
  for c in conds[1:]: out = out & c
  return out

def _unwrap_cast(u:UOp) -> UOp:
  while u.op is Ops.CAST: u = u.src[0]
  return u

def _match_contraction(red:UOp) -> tuple[UOp, UOp, tuple[UOp, ...], UOp|bool]|None:
  """Recognize `REDUCE(ADD, MUL(lhs, rhs), *k_rngs)` (including nested spatial ADD around inner contraction,
  optional CAST around MUL, and optional WHERE(outer_cond, ..., 0)).
  Returns `(lhs, rhs, all_k_rngs, outer_gate)` or None."""
  if red.op is not Ops.REDUCE or red.arg[0] is not Ops.ADD: return None
  outer_gate: UOp|bool = True
  k_rngs = list(red.src[1:])
  body = red.src[0]

  # Unwrap nested `REDUCE(ADD, WHERE(g, REDUCE(ADD, ...), 0), *outer_k)` (e.g. Conv2d dx backward)
  while True:
    if body.op is Ops.WHERE and body.src[2].op is Ops.CONST and body.src[2].arg == 0:
      g, inner = body.src[0], body.src[1]
      if inner.op is Ops.REDUCE and inner.arg[0] is Ops.ADD:
        outer_gate = g if outer_gate is True else (outer_gate & g)
        k_rngs = list(inner.src[1:]) + k_rngs
        body = inner.src[0]
        continue
    elif body.op is Ops.REDUCE and body.arg[0] is Ops.ADD:
      k_rngs = list(body.src[1:]) + k_rngs
      body = body.src[0]
      continue
    break

  # Optional WHERE(..., MUL, 0) directly inside REDUCE
  if body.op is Ops.WHERE and body.src[2].op is Ops.CONST and body.src[2].arg == 0:
    outer_gate = body.src[0] if outer_gate is True else (outer_gate & body.src[0])
    body = body.src[1]

  mul = _unwrap_cast(body)
  if mul.op is not Ops.MUL or len(mul.src) != 2: return None
  lhs, rhs = mul.src
  if lhs is rhs: return None  # e.g. sum(x * x) in RMSNorm is a row reduction, not a matmul

  k_set = {r for r in k_rngs if r.op is Ops.RANGE}
  if not k_set: return None
  lr, rr = set(lhs.ranges), set(rhs.ranges)
  shared_k = lr & rr & k_set
  if not shared_k: return None
  # Must have at least one non-contracted output range on lhs or rhs (allows M=empty decode matvec!)
  m_rngs = lr - rr - k_set
  n_rngs = rr - lr - k_set
  if not m_rngs and not n_rngs: return None
  # Preserve any cast dtype on MUL by casting operands up if needed
  if body.dtype != mul.dtype:
    lhs, rhs = lhs.cast(body.dtype), rhs.cast(body.dtype)
  return lhs, rhs, tuple(dedup(k_rngs)), outer_gate

# ---- Stage 1: logical rewrites + contraction recognition ----

def _merge_and_tag_contractions(sink:UOp) -> UOp:
  """Bottom-up pass marking contractions as `TTMatmul` placeholders (before range splitting)."""
  # First collect inner reduces that are absorbed by an outer nested reduce so we don't rewrite them standalone
  topo = sink.toposort()
  absorbed: set[UOp] = set()
  matched: dict[UOp, tuple[UOp, UOp, tuple[UOp, ...], UOp|bool]] = {}
  for u in reversed(topo):
    if u.op is Ops.REDUCE and u not in absorbed:
      if (m := _match_contraction(u)) is not None:
        matched[u] = m
        # mark any inner reduces absorbed into u
        cur = u.src[0]
        while True:
          if cur.op is Ops.WHERE and cur.src[2].op is Ops.CONST and cur.src[2].arg == 0 and cur.src[1].op is Ops.REDUCE:
            absorbed.add(cur.src[1]); cur = cur.src[1].src[0]
          elif cur.op is Ops.REDUCE:
            absorbed.add(cur); cur = cur.src[0]
          else: break
  if not matched: return sink
  # Replace matched reduces with a temporary staged Ops.REDUCE carrying (lhs, rhs, gate) via TTMatmul
  memo: dict[UOp, UOp] = {}
  for u in topo:
    if u in matched:
      lhs, rhs, k_rngs, gate = matched[u]
      lhs_m, rhs_m = memo.get(lhs, lhs), memo.get(rhs, rhs)
      gate_m = UOp.const(True, dtypes.bool) if gate is True else memo.get(gate, gate)
      k_m = tuple(memo.get(r, r) for r in k_rngs)
      k_size = prod(int(r.vmax) + 1 for r in k_m if r.op is Ops.RANGE and r.src[0].op is Ops.CONST)
      memo[u] = UOp.ins(TTMatmul(None, None, None, k_size), (lhs_m, rhs_m, gate_m, *k_m), u.dtype)
    elif u.src:
      ns = tuple(memo.get(s, s) for s in u.src)
      memo[u] = u.replace(src=ns) if ns != u.src else u
    else:
      memo[u] = u
  return memo[sink]

def tt_logical_rewrite(sink:UOp) -> UOp:
  """Stage 1: logical hygiene + contraction recognition (keeps ParamArg.tile and logical RANGE bounds intact)."""
  from tinygrad.codegen import pm_cast_float_alu
  from tinygrad.codegen.simplify import pm_reduce_unparented
  sink = graph_rewrite(sink, sym + pm_reduce_unparented + pm_cast_float_alu, name="tt stage1 hygiene")
  sink = _merge_and_tag_contractions(sink)
  return sink

# ---- Stage 2 & 3: Tile axis selection, range splitting, masking, and typed transfer lowering ----

def _extract_leading_tile_range(expr:UOp) -> tuple[UOp, int]|None:
  """Find the innermost unit-stride RANGE driving a view coordinate `expr` (e.g. `r`, `r % 64`, `r % 128`,
  `r2*128 + r3`, `r % 64 + 64`) if its stride is 1 and any outer term/mod is a multiple of 16."""
  if expr.op is Ops.RANGE and expr.src[0].op is Ops.CONST:
    return expr, int(expr.vmax) + 1
  if expr.op is Ops.MOD and expr.src[0].op is Ops.RANGE and expr.src[0].src[0].op is Ops.CONST and expr.src[1].op is Ops.CONST:
    m = int(expr.src[1].arg)
    if m % 16 == 0: return expr.src[0], int(expr.src[0].vmax) + 1
  if expr.op is Ops.ADD:
    # Look for unit-stride RANGE or (RANGE % (16*k)) + (multiple of 16)
    unit, ok = None, True
    for t in expr.split_uop(Ops.ADD):
      if t.op is Ops.RANGE and t.src[0].op is Ops.CONST:
        if unit is not None: ok = False
        unit = t
      elif t.op is Ops.MOD and t.src[0].op is Ops.RANGE and t.src[0].src[0].op is Ops.CONST and t.src[1].op is Ops.CONST and int(t.src[1].arg) % 16 == 0:
        if unit is not None: ok = False
        unit = t.src[0]
      elif t.op is Ops.CONST and int(t.arg) % 16 == 0:
        continue
      elif t.op is Ops.MUL and t.src[1].op is Ops.CONST and int(t.src[1].arg) % 16 == 0:
        continue
      else:
        ok = False
    if ok and unit is not None: return unit, int(unit.vmax) + 1
  return None

def _choose_range_splits(sink:UOp, idx_views:dict[UOp, tuple[TileLayout, tuple[UOp, ...], UOp|bool]]) -> dict[UOp, int]:
  """Decide tile split size `step` for each RANGE that drives a tiled buffer's row/col or a MATMUL K axis."""
  topo = sink.toposort()
  stores = [u for u in topo if u.op is Ops.STORE]
  dst_idxs = {st.src[0] for st in stores}

  # Collect candidate (rng -> desired step) from stores first (highest priority), then MATMUL K, then loads
  steps: dict[UOp, int] = {}
  def register(rng:UOp, step:int):
    if rng.op is not Ops.RANGE or rng.src[0].op is not Ops.CONST: return
    L = int(rng.vmax) + 1
    if L <= 1 or step <= 1: return
    # Cap step to smallest power of two >= L if L < step (never over-split a small dim beyond its row tile unless tc=16)
    if rng in steps:
      steps[rng] = min(steps[rng], step)
    else:
      steps[rng] = step

  # Never split a range that appears in an outer (batch) dim of a STORE destination — keeps output stores tile/row-aligned
  store_outer_rngs: set[UOp] = set()
  for st in stores:
    if st.src[0] in idx_views:
      *bcoords, _, _ = idx_views[st.src[0]][1]
      for bc in bcoords: store_outer_rngs.update(bc.ranges)

  # 1. Output store tile row & col axes
  for st in stores:
    if st.src[0] not in idx_views: continue
    tl, vcoords, _ = idx_views[st.src[0]]
    tr, tc = tl.tile
    *_, row_c, col_c = vcoords
    if (m := _extract_leading_tile_range(col_c)) is not None and m[0] not in store_outer_rngs: register(m[0], tc)
    if tr > 1 and (m := _extract_leading_tile_range(row_c)) is not None and m[0] not in store_outer_rngs: register(m[0], tr)

  # 2. MATMUL contracted K axis (pick at most ONE K range per MATMUL, preferring the one driving a tiled row/col)
  k_no_split: set[UOp] = set()
  for u in topo:
    if u.op is Ops.CALL and isinstance(u.body.arg.code, TTMatmul):
      lhs, rhs, _, *k_rngs = u.src[1:]
      k_set = {r for r in k_rngs if r.op is Ops.RANGE and r.src[0].op is Ops.CONST}
      chosen_k: UOp|None = None
      for idx_u in (x for x in (*lhs.toposort(), *rhs.toposort()) if x in idx_views):
        tl, vcoords, _ = idx_views[idx_u]
        tr, tc = tl.tile
        *_, row_c, col_c = vcoords
        for expr, stp in ((col_c, tc), (row_c, tr)):
          if stp > 1 and (m := _extract_leading_tile_range(expr)) is not None and m[0] in k_set and m[0] not in store_outer_rngs:
            register(m[0], stp)
            chosen_k = m[0]
            break
        if chosen_k is not None: break
      if chosen_k is not None:
        k_no_split.update(k_set - {chosen_k})

  # 3. Remaining loads (including non-contraction REDUCE inputs!)
  for idx_u, (tl, vcoords, _) in idx_views.items():
    if idx_u in dst_idxs: continue
    tr, tc = tl.tile
    *_, row_c, col_c = vcoords
    if (m := _extract_leading_tile_range(col_c)) is not None and m[0] not in steps and m[0] not in store_outer_rngs and m[0] not in k_no_split:
      register(m[0], tc)
    if tr > 1 and (m := _extract_leading_tile_range(row_c)) is not None and m[0] not in steps and m[0] not in store_outer_rngs and m[0] not in k_no_split:
      register(m[0], tr)

  # 4. Guard against splitting too many ranges inside a single buffer's tile (each buffer only has 2 in-tile dims)
  #    Also never split a range if it is used in an integer DIV/MOD in value computation (outside INDEX) — keep logical bounds
  #    Actually with explicit valid masks, we only need to avoid >2 UPCAST lanes on any single transfer;
  #    check that no non-index value op is int DIV/MOD on a padded lane? Wait: if a value op does int DIV/MOD on a padded lane,
  #    masking the denominator to 1 on padded lanes or keeping logical bounds prevents SIGFPE/garbage.
  #    Even simpler: if a range is padded (L % step != 0) AND used inside an integer DIV/MOD value op (outside INDEX),
  #    skip splitting that range so it never executes on a padded lane!
  idx_subtree: set[UOp] = set()
  for u in topo:
    if u.op is Ops.INDEX: idx_subtree.update(u.src[1].toposort())
  unsafe_divmod = [u for u in topo if u.op in (Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD) and u not in idx_subtree]
  if unsafe_divmod:
    for r in list(steps):
      L = int(r.vmax) + 1
      if L % steps[r] != 0:
        del steps[r]
  return steps

def _subst_with_memo(expr:UOp, subs:dict[UOp, UOp], cache:dict[UOp, UOp]) -> UOp:
  if expr in subs: return subs[expr]
  if expr in cache: return cache[expr]
  if not expr.src: return expr
  ns = tuple(_subst_with_memo(s, subs, cache) for s in expr.src)
  res = expr.replace(src=ns) if ns != expr.src else expr
  cache[expr] = res
  return res

def _has_upcast(u:UOp|bool) -> bool:
  return isinstance(u, UOp) and any(_is_upcast(r) for r in u.ranges)

def _upcast_ranges(u:UOp) -> tuple[UOp, ...]:
  return tuple(sorted((r for r in u.ranges if _is_upcast(r)), key=lambda r: r.arg))

def _classify_tiled_access(param:UOp, tl:TileLayout, vcoords:tuple[UOp, ...], orig_valid:UOp|bool,
                           pad_valid:UOp|bool, idx_dtype:DType, is_indirect:bool) -> tuple[TTOps, tuple[int, int], tuple[UOp, ...], UOp, UOp|bool, bool]:
  """Classify a tiled buffer access into (TTOps.*_LOAD, shape, lanes, offset_uop, gate_uop, exact_tile_bounds).
  Returns `exact_tile_bounds=True` iff the access's physical tile/row is completely independent of UPCAST lanes
  and covers the exact (tr, tc) or (1, tc) contiguous layout."""
  tr, tc = tl.tile
  *bcoords, row, col = vcoords
  total_valid = orig_valid if pad_valid is True else (pad_valid if orig_valid is True else (orig_valid & pad_valid))

  if not is_indirect:
    rt_c = row if tr == 1 else graph_rewrite(row // tr, sym)
    ri_c = row.const_like(0) if tr == 1 else graph_rewrite(row % tr, sym)
    ct_c = graph_rewrite(col // tc, sym)
    ci_c = graph_rewrite(col % tc, sym)
    tile_base = graph_rewrite(_ravel((*bcoords, rt_c, ct_c, row.const_like(0), col.const_like(0)), tl.phys_shape, idx_dtype), sym)

    if tr > 1 and _is_upcast(ri_c) and _is_upcast(ci_c) and ri_c is not ci_c and int(ri_c.vmax) + 1 == tr and int(ci_c.vmax) + 1 == tc:
      if ri_c not in tile_base.ranges and ci_c not in tile_base.ranges:
        batch_lanes = _upcast_ranges(tile_base)
        return TTOps.TILE_LOAD, (tr, tc), (*batch_lanes, ri_c, ci_c), tile_base, orig_valid, True
    # Case 2: Whole 1D (1, tc) contiguous row (either tr==1 buffer, or 1 row out of a tr x tc tile!)
    if _is_upcast(ci_c) and int(ci_c.vmax) + 1 == tc:
      row_base = graph_rewrite(tile_base + ri_c * tc, sym)
      if ci_c not in row_base.ranges:
        batch_lanes = _upcast_ranges(row_base)
        return TTOps.ROW_LOAD, (1, tc), (*batch_lanes, ci_c), row_base, orig_valid, True
    # Case 3: Scalar broadcast (0 UPCAST lanes in offset)
    if not _has_upcast(tile_base) and not _has_upcast(ri_c) and not _has_upcast(ci_c):
      elem_off = graph_rewrite(tile_base + ri_c * tc + ci_c, sym)
      return TTOps.SCALAR_LOAD, (1, 1), (), elem_off, orig_valid, True

  # Case 4: General fallback gather (exact physical element offset + full valid mask)
  phys_off = graph_rewrite(tl.view_coords_to_phys((*bcoords, row, col), idx_dtype), sym)
  lanes = _upcast_ranges(phys_off)
  if isinstance(total_valid, UOp):
    lanes = tuple(sorted(set(lanes) | set(_upcast_ranges(total_valid)), key=lambda r: r.arg))
  return TTOps.GATHER_LOAD, (1, 1), lanes, phys_off, total_valid, False

def _store_overshoot_is_padding_only(tl:TileLayout, orig_vcoords:tuple[UOp, ...], orig_valid:UOp|bool,
                                     split_map:dict[UOp, tuple[UOp, UOp, int]], is_row_only:bool) -> bool:
  """True iff every padded lane generated by splitting ranges lands strictly in `tl`'s dedicated storage padding,
  never clobbering any live element of `tl.view_shape`."""
  if not _is_const_true(orig_valid):
    # If there's an existing store gate (e.g. from a shrunk/padded view), don't drop masks
    return False
  *bcoords, row_c, col_c = orig_vcoords
  *_, view_R, view_C = tl.view_shape
  tr, tc = tl.tile
  # Outer batch coords must not contain any padded (non-multiple) split range
  for bc in bcoords:
    for r in bc.ranges:
      if r in split_map and (int(r.vmax) + 1) % split_map[r][2] != 0: return False
  # Col coord: must cover full view_C if padded
  if col_c.op is Ops.RANGE and col_c in split_map:
    L_c = int(col_c.vmax) + 1
    if L_c % split_map[col_c][2] != 0 and L_c != view_C: return False
  elif any(r in split_map and (int(r.vmax) + 1) % split_map[r][2] != 0 for r in col_c.ranges):
    return False
  if is_row_only:
    # For ROW_STORE (e.g. KV-cache row=pos, col=0..view_C), row must not be padded
    if any(r in split_map and (int(r.vmax) + 1) % split_map[r][2] != 0 for r in row_c.ranges): return False
    return True
  # Row coord: must cover full view_R if padded
  if row_c.op is Ops.RANGE and row_c in split_map:
    L_r = int(row_c.vmax) + 1
    if L_r % split_map[row_c][2] != 0 and L_r != view_R: return False
  elif any(r in split_map and (int(r.vmax) + 1) % split_map[r][2] != 0 for r in row_c.ranges):
    return False
  return True

def tt_lower_to_ops(sink:UOp) -> UOp:
  """Run Stages 1 -> 2 -> 3 on a preprocessed logical SINK, returning a pure TTOps UOp SINK."""
  # Stage 1: logical hygiene & contraction matching
  sink = tt_logical_rewrite(sink)
  topo = sink.toposort()

  # Unravel EVERY tiled INDEX into logical view_coords WHILE ranges still have exact logical bounds!
  idx_views: dict[UOp, tuple[TileLayout, tuple[UOp, ...], UOp|bool]] = {}
  idx_indirect: set[UOp] = set()
  for u in topo:
    if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM:
      if any(x.op is Ops.INDEX for x in u.src[1].toposort()):
        idx_indirect.add(u)
      if (tl := u.src[0].arg.tile) is not None:
        idx_views[u] = (tl, view_coords(u.src[1], tl), u.src[1].get_valid())

  # Stage 2: Choose range tile splits -> (tile_rng, lane_rng: UPCAST)
  steps = _choose_range_splits(sink, idx_views)
  next_axis = max((u.axis_id[0] for u in topo if u.op is Ops.RANGE), default=-1) + 1
  split_map: dict[UOp, tuple[UOp, UOp, int]] = {}  # orig_rng -> (outer_tile_rng, inner_lane_rng, step)
  rng_expr_subs: dict[UOp, UOp] = {}
  rng_valid: dict[UOp, UOp] = {}
  for r, step in sorted(steps.items(), key=lambda kv: kv[0].arg):
    L = int(r.vmax) + 1
    n_tiles = ceildiv(L, step)
    outer = UOp.range(n_tiles, next_axis, r.axis_type, dtype=r.dtype); next_axis += 1
    lane = UOp.range(step, next_axis, AxisType.UPCAST, dtype=r.dtype); next_axis += 1
    split_map[r] = (outer, lane, step)
    expr = lane if n_tiles == 1 else (outer * step + lane)
    rng_expr_subs[r] = expr
    if L % step != 0:
      rng_valid[r] = expr < L

  # Stage 3: Rebuild DAG bottom-up with explicit TTOps transfers, masked reductions/matmuls, and typed stores
  read_idxs = {s for u in topo for i, s in enumerate(u.src) if s.op is Ops.INDEX and not (u.op is Ops.STORE and i == 0)}
  memo: dict[UOp, UOp] = {}
  scache: dict[UOp, UOp] = {}

  def split_expr(e:UOp) -> UOp:
    return graph_rewrite(_subst_with_memo(e, rng_expr_subs, scache), sym)

  def pad_valid_for_ranges(rngs) -> UOp|bool:
    conds = [rng_valid[r] for r in rngs if r in rng_valid]
    return _and_all(conds)

  for u in topo:
    if u in rng_expr_subs:
      memo[u] = rng_expr_subs[u]
    elif u.op is Ops.INDEX and u.src[0].op is Ops.PARAM:
      if u not in read_idxs:
        # Pure store destination (never read as a value): handled at Ops.STORE
        memo[u] = u
        continue
      p = u.src[0]
      is_ind = u in idx_indirect
      if u in idx_views:
        tl, orig_vcoords, orig_valid = idx_views[u]
        if is_ind:
          # Substitute already-lowered nested loads inside the index expression!
          new_idx = memo.get(u.src[1], u.src[1])
          new_raw, new_v = new_idx.get_idx(), new_idx.get_valid()
          new_vcoords = tuple(graph_rewrite(c, sym) for c in tl.logical_to_view_coords(new_raw))
          new_orig_v = new_v
        else:
          new_vcoords = tuple(split_expr(c) for c in orig_vcoords)
          new_orig_v = split_expr(orig_valid) if isinstance(orig_valid, UOp) else orig_valid
        pvalid = pad_valid_for_ranges(u.src[1].ranges)
        op, shape, lanes, off, gate, exact = _classify_tiled_access(
          p, tl, new_vcoords, new_orig_v, pvalid, u.src[1].get_idx().dtype, is_ind)
        if exact:
          n_tile = 2 if op is TTOps.TILE_LOAD else (1 if op is TTOps.ROW_LOAD else 0)
          batch_lanes = set(lanes[:-n_tile]) if n_tile else set()
          batch_pvalid = _and_all([rng_valid[r] for r in u.src[1].ranges if r in rng_valid and split_map[r][1] in batch_lanes])
          gate_clauses = list(gate.split_uop(Ops.AND)) if isinstance(gate, UOp) else []
          transfer_clauses = [c for c in gate_clauses if not any(_is_upcast(r) and r not in batch_lanes for r in c.ranges)]
          post_clauses = [c for c in gate_clauses if any(_is_upcast(r) and r not in batch_lanes for r in c.ranges)]
          if isinstance(batch_pvalid, UOp): transfer_clauses.append(batch_pvalid)
          transfer_g = _and_all(transfer_clauses)
          post_g = _and_all(post_clauses)
          ld = UOp.ins(TTLoad(op, p.arg.slot, shape, lanes, tl),
                       (p, off, UOp.const(True, dtypes.bool) if transfer_g is True else transfer_g), p.dtype)
          memo[u] = post_g.where(ld, UOp.const(0, p.dtype)) if isinstance(post_g, UOp) else ld
        else:
          gate_u = UOp.const(True, dtypes.bool) if gate is True else gate
          memo[u] = UOp.ins(TTLoad(op, p.arg.slot, shape, lanes, tl), (p, off, gate_u), p.dtype)
      else:
        # Untiled PARAM (0-D scalar buffer, tile=None)
        new_idx = memo.get(u.src[1], u.src[1])
        raw_i, val_i = new_idx.get_idx(), new_idx.get_valid()
        gate_u = UOp.const(True, dtypes.bool) if val_i is True else val_i
        op = TTOps.SCALAR_LOAD if not _has_upcast(raw_i) else TTOps.GATHER_LOAD
        lanes = () if op is TTOps.SCALAR_LOAD else _upcast_ranges(raw_i)
        memo[u] = UOp.ins(TTLoad(op, p.arg.slot, (1, 1), lanes, None), (p, raw_i, gate_u), p.dtype)

    elif u.op is Ops.CALL and isinstance(mm := u.body.arg.code, TTMatmul):
      orig_lhs, orig_rhs, orig_gate, *orig_k_rngs = u.src[1:]
      lhs, rhs = memo.get(orig_lhs, orig_lhs), memo.get(orig_rhs, orig_rhs)
      gate = memo.get(orig_gate, orig_gate)
      # Mask BOTH lhs and rhs on any padded K range (prevents 0 * NaN = NaN!)
      k_pvalid = pad_valid_for_ranges(orig_k_rngs)
      if isinstance(k_pvalid, UOp):
        lhs = k_pvalid.where(lhs, UOp.const(0, lhs.dtype))
        rhs = k_pvalid.where(rhs, UOp.const(0, rhs.dtype))
      k_outer: list[UOp] = []
      k_lanes: list[UOp] = []
      for r in orig_k_rngs:
        if r in split_map:
          o, l, _ = split_map[r]
          if int(o.vmax) > 0: k_outer.append(o)
          k_lanes.append(l)
        elif r.op is Ops.RANGE:
          k_outer.append(r)
      k_lane = k_lanes[0] if k_lanes else None
      # Identify output M and N lanes from lhs / rhs
      lhs_lanes = set(_upcast_ranges(lhs)) - set(k_lanes)
      rhs_lanes = set(_upcast_ranges(rhs)) - set(k_lanes)
      m_only = sorted(lhs_lanes - rhs_lanes, key=lambda r: r.arg)
      n_only = sorted(rhs_lanes - lhs_lanes, key=lambda r: r.arg)
      m_lane = m_only[0] if len(m_only) == 1 else None
      n_lane = n_only[0] if len(n_only) == 1 else None
      mm_u = UOp.ins(TTMatmul(k_lane, m_lane, n_lane, mm.k_size), (lhs, rhs, gate, *k_outer), u.dtype)
      if len(k_lanes) > 1:
        mm_u = UOp.ins(TTReduce(Ops.ADD, tuple(k_lanes[1:])), (mm_u,), u.dtype)
      memo[u] = mm_u

    elif u.op is Ops.REDUCE:
      val = memo.get(u.src[0], u.src[0])
      # Mask padded reduce axes to identity_element(op, dtype)
      r_pvalid = pad_valid_for_ranges(u.src[1:])
      if isinstance(r_pvalid, UOp):
        val = r_pvalid.where(val, UOp.const(identity_element(u.arg[0], val.dtype), val.dtype))
      outer_r: list[UOp] = []
      lane_r: list[UOp] = []
      for r in u.src[1:]:
        if r in split_map:
          o, l, _ = split_map[r]
          if int(o.vmax) > 0: outer_r.append(o)
          lane_r.append(l)
        elif r.op is Ops.RANGE:
          outer_r.append(r)
      memo[u] = UOp.ins(TTReduce(u.arg[0], tuple(lane_r)), (val, *outer_r), u.dtype)

    elif u.op is Ops.STORE:
      dst_idx, val = u.src[0], memo.get(u.src[1], u.src[1])
      p = dst_idx.src[0]
      if dst_idx in idx_views:
        tl, orig_vcoords, orig_valid = idx_views[dst_idx]
        new_vcoords = tuple(split_expr(c) for c in orig_vcoords)
        new_orig_v = split_expr(orig_valid) if isinstance(orig_valid, UOp) else orig_valid
        # Store validity includes ALL split ranges in the store's index (and any in val/END)
        pvalid = pad_valid_for_ranges(dst_idx.src[1].ranges)
        ld_op, shape, lanes, off, gate, exact = _classify_tiled_access(
          p, tl, new_vcoords, new_orig_v, pvalid, dst_idx.src[1].get_idx().dtype, dst_idx in idx_indirect)
        if ld_op is TTOps.TILE_LOAD and len(lanes) == 2:
          safe_unmasked = _store_overshoot_is_padding_only(tl, orig_vcoords, orig_valid, split_map, is_row_only=False)
          if safe_unmasked:
            st_op, st_gate = TTOps.TILE_STORE, UOp.const(True, dtypes.bool)
          else:
            st_op = TTOps.RMW_STORE
            tot_v = new_orig_v if pvalid is True else (pvalid if new_orig_v is True else (new_orig_v & pvalid))
            st_gate = UOp.const(True, dtypes.bool) if tot_v is True else tot_v
        elif ld_op is TTOps.ROW_LOAD and len(lanes) == 1:
          safe_unmasked = _store_overshoot_is_padding_only(tl, orig_vcoords, orig_valid, split_map, is_row_only=True)
          if safe_unmasked:
            st_op, st_gate = TTOps.ROW_STORE, UOp.const(True, dtypes.bool)
          else:
            st_op = TTOps.SCATTER_STORE
            off = graph_rewrite(tl.view_coords_to_phys(new_vcoords, dst_idx.src[1].get_idx().dtype), sym)
            tot_v = new_orig_v if pvalid is True else (pvalid if new_orig_v is True else (new_orig_v & pvalid))
            st_gate = UOp.const(True, dtypes.bool) if tot_v is True else tot_v
        elif ld_op is TTOps.SCALAR_LOAD:
          st_op = TTOps.SCALAR_STORE
          tot_v = new_orig_v if pvalid is True else (pvalid if new_orig_v is True else (new_orig_v & pvalid))
          st_gate = UOp.const(True, dtypes.bool) if tot_v is True else tot_v
        else:
          st_op = TTOps.SCATTER_STORE
          off = graph_rewrite(tl.view_coords_to_phys(new_vcoords, dst_idx.src[1].get_idx().dtype), sym)
          tot_v = new_orig_v if pvalid is True else (pvalid if new_orig_v is True else (new_orig_v & pvalid))
          st_gate = UOp.const(True, dtypes.bool) if tot_v is True else tot_v
        memo[u] = UOp.ins(TTStore(st_op, p.arg.slot, shape, lanes, tl), (p, off, val, st_gate), dtypes.void)
      else:
        # Untiled 0-D scalar store
        new_idx = memo.get(dst_idx.src[1], dst_idx.src[1])
        raw_i, val_i = new_idx.get_idx(), new_idx.get_valid()
        st_gate = UOp.const(True, dtypes.bool) if val_i is True else val_i
        st_op = TTOps.SCALAR_STORE if not _has_upcast(raw_i) else TTOps.SCATTER_STORE
        lanes = () if st_op is TTOps.SCALAR_STORE else _upcast_ranges(raw_i)
        memo[u] = UOp.ins(TTStore(st_op, p.arg.slot, (1, 1), lanes, None), (p, raw_i, val, st_gate), dtypes.void)

    elif u.op is Ops.END:
      body = memo.get(u.src[0], u.src[0])
      end_rngs: list[UOp] = []
      for r in u.src[1:]:
        if r in split_map:
          o, _, _ = split_map[r]
          if int(o.vmax) > 0: end_rngs.append(o)
        elif r.op is Ops.RANGE:
          end_rngs.append(r)
      memo[u] = body.end(*end_rngs) if end_rngs else body

    elif u.src:
      ns = tuple(memo.get(s, s) for s in u.src)
      memo[u] = u.replace(src=ns) if ns != u.src else u
    else:
      memo[u] = u

  return memo[sink]

def tt_plan_stats(tt_sink:UOp) -> dict[str, int]:
  """Summarize transfer & compute op counts in a Stage-3 TTOps SINK (basis for cost model / diagnostics)."""
  counts: dict[str, int] = {}
  for u in tt_sink.toposort():
    if u.op is Ops.CALL and u.body.op is Ops.NATIVE:
      code = u.body.arg.code
      if isinstance(code, (TTLoad, TTStore)):
        k = code.op.name
      elif isinstance(code, TTMatmul):
        k = "MATMUL"
      elif isinstance(code, TTReduce):
        k = f"REDUCE_{code.reduce_op.name}"
      else: continue
      counts[k] = counts.get(k, 0) + 1
  return counts
