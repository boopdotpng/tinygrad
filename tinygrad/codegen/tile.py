"""First-class 2D tiled storage layout on `ParamArg` + post-rangeify kernel layout lowering (Blackhole / TPU style).

Layout belongs to buffers (`ParamArg.tile: TileLayout | None`), while the tensor graph, scheduling, and rangeify
operate purely on logical shapes (identical to CPU/GPU):
  - Every tiled buffer has logical shape `logical_shape` and physical storage shape `(*B, rt, ct, r, tc)` where
    `r = 1` for 1D vectors, `keepdim=True` reduction outputs, and `H == 1` decode rows, else `r = tr`.
  - Buffer allocation (`new_buffer`, `bufferize_buf`, `memory_plan_rewrite`) allocates `layout.phys_numel()` elements.
  - Cross-device copies between different tile layouts stage a 1-kernel tilize/untilize on the compute-capable host so
    the cross-device transfer is always a raw contiguous DMA of `phys_numel()` bytes.
  - After rangeify, `apply_tile_layout(sink)` unravels each tiled `PARAM`'s logical index into `view_shape` coords,
    pads tiled row/col/reduce ranges (dropping `LOAD`/`STORE` gates ONLY on dedicated storage-padding lanes, never on
    partial-slice writes), and lowers every tiled `INDEX` to its physical tile offset.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import all_int, ceildiv, prod, strides_for_shape
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UOp, UPat, graph_rewrite, identity_element, sint
from tinygrad.uop.symbolic import sym

@dataclass(frozen=True, order=True)
class TileLayout:
  logical_shape: tuple[int, ...]
  view_shape: tuple[int, ...]          # (*B, R, C) with prod(view_shape) == prod(logical_shape)
  tile: tuple[int, int]                # (r, tc) with r in {1, tr}
  perm: tuple[int, ...] = ()           # optional dim permute before reshaping to view_shape (empty = identity)

  @property
  def padded_view(self) -> tuple[int, ...]:
    *b, h, w = self.view_shape
    r, tc = self.tile
    return (*b, ceildiv(h, r) * r, ceildiv(w, tc) * tc)

  @property
  def phys_shape(self) -> tuple[int, ...]:
    *b, h, w = self.view_shape
    r, tc = self.tile
    return (*b, ceildiv(h, r), ceildiv(w, tc), r, tc)

  @property
  def logical_numel(self) -> int: return prod(self.logical_shape)

  @property
  def phys_numel(self) -> int: return prod(self.phys_shape)

  def logical_to_view_coords(self, flat:UOp) -> tuple[UOp, ...]:
    """Unravel a logical flat index into `(*B, row, col)` coordinates of `self.view_shape`."""
    if self.perm:
      lcoords = _unravel(flat, self.logical_shape)
      pcoords = tuple(lcoords[i] for i in self.perm)
      pshape = tuple(self.logical_shape[i] for i in self.perm)
      flat = _ravel(pcoords, pshape, flat.dtype)
    return _unravel(flat, self.view_shape)

  def view_coords_to_phys(self, vcoords:tuple[UOp, ...], dtype) -> UOp:
    """Map `(*B, row, col)` coordinates of `self.view_shape` into a physical flat index in `[0, phys_numel)`."""
    *bcoords, row, col = vcoords
    r, tc = self.tile
    rt_c = row if r == 1 else row // r
    ri_c = row.const_like(0) if r == 1 else row % r
    ct_c = col // tc
    ci_c = col % tc
    return _ravel((*bcoords, rt_c, ct_c, ri_c, ci_c), self.phys_shape, dtype)

def _unravel(flat:UOp, shape:tuple[int, ...]) -> tuple[UOp, ...]:
  if not shape: return ()
  coords: list[UOp] = []
  rem = flat
  first_nz = next((i for i, d in enumerate(shape) if d != 1), -1)
  for i in range(len(shape) - 1, -1, -1):
    d = shape[i]
    if d == 1: coords.append(flat.const_like(0))
    elif i == first_nz: coords.append(rem)
    else:
      coords.append(rem % d)
      rem = rem // d
  coords.reverse()
  return tuple(coords)

def _ravel(coords:tuple[UOp, ...], shape:tuple[int, ...], dtype) -> UOp:
  strides = strides_for_shape(shape)
  terms = [c * s if s != 1 else c for c, s, d in zip(coords, strides, shape) if d != 1]
  if not terms: return UOp.const(0, dtype)
  out = terms[0]
  for t in terms[1:]: out = out + t
  return out

def dev_tile_shape(dev:str|tuple[str, ...]|None) -> tuple[int, int]|None:
  if dev is None: return None
  d = dev[0] if isinstance(dev, tuple) else dev
  if not isinstance(d, str): return None
  from tinygrad.device import Device
  return Device.get_class(d).tile_shape

def channels_last_tile_layout(shape:tuple[sint, ...], ts:tuple[int, int]) -> TileLayout|None:
  """Spatial / channels-last TileLayout permuting `(B, C, *sp)` -> `(*sp, B, C)` (or `(1, Cout, Cin, *sp)` ->
  `(*sp, Cout, Cin)`, or `(Cout, Cin<tc, *small_sp)` -> `(*small_sp, Cin, Cout)`), then widening `R` leftwards."""
  if not shape or not all_int(shape) or 0 in shape: return None
  ishape = tuple(int(x) for x in shape)
  tr, tc = ts
  # Leading size-1 group dim (e.g. dW `(1, Cout, Cin, kh, kw)`)
  if len(ishape) >= 4 and ishape[0] == 1 and ishape[1] >= tc and ishape[2] >= tc:
    sp = ishape[3:]
    perm = (0, *range(3, len(ishape)), 1, 2)
    s, c = [d for d in (*sp, ishape[1]) if d != 1], ishape[2]
  elif len(ishape) >= 3 and ishape[1] >= tc:
    b, c, sp = ishape[0], ishape[1], ishape[2:]
    perm = (*range(2, len(ishape)), 0, 1)
    s = [d for d in (*sp, b) if d != 1]
  elif len(ishape) >= 3 and ishape[0] >= tc and ishape[1] < tc and all(d < tc for d in ishape[2:]):
    # Conv weight with small Cin (e.g. `(32, 1, 5, 5)` or `(32, 3, 3, 3)`): put Cout in columns
    cout, cin, sp = ishape[0], ishape[1], ishape[2:]
    perm = (*range(2, len(ishape)), 1, 0)
    if cin == 1: return TileLayout(ishape, (*sp, 1, cout), (1, tc), perm=perm)
    s, c = [d for d in (*sp, cin) if d != 1], cout
  else:
    return None
  if not s: return TileLayout(ishape, (1, c), (1, tc), perm=perm)
  h = s.pop()
  while h < tr and s: h *= s.pop()
  return TileLayout(ishape, (*s, h, c), (1 if h == 1 else tr, tc), perm=perm)

def default_tile_layout(shape:tuple[sint, ...], ts:tuple[int, int]) -> TileLayout|None:
  """Minimal byte-efficient storage layout for a concrete non-empty tensor shape, or None if untiled."""
  if not shape or not all_int(shape) or 0 in shape: return None
  ishape = tuple(int(x) for x in shape)
  tr, tc = ts
  # 1. Pure 1D / single-axis vector -> flat 1x16 rows (at most tc-1 elements padded)
  if prod(ishape) == max(ishape):
    return TileLayout(ishape, (1, prod(ishape)), (1, tc))
  # 2. Strip layout-irrelevant size-1 dims (groups=1, trailing 1s), preserving decode shape[-2]==1
  had_t1 = (ishape[-1] == 1)
  s = ishape
  while len(s) > 1 and s[-1] == 1: s = s[:-1]
  if prod(s) == max(s):
    return TileLayout(ishape, (1, prod(s)), (1, tc))
  if had_t1 and s[-1] >= tc:
    # keepdim=True reductions like (4, 77, 1) -> (*B, 1, C) with r=1 (zero batch bloat)
    return TileLayout(ishape, (*s[:-1], 1, s[-1]), (1, tc))
  if s[-1] >= tc and s[-2] == 1:
    s = (*(d for d in s[:-2] if d != 1), 1, s[-1])
  else:
    s = tuple(d for d in s if d != 1)
  # 3. Partition s into (*B, R, C):
  #    - Full-width last dim (>=tc): C = s[-1]; keep R = s[-2] if ==1 or >=tr (never straddles BMM/attn),
  #      only widen R leftwards if 1 < s[-2] < tr (avoids 2x-8x bloat on KV caches & SWA).
  #    - Narrow last dim (<tc): prefer channels-last `(*sp, B, C)` when all trailing spatial dims are <tc
  #      (conv weights, dW, small-spatial conv activations), else pick trailing C minimizing phys_numel.
  def make(k:int) -> TileLayout:
    c, j = prod(s[k:]), k - 1
    h = s[j]
    if h > 1:
      while h < tr and j > 0: j -= 1; h *= s[j]
    return TileLayout(ishape, (*s[:j], h, c), (1 if h == 1 else tr, tc))
  if s[-1] >= tc: return make(len(s) - 1)
  best = min((make(k) for k in range(1, len(s))), key=lambda l: (l.phys_numel, -len(l.view_shape)))
  sp_start = 3 if (len(ishape) >= 4 and ishape[0] == 1 and ishape[1] >= tc and ishape[2] >= tc) else 2
  if len(ishape) >= 3 and all(d < tc for d in ishape[sp_start:]):
    if (cl := channels_last_tile_layout(ishape, ts)) is not None and cl.phys_numel <= best.phys_numel * 1.15:
      return cl
  return best

def choose_tile_layout(shape:tuple[sint, ...], dev:str|tuple[str, ...]|None) -> TileLayout|None:
  if (ts := dev_tile_shape(dev)) is None: return None
  return default_tile_layout(shape, ts)

def tiled_dims(shape:tuple[sint, ...], ts:tuple[int, int]) -> tuple[tuple[int, ...], tuple[int, ...]]|None:
  """Compatibility helper returning `(padded_view, phys_shape)` for `default_tile_layout(shape, ts)`."""
  if (tl := default_tile_layout(shape, ts)) is None: return None
  return tl.padded_view, tl.phys_shape

def _can_compute(dev:str|tuple[str, ...]|None) -> bool:
  if not isinstance(dev, str): return False
  from tinygrad.device import Device
  return bool(Device.get_class(dev).renderers)

def assign_spatial_layouts(tsink:UOp) -> UOp:
  """Pre-split graph pass: assign channels-last `TileLayout.perm` to intermediate spatial `Ops.ALLOC`s
  (Conv1d/2d/Transpose, MaxPool/AvgPool, BatchNorm/InstanceNorm/LayerNorm2d and their elementwise/backward DAGs)."""
  topo = tsink.toposort()
  tiled_allocs = {u for u in topo if u.op is Ops.ALLOC and getattr(u.arg, "tile", None) is not None}
  if not tiled_allocs: return tsink

  # Never change layout of ALLOCs involved in cross-device copies or passed directly to nested CALLs
  protected: set[UOp] = set()
  stores: list[UOp] = []
  for u in topo:
    if u.op is Ops.CALL:
      for s in u.src[1:]:
        b = s.buf_uop
        if b in tiled_allocs: protected.add(b)
    elif u.op is Ops.STORE:
      stores.append(u)

  store_info: list[tuple[UOp, list[tuple[UOp, UOp]], list[UOp]]] = []
  for st in stores:
    dst = st.src[0].buf_uop
    idxs: list[tuple[UOp, UOp]] = []
    reds: list[UOp] = []
    def _gate(x:UOp) -> bool:
      if x.op is Ops.INDEX:
        b = x.buf_uop
        if b.op in GroupOp.Defines or b.op is Ops.EXTERN: idxs.append((b, x))
      if x.op is Ops.AFTER: return False
      if x.op is Ops.REDUCE: reds.append(x)
      return True
    st.src[1].toposort(gate=_gate)
    # Cross-device copy protection
    if any(b.device != dst.device for b, _ in idxs):
      if dst in tiled_allocs: protected.add(dst)
      for b, _ in idxs:
        if b in tiled_allocs: protected.add(b)
    store_info.append((dst, idxs, reds))

  spatial: set[UOp] = set()
  # Seed 1 & 2: sliding-window spatial access (Conv / Pool fwd & bwd) and 4D channel-preserving reductions (BatchNorm / IN / LN2d)
  for dst, idxs, reds in store_info:
    if not reds: continue
    red_rngs = {r for red in reds for r in red.src[1:] if r.op is Ops.RANGE}
    if not red_rngs: continue
    dst_tl = getattr(dst.arg, "tile", None)
    found_slide = False
    for b, idx_u in idxs:
      btl = getattr(b.arg, "tile", None)
      if btl is None or len(btl.logical_shape) < 3: continue
      sh = btl.logical_shape
      raw = idx_u.src[1].get_idx() if len(idx_u.src) == 2 else None
      if raw is None: continue
      lcoords = tuple(graph_rewrite(c, sym) for c in _unravel(raw, sh))
      # Criterion A: any spatial dim (d >= 2) mixes a reduce range and a non-reduce range (oh+kh, stride*oh+kh, etc.)
      if any((set(c.ranges) & red_rngs) and (set(c.ranges) - red_rngs) for c in lcoords[2:]):
        found_slide = True
        if b in tiled_allocs and b not in protected: spatial.add(b)
      # Criterion B: 4D reduction over both spatial dims H and W while preserving channel dim 1 (BatchNorm / IN / LN2d)
      elif len(sh) == 4 and b in tiled_allocs and b not in protected:
        c1_r, c2_r, c3_r = set(lcoords[1].ranges), set(lcoords[2].ranges), set(lcoords[3].ranges)
        if not (c1_r & red_rngs) and (c2_r & red_rngs) and (c3_r & red_rngs):
          spatial.add(b)
    if found_slide and dst in tiled_allocs and dst not in protected and dst_tl is not None and len(dst_tl.logical_shape) >= 3:
      spatial.add(dst)

  # Seed 3 + fixpoint propagation across matching-shape elementwise / norm / residual / backward STOREs
  changed = True
  while changed:
    changed = False
    for dst, idxs, _ in store_info:
      dst_tl = getattr(dst.arg, "tile", None)
      if dst_tl is None or len(dst_tl.logical_shape) < 3: continue
      dsh = dst_tl.logical_shape
      dst_is_sp = (dst in spatial) or bool(dst_tl.perm)
      for b, _ in idxs:
        btl = getattr(b.arg, "tile", None)
        if btl is None or btl.logical_shape != dsh: continue
        b_is_sp = (b in spatial) or bool(btl.perm)
        if b_is_sp and not dst_is_sp and dst in tiled_allocs and dst not in protected:
          spatial.add(dst); dst_is_sp = True; changed = True
        elif dst_is_sp and not b_is_sp and b in tiled_allocs and b not in protected:
          spatial.add(b); changed = True

  if not spatial: return tsink
  subs: dict[UOp, UOp] = {}
  for alloc in spatial:
    old_tl: TileLayout = alloc.arg.tile
    if old_tl.perm or (ts := dev_tile_shape(alloc.device)) is None: continue
    cl = channels_last_tile_layout(old_tl.logical_shape, ts)
    if cl is not None and cl.phys_numel <= old_tl.phys_numel * 1.15:
      subs[alloc] = alloc.replace(arg=replace(alloc.arg, tile=cl))
  return tsink.substitute(subs, walk=True) if subs else tsink

# **** post-rangeify kernel layout lowering ****

_UNSAFE_PAD_ALU = {Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD}

def _merge_view_ranges(sink:UOp, tiled_idxs:list[tuple[UOp, TileLayout]]) -> UOp:
  """If a merged dim of a tiled buffer's `view_shape` is indexed as a pure linear chain `r0*d1 + r1` (or more)
  and those ranges NEVER appear separately anywhere else in the kernel, collapse them into one range so padding
  and tile-splitting apply directly without div/mod."""
  topo = sink.toposort()
  # Map each range to its parent UOps in the DAG (excluding END)
  parents: dict[UOp, list[UOp]] = {}
  reduce_of: dict[UOp, UOp|None] = {}
  for u in topo:
    if u.op is Ops.REDUCE:
      for r in u.src[1:]:
        if r.op is Ops.RANGE: reduce_of[r] = u
    if u.op is Ops.END: continue
    for s in u.src:
      parents.setdefault(s, []).append(u)

  # Find candidate linear expressions from unraveled view coords (only when flat index is a clean chain of ranges)
  def extract_chain(u:UOp) -> list[UOp]|None:
    """Extract `[r0, r1, ...]` if `u` is `((r0*s1 + r1)*s2 + r2)...` with exact range sizes."""
    terms = list(u.split_uop(Ops.ADD))
    if len(terms) < 2: return None
    pairs: list[tuple[int, UOp]] = []
    for t in terms:
      if t.op is Ops.RANGE and t.src[0].op is Ops.CONST: pairs.append((1, t))
      elif t.op is Ops.MUL and len(t.src) == 2:
        a, b = t.src
        if a.op is Ops.RANGE and a.src[0].op is Ops.CONST and b.op is Ops.CONST: pairs.append((int(b.arg), a))
        elif b.op is Ops.RANGE and b.src[0].op is Ops.CONST and a.op is Ops.CONST: pairs.append((int(a.arg), b))
        else: return None
      else: return None
    pairs.sort(key=lambda x: x[0])
    stride = 1
    chain: list[UOp] = []
    for st, r in pairs:
      if st != stride: return None
      chain.append(r)
      stride *= int(r.vmax) + 1
    chain.reverse()  # outermost first
    return chain

  used_rngs: set[UOp] = set()
  merges: list[tuple[list[UOp], UOp]] = []
  next_axis = max((r.axis_id[0] for r in topo if r.op is Ops.RANGE), default=-1) + 1
  for idx_uop, tl in tiled_idxs:
    raw = idx_uop.src[1].get_idx()
    for vc in tl.logical_to_view_coords(raw):
      vc_s = graph_rewrite(vc, sym)
      if (chain := extract_chain(vc_s)) is None: continue
      if any(r in used_rngs for r in chain): continue
      # All ranges in chain must have the same axis_type and belong to the same REDUCE (or none)
      if len({(r.axis_type, reduce_of.get(r)) for r in chain}) != 1: continue
      # Check that EVERY occurrence of every range in chain (outside END/REDUCE) is inside a linear expr matching chain!
      # Simple sound check: rebuild the exact linear expr and verify substituting chain -> new_r leaves no old range.
      total = prod(int(r.vmax) + 1 for r in chain)
      new_r = UOp.range(total, next_axis, chain[0].axis_type, dtype=chain[0].dtype)
      # Build unraveled expressions for each old range in terms of new_r
      unr = _unravel(new_r, tuple(int(r.vmax) + 1 for r in chain))
      # Only merge if EVERY index in the kernel that uses any range in chain simplifies to no DIV/MOD on new_r!
      subs = dict(zip(chain, unr))
      ok = True
      for u in topo:
        if u.op is Ops.INDEX and any(r in u.src[1].ranges for r in chain):
          tl_u = u.src[0].arg.tile if u.src[0].op is Ops.PARAM else None
          if tl_u is not None:
            raw_u, val_u = u.src[1].get_idx(), u.src[1].get_valid()
            exprs = list(tl_u.logical_to_view_coords(raw_u)) + ([val_u] if isinstance(val_u, UOp) else [])
          else:
            exprs = [u.src[1]]
          for e in exprs:
            test = graph_rewrite(e.substitute(subs), sym)
            if any(x.op in _UNSAFE_PAD_ALU and new_r in x.ranges for x in test.toposort()):
              ok = False; break
          if not ok: break
        elif u.op not in (Ops.INDEX, Ops.END, Ops.REDUCE, Ops.STORE, Ops.LOAD, Ops.AFTER, Ops.SINK) and any(r in u.src for r in chain):
          # Don't merge ranges used directly as value data (e.g. arange) unless they simplify cleanly
          if not all(p.op in (Ops.ADD, Ops.MUL, Ops.INDEX, Ops.WHERE, Ops.CMPLT, Ops.END, Ops.REDUCE) for p in parents.get(u, [])):
            ok = False; break
      if not ok: continue
      next_axis += 1
      used_rngs.update(chain)
      merges.append((chain, new_r))

  if not merges: return sink
  subs_all: dict[UOp, UOp] = {}
  end_subs: dict[UOp, UOp] = {}
  for chain, new_r in merges:
    unr = _unravel(new_r, tuple(int(r.vmax) + 1 for r in chain))
    for r, expr in zip(chain, unr): subs_all[r] = expr
    # In END / REDUCE range lists, replace the chain ranges with [new_r]
    for r in chain: end_subs[r] = new_r
  def rewrite_sink(u:UOp) -> UOp|None:
    if u.op in (Ops.END, Ops.REDUCE):
      new_rngs, seen = [], set()
      changed = False
      for r in u.src[1:]:
        nr = end_subs.get(r, r)
        if nr is not r: changed = True
        if nr not in seen: new_rngs.append(nr); seen.add(nr)
      if changed: return u.replace(src=(u.src[0], *new_rngs))
    return None
  # First substitute values inside non-range slots, then update END/REDUCE range lists
  # Do it in one clean bottom-up walk
  memo: dict[UOp, UOp] = {}
  for u in topo:
    if u in subs_all:
      memo[u] = subs_all[u]
    elif u.op in (Ops.END, Ops.REDUCE):
      ns0 = memo.get(u.src[0], u.src[0])
      new_rngs, seen = [], set()
      for r in u.src[1:]:
        nr = end_subs.get(r, memo.get(r, r))
        if nr not in seen: new_rngs.append(nr); seen.add(nr)
      memo[u] = u.replace(src=(ns0, *new_rngs))
    elif u.src:
      ns = tuple(memo.get(s, s) for s in u.src)
      memo[u] = u.replace(src=ns) if ns != u.src else u
    else:
      memo[u] = u
  return graph_rewrite(memo[sink], sym)

def apply_tile_layout(sink:UOp, pad:bool=True) -> UOp:
  """Post-rangeify pass: lower `ParamArg.tile` on all global `PARAM`s in `sink` to physical tile indexing,
  padding tiled row/col/reduce ranges cleanly without tensor-graph `pad_undef` or `untile` movement ops."""
  topo = sink.toposort()
  tiled_params = [u for u in topo if u.op is Ops.PARAM and u.arg.tile is not None]
  if not tiled_params: return sink

  # 0. Collect tiled INDEXes and optionally collapse pure merged-view range chains (e.g. H*W=14*14 -> 196)
  tiled_idxs = [(u, u.src[0].arg.tile) for u in topo if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and u.src[0].arg.tile is not None]
  if pad and tiled_idxs:
    sink = _merge_view_ranges(sink, tiled_idxs)
    topo = sink.toposort()

  # 1. Unravel EVERY tiled INDEX into simplified `view_shape` coordinates WHILE ranges still have exact logical bounds!
  #    This guarantees padding a range later NEVER overflows an inner dim into an outer batch/row dim.
  st_idx_set = {u.src[0] for u in topo if u.op is Ops.STORE and u.src[0].op is Ops.INDEX}
  idx_meta: dict[UOp, tuple[TileLayout, tuple[UOp, ...], UOp|bool]] = {}
  for u in topo:
    if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and (tl := u.src[0].arg.tile) is not None:
      raw, valid = u.src[1].get_idx(), u.src[1].get_valid()
      vcoords = tuple(graph_rewrite(c, sym) for c in tl.logical_to_view_coords(raw))
      idx_meta[u] = (tl, vcoords, valid)

  # 2. Decide which ranges to pad to tile multiples (when pad=True)
  pad_map: dict[UOp, tuple[UOp, int]] = {}  # old_rng -> (new_rng, old_size)
  reduce_rngs = {r for u in topo if u.op is Ops.REDUCE for r in u.src[1:] if r.op is Ops.RANGE}
  backedge_rngs = {r for u in topo if u.op is Ops.BACKEDGE for r in u.ranges}
  # Check if any value computation (outside INDEX addressing) uses unsafe int div/mod
  idx_subtree: set[UOp] = set()
  for u in topo:
    if u.op is Ops.INDEX: idx_subtree.update(u.src[1].toposort())
  has_unsafe_val_op = any(u.op in _UNSAFE_PAD_ALU and u not in idx_subtree for u in topo)

  if pad:
    # Gather candidate (rng, step) pairs from tiled INDEX row/col coords
    cand_steps: dict[UOp, int] = {}
    for u, (tl, vcoords, _) in idx_meta.items():
      r_step, c_step = tl.tile
      row_c, col_c = vcoords[-2], vcoords[-1]
      if row_c.op is Ops.RANGE and row_c.src[0].op is Ops.CONST and r_step > 1:
        L = int(row_c.vmax) + 1
        if L > 1 and L % r_step != 0: cand_steps.setdefault(row_c, r_step)
      if col_c.op is Ops.RANGE and col_c.src[0].op is Ops.CONST and c_step > 1:
        L = int(col_c.vmax) + 1
        if L > 1 and L % c_step != 0: cand_steps.setdefault(col_c, c_step)

    stores = [u for u in topo if u.op is Ops.STORE]
    for rng, step in cand_steps.items():
      if rng in backedge_rngs: continue
      L = int(rng.vmax) + 1
      L_pad = ceildiv(L, step) * step
      if rng in reduce_rngs:
        pad_map[rng] = (rng.replace(src=(rng.src[0].const_like(L_pad),)), L)
      else:
        # Non-reduce range: pad ONLY if every STORE touching rng is strictly storage-padding-only!
        # (Protects partial slice assigns like buf[:10, :20].assign(zeros) from ever clobbering live lanes.)
        rng_stores = [st for st in stores if rng in st.ranges]
        if not rng_stores: continue
        safe = True
        for st in rng_stores:
          idx_u = st.src[0]
          if idx_u not in idx_meta: safe = False; break
          tl, vcoords, _ = idx_meta[idx_u]
          *bcoords, row_c, col_c = vcoords
          *_, view_R, view_C = tl.view_shape
          r_step, c_step = tl.tile
          if any(rng in bc.ranges for bc in bcoords): safe = False; break
          in_row, in_col = (rng in row_c.ranges), (rng in col_c.ranges)
          if in_row and in_col: safe = False; break
          if in_row and not (row_c is rng and L == view_R and step == r_step): safe = False; break
          if in_col and not (col_c is rng and L == view_C and step == c_step): safe = False; break
          if not in_row and not in_col: safe = False; break
        if safe:
          pad_map[rng] = (rng.replace(src=(rng.src[0].const_like(L_pad),)), L)

  # 3. Build physical PARAMs (size = phys_numel, tile = None) and lower every INDEX + padded range
  phys_params: dict[UOp, UOp] = {}
  for p in tiled_params:
    tl: TileLayout = p.arg.tile
    phys_params[p] = UOp.param(p.arg.slot, p.dtype, tl.phys_numel, device=p.device, name=p.arg.name,
                               addrspace=p.arg.addrspace, volatile=p.arg.volatile)

  rng_subs = {old: new for old, (new, _) in pad_map.items()}
  valid_for = {old: (new < L) for old, (new, L) in pad_map.items()}

  def _idx_needs_gate(idx_u:UOp, old_rng:UOp) -> bool:
    """Return True if padding `old_rng` -> `new_rng` could read/write out-of-bounds or trigger unsafe int div/mod."""
    if idx_u in st_idx_set: return False  # stores were already verified storage-padding-only (or old_rng wasn't padded)
    if has_unsafe_val_op: return True
    if idx_u not in idx_meta: return True
    tl, vcoords, _ = idx_meta[idx_u]
    # Check that substituting old_rng -> new_rng keeps every view coord strictly inside padded_view bounds!
    pview = tl.padded_view
    for vc, bound in zip(vcoords, pview):
      if old_rng not in vc.ranges: continue
      vc_pad = graph_rewrite(vc.substitute(rng_subs), sym)
      if not isinstance(vc_pad.vmin, int) or not isinstance(vc_pad.vmax, int): return True
      if vc_pad.vmin < 0 or vc_pad.vmax >= bound: return True
    return False

  def _subst_memo(expr:UOp, cache:dict[UOp, UOp]) -> UOp:
    if expr in memo: return memo[expr]
    if expr in cache: return cache[expr]
    if not expr.src: return expr
    ns = tuple(_subst_memo(s, cache) for s in expr.src)
    res = expr.replace(src=ns) if ns != expr.src else expr
    cache[expr] = res
    return res

  # Rebuild DAG bottom-up
  memo: dict[UOp, UOp] = {}
  scache: dict[UOp, UOp] = {}
  for u in topo:
    if u in rng_subs:
      memo[u] = rng_subs[u]
    elif u in phys_params:
      memo[u] = phys_params[u]
    elif u.op is Ops.INDEX and u.src[0].op is Ops.PARAM:
      p = u.src[0]
      new_p = memo.get(p, p)
      if u in idx_meta:
        tl, vcoords, orig_valid = idx_meta[u]
        new_vcoords = tuple(_subst_memo(c, scache) for c in vcoords)
        phys_idx = tl.view_coords_to_phys(new_vcoords, u.src[1].get_idx().dtype)
        # Re-apply original valid + any safety gates required for padded ranges
        v: UOp|bool = _subst_memo(orig_valid, scache) if isinstance(orig_valid, UOp) else orig_valid
        for old_r in pad_map:
          if old_r in u.src[1].ranges and _idx_needs_gate(u, old_r):
            g = valid_for[old_r]
            v = g if v is True else (v & g)
        if isinstance(v, UOp): phys_idx = phys_idx.valid(v)
        memo[u] = new_p.index(phys_idx)
      else:
        # Untiled PARAM (e.g. cross-device tilize/untilize host buffer): substitute ranges and gate if padded!
        new_idx = memo.get(u.src[1], u.src[1])
        v_list = [valid_for[old_r] for old_r in pad_map if old_r in u.src[1].ranges]
        if v_list:
          g = v_list[0]
          for x in v_list[1:]: g = g & x
          raw_i, old_v = new_idx.get_idx(), new_idx.get_valid()
          new_idx = raw_i.valid(g if old_v is True else (old_v & g))
        memo[u] = new_p.index(new_idx)
    elif u.op is Ops.REDUCE:
      new_src = memo.get(u.src[0], u.src[0])
      new_rngs = tuple(memo.get(r, r) for r in u.src[1:])
      # Mask padded reduce axes right before REDUCE
      red_gates = [valid_for[r] for r in u.src[1:] if r in pad_map]
      if red_gates:
        g = red_gates[0]
        for x in red_gates[1:]: g = g & x
        op = u.arg[0]
        if op is Ops.ADD and new_src.op is Ops.MUL:
          # Contraction (sum of product): mask BOTH operands with 0 so 0 * NaN cannot produce NaN
          a, b = new_src.src
          new_src = g.where(a, UOp.const(0, a.dtype)) * g.where(b, UOp.const(0, b.dtype))
        else:
          new_src = g.where(new_src, UOp.const(identity_element(op, new_src.dtype), new_src.dtype))
      memo[u] = u.replace(src=(new_src, *new_rngs))
    elif u.src:
      ns = tuple(memo.get(s, s) for s in u.src)
      memo[u] = u.replace(src=ns) if ns != u.src else u
    else:
      memo[u] = u

  return graph_rewrite(memo[sink], sym, name="tile layout sym")
