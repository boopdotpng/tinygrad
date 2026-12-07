"""First-class 2D tiled storage layout on `ParamArg` + post-rangeify kernel layout lowering (Blackhole / TPU style).

Layout belongs to buffers (`ParamArg.tile: TileLayout | None`), while the tensor graph, scheduling, and rangeify
operate purely on logical shapes (identical to CPU/GPU):
  - Every tiled buffer has logical shape `logical_shape` and physical storage shape `(*B, rt, ct, r, tc)` where
    `r = row_tile(R, tr)`: the smallest power of two >= R capped at `tr` (r=1 for 1D vectors / decode rows, r=2..8
    for small-batch rows like (2, 4096), r=tr otherwise).
  - Buffer allocation (`new_buffer`, `bufferize_buf`, `memory_plan_rewrite`) allocates `layout.phys_numel()` elements.
  - Cross-device copies between different tile layouts stage a 1-kernel tilize/untilize on the compute-capable host so
    the cross-device transfer is always a raw contiguous DMA of `phys_numel()` bytes.
  - After rangeify, `apply_tile_layout(sink)` unravels each tiled `PARAM`'s logical index into `view_shape` coords,
    pads tiled row/col/reduce ranges (dropping `LOAD`/`STORE` gates ONLY on dedicated storage-padding lanes, never on
    partial-slice writes), and lowers every tiled `INDEX` to its physical tile offset.
"""
from __future__ import annotations
from dataclasses import dataclass, replace as dc_replace
from tinygrad.helpers import all_int, ceildiv, prod, strides_for_shape, getenv
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, graph_rewrite, identity_element, sint
from tinygrad.uop.symbolic import sym, uop_given_valid, parse_valid

@dataclass(frozen=True, order=True)
class TileLayout:
  logical_shape: tuple[int, ...]
  view_shape: tuple[int, ...]          # (*B, R, C) with prod(view_shape) == prod(logical_shape)
  tile: tuple[int, int]                # (r, tc) with r a power of two <= tr (see row_tile)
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

# which two dims a buffer tiles: "rowmajor" = last two, "narrow" = byte-minimal pair only when the last dim is < tc,
# "bytes" = always the byte-minimal pair (XLA's compact TPU entry layout)
TILE_LAYOUT_RULE = getenv("TILE_LAYOUT_RULE", "narrow")

def row_tile(h:int, tr:int) -> int:
  """Rows per tile for a view with `h` rows: the smallest power of two >= h, capped at `tr` (so r in {1, 2, 4, ..., tr})."""
  r = 1
  while r < h and r < tr: r *= 2
  return r

def dev_tile_shape(dev:str|tuple[str, ...]|None) -> tuple[int, int]|None:
  if dev is None: return None
  d = dev[0] if isinstance(dev, tuple) else dev
  if not isinstance(d, str): return None
  from tinygrad.device import Device
  return Device.get_class(d).tile_shape

def tile_layout_for(ishape:tuple[int, ...], ri:int, ci:int, ts:tuple[int, int]) -> TileLayout:
  """The layout tiling logical dims (ri rows, ci cols); every other dim is an unpadded outer dim, in order."""
  outer = [i for i in range(len(ishape)) if i not in (ri, ci)]
  perm = (*outer, ri, ci)
  view = (*(ishape[i] for i in outer if ishape[i] != 1), ishape[ri], ishape[ci])
  return TileLayout(ishape, view, (row_tile(ishape[ri], ts[0]), ts[1]), perm=() if perm == tuple(range(len(ishape))) else perm)

def candidate_tile_layouts(shape:tuple[int, ...], ts:tuple[int, int]) -> list[TileLayout]:
  """Every layout a buffer of this shape could use: each ordered pair of non-1 dims as the tile."""
  dims = [i for i, d in enumerate(shape) if d != 1]
  if len(dims) < 2: return [tl] if (tl := default_tile_layout(shape, ts)) is not None else []
  return [tile_layout_for(shape, ri, ci, ts) for ci in dims for ri in dims if ri != ci]

def default_tile_layout(shape:tuple[sint, ...], ts:tuple[int, int]) -> TileLayout|None:
  """Minimal byte-efficient storage layout for a concrete non-empty tensor shape, or None if untiled."""
  if not shape or not all_int(shape) or 0 in shape: return None
  ishape = tuple(int(x) for x in shape)
  tr, tc = ts
  # 1. Pure 1D / single-axis vector -> flat 1x16 rows (at most tc-1 elements padded)
  if prod(ishape) == max(ishape):
    return TileLayout(ishape, (1, prod(ishape)), (1, tc))
  # 2. Size-1 dims never affect layout: (77,1,300) == (77,300), (4,77,1) == (4,77), (2,8,1,64) == (2,8,64),
  #    so reshapes that only add/remove 1s are always free (same physical bytes).
  dims = [i for i, d in enumerate(ishape) if d != 1]
  # 3. The tile covers exactly two logical dims (R rows, C cols); every other dim is an unpadded outer (batch) dim, so a
  #    tile never mixes batches. Like XLA's compact TPU layout, the two tiled dims may be any pair, the others keep order.
  def make(ri:int, ci:int) -> TileLayout: return tile_layout_for(ishape, ri, ci, ts)
  row_major = make(dims[-2], dims[-1])
  if TILE_LAYOUT_RULE == "rowmajor" or (TILE_LAYOUT_RULE == "narrow" and ishape[dims[-1]] >= tc): return row_major
  # fewest padded bytes, then fuller row tiles, then closest to row-major (C as late as possible, then R)
  return min((make(ri, ci) for ci in dims for ri in dims if ri != ci),
             key=lambda l: (l.phys_numel, -l.tile[0], -l.perm[-1] if l.perm else -dims[-1], -l.perm[-2] if l.perm else -dims[-2]))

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
      idx_meta[u] = (tl, view_coords(u.src[1], tl), u.src[1].get_valid())

  # 2. Decide which ranges to pad to tile multiples (when pad=True)
  pad_map: dict[UOp, tuple[UOp, int]] = {}  # old_rng -> (new_rng, old_size)
  reduce_rngs = {r for u in topo if u.op is Ops.REDUCE for r in u.src[1:] if r.op is Ops.RANGE}
  backedge_rngs = {r for u in topo if u.op is Ops.BACKEDGE for r in u.ranges}
  # Integer div/mod in the value computation (outside INDEX addressing) can trap on padded lanes: gated loads read 0, so
  # `x // y` divides by zero. Those kernels keep their logical loop bounds (still physically tiled, just not padded).
  idx_subtree: set[UOp] = set()
  for u in topo:
    if u.op is Ops.INDEX: idx_subtree.update(u.src[1].toposort())
  has_unsafe_val_op = any(u.op in _UNSAFE_PAD_ALU and u not in idx_subtree for u in topo)

  if pad and not has_unsafe_val_op:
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
    """Return True if padding `old_rng` -> `new_rng` could read/write out-of-bounds."""
    if idx_u in st_idx_set: return False  # stores were already verified storage-padding-only (or old_rng wasn't padded)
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

# **** layout assignment: choose each intermediate buffer's layout from the kernels that read and write it ****

_DIVMOD = {Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD}
TILE_ASSIGN = getenv("TILE_ASSIGN", 1)

def _bounds_given_valid(e:UOp, valid:UOp|bool) -> tuple[int, int]|None:
  lo, hi = e.vmin, e.vmax
  if not isinstance(lo, int) or not isinstance(hi, int): return None
  if isinstance(valid, UOp):
    for stmt in valid.split_uop(Ops.AND):
      if (res := parse_valid(stmt)) is not None and res[0] is e:
        if res[1]: hi = min(hi, int(res[2]))
        else: lo = max(lo, int(res[2]))
  return lo, hi

def _unravel_affine(flat:UOp, shape:tuple[int, ...], valid:UOp|bool) -> tuple[UOp, ...]|None:
  """Split an affine flat index into per-dim coords by stride, instead of `(flat // stride) % dim`. A constant offset such
  as `-15 = -1*14 + -1` (a padded conv window) is split per dim so each coord stays in [0, dim) wherever the access is valid.
  None if a term does not belong to one dim."""
  strides = [prod(shape[k+1:]) for k in range(len(shape))]
  parts: list[list[UOp]] = [[] for _ in shape]
  const = 0
  for t in flat.split_uop(Ops.ADD):
    if t.op is Ops.CONST: const += int(t.arg); continue
    coef, x = (int(t.src[1].arg), t.src[0]) if t.op is Ops.MUL and t.src[1].op is Ops.CONST else (1, t)
    k = next((k for k, st in enumerate(strides) if shape[k] != 1 and coef % st == 0), None)
    if k is None: return None
    parts[k].append(x * (coef // strides[k]) if coef // strides[k] != 1 else x)
  coords: list[UOp] = []
  outermost = next(k for k, d in enumerate(shape) if d != 1)
  for k in range(len(shape)-1, -1, -1):
    if shape[k] == 1: coords.append(flat.const_like(0)); continue
    e = UOp.usum(*parts[k]) if parts[k] else flat.const_like(0)
    outer = strides[k] * shape[k] if k > outermost else None
    if (bounds := _bounds_given_valid(e, valid)) is None: return None
    for c in ((const % outer) // strides[k], (const % outer) // strides[k] - shape[k]) if outer is not None else (const // strides[k],):
      if outer is None or (0 <= bounds[0] + c and bounds[1] + c < shape[k]): break
    else: return None
    ce = graph_rewrite(e + c if c else e, sym)
    const -= c * strides[k]
    coords.append(ce)
  return tuple(reversed(coords)) if const == 0 else None

def view_coords(idx:UOp, tl:TileLayout) -> tuple[UOp, ...]:
  """`(*B, row, col)` coords of `tl.view_shape` for a logical INDEX src (simplified given its valid: masked lanes never access)."""
  raw, valid = idx.get_idx(), idx.get_valid()
  pshape = tuple(tl.logical_shape[i] for i in tl.perm) if tl.perm else tl.logical_shape
  if tuple(d for d in pshape if d != 1) == tl.view_shape and (lc := _unravel_affine(raw, tl.logical_shape, valid)) is not None:
    return tuple(lc[i] for i in (tl.perm or range(len(lc))) if tl.logical_shape[i] != 1)
  coords = tuple(graph_rewrite(c, sym) for c in tl.logical_to_view_coords(raw))
  return tuple(graph_rewrite(uop_given_valid(valid, c), sym) for c in coords) if isinstance(valid, UOp) else coords

def _dense_chain(c:UOp) -> int|None:
  """If `c` is `sum(r_i * stride_i)` over distinct ranges with strides forming an exact mixed radix, the size it spans."""
  terms = []
  for t in c.split_uop(Ops.ADD):
    if t.op is Ops.RANGE and t.src[0].op is Ops.CONST: terms.append((1, t))
    elif t.op is Ops.MUL and t.src[0].op is Ops.RANGE and t.src[0].src[0].op is Ops.CONST and t.src[1].op is Ops.CONST:
      terms.append((int(t.src[1].arg), t.src[0]))
    else: return None
  if len(terms) < 2: return None
  size = 1
  for coef, rng in sorted(terms, key=lambda x: x[0]):
    if coef != size: return None
    size *= int(rng.vmax) + 1
  return size

def tile_interior_coords(idx:UOp, tl:TileLayout) -> tuple[UOp, UOp]:
  """The (row % r, col % tc) position inside the tile that a logical INDEX touches, with every range split at the tile size.
  Whole-tile access (contiguous DMA, maybe transposed) means both are plain affine functions of ranges; div/mod or a
  shifted window here is a real gather. div/mod in the outer (tile index) coords only picks which whole tile to read."""
  *_, row, col = view_coords(idx, tl)
  r, tc = tl.tile
  # a dense mixed-radix chain like `r7*4 + r0` (r0 < 4) is one contiguous range: check it as a single range
  row, col = (UOp.range(n, -1-i, dtype=c.dtype) if (n:=_dense_chain(c)) is not None else c for i, c in enumerate((row, col)))
  splits: dict[UOp, UOp] = {}
  for rng in {x for c in (row, col) for x in c.toposort() if x.op is Ops.RANGE and x.src[0].op is Ops.CONST}:
    n = int(rng.vmax) + 1
    if n >= tc:  # split at the tile size, padded up like apply_tile_layout pads tiled ranges
      hi = UOp.range(ceildiv(n, tc), rng.axis_id[0]*1000+1, rng.axis_type, dtype=rng.dtype)
      lo = UOp.range(tc, rng.axis_id[0]*1000+2, rng.axis_type, dtype=rng.dtype)
      splits[rng] = hi*tc + lo
  row, col = (c.substitute(splits) if splits else c for c in (row, col))
  return graph_rewrite(row % r if r > 1 else row.const_like(0), sym), graph_rewrite(col % tc, sym)

def kernel_gathers(ast:UOp) -> int:
  """Tiled accesses in a kernel that are not whole tiles: each one is a gather/scatter, which on Tensix means many small NoC
  transactions or an unpack/repack shuffle instead of contiguous DMA."""
  n = 0
  for u in ast.toposort():
    if u.op is not Ops.INDEX or u.src[0].op is not Ops.PARAM or (tl:=u.src[0].arg.tile) is None: continue
    if any(x.op in _DIVMOD for c in tile_interior_coords(u.src[1], tl) for x in c.toposort()): n += 1
  return n

def _kernel_param(body:UOp, slot:int) -> UOp|None:
  return next((p for p in body.toposort() if p.op is Ops.PARAM and p.arg.slot == slot and p.arg.tile is not None), None)

def assign_tile_layouts(tsink:UOp) -> UOp:
  """After the kernel split, every intermediate buffer's readers and writers are known. Give each intermediate ALLOC the
  layout that leaves the fewest gathers in those kernels (padded bytes break ties). It only moves away from the
  shape default (choose_tile_layout) on a strict improvement. Storage that outlives the schedule keeps its default."""
  if not TILE_ASSIGN: return tsink
  calls = [u for u in tsink.toposort() if u.op is Ops.CALL]
  uses: dict[UOp, list[tuple[UOp, int]]] = {}
  protected: set[UOp] = set()
  for c in calls:
    bufs = [(i, a.buf_uop) for i, a in enumerate(c.src[1:]) if a.op in (Ops.ALLOC, Ops.BUFFER, Ops.AFTER)]
    cross_device = len({b.device for _, b in bufs}) > 1
    for i, b in bufs:
      if c.src[0].op is not Ops.SINK or cross_device or _kernel_param(c.src[0], i) is None: protected.add(b)
      uses.setdefault(b, []).append((c, i))
  cands = [b for b in uses if b.op is Ops.ALLOC and b.arg.tile is not None and not b.arg.bind_on_realize and b not in protected
           and isinstance(b.device, str) and dev_tile_shape(b.device) is not None]
  if not cands: return tsink

  layout: dict[UOp, TileLayout] = {b: b.arg.tile for b in cands}
  cache: dict[tuple, int] = {}
  def call_cost(c:UOp) -> int:
    key = (c, tuple(layout.get(a.buf_uop) for a in c.src[1:] if a.op in (Ops.ALLOC, Ops.AFTER)))
    if key not in cache:
      subs = {p: p.replace(arg=dc_replace(p.arg, tile=layout[b])) for i, a in enumerate(c.src[1:])
              if a.op in (Ops.ALLOC, Ops.AFTER) and (b:=a.buf_uop) in layout and (p:=_kernel_param(c.src[0], i)) is not None}
      cache[key] = kernel_gathers(c.src[0].substitute(subs) if subs else c.src[0])
    return cache[key]
  for _ in range(2):
    changed = False
    for b in cands:
      cur = layout[b]
      base = sum(call_cost(c) for c, _ in uses[b])
      if base == 0: continue
      best, best_key = cur, (base, cur.phys_numel)
      for tl in candidate_tile_layouts(cur.logical_shape, dev_tile_shape(b.device)):
        if tl == cur: continue
        layout[b] = tl
        if (k := (sum(call_cost(c) for c, _ in uses[b]), tl.phys_numel)) < best_key: best, best_key = tl, k
      layout[b] = best
      changed |= best != cur
    if not changed: break

  # rewrite children-first: chosen ALLOCs get their layout, then every kernel's PARAM is synced to the buffer in its slot
  # (per call: identical PARAMs are shared between kernels, so a global substitute would be wrong)
  new_tile = {b.arg.slot: layout[b] for b in cands if layout[b] != b.arg.tile}
  return graph_rewrite(tsink, pm_sync_tile_layouts, ctx=new_tile, name="assign tile layouts") if new_tile else tsink

def _sync_call(c:UOp) -> UOp|None:
  subs = {p: p.replace(arg=dc_replace(p.arg, tile=b.arg.tile)) for i, a in enumerate(c.src[1:]) if a.op in (Ops.ALLOC, Ops.AFTER)
          and (b:=a.buf_uop).op is Ops.ALLOC and (p:=_kernel_param(c.src[0], i)) is not None and p.arg.tile != b.arg.tile}
  return c.replace(src=(c.src[0].substitute(subs), *c.src[1:])) if subs else None

pm_sync_tile_layouts = PatternMatcher([
  (UPat(Ops.ALLOC, name="b"), lambda ctx, b: b.replace(arg=dc_replace(b.arg, tile=ctx[b.arg.slot]))
   if b.arg.slot in ctx and b.arg.tile != ctx[b.arg.slot] else None),
  (UPat(Ops.CALL, src=(UPat(Ops.SINK),), allow_any_len=True, name="c"), lambda c: _sync_call(c)),
])
