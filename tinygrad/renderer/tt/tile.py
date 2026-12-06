"""Tiling a kernel at the cut (uir.from_tinygrad) for the TT backend: which dims run along a tile's columns and rows.

A Tensix tile is rows x 16 columns. A row reduction (SFPU) runs along the columns and leaves each row's result in all 16
columns of that row; the matrix unit computes Dst[rows x 16 of N] += SrcB[rows x 16 of K] @ SrcA[16 of K x 16 of N]. So
a kernel's column range is its row reduction's range, else (contractions, elementwise) the range its output is
contiguous along; its row range is the one stepping its output's rows (place.py chooses each buffer's row pitch for the
whole schedule)."""
from __future__ import annotations
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import Ops, UOp, identity_element

def affine(idx: UOp) -> dict[UOp | None, int] | None:
  """idx as {variable: stride} plus {None: constant}, or None if it isn't a sum of variables times constants (gates
  dropped). Variables are ranges, and `x // c` / `x % c` of an affine x."""
  idx = idx.get_idx()
  if idx.op is Ops.CONST: return {None: idx.arg} if isinstance(idx.arg, int) else None
  if idx.op is Ops.RANGE: return {idx: 1}
  if idx.op is Ops.ADD:
    a, b = affine(idx.src[0]), affine(idx.src[1])
    if a is None or b is None: return None
    out = dict(a)
    for k, v in b.items(): out[k] = out.get(k, 0) + v
    return out
  if idx.op is Ops.MUL:
    for x, c in ((idx.src[0], idx.src[1]), (idx.src[1], idx.src[0])):
      if c.op is Ops.CONST and isinstance(c.arg, int) and (a := affine(x)) is not None: return {k: v * c.arg for k, v in a.items()}
  if idx.op in (Ops.DIV, Ops.MOD) and idx.src[1].op is Ops.CONST and affine(idx.src[0]) is not None:
    return {idx: 1}   # range // c, range % c (a grouped-query head): its own variable, never a tile's column
  return None

def size(r: UOp) -> int | None: return r.src[0].arg if r.src[0].op is Ops.CONST else None

def buffer_param(u: UOp) -> UOp | None:
  b = u.src[0]
  while b.op in (Ops.AFTER, Ops.BITCAST): b = b.src[0]
  return b if b.op is Ops.PARAM else None

def loads(u: UOp) -> list[UOp]: return [x for x in u.toposort() if x.op is Ops.INDEX and buffer_param(x) is not None]

def is_contraction(red: UOp) -> bool:
  """An ADD reduction whose ranges index two different buffers it multiplies (a matmul / matvec)."""
  if red.arg[0] is not Ops.ADD or not dtypes.is_float(red.dtype): return False
  body = red.src[0]
  while body.op is Ops.CAST and dtypes.is_float(body.dtype) and dtypes.is_float(body.src[0].dtype): body = body.src[0]
  if body.op is not Ops.MUL: return False
  axes = []
  for operand in body.src:
    while operand.op is Ops.CAST and dtypes.is_float(operand.dtype) and dtypes.is_float(operand.src[0].dtype): operand = operand.src[0]
    if operand.op is not Ops.INDEX or (a := affine(operand.src[1])) is None or not any(r in a for r in red.src[1:]): return False
    axes.append({r for v in a if v is not None for r in v.ranges})
  # A matrix product has an output axis belonging to only one operand. A row-wise dot uses the vector unit.
  return axes[0] != axes[1]

def _stride1(idx: UOp, among) -> UOp | None:
  a = affine(idx)
  return None if a is None else next((r for r in among if a.get(r) == 1), None)

def indirect_ranges(k: UOp) -> set[UOp]:
  """Ranges selecting an address from memory must stay scalar on the data mover."""
  ranges: set[UOp] = set()
  for ix in loads(k):
    idx = ix.src[1]
    for x in idx.get_idx().toposort():
      if x.op is Ops.INDEX: ranges.update(x.ranges)
    for gate in idx.get_valid().split_uop(Ops.AND):
      if gate.op_in_backward_slice_with_self(Ops.INDEX): ranges.update(gate.ranges)
  return ranges

def column_range(k: UOp) -> UOp | None:
  """The range a kernel's output tiles run along their columns. A row reduction (SFPU) reduces along the columns, so
  there it's the reduction's stride-1 range; a contraction (matrix unit) keeps its output's N along the columns, and K
  runs along A's columns and B's rows, so there and for elementwise kernels it's the output's stride-1 range."""
  topo = k.toposort()
  reds = [u for u in topo if u.op is Ops.REDUCE]
  through = indirect_ranges(k)
  if not any(is_contraction(r) for r in reds):
    for red in reds:
      for ld in loads(red.src[0]):
        if (r := _stride1(ld.src[1], red.src[1:])) is not None and r not in through: return r
  for st in (u for u in topo if u.op is Ops.STORE):
    a = affine(st.src[0].src[1])
    if a is not None:
      for r, s in a.items():
        if r is not None and r.op is Ops.RANGE and r not in through and s == 1: return r
  return None

def _weights(contractions: list[UOp], col: UOp | None) -> list[UOp]:
  """A matmul's weight loads (SrcA): the ones indexed by the output's columns N."""
  return [ld for red in contractions for ld in loads(red.src[0]) if col is not None and col in ld.src[1].toposort()]

def matmul_k(red: UOp, col: UOp | None) -> UOp | None:
  """The K range a matmul's tiles run along: prefer the reduce range the activation (the load not indexed by N) is
  contiguous along, else the largest affine reduce range shared by both operands. Only valid when `col` indexes
  exclusively one operand (the weight); if both operands depend on `col`, this isn't a contraction along `col`."""
  lds = loads(red.src[0])
  acts = [ld for ld in lds if col is None or col not in ld.src[1].toposort()]
  ws = [ld for ld in lds if col is not None and col in ld.src[1].toposort()]
  if not acts or (col is not None and not ws): return None
  # Prefer stride-1 K in the activation (direct tiled SrcB read)
  if (r := next((r for ld in acts if (a := affine(ld.src[1])) is not None for r in red.src[1:] if a.get(r) == 1), None)) is not None:
    return r
  # Otherwise pick the largest reduce range that is affine in both activation and weight (gather into SrcB + MVMUL)
  cands = [r for r in red.src[1:] if size(r) is not None and
           all((a := affine(ld.src[1])) is not None and r in a for ld in acts) and
           all((a := affine(ld.src[1])) is not None and r in a for ld in ws)]
  return max(cands, key=lambda r: size(r) or 0) if cands else None

# ---- A -> B: tile a kernel and spread its tiles over the cores ----


def row_range(k: UOp, col: UOp | None, pitch: int | None = None) -> UOp | None:
  """The range that steps a kernel's tile rows. With the output's row pitch: the output's range at that stride.
  Without (the output not placed yet): in a row reduction, the one indexing its input at a stride equal to the column
  range's extent; otherwise the output range that fills tiles best (the largest) among those whose stride can be the
  output's row pitch (every other range of the output inside one row or stepping whole rows)."""
  if col is None: return None
  stores = [st.src[0].src[1] for st in k.toposort() if st.op is Ops.STORE]
  # a range indexing a value an address is made from (a gather's tokens[t]): each of its rows comes from elsewhere, so it
  # can't run down a tile
  through = indirect_ranges(k)
  def at(ixs, stride: int) -> UOp | None:
    for ix in ixs:
      if (a := affine(ix)) is not None and (r := next((r for r, s in a.items() if r is not None and r.op is Ops.RANGE
                                                       and r is not col and r not in through and s == stride), None)) is not None: return r
    return None
  if pitch is not None: return at(stores, pitch)
  reds = [u for u in k.toposort() if u.op is Ops.REDUCE and col in u.src[1:]]
  if reds: return at([ld.src[1] for red in reds for ld in loads(red.src[0])] + stores, size(col))
  a = affine(stores[0]) if stores else None
  if a is None or col not in a: return None
  def ext(v: UOp) -> int: return size(v) if v.op is Ops.RANGE and size(v) is not None else int(v.vmax) + 1
  def fits(p: int) -> bool: return all(v is None or s % p == 0 or s * ext(v) <= p for v, s in a.items() if s != 0)
  cands = [r for r, s in a.items() if r is not None and r.op is Ops.RANGE and r is not col and r not in through and s > 0
           and size(r) and fits(s)]
  return max(cands, key=lambda r: (size(r), -a[r])) if cands else None

def unflatten(k: UOp, pitch: int) -> UOp:
  """tinygrad merges the dims of a contiguous elementwise kernel into one range; a layout's rows are `pitch` apart. The
  output's stride-1 range over whole rows (extent a multiple of the pitch) becomes a row range and a pitch-wide column
  range, so the kernel's tiles are its output's tiles."""
  from tinygrad.uop.ops import graph_rewrite
  from tinygrad.uop.symbolic import symbolic
  reduced = {r for u in k.toposort() if u.op is Ops.REDUCE for r in u.src[1:]}
  for st in (u for u in k.toposort() if u.op is Ops.STORE):
    a = affine(st.src[0].src[1])
    if a is None: continue
    r = next((r for r, s in a.items() if r is not None and r.op is Ops.RANGE and s == 1 and r not in reduced), None)
    if r is None or (e := size(r)) is None or e <= pitch or e % pitch: continue
    ids = max(u.arg[1] for u in k.toposort() if u.op is Ops.RANGE) + 1
    rr, cc = UOp.range(e // pitch, ids, r.arg[0]), UOp.range(pitch, ids + 1, r.arg[0])
    def lists(u: UOp) -> UOp:   # an END closes both ranges in r's place
      return u.replace(src=(u.src[0], *(x for s in u.src[1:] for x in ((rr, cc) if s is r else (s,))))) if u.op is Ops.END and r in u.src[1:] else u
    k = k.substitute({u: lists(u) for u in k.toposort() if u.op is Ops.END and r in u.src[1:]})
    return graph_rewrite(k.substitute({r: rr * pitch + cc}), symbolic, name="tt unflatten")
  return k

class UnsupportedTile(NotImplementedError):
  """A legal kernel whose index or mask cannot be expressed along the selected tile axes."""

def tile(k: UOp, num_cores: int, pitch: int | None = None, tile_rows: int = 8, *, vector_dims: int = 2, split_selects: bool = True,
         col_tiles: int = 1, k_tiles: int = 1, mcast_grid: tuple[int, int] | None = None) -> UOp:
  """An elementwise, row-reduction or matmul kernel at the cut, tiled for the TT backend (the B form): the column range split
  into 16-wide UPCAST tile columns, the row range (the output's range at row pitch `pitch`, see row_range) into
  tile_rows-high UPCAST tile rows (8: the matrix and vector units' block; rows past the tensor's last are its tile's
  padding), and every other tile-level range spread over `num_cores` cores as core_id + num_cores * l with
  one trip count on every core. Indices that can reach past a partial last tile, or past the last core's tiles, are
  gated; a reduction's input past the edge is selected to the reduction's identity.
  A matmul (contraction): its columns are N, its rows M (none when the weight depends on every candidate: one output
  row per tile, a matvec or a grouped-query head), and its K is split along the activation's contiguous K range into a
  loop of 16-wide in-tile slices (matmul_k); a ragged K leaves the product unselected, its loads gated instead."""
  from tinygrad.uop.ops import AxisType
  from tinygrad.uop.symbolic import symbolic
  from tinygrad.uop.ops import graph_rewrite
  if pitch is not None: k = unflatten(k, pitch)
  topo = k.toposort()
  contractions = [r for r in topo if r.op is Ops.REDUCE and is_contraction(r)] if vector_dims else []
  col = column_range(k) if vector_dims else None
  row = row_range(k, col, pitch) if vector_dims == 2 else None
  # Only treat a reduction as a matrix-unit contraction when it has a valid K axis along `col`.
  contractions = [red for red in contractions if matmul_k(red, col) is not None]
  if contractions and row is not None and any(row in ld.src[1].toposort() for ld in _weights(contractions, col)):
    row = None   # a batch range the weight depends on too (grouped-query attention's h // G): one output row per tile
  ids = iter(range(1000, 2000))
  new: dict[UOp, tuple[UOp, tuple[UOp, ...], int | None]] = {}   # range -> (its value, ranges replacing it, its extent if ragged)
  factor: dict[UOp, int] = {}
  # one trip: no range. (a kernel may have none: one element)
  idx_dtype = next((u.dtype for u in topo if u.op is Ops.RANGE), UOp.range(2, 0).dtype)
  def rng(n: int, t) -> UOp: return UOp.range(n, next(ids), t) if n > 1 else UOp.const(0, idx_dtype)
  def split(r: UOp, n: int):
    e = size(r)
    if e is None: raise NotImplementedError(f"a {r} of symbolic size")
    t, u = rng(-(-e // n), AxisType.LOOP), rng(n, AxisType.UPCAST)
    v = t * n + u
    new[r] = (v, (t, u), e if e % n else None)
    factor[r] = n
  if col is not None: split(col, 16 * col_tiles)
  if row is not None:
    split(row, tile_rows)
  for red in contractions:   # K: 16 * k_tiles at a time along the selected K range (the matrix unit's K), the rest loops
    kr = matmul_k(red, col)
    assert kr is not None
    if kr not in new: split(kr, 16 * k_tiles)
  reduced = {r for u in topo if u.op is Ops.REDUCE for r in u.src[1:]}
  # tile-level ranges: the tile loops of the row / column splits (unless reduced) and every other unreduced range
  outer = [new[r][1][0] if r in new else r for r in sorted((r for r in topo if r.op is Ops.RANGE and r not in reduced),
                                                            key=lambda r: r.arg[1])]
  spread: dict[UOp, UOp] = {}
  row_in_range: UOp | None = None
  core_y: UOp | None = None
  if mcast_grid is not None and row is not None and row in new and new[row][1][0].op is Ops.RANGE:
    gx, gy = mcast_grid
    row_t = new[row][1][0]
    col_t = new[col][1][0] if col is not None and col in new else None
    M_super = size(row_t)
    assert M_super is not None
    M_bands = -(-M_super // gy)
    batch_outer = [r for r in outer if r is not row_t and r is not col_t and r.op is Ops.RANGE]
    n_col = size(col_t) if col_t is not None and col_t.op is Ops.RANGE else 1
    col_jobs = M_bands * n_col
    for r in batch_outer: col_jobs *= size(r) or 1
    core = UOp.special(gx, "core_x")
    core_y = UOp.special(gy, "core_y")
    loop = rng(-(-col_jobs // gx), AxisType.LOOP)
    flat = core + loop * gx
    rest = flat
    if col_t is not None and col_t.op is Ops.RANGE:
      spread[col_t] = rest % n_col
      rest = rest // n_col
    m_band = rest % M_bands
    rest = rest // M_bands
    for r in reversed(batch_outer):
      spread[r] = rest % size(r)
      rest = rest // size(r)
    spread[row_t] = m_band * gy + core_y
    in_range = (flat < col_jobs) if col_jobs % gx else None
    row_in_range = (spread[row_t] < M_super) if M_super % gy else None
  else:
    n_tiles = 1
    for r in outer: n_tiles *= size(r) if r.op is Ops.RANGE else 1
    core = UOp.special(num_cores, "core_id")
    loop = rng(-(-n_tiles // num_cores), AxisType.LOOP)
    flat = core + loop * num_cores
    rest = flat
    for r in reversed(outer):   # the last tile-level range varies fastest across cores
      if r.op is not Ops.RANGE: continue
      spread[r] = rest % size(r)
      rest = rest // size(r)
    in_range = (flat < n_tiles) if n_tiles % num_cores else None
  memo: dict[UOp, UOp] = {}
  def value(r: UOp) -> UOp:
    if r in new:
      t, u = new[r][1]
      return spread.get(t, t) * factor[r] + u
    return spread.get(r, r)
  def edge_of(r: UOp) -> UOp: return value(r) < new[r][2]   # in the core's own tile (its tile loop spread), not the loop's
  def ranges(rs) -> list[UOp]:
    return [x for r in rs for x in (new[r][1] if r in new else (r,)) if x.op is Ops.RANGE and x not in spread]
  def edge(u: UOp) -> list[UOp]:
    deps = set(u.toposort())
    conds = [edge_of(r) for r, (_, _, e) in new.items() if e is not None and any(x.op is Ops.RANGE and x in deps for x in new[r][1])]
    if in_range is not None and (core in deps or (loop.op is Ops.RANGE and loop in deps)): conds.append(in_range)
    if row_in_range is not None and core_y is not None and core_y in deps: conds.append(row_in_range)
    return conds
  def go(u: UOp) -> UOp:
    if u in memo: return memo[u]
    if u.op is Ops.RANGE: out = value(u)
    elif u.op is Ops.REDUCE:
      x = go(u.src[0])
      # a matmul's ragged K: its loads are gated (zero past the edge), so x * w stays a plain product the matrix unit takes
      if u not in contractions and any(new[r][2] is not None for r in u.src[1:] if r in new):
        cnd = [edge_of(r) for r in u.src[1:] if r in new and new[r][2] is not None]
        c = cnd[0]
        for x2 in cnd[1:]: c = c & x2
        x = c.where(x, x.const_like(identity_element(u.arg[0], u.dtype)))
      out = x.reduce(*ranges(u.src[1:]), arg=u.arg[0])
    elif u.op is Ops.END:
      body = go(u.src[0])
      rs = ranges(u.src[1:]) + ([loop] if loop.op is Ops.RANGE and any(r in spread or (r in new and new[r][1][0] in spread)
                                                                         for r in u.src[1:]) else [])
      out = body.end(*dict.fromkeys(rs))
    elif u.op is Ops.INDEX and buffer_param(u) is not None:
      idx = go(u.src[1])
      conds = edge(idx)
      if conds:
        c = conds[0]
        for x in conds[1:]: c = c & x
        idx = idx.valid(c)
      out = u.src[0].index(idx) if u.src[0].op is Ops.PARAM else go(u.src[0]).index(idx)
    else: out = u.replace(src=tuple(go(s) for s in u.src)) if u.src else u
    memo[u] = out
    return out
  tiled = graph_rewrite(go(k), symbolic, name="tt tile symbolic")
  return split_tile_selects(tiled) if split_selects else tiled

MAX_SELECT_SPLITS = 3   # per store: up to 2**3 copies of its pipeline

def _per_tile(c: UOp) -> bool:
  """A condition with one value per tile: no in-tile (UPCAST) range and nothing loaded or reduced in it."""
  from tinygrad.uop.ops import AxisType
  return not any(dtypes.is_float(x.dtype) or x.op in (Ops.INDEX, Ops.REDUCE)
                 or (x.op is Ops.RANGE and x.arg[0] is AxisType.UPCAST) for x in c.toposort())

def _tile_select(v: UOp) -> UOp | None:
  """A WHERE in a stored value, outside any reduction, whose condition is the same for the whole tile."""
  seen: set[UOp] = set()
  def find(u: UOp) -> UOp | None:   # not into an INDEX (its address and gates) or a REDUCE
    if u in seen or u.op in (Ops.INDEX, Ops.REDUCE): return None
    seen.add(u)
    if u.op is Ops.WHERE and _per_tile(u.src[0]): return u
    return next((w for s in u.src if (w := find(s)) is not None), None)
  return find(v)

def split_tile_selects(k: UOp) -> UOp:
  """A select whose condition is the same for the whole tile (it uses only ranges outside the tile, the core id or
  loop counters, e.g. rope's `cat`: which half of the head this core's tile is in) is control flow, not lane math: the
  store becomes one store per branch, each gated on its condition, and the lowering puts an IF around each one's
  pipeline. A tile runs only its own branch. Selects that differ within a tile stay SFPU_WHERE."""
  from tinygrad.uop.ops import graph_rewrite
  from tinygrad.uop.symbolic import symbolic
  def split(st: UOp, depth: int) -> UOp:
    if (w := _tile_select(st.src[1])) is None: return st
    if depth == MAX_SELECT_SPLITS: return st
    ix = st.src[0]
    idx, valid = ix.src[1].get_idx(), ix.src[1].get_valid()
    def gated(c: UOp, val: UOp) -> UOp:
      g = c if valid.op is Ops.CONST and valid.arg is True else valid & c
      return split(st.replace(src=(ix.replace(src=(ix.src[0], idx.valid(g))), st.src[1].substitute({w: val}), *st.src[2:])), depth + 1)
    return UOp.group(gated(w.src[0], w.src[1]), gated(w.src[0].logical_not(), w.src[2]))
  subst = {st: split(st, 0) for st in k.toposort() if st.op is Ops.STORE}
  subst = {a: b for a, b in subst.items() if a is not b}
  return graph_rewrite(k.substitute(subst), symbolic, name="tt split tile selects") if subst else k

def matmul_plan(k: UOp, args: list, cols: int) -> list[tuple[int, int, int, tuple[int, int] | None, int]]:
  """For a clean tiled matmul kernel, return blocked (Mt, Nt, kb, mcast_grid, nworkers) plans to attempt before the
  unblocked fallback. Uses Dst blocking (up to 4x4 = 16 faces), K-blocking (kb up to 4), and optional column multicast."""
  from tinygrad.helpers import getenv
  from .dtype import dtypes as bh_dt
  from .uir import Fidelity
  topo0 = k.toposort()
  stores = [u for u in topo0 if u.op is Ops.STORE]
  if len(stores) != 1: return []
  out_p = buffer_param(stores[0].src[0])
  if out_p is None: return []
  out_arg = args[out_p.arg.slot]
  if out_arg.layout is None: return []
  pitch = out_arg.shape[-1]
  ku = unflatten(k, pitch)
  topo = ku.toposort()
  reds = [u for u in topo if u.op is Ops.REDUCE]
  if len(reds) != 1 or not is_contraction(reds[0]): return []
  red = reds[0]
  col = column_range(ku)
  row = row_range(ku, col, pitch)
  kr = matmul_k(red, col)
  if col is None or row is None or kr is None: return []
  if any(row in ld.src[1].toposort() for ld in _weights([red], col)): return []
  body = red.src[0]
  while body.op is Ops.CAST and dtypes.is_float(body.dtype) and dtypes.is_float(body.src[0].dtype): body = body.src[0]
  a, b = body.src
  while a.op is Ops.CAST and dtypes.is_float(a.dtype) and dtypes.is_float(a.src[0].dtype): a = a.src[0]
  while b.op is Ops.CAST and dtypes.is_float(b.dtype) and dtypes.is_float(b.src[0].dtype): b = b.src[0]
  w_ix = a if col in a.src[1].toposort() else b
  x_ix = b if w_ix is a else a
  x_arg, w_arg = args[x_ix.src[0].arg.slot], args[w_ix.src[0].arg.slot]
  fid = next((o.phases for o in (k.arg.opts_to_apply or ()) if isinstance(o, Fidelity)), None) if k.arg is not None else None
  wide = x_arg.dtype is bh_dt.fp32 or w_arg.dtype is bh_dt.fp32
  if wide and fid is None and not getenv("TT_TF32", 0) and x_arg.dtype not in (bh_dt.bfp8, bh_dt.bfp4) and w_arg.dtype not in (bh_dt.bfp8, bh_dt.bfp4):
    return []
  if x_arg.dtype in (bh_dt.bfp8, bh_dt.bfp4): return []
  st_u = next(u for u in topo if u.op is Ops.STORE)
  xa, wa, oa = affine(x_ix.src[1]), affine(w_ix.src[1]), affine(st_u.src[0].src[1])
  if xa is None or wa is None or oa is None: return []
  if oa.get(col) != 1 or oa.get(row) != out_arg.shape[-1]: return []
  if xa.get(kr) != 1 or xa.get(row) != x_arg.shape[-1]: return []
  w_tr = wa.get(kr) == 1 and wa.get(col) == w_arg.shape[-1]
  w_nt = wa.get(col) == 1 and wa.get(kr) == w_arg.shape[-1]
  if not (w_tr or w_nt) or (w_tr and w_arg.layout.rows != 16): return []
  if out_arg.layout.rows not in (8, 16) or x_arg.layout.rows not in (8, 16) or w_arg.layout.rows not in (8, 16): return []
  M, N, K = size(row), size(col), size(kr)
  if not M or not N or not K or M % 8 or N % 16 or K % 16: return []
  x_tb = x_arg.layout.elems * x_arg.dtype.itemsize
  w_blk = w_arg.dtype in (bh_dt.bfp8, bh_dt.bfp4)
  w_tb = (w_arg.dtype.tile_bytes * w_arg.layout.elems // 1024) if w_blk else (w_arg.layout.elems * w_arg.dtype.itemsize)
  x_stride = -(-x_arg.shape[-1] // 16) * x_tb
  w_stride = -(-w_arg.shape[-1] // 16) * w_tb
  if x_stride % 64 or x_stride // 64 >= 65536 or w_stride % 64 or w_stride // 64 >= 65536: return []
  reduced = set(red.src[1:])
  batch_rs = [r for r in topo if r.op is Ops.RANGE and r not in reduced and r is not row and r is not col]
  B = 1
  for r in batch_rs: B *= size(r) or 1
  full_w = 10 * cols - 2
  mt_cands = [m for m in (8, 4, 2, 1) if M % (8 * m) == 0 and (out_arg.layout.rows != 16 or m % 2 == 0) and (x_arg.layout.rows != 16 or m % 2 == 0)]
  nt_cands = [n for n in (4, 2, 1) if N % (16 * n) == 0]
  if not mt_cands or not nt_cands: return []
  pairs = [(m, n) for m in mt_cands for n in nt_cands if m * n <= 32]
  def score(p: tuple[int, int]) -> tuple[int, int, int]:
    m, n = p
    waves = -(-(B * (M // (8 * m)) * (N // (16 * n))) // full_w)
    # Minimize critical-path DRAM traffic (waves * (m + 2*n)) and compute (waves * m * n); tie-break by larger tile.
    return (waves * (m + 2 * n), waves * m * n, -(m * n), -n)
  Mt, Nt = min(pairs, key=score)
  kb = next((k_ for k_ in (4, 2, 1) if K % (16 * k_) == 0), 1)
  if Mt == 1 and Nt == 1 and kb == 1: return []
  gx, gy = cols - 1, 10
  M_super, N_super = M // (8 * Mt), N // (16 * Nt)
  mcast_env = getenv("TT_MCAST", 0)
  mcast_ok = gx >= 1 and M_super >= gy
  use_mcast = bool(mcast_ok and mcast_env == 1)
  plans: list[tuple[int, int, int, tuple[int, int] | None, int]] = []
  if use_mcast: plans.append((Mt, Nt, kb, (gx, gy), gx * gy))
  else: plans.append((Mt, Nt, kb, None, full_w))
  if Nt > 1: plans.append((Mt, 1, kb, None, full_w))
  return plans
