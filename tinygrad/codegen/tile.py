"""First-class 2D row-major tiled storage layout metadata on `ParamArg` (logical shapes in graph, physical tiling in backend).

Every tiled buffer uses one uniform, predictable row-major 2D tile layout on its last two non-singleton dims:
  - Logical shape `logical_shape`, view shape `(*B, R, C)`, physical shape `(*B, rt, ct, r, tc)` where
    `r = row_tile(R, tr)` is the smallest power of two >= R capped at `tr` (r in {1, 2, 4, 8, 16}).
  - Buffer allocation (`new_buffer`, `bufferize_buf`, `memory_plan_rewrite`) allocates `layout.phys_numel()` elements.
  - Cross-device copies stage a host tilize/untilize kernel so PCIe/DMA always transfers `phys_numel()` raw bytes.
  - Native tiled backends (`Renderer.lower_sink`) receive the pure logical SINK with `ParamArg.tile` intact and own all
    physical tile lowering, range splitting, padding, and codegen. Host copy kernels use `lower_tiled_params`.
"""
from __future__ import annotations
from dataclasses import dataclass
from tinygrad.helpers import all_int, ceildiv, prod, strides_for_shape
from tinygrad.uop.ops import Ops, GroupOp, PatternMatcher, UOp, UPat, graph_rewrite, sint
from tinygrad.dtype import AddrSpace, dtypes

@dataclass(frozen=True, order=True)
class TileLayout:
  logical_shape: tuple[int, ...]
  view_shape: tuple[int, ...]          # (*B, R, C) with prod(view_shape) == prod(logical_shape)
  tile: tuple[int, int]                # (r, tc) with r a power of two <= tr (see row_tile)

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

  def equiv(self, other:TileLayout|None) -> bool:
    return other is not None and self.view_shape == other.view_shape and self.tile == other.tile

def tiles_equiv(a:TileLayout|None, b:TileLayout|None) -> bool:
  return a is b or (a is not None and a.equiv(b))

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

def default_tile_layout(shape:tuple[sint, ...], ts:tuple[int, int]) -> TileLayout|None:
  """Uniform row-major 2D tile layout on the last two non-singleton dims, or None if untiled."""
  if not shape or not all_int(shape) or 0 in shape: return None
  ishape = tuple(int(x) for x in shape)
  tr, tc = ts
  if prod(ishape) == max(ishape):
    return TileLayout(ishape, (1, prod(ishape)), (1, tc))
  view = tuple(d for d in ishape if d != 1)
  # a last dim narrower than a tile (conv taps kh*kw, small spatial W) merges into the dim before it instead of padding to tc,
  # so (Cout, Cin, 3, 3) is stored as (Cout, Cin*9) and (N, C, 7, 7) as (N, C, 49)
  while len(view) > 2 and view[-1] < tc: view = (*view[:-2], view[-2] * view[-1])
  return TileLayout(ishape, view, (row_tile(view[-2], tr), tc))

def stage_tile_layout(stage:UOp) -> TileLayout|None:
  """The tile layout `tile_stage_to_store` gives a GLOBAL STAGE (a buffer rangeify adds between kernels)."""
  if stage.arg.addrspace is not AddrSpace.GLOBAL or stage.src[0].op is Ops.AFTER: return None
  if (tl := choose_tile_layout(stage.shape, stage.arg.device)) is None: return None
  return reduce_column_layout(stage.shape, stage.src[0], stage.src[1:], stage.arg.device) or tl

def _read_coords(u:UOp) -> tuple[UOp, ...]|None:
  """View coordinates of an INDEX into a tiled buffer, or into a STAGE that will become one."""
  if u.src[0].op is Ops.STAGE:
    if (tl := _stage_layout_cached(u.src[0])) is None or len(u.src) != 1 + len(u.src[0].shape): return None
    return tl.logical_to_view_coords(_ravel(tuple(i.get_idx() for i in u.src[1:]), tl.logical_shape, dtypes.weakint))
  if len(u.src) != 2 or (b := u.src[0].storage_base).op not in GroupOp.Defines or (tl := b.arg.tile) is None: return None
  return tl.logical_to_view_coords(u.src[1].get_idx())

def reduce_column_layout(shape:tuple[sint, ...], value:UOp, out_idxs:tuple[UOp, ...], dev) -> TileLayout|None:
  """A reduction along the tile columns of its input, one value per input tile row (softmax max/sum, norm statistics), is stored as a
  row vector (*outer, 1, S) of (1, tc) tiles: the row a row reduce leaves in Dst (the FPU pools the transposed tile into one Dst row)
  and the row vector a column broadcast reads (transposed into SrcB column 0), with outer dims (heads, batch) outside the tile
  instead of packed into its rows. Anything else (matmul, dW, reductions over tile rows) returns None."""
  if (ts := dev_tile_shape(dev)) is None or not shape or not all_int(shape) or 0 in shape: return None
  rngs = [i for i in out_idxs if i.op is Ops.RANGE]
  if not rngs or out_idxs[-1] is not rngs[-1]: return None
  # the value's own graph: stop at INDEX (a read of another buffer) without descending into that buffer's producer
  inner, stack = dict[UOp, None](), [value]
  while stack:
    if (u := stack.pop()) in inner: continue
    inner[u] = None
    if u.op is not Ops.INDEX: stack.extend(u.src)
  last = rngs[-1]
  if not (red := {r for u in inner if u.op is Ops.REDUCE for r in u.src[1:] if r.op is Ops.RANGE}): return None
  along_cols, per_row = False, {}
  for u in inner:
    if u.op is not Ops.INDEX or (vc := _read_coords(u)) is None: continue
    coords = [{r for r in c.simplify().toposort() if r.op is Ops.RANGE} for c in vc]
    *_, row, col = coords
    if any(r in row | col for r in rngs if r is not last): return None   # another output dim lives inside an input tile: a matrix
    per_row[u] = last in set().union(*coords)
    along_cols |= last in row and bool(col) and col <= red
  if not along_cols: return None
  # a contraction (matvec y[n] = x[k] W[n,k]) multiplies a per-row read by one shared across rows: its output is a row like a matmul's
  def reads(x:UOp) -> set[UOp]:
    seen, stack = set(), [x]
    while stack:
      if (v := stack.pop()) in seen: continue
      seen.add(v)
      if v.op is not Ops.INDEX: stack.extend(v.src)
    return seen & per_row.keys()
  for m in inner:
    if m.op is Ops.MUL and any((ra := reads(a)) and not any(per_row[v] for v in ra) and any(per_row[v] for v in reads(b))
                               for a, b in (m.src, m.src[::-1])): return None
  ishape = tuple(int(x) for x in shape)
  view = (*(d for d in ishape[:-1] if d != 1), 1, ishape[-1])
  return TileLayout(ishape, view, (1, ts[1]))

_stage_cache: dict[UOp, TileLayout|None] = {}
def _stage_layout_cached(stage:UOp) -> TileLayout|None:
  if stage not in _stage_cache:
    if len(_stage_cache) > 4096: _stage_cache.clear()
    _stage_cache[stage] = stage_tile_layout(stage)
  return _stage_cache[stage]

def choose_tile_layout(shape:tuple[sint, ...], dev:str|tuple[str, ...]|None) -> TileLayout|None:
  if (ts := dev_tile_shape(dev)) is None: return None
  return default_tile_layout(shape, ts)

def effective_tile_layout(u:UOp) -> TileLayout|None:
  """Tile layout for a parameter bound to `u`: reuse `u`'s storage layout when compatible, else canonical layout for `u`'s shard shape."""
  base = u.storage_base
  want = choose_tile_layout(u.max_shard_shape, u.device)
  if u.has_buffer_identity(after_ok=True) and base.op in GroupOp.Defines and base.arg.tile is not None:
    if want is None or base.arg.tile.equiv(want): return base.arg.tile
  return want

def _can_compute(dev:str|tuple[str, ...]|None) -> bool:
  if not isinstance(dev, str): return False
  from tinygrad.device import Device
  return bool(Device.get_class(dev).renderers)

def _lower_tiled_idx(ctx:dict[UOp, UOp], idx:UOp, p:UOp) -> UOp|None:
  if (new_p := ctx.get(p)) is None: return None
  tl = p.arg.tile
  raw, valid = idx.src[1].get_idx(), idx.src[1].get_valid()
  phys = tl.view_coords_to_phys(tl.logical_to_view_coords(raw), raw.dtype)
  return new_p.index(phys.valid(valid) if isinstance(valid, UOp) else phys)

pm_lower_tiled_params = PatternMatcher([
  (UPat(Ops.INDEX, src=(UPat(Ops.PARAM, name="p"), UPat()), name="idx"), _lower_tiled_idx),
])

def lower_tiled_params(sink:UOp) -> UOp:
  """Lower `ParamArg.tile` on global `PARAM`s to physical flat offsets without padding ranges (used for host tilize/untilize)."""
  tiled = {u: UOp.param(u.arg.slot, u.dtype, u.arg.tile.phys_numel, device=u.device, name=u.arg.name,
                        addrspace=u.arg.addrspace, volatile=u.arg.volatile)
           for u in sink.toposort() if u.op is Ops.PARAM and u.arg.tile is not None}
  if not tiled: return sink
  return graph_rewrite(sink, pm_lower_tiled_params, ctx=tiled, name="lower tiled params").substitute(tiled)
