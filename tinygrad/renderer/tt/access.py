# flake8: noqa: E702
"""Unified memory access pattern classifier for Tenstorrent Blackhole NoC DMA."""
from __future__ import annotations
import math
from dataclasses import dataclass
from tinygrad.dtype import DType, dtypes
from tinygrad.uop import FastEnum, auto
from tinygrad.uop.ops import Ops, UOp
from tinygrad.uop.symbolic import uop_given_valid
from tinygrad.renderer.tt.rv32 import _cc

L1_WINDOW_MAX_BYTES = 131072  # max L1 staging window per operand (128 KiB of 1.5 MiB worker L1)

class AccessKind(FastEnum):
  CONTIG = auto()      # single 64B-aligned contiguous DMA per tile
  STRIDED_2D = auto()  # strided_rows x chunk_elems (64B-aligned rows)
  ROW_BCAST = auto()   # single contiguous sub-row repeated across outer tile axis (e.g. 1D bias)
  BCAST = auto()       # scalar broadcast across all tile lanes
  L1_WINDOW = auto()   # bounded non-affine span staged via 1 bulk DMA into L1, then gathered from L1
  SCALAR = auto()      # single-element (tile_elems == 1) scalar DMA
  GATHER = auto()      # general multi-lane gather/scatter (indirect or unbounded span)

@dataclass(frozen=True)
class AccessPattern:
  dtype: DType
  kind: AccessKind
  base_elem: UOp
  canon_ups: tuple[UOp, ...]
  chunk_elems: int = 0
  strided_rows: int = 0
  row_stride_elems: int = 0
  transpose: bool = False
  tile_gate: UOp|None = None  # tile-uniform gate (independent of UPCAST ranges) for bulk DMA
  # L1_WINDOW metadata: bulk DMA `window_bytes` starting at `window_base` (elements), lane reads `rel_idx` inside window
  window_base: UOp|None = None
  window_bytes: int = 0
  clamp_buf_bytes: int = 0    # if > 0, clamp DMA length to `clamp_buf_bytes - window_base * itemsize`
  rel_idx: UOp|None = None
  hoist_loops: tuple[UOp, ...] = ()

  @property
  def is_bcast(self) -> bool: return self.kind is AccessKind.BCAST
  @property
  def is_bulk(self) -> bool: return self.kind in (AccessKind.CONTIG, AccessKind.STRIDED_2D)

def const_int(u:UOp) -> int|None:
  while u.op is Ops.CAST: u = u.src[0]
  return int(u.arg) if u.op is Ops.CONST else None

def is_divisible(u:UOp, d:int) -> bool:
  if d <= 1: return True
  while u.op in (Ops.CAST, Ops.AFTER): u = u.src[0]
  if u.op is Ops.CONST: return int(u.arg) % d == 0
  if u.op in (Ops.ADD, Ops.SUB): return all(is_divisible(s, d) for s in u.src)
  if u.op is Ops.SHL and (sh := const_int(u.src[1])) is not None:
    return (1 << sh) % d == 0 or is_divisible(u.src[0], d // math.gcd(d, 1 << sh))
  if u.op is Ops.MUL:
    return any((c := const_int(s)) is not None and (c % d == 0 or is_divisible(u.src[1 - i], d // math.gcd(d, abs(c))))
               for i, s in enumerate(u.src))
  if u.op is Ops.WHERE: return is_divisible(u.src[1], d) and is_divisible(u.src[2], d)
  return u.divides(d) is not None

def _is_64b_aligned(base:UOp, itemsize:int) -> bool:
  return is_divisible(base, max(1, 64 // itemsize)) or ((base * _cc(itemsize)) & _cc(63)).simplify().vmax == 0

def _direct_upcasts(u:UOp, up_set:set[UOp]) -> list[UOp]:
  out, seen, stack = [], set(), [u]
  while stack:
    x = stack.pop()
    if x in seen: continue
    seen.add(x)
    if x in up_set: out.append(x); continue
    if x.op is Ops.RANGE: continue
    stack.extend(x.src)
  return out

def _keep_kernel_ranges(expr:UOp, ref:UOp) -> UOp:
  # simplify can rewrite a runtime loop bound (e.g. start_pos+1) inside its RANGE; restore the kernel's RANGE identity
  if (moved := {s: r for r in ref.ranges if (s := r.replace(src=tuple(x.simplify() for x in r.src))) is not r}):
    return expr.substitute(moved)
  return expr

def linear_step(expr:UOp, r:UOp) -> int|None:
  """Return constant `expr(r=1) - expr(r=0)` if `expr` steps linearly with `r`, else None."""
  if r not in expr.ranges: return 0
  step = (expr.substitute({r: _cc(1)}) - expr.substitute({r: _cc(0)})).simplify()
  if step.ranges: return None
  return const_int(step)

def _extract_affine_strides(idx:UOp, upcasts:list[UOp]) -> dict[UOp, int]|None:
  up_set = set(upcasts)
  strides: dict[UOp, int] = {r: 0 for r in upcasts}
  for term in idx.split_uop(Ops.ADD):
    t_ups = _direct_upcasts(term, up_set)
    if not t_ups: continue
    if len(t_ups) != 1: return None
    r = t_ups[0]
    if term is r: st = 1
    elif term.op is Ops.MUL and r in term.src:
      cs = [const_int(s) for s in term.src if s is not r]
      if len(cs) != 1 or cs[0] is None: return None
      st = cs[0]
    elif term.op is Ops.SHL and term.src[0] is r and (sh := const_int(term.src[1])) is not None:
      st = 1 << sh
    else: return None
    strides[r] += st
  return strides

def _try_l1_window(mem:UOp, idx:UOp, gate:UOp|None, upcasts:list[UOp], loops:list[UOp],
                   canon:tuple[UOp, ...], budget:int) -> AccessPattern|None:
  """Try staging a bounded non-affine slice `[vmin, vmax]` into L1 with 1 bulk DMA + L1 gathers."""
  if idx.op_in_backward_slice_with_self(Ops.LOAD): return None
  eff_idx = uop_given_valid(gate, idx) if gate is not None else idx
  up_set = set(upcasts)
  vary_terms, fixed_terms = [], []
  for t in eff_idx.split_uop(Ops.ADD):
    (vary_terms if _direct_upcasts(t, up_set) else fixed_terms).append(t)
  if not vary_terms: return None
  rel = UOp.usum(*vary_terms) if len(vary_terms) > 1 else vary_terms[0]
  outer = UOp.usum(*fixed_terms) if len(fixed_terms) > 1 else (fixed_terms[0] if fixed_terms else _cc(0))
  lo, hi = rel.vmin, rel.vmax
  if not (isinstance(lo, int) and isinstance(hi, int)) or hi < lo: return None
  dt = mem.dtype
  align_elems = max(1, 64 // dt.itemsize)
  if outer.vmin < 0 or lo < 0: return None
  if _is_64b_aligned(outer, dt.itemsize):
    lo_aligned = (lo // align_elems) * align_elems
    win_base = (outer + _cc(lo_aligned)).simplify() if lo_aligned else outer
    rel_off = (rel - _cc(lo_aligned)).simplify() if lo_aligned else rel
    span_elems = hi - lo_aligned + 1
  else:
    # Align base down to 64B boundary and fold the sub-64B remainder into rel_idx
    win_base = outer & _cc(~(align_elems - 1))
    rel_off = (rel + (outer & _cc(align_elems - 1))).simplify()
    span_elems = (hi - lo) + align_elems
  win_base = _keep_kernel_ranges(win_base, idx)
  rel_off = _keep_kernel_ranges(rel_off, idx)
  win_bytes = ((span_elems * dt.itemsize + 63) // 64) * 64
  if win_bytes <= 0 or win_bytes > budget: return None
  # Ensure bulk read stays within buffer bounds (clamp at runtime if independent vmax overestimates)
  buf_bytes = ((mem.max_numel() * dt.itemsize + 63) // 64) * 64
  needs_clamp = not isinstance(win_base.vmax, int) or (win_base.vmax * dt.itemsize + win_bytes) > buf_bytes
  if win_bytes > buf_bytes: win_bytes = buf_bytes
  # Hoist DMA out of the longest innermost suffix of `loops` that `win_base` does not depend on
  hoist: list[UOp] = []
  for r in reversed(loops):
    if r not in win_base.ranges: hoist.append(r)
    else: break
  hoist.reverse()
  return AccessPattern(dt, AccessKind.L1_WINDOW, win_base, canon,
                       window_base=win_base, window_bytes=win_bytes,
                       clamp_buf_bytes=buf_bytes if needs_clamp else 0,
                       rel_idx=rel_off, hoist_loops=tuple(hoist))

def analyze_access(u:UOp, upcasts:list[UOp], *, canonical_order:list[UOp]|None=None,
                   loops:list[UOp]|None=None, allow_transpose:bool=False,
                   l1_window_budget:int=L1_WINDOW_MAX_BYTES) -> AccessPattern:
  """Classify a LOAD or STORE UOp into the cheapest Blackhole NoC DMA AccessPattern."""
  assert u.op in (Ops.LOAD, Ops.STORE), f"expected LOAD/STORE, got {u.op}"
  mem, idx = u.src[0].src
  dt = mem.dtype
  is_store = u.op is Ops.STORE
  gated = len(u.src) > (2 if is_store else 1)
  gate = u.src[2] if gated else None
  up_set = set(upcasts)
  tile_elems = math.prod(int(r.vmax) + 1 for r in upcasts) if upcasts else 1
  # A gate independent of UPCAST ranges is tile-uniform (can guard a bulk DMA directly!)
  lane_gated = gate is not None and bool(_direct_upcasts(gate, up_set))
  tile_gate = gate if (gate is not None and not lane_gated) else None

  def _fallback(canon:tuple[UOp, ...]) -> AccessPattern:
    if tile_elems == 1:
      return AccessPattern(dt, AccessKind.SCALAR, _cc(0), canon, tile_gate=tile_gate)
    if not is_store and l1_window_budget > 0:
      if (win := _try_l1_window(mem, idx, gate, upcasts, loops or [], canon, l1_window_budget)) is not None:
        return win
    return AccessPattern(dt, AccessKind.GATHER, _cc(0), canon, tile_gate=tile_gate)

  if idx.op_in_backward_slice_with_self(Ops.LOAD):
    return AccessPattern(dt, AccessKind.SCALAR if tile_elems == 1 else AccessKind.GATHER, _cc(0), tuple(canonical_order or upcasts), tile_gate=tile_gate)

  used_ups = _direct_upcasts(idx, up_set)
  base = _keep_kernel_ranges(idx.substitute({r: _cc(0) for r in upcasts}).simplify(), idx)

  # Tier 1: Scalar broadcast (independent of all UPCAST ranges; gated broadcasts still do 1 scalar DMA + lane mask!)
  if not used_ups:
    canon = tuple(canonical_order or upcasts)
    if tile_elems == 1:
      if not lane_gated and tile_gate is None and dt.itemsize >= 2 and _is_64b_aligned(base, dt.itemsize):
        return AccessPattern(dt, AccessKind.CONTIG, base, canon, chunk_elems=1, strided_rows=1)
      return AccessPattern(dt, AccessKind.SCALAR, base, canon, tile_gate=tile_gate)
    if not is_store:
      return AccessPattern(dt, AccessKind.BCAST, base, canon, chunk_elems=1, strided_rows=0, tile_gate=tile_gate)
    return _fallback(canon)

  # Tier 2: Check for affine strides across UPCAST ranges
  strides = _extract_affine_strides(idx, upcasts)
  if strides is not None:
    order = list(canonical_order) if canonical_order is not None else sorted(upcasts, key=lambda r: (strides[r], r.arg[1]))
    canon = tuple(order)
    ordered = [(int(r.vmax) + 1, strides[r]) for r in order]

    # Check 1D row-broadcast (e.g. 1D bias `bias[n_c]` where outer upcast has stride 0 and inner has stride 1)
    if not is_store and not lane_gated and tile_gate is None and dt.itemsize in (2, 4):
      chunk, i = 1, 0
      while i < len(ordered) and ordered[i][1] == chunk:
        chunk *= ordered[i][0]; i += 1
      if 1 < chunk < tile_elems and all(st == 0 for _, st in ordered[i:]) and (chunk * dt.itemsize) % 4 == 0:
        return AccessPattern(dt, AccessKind.ROW_BCAST, base, canon, chunk_elems=chunk, strided_rows=tile_elems // chunk)

    # Check transposed 2D contiguous tile (e.g. B.T in WMMA: strides swapped `(cols, 1)` -> `(1, rows)`)
    if allow_transpose and not is_store and not lane_gated and tile_gate is None and len(ordered) == 2 and dt.itemsize >= 2:
      (d0, s0), (d1, s1) = ordered
      if s0 == d1 and s1 == 1 and _is_64b_aligned(base, dt.itemsize):
        return AccessPattern(dt, AccessKind.CONTIG, base, canon, chunk_elems=d0 * d1, strided_rows=1, transpose=True)

    # Contiguous or 2D strided bulk DMA (allows tile-uniform gate on STORE; requires 64B alignment and >= 2B storage dtype)
    if not lane_gated and (is_store or tile_gate is None) and dt.itemsize >= 2 and _is_64b_aligned(base, dt.itemsize):
      chunk, i = 1, 0
      while i < len(ordered) and ordered[i][1] == chunk:
        chunk *= ordered[i][0]; i += 1
      if i == len(ordered):
        return AccessPattern(dt, AccessKind.CONTIG, base, canon, chunk_elems=chunk, strided_rows=1, tile_gate=tile_gate)
      if i == len(ordered) - 1 and ordered[i][1] > 0 and ((ordered[i][1] - chunk) * dt.itemsize) % 64 == 0:
        return AccessPattern(dt, AccessKind.STRIDED_2D, base, canon,
                             chunk_elems=chunk, strided_rows=ordered[i][0], row_stride_elems=ordered[i][1], tile_gate=tile_gate)
    return _fallback(canon)

  # Tier 3: Legacy 1D row-broadcast pattern `base + (lane & (k-1))`
  canon = tuple(canonical_order or upcasts)
  if not is_store and not lane_gated and tile_gate is None and len(canon) == 1 and tile_elems % 16 == 0 and dt.itemsize in (2, 4):
    lane = canon[0]
    varying = [t for t in idx.split_uop(Ops.ADD) if lane in t.ranges]
    if len(varying) == 1 and (row := varying[0]).op is Ops.AND and row.src[0] is lane and const_int(row.src[1]) == 15 \
       and is_divisible(base, 16):
      return AccessPattern(dt, AccessKind.ROW_BCAST, base, canon, chunk_elems=16, strided_rows=tile_elems // 16)

  # Tier 4 & 5: L1_WINDOW (if bounded span fits budget) or GATHER
  return _fallback(canon)
