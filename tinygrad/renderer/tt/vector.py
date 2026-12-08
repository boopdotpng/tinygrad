# flake8: noqa: E702
"""SFPU programs that move values between lanes. A value is evaluated as one LReg vector per Dst footprint of its layout; lane
reductions combine footprints elementwise and finish inside the LReg with SFPTRANSP (four rows) and SFPSHFT2 rotations (eight
lanes). Dst holds a layout's elements row-major in rows of 16, and footprint f is rows 4*(f>>1)..+3 at column parity f&1."""
from __future__ import annotations
import functools, itertools
from dataclasses import dataclass
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import ceildiv, prod
from tinygrad.uop.ops import AxisType, Ops, UOp, identity_element
from tinygrad.renderer.tt.sfpu import SFPUOps, LANE_REDUCE, ROWBCAST, byte_pairs, dst_load, dst_store, _op_src

def footprints(n:int) -> int: return 2*ceildiv(n, 64)

@dataclass(frozen=True)
class Layout:
  lanes: tuple[UOp, ...]  # outermost first, dense row-major
  @property
  def sizes(self) -> tuple[int, ...]: return tuple(int(r.vmax)+1 for r in self.lanes)
  @property
  def n(self) -> int: return prod(self.sizes)
  @property
  def strides(self) -> dict[UOp, int]: return {r:prod(self.sizes[i+1:]) for i,r in enumerate(self.lanes)}

def _dst(dtype:DType, row:int) -> UOp: return UOp.placeholder((128,), dtype, row, AddrSpace.REG, name="dst")
def _i(v:int) -> UOp: return UOp.const(v, dtypes.int32)
def _const(dt:DType, v) -> UOp: return UOp.const(v, dtypes.int32 if dt in dtypes.weaks else dt)

def vector_program(st:UOp, dst, lanes_of, iota_row:int|None, tile_stride:dict[UOp, tuple[int, int]]) -> tuple[UOp, int]:
  """The SFPU STOREs of one TRISC1 STORE whose value reduces over lanes, and how many footprints its output has. `lanes_of(idx)`
  gives the lanes of a Dst INDEX in the order its data is laid out, which can differ from the order its index expression uses."""
  def place(idx:UOp, lay:Layout, env:dict[UOp, int]) -> int:
    """The Dst row of the first element `idx` addresses for its data layout `lay` and these unrolled ranges."""
    off = idx.src[1].get_idx().substitute({r:r.const_like(v) for r,v in env.items()})
    # Only the resident (non-lane) part of the index places the operand: within a tile the data follows `lay`.
    base_u = off.substitute({r:r.const_like(0) for r in lay.lanes}).simplify()
    base = int(base_u.arg) if base_u.op is Ops.CONST else None
    if base is None: raise NotImplementedError("TT SFPU operand at a runtime Dst offset")
    tile, stride = tile_stride.get(idx.buf_uop, (lay.n, lay.n))
    if base % tile: raise NotImplementedError("TT SFPU operand starts inside a tile")
    base = base // tile * stride
    if base % 64: raise NotImplementedError("TT SFPU operand starts inside a footprint")
    return dst.row(idx.buf_uop) + base // 16
  def iota(f:int) -> UOp:
    assert iota_row is not None
    return UOp.ins(SFPUOps.LOAD, (_dst(dtypes.int, iota_row+2*f),), dtypes.int32)
  def load(idx:UOp, row:int, f:int) -> UOp:
    dt = dst.dtypes[idx.buf_uop]
    return dst_load(_dst(dt, row+4*(f>>1)), idx.dtype, f&1) if byte_pairs(dt, idx.dtype) else dst_load(_dst(dt, row+2*f), idx.dtype)

  # Regather: an operand laid out in other lanes than the layout evaluating it (a broadcast, or a permutation) is moved lane by lane.
  # Each output lane takes one element of one source footprint: rows move with ROWBCAST (a source row into all four rows), and
  # within a row of 8 lanes with ROR rotations, or for a lane broadcast to its whole row with a masked OR over rotations. Lane sets
  # are tested on the lane index the iota gives, as patterns (mask, value) of its five bits.
  def lane_index() -> UOp: return (iota(0) >> _i(1)) & _i(31)
  def select(lanes:set[int], yes:UOp, no:UOp) -> UOp:
    def cubes(S:frozenset[int], mask:int, val:int, bit:int) -> list[tuple[int, int]]:
      block = {L for L in range(32) if L & mask == val}
      if S >= block: return [(mask, val)]
      if not S: return []
      return cubes(S & {L for L in block if not L >> bit & 1}, mask | 1 << bit, val, bit-1) + \
             cubes(S & {L for L in block if L >> bit & 1}, mask | 1 << bit, val | 1 << bit, bit-1)
    ret = no
    for mask, val in cubes(frozenset(lanes), 0, 0, 4):
      if mask == 0: return yes
      t = lane_index() & _i(mask)
      if val: t = t ^ _i(val)
      ret = UOp.ins(SFPUOps.WHERE, (t, _op_src(ret), _op_src(yes)), yes.dtype)  # t is zero exactly in the selected lanes
    return ret
  def ror(v:UOp, k:int) -> UOp:
    for _ in range(k % 8): v = UOp.ins(SFPUOps.ROR, (v,), v.dtype)
    return v
  gathered: dict[tuple, UOp] = {}
  def gather(need:dict[int, tuple[int, int]], idx:UOp, row:int) -> UOp:
    """The vector whose lane L is lane Ls of footprint F of the operand `idx` at Dst `row`, for need[L] = (F, Ls)."""
    key = (idx, row, tuple(sorted(need.items())))
    if key in gathered: return gathered[key]
    pieces: list[tuple[set[int], UOp]] = []
    for F in sorted({F for F,_ in need.values()}):
      lanes = {L:Ls for L,(F2,Ls) in need.items() if F2 == F}
      x = load(idx, row, F)
      aligned = all(Ls >> 3 == L >> 3 for L,Ls in lanes.items())
      for R in sorted({None if aligned else Ls >> 3 for Ls in lanes.values()}, key=lambda r: -1 if r is None else r):
        part = {L:Ls for L,Ls in lanes.items() if aligned or Ls >> 3 == R}
        b = x if R is None else UOp.ins(ROWBCAST[R], (x,), x.dtype)
        shift = {L:((L & 7) - (Ls & 7)) & 7 for L,Ls in part.items()}
        cols = {L >> 3:set() for L in part}
        for L,Ls in part.items(): cols[L >> 3].add(Ls & 7)
        if len(set(shift.values())) == 1: v = ror(b, next(iter(shift.values())))
        elif all(len(c) == 1 for c in cols.values()):
          # each row takes one lane: keep that lane, zero the others, and OR it across the row
          v = select({8*r + next(iter(c)) for r,c in cols.items()}, b, _const(b.dtype, 0))
          for k in (4, 2, 1): v = UOp.ins(SFPUOps.OR, (v, ror(v, k)), v.dtype)
        else:
          v = ror(b, shift[min(part)])
          for k in sorted(set(shift.values()) - {shift[min(part)]}): v = select({L for L,sh in shift.items() if sh == k}, ror(b, k), v)
        pieces.append((set(part), v))
    ret = pieces[0][1]
    for lanes_, v in pieces[1:]: ret = select(lanes_, v, ret)
    gathered[key] = ret
    return ret
  def element(f:int, L:int) -> int: return 64*(f >> 1) + 16*(L >> 3) + 2*(L & 7) + (f & 1)
  def regather(u:UOp, data:Layout, row:int, lay:Layout, env:dict[UOp, int]) -> list[UOp]:
    if missing:=[r for r in data.lanes if r not in lay.strides and r not in env]:
      raise NotImplementedError(f"TT SFPU operand lanes {[r.arg for r in missing]} are neither evaluated nor unrolled")
    ret = []
    for f in range(footprints(lay.n)):
      need = {}
      for L in range(32):
        if (e:=element(f, L)) >= lay.n: continue
        s = sum((e // lay.strides[r] % (int(r.vmax)+1) if r in lay.strides else env[r]) * st for r,st in data.strides.items())
        need[L] = (2*(s >> 6) + (s & 1), 8*(s >> 4 & 3) + (s >> 1 & 7))
      ret.append(gather(need, u, row) if need else _const(u.dtype, 0))
    return ret

  memo: dict[tuple, list[UOp]] = {}
  carried: dict[UOp, list[UOp]] = {}  # the accumulator of an unrolled store, still in LRegs
  def vec(u:UOp, lay:Layout, env:dict[UOp, int]) -> list[UOp]:
    key = (u, lay, tuple(env.items()))
    if key in memo: return memo[key]
    nf = footprints(lay.n)
    if u in carried: ret = carried[u]
    elif u.op is Ops.INDEX:
      data = Layout(lanes_of(u))
      row = place(u, data, env)
      ret = [load(u, row, f) for f in range(nf)] if data == lay else regather(u, data, row, lay, env)
    elif u.op is Ops.RANGE:
      if u in env: ret = [_const(u.dtype, env[u])]*nf
      elif u in lay.strides:
        st_, sz = lay.strides[u], int(u.vmax)+1
        ret = [(iota(f) >> _i(st_.bit_length()-1) if st_ & (st_-1) == 0 else iota(f) // _i(st_)) for f in range(nf)]
        if st_*sz < lay.n: ret = [c & _i(sz-1) if sz & (sz-1) == 0 else c % _i(sz) for c in ret]
      else: raise NotImplementedError(f"TT SFPU range {u.arg} is neither a lane nor unrolled")
    elif u.op is Ops.REDUCE: ret = reduce_vec(u, lay, env)
    elif u.op in (Ops.CALL, Ops.CONST) or not u.src: ret = [u]*nf
    else:
      srcs = [vec(s, lay, env) for s in u.src]
      ret = [u.replace(src=tuple(s[f] for s in srcs)) for f in range(nf)]
    memo[key] = ret
    return ret

  def reduce_vec(u:UOp, lay:Layout, env:dict[UOp, int]) -> list[UOp]:
    op, rngs = u.arg[0], u.src[1:]
    lane_r = [r for r in rngs if r.axis_type is AxisType.UPCAST]
    unroll = [r for r in rngs if r not in lane_r]
    lay_in = lay
    if lane_r:
      # Evaluate the reduced value in an operand's own layout when one has all its lanes (no regather for it), else in a dense layout
      # lane_reduce handles: it needs the column bits of an element (0-3) either all reduced or all kept. With power-of-two sizes,
      # reduced lanes innermost and at least 16 elements own bits 0-3 entirely (all reduced); fewer than 16 reduced lanes go
      # outermost, so the kept lanes own the low bits, which covers bits 0-3 whenever the kept lanes hold 16 or more elements. Only
      # a reduction where both the kept and the reduced lanes hold fewer than 16 elements is left, and lane_reduce refuses it.
      need = set(lay.lanes) | set(lane_r)
      cands = [Layout(lanes_of(v)) for v in u.src[0].toposort() if v.op is Ops.INDEX and set(lanes_of(v)) == need]
      kept = tuple(r for r in lay.lanes if r not in lane_r)
      inner = prod(int(r.vmax)+1 for r in lane_r) >= 16
      lay_in = cands[0] if cands else Layout(kept + tuple(lane_r) if inner else tuple(lane_r) + kept)
    acc: list[UOp]|None = None
    for vals in itertools.product(*(range(int(r.vmax)+1) for r in unroll)):
      x = vec(u.src[0], lay_in, env | dict(zip(unroll, vals)))
      acc = x if acc is None else [a.alu(op, b) for a,b in zip(acc, x)]
    assert acc is not None
    return lane_reduce(acc, op, u.dtype, lay_in, set(lane_r), lay) if lane_r else acc

  def lane_reduce(X:list[UOp], op:Ops, dt:DType, lay:Layout, reduced:set[UOp], out:Layout) -> list[UOp]:
    # SFPU combines float add, max and mul and integer add in one instruction (bools are 1.0 or 0, so max and mul work as floats).
    # Any other op combines the moved lanes as ordinary values: ROWBCAST for rows, ROR for lanes.
    kind = {Ops.ADD:"add" if dtypes.is_float(dt) else "iadd", Ops.MAX:"max", Ops.MUL:"mul"}[op]
    native = kind in ("add", "iadd") or dtypes.is_float(dt) or dt is dtypes.bool
    if any(z & (z-1) for z in lay.sizes): raise NotImplementedError(f"TT SFPU lane reduction over {lay.sizes}")
    ident = _const(dt, identity_element(op, dt))
    def rows4(v:UOp) -> UOp:
      if native: return UOp.ins(LANE_REDUCE[("rows4", kind)], (v,), dt)
      return functools.reduce(lambda a,b: a.alu(op, b), [UOp.ins(ROWBCAST[r], (v,), dt) for r in range(4)])
    def lanes8(v:UOp) -> UOp:
      if native: return UOp.ins(LANE_REDUCE[("lanes8", kind)], (v,), dt)
      for k in (4, 2, 1): v = v.alu(op, ror(v, k))
      return v
    def fold(vs:list[UOp]) -> UOp: return functools.reduce(lambda a,b: a.alu(op, b), vs)
    # Element bits: 0 the footprint parity, 1-3 the lane in an 8-lane row, 4-5 the LReg row, 6+ the footprint group.
    kept = [r for r in lay.lanes if r not in reduced]
    bits = {r:(lay.strides[r].bit_length()-1, int(r.vmax).bit_length()) for r in lay.lanes}
    col_bits = {b for r in lay.lanes for b in range(bits[r][0], sum(bits[r])) if b < 4}
    kept_cols = {b for r in kept for b in range(bits[r][0], sum(bits[r])) if b < 4}
    if kept_cols and kept_cols != col_bits | set(range(4)) & {b for b in range(4) if (1 << b) < lay.n}:
      raise NotImplementedError(f"TT SFPU reduction over part of a row: {lay.sizes}")
    # lanes past the layout hold stale Dst
    X = [select({L for L in range(32) if element(f, L) < lay.n}, x, ident) for f,x in enumerate(X)]
    if not kept_cols:  # every column reduced: combine the parities, then the 8 lanes of each row
      X = [v for g in range(len(X)//2) for v in [lanes8(X[2*g].alu(op, X[2*g+1]))]*2]
    def key(e:UOp) -> UOp:  # the output element an input element contributes to (all sizes are powers of two)
      k = _i(0)
      for r in kept:
        lo, w = bits[r]
        if w: k = k + (((e >> _i(lo)) & _i((1 << w)-1)) << _i(out.strides[r].bit_length()-1))
      return k
    if not kept: return [lanes8(fold([rows4(fold(X[p::2])) for p in (0, 1)]))]*2 if kept_cols else [rows4(fold(X[::2]))]*2
    # Each output row q gathers, per column, from the input rows whose kept bits are its element (a masked ROWS4): only the input
    # footprints holding one of the row's elements take part.
    def key_of(e:int) -> int: return sum((e >> bits[r][0] & ((1 << bits[r][1])-1)) * out.strides[r] for r in kept)
    keys = [{key_of(element(g, L)) for L in range(32) if element(g, L) < lay.n} for g in range(len(X))]
    res = []
    for f in range(footprints(out.n)):
      e_out = iota(f) & _i(~0x30)
      def srcs_of(q:int) -> list[int]:
        want = {element(f, 8*q + c) for c in range(8)}
        # reduced columns left both parities equal
        return [g for g in range(len(X)) if g % 2 == (f % 2 if kept_cols else 0) and keys[g] & want] or [f % 2]
      # the input rows of an output row: where the key equals its element (the XOR is zero), else the identity
      def gather_row(q:int) -> UOp:
        return rows4(fold([UOp.ins(SFPUOps.WHERE, (key(iota(g)) ^ (e_out + _i(16*q)), _op_src(ident), X[g]), dt) for g in srcs_of(q)]))
      rows = [q for q in range(4) if element(f, 8*q) < out.n]  # output rows past the layout are don't-care
      v = gather_row(rows[0])
      for q in rows[1:]: v = select(set(range(8*q, 8*q+8)), gather_row(q), v)
      res.append(v)
    return res

  dest = st.src[0]
  lay = Layout(lanes_of(dest))
  # A STORE inside resident (WEAK) loops runs once per position: unroll them in order, the accumulator carried in LRegs.
  resident = sorted((r for r in st.ranges if r.op is Ops.RANGE and r.axis_type is AxisType.WEAK), key=lambda r:r.axis_id)
  vals: list[UOp] = []
  for pos in itertools.product(*(range(int(r.vmax)+1) for r in resident)):
    memo.clear()
    vals = vec(st.src[1], lay, dict(zip(resident, pos)))
    carried[dest] = vals
  row = place(dest, lay, {})
  if Layout(lanes_of(dest)) != lay: raise NotImplementedError("TT SFPU store in other lanes than its value")
  out_dt = dst.dtypes[dest.buf_uop]
  if byte_pairs(out_dt, dest.dtype): stores = [dst_store(vals[f], _dst(out_dt, row+2*f), vals[f+1]) for f in range(0, len(vals), 2)]
  else: stores = [dst_store(v, _dst(out_dt, row+2*f)) for f,v in enumerate(vals)]
  return UOp.sink(*stores), len(vals)
