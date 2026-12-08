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
from tinygrad.renderer.tt.sfpu import SFPUOps, LANE_REDUCE, byte_pairs, dst_load, dst_store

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
    """The Dst row of the first element `idx` addresses for this layout and these unrolled ranges."""
    off = idx.src[1].get_idx().substitute({r:r.const_like(v) for r,v in env.items()})
    if lanes_of(idx) != lay.lanes: raise NotImplementedError(f"TT SFPU operand {idx.buf_uop.arg} is not laid out like its {lay.sizes} lanes")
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

  memo: dict[tuple, list[UOp]] = {}
  carried: dict[UOp, list[UOp]] = {}  # the accumulator of an unrolled store, still in LRegs
  def vec(u:UOp, lay:Layout, env:dict[UOp, int]) -> list[UOp]:
    key = (u, lay, tuple(env.items()))
    if key in memo: return memo[key]
    nf = footprints(lay.n)
    if u in carried: ret = carried[u]
    elif u.op is Ops.INDEX:
      row = place(u, lay, env)
      dt = dst.dtypes[u.buf_uop]
      ret = [dst_load(_dst(dt, row+4*(f>>1)), u.dtype, f&1) if byte_pairs(dt, u.dtype) else dst_load(_dst(dt, row+2*f), u.dtype)
             for f in range(nf)]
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
      cands = [Layout(lanes_of(v)) for v in u.src[0].toposort() if v.op is Ops.INDEX and set(lane_r) <= set(lanes_of(v))]
      if not cands or set(cands[0].lanes) != set(lay.lanes) | set(lane_r): raise NotImplementedError("TT SFPU reduction layout")
      lay_in = cands[0]
    acc: list[UOp]|None = None
    for vals in itertools.product(*(range(int(r.vmax)+1) for r in unroll)):
      x = vec(u.src[0], lay_in, env | dict(zip(unroll, vals)))
      acc = x if acc is None else [a.alu(op, b) for a,b in zip(acc, x)]
    assert acc is not None
    return lane_reduce(acc, op, u.dtype, lay_in, set(lane_r), lay) if lane_r else acc

  def lane_reduce(X:list[UOp], op:Ops, dt:DType, lay:Layout, reduced:set[UOp], out:Layout) -> list[UOp]:
    kind = {Ops.ADD:"add" if dtypes.is_float(dt) else "iadd", Ops.MAX:"max", Ops.MUL:"mul"}[op]
    if kind in ("max", "mul") and not dtypes.is_float(dt): raise NotImplementedError(f"TT SFPU lane {op} of {dt}")
    if any(z & (z-1) for z in lay.sizes): raise NotImplementedError(f"TT SFPU lane reduction over {lay.sizes}")
    ident = _const(dt, identity_element(op, dt))
    def rows4(v:UOp) -> UOp: return UOp.ins(LANE_REDUCE[("rows4", kind)], (v,), dt)
    def lanes8(v:UOp) -> UOp: return UOp.ins(LANE_REDUCE[("lanes8", kind)], (v,), dt)
    def fold(vs:list[UOp]) -> UOp: return functools.reduce(lambda a,b: a.alu(op, b), vs)
    # Element bits: 0 the footprint parity, 1-3 the lane in an 8-lane row, 4-5 the LReg row, 6+ the footprint group.
    kept = [r for r in lay.lanes if r not in reduced]
    bits = {r:(lay.strides[r].bit_length()-1, int(r.vmax).bit_length()) for r in lay.lanes}
    col_bits = {b for r in lay.lanes for b in range(bits[r][0], sum(bits[r])) if b < 4}
    kept_cols = {b for r in kept for b in range(bits[r][0], sum(bits[r])) if b < 4}
    if kept_cols and kept_cols != col_bits | set(range(4)) & {b for b in range(4) if (1 << b) < lay.n}:
      raise NotImplementedError(f"TT SFPU reduction over part of a row: {lay.sizes}")
    if lay.n % 64: X = [(iota(f) < _i(lay.n)).where(x, ident) for f,x in enumerate(X)]  # lanes past the layout hold stale Dst
    if not kept_cols:  # every column reduced: combine the parities, then the 8 lanes of each row
      X = [v for g in range(len(X)//2) for v in [lanes8(X[2*g].alu(op, X[2*g+1]))]*2]
    def key(e:UOp) -> UOp:  # the output element an input element contributes to
      k = _i(0)
      for r in kept:
        lo, w = bits[r]
        k = k + (((e >> _i(lo)) & _i((1 << w)-1)) * _i(out.strides[r]) if w else _i(0))
      return k
    if not kept: return [lanes8(fold([rows4(fold(X[p::2])) for p in (0, 1)]))]*2 if kept_cols else [rows4(fold(X[::2]))]*2
    # Each output row q gathers, per column, from the input rows whose kept bits are its element (a masked ROWS4).
    res = []
    for f in range(footprints(out.n)):
      e_out = iota(f) & _i(~0x30)
      srcs = [g for g in range(len(X)) if g % 2 == (f % 2 if kept_cols else 0)]  # reduced columns left both parities equal
      t = [rows4(fold([key(iota(g)).eq(e_out + _i(16*q)).where(X[g], ident) for g in srcs])) for q in range(4)]
      row = (iota(f) >> _i(4)) & _i(3)
      res.append(row.eq(_i(0)).where(t[0], row.eq(_i(1)).where(t[1], row.eq(_i(2)).where(t[2], t[3]))))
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
  out_dt = dst.dtypes[dest.buf_uop]
  if byte_pairs(out_dt, dest.dtype): stores = [dst_store(vals[f], _dst(out_dt, row+2*f), vals[f+1]) for f in range(0, len(vals), 2)]
  else: stores = [dst_store(v, _dst(out_dt, row+2*f)) for f,v in enumerate(vals)]
  return UOp.sink(*stores), len(vals)
