"""Host-side reference simulator for Stage-3 TTOps UOp graphs on physically tiled DRAM buffers.

Directly executes `TILE_LOAD`, `ROW_LOAD`, `SCALAR_LOAD`, `GATHER_LOAD`, `MATMUL`, `REDUCE`,
`TILE_STORE`, `ROW_STORE`, `SCALAR_STORE`, `RMW_STORE`, `SCATTER_STORE` against raw 1D physical
NumPy buffers with NaN-poisoned padding lanes to formally validate lowering before hardware emission.
"""
from __future__ import annotations
import itertools
import numpy as np
from dataclasses import dataclass
from tinygrad.dtype import AddrSpace, DType, dtypes, _to_np_dtype
from tinygrad.uop import GroupOp, Ops
from tinygrad.uop.ops import UOp, AxisType, identity_element
from tinygrad.codegen.tile import TileLayout
from tinygrad.renderer.tt.ops import TTOps, TTLoad, TTStore, TTMatmul, TTReduce

@dataclass
class LaneVal:
  arr: np.ndarray
  axes: tuple[UOp, ...]  # ordered UPCAST lane UOps matching arr.shape

def _align(vals:list[LaneVal]) -> tuple[list[np.ndarray], tuple[UOp, ...]]:
  """Broadcast a list of LaneVals to the union of their UPCAST lane axes."""
  axes = tuple(sorted({a for v in vals for a in v.axes}, key=lambda r: r.arg))
  if not axes: return [v.arr for v in vals], ()
  shape = tuple(int(a.vmax) + 1 for a in axes)
  pos = {a: i for i, a in enumerate(axes)}
  out: list[np.ndarray] = []
  for v in vals:
    if not v.axes:
      out.append(np.broadcast_to(v.arr, shape))
    else:
      # Permute v.arr to match axes order, then insert size-1 dims and broadcast
      order = [v.axes.index(a) for a in axes if a in v.axes]
      a_perm = np.transpose(v.arr, order) if order != list(range(len(v.axes))) else v.arr
      bshape = tuple(int(a.vmax) + 1 if a in v.axes else 1 for a in axes)
      out.append(np.broadcast_to(a_perm.reshape(bshape), shape))
  return out, axes

def _reorder(v:LaneVal, target_axes:tuple[UOp, ...]) -> np.ndarray:
  """Align/broadcast LaneVal to exact `target_axes` ordering."""
  if not target_axes:
    assert not v.axes, f"expected scalar LaneVal, got axes {v.axes}"
    return v.arr
  assert set(v.axes) <= set(target_axes), f"LaneVal has unexpected axes {set(v.axes) - set(target_axes)}"
  shape = tuple(int(a.vmax) + 1 for a in target_axes)
  if not v.axes: return np.broadcast_to(v.arr, shape)
  order = [v.axes.index(a) for a in target_axes if a in v.axes]
  a_perm = np.transpose(v.arr, order) if order != list(range(len(v.axes))) else v.arr
  bshape = tuple(int(a.vmax) + 1 if a in v.axes else 1 for a in target_axes)
  return np.broadcast_to(a_perm.reshape(bshape), shape)

def _np_dtype(dt:DType):
  if dt in dtypes.weaks:
    if dtypes.is_float(dt): return np.float32
    return np.int64
  return _to_np_dtype(dt) or np.float32

def _cdiv(a:np.ndarray, b:np.ndarray) -> np.ndarray:
  with np.errstate(divide="ignore", invalid="ignore"):
    return np.trunc(a / b).astype(a.dtype)

def _cmod(a:np.ndarray, b:np.ndarray) -> np.ndarray:
  return a - _cdiv(a, b) * b

def _threefry2x32(x:np.ndarray, key:np.ndarray) -> np.ndarray:
  x = x.astype(np.uint64)
  key = key.astype(np.uint64)
  x0 = (x & np.uint64(0xFFFFFFFF)).astype(np.uint32)
  x1 = (x >> np.uint64(32)).astype(np.uint32)
  k0 = (key & np.uint64(0xFFFFFFFF)).astype(np.uint32)
  k1 = (key >> np.uint64(32)).astype(np.uint32)
  ks2 = k0 ^ k1 ^ np.uint32(0x1BD11BDA)
  with np.errstate(over="ignore"):
    x0 = x0 + k0; x1 = x1 + k1
    for r, rot in enumerate((13, 15, 26, 6, 17, 29, 16, 24, 13, 15, 26, 6, 17, 29, 16, 24, 13, 15, 26, 6)):
      x0 = x0 + x1
      x1 = ((x1 << np.uint32(rot)) | (x1 >> np.uint32(32 - rot))) ^ x0
      if (r + 1) % 4 == 0:
        s = (r + 1) // 4
        k_a = (k0, k1, ks2)[s % 3]
        k_b = (k0, k1, ks2)[(s + 1) % 3]
        x0 = x0 + k_a
        x1 = x1 + k_b + np.uint32(s)
  return x0.astype(np.uint64) | (x1.astype(np.uint64) << np.uint64(32))

def _eval_alu(op:Ops, srcs:list[np.ndarray], out_dt:DType) -> np.ndarray:
  with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
    if op is Ops.NEG: return -srcs[0]
    if op is Ops.RECIP: return (1.0 / srcs[0]).astype(_np_dtype(out_dt))
    if op is Ops.EXP2: return np.exp2(srcs[0]).astype(_np_dtype(out_dt))
    if op is Ops.LOG2: return np.log2(srcs[0]).astype(_np_dtype(out_dt))
    if op is Ops.SQRT: return np.sqrt(srcs[0]).astype(_np_dtype(out_dt))
    if op is Ops.SIN: return np.sin(srcs[0]).astype(_np_dtype(out_dt))
    if op is Ops.TRUNC: return np.trunc(srcs[0]).astype(_np_dtype(out_dt))
    if op is Ops.ADD: return (srcs[0] + srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.SUB: return (srcs[0] - srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.MUL: return (srcs[0] * srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.MAX: return np.maximum(srcs[0], srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.POW: return np.power(srcs[0], srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.FDIV: return (srcs[0] / srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.DIV:
      if dtypes.is_float(out_dt): return (srcs[0] / srcs[1]).astype(_np_dtype(out_dt))
      return np.floor_divide(srcs[0], srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.MOD: return np.remainder(srcs[0], srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.TRUNCDIV: return _cdiv(srcs[0], srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.TRUNCMOD: return _cmod(srcs[0], srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.CMPLT: return srcs[0] < srcs[1]
    if op is Ops.CMPEQ: return srcs[0] == srcs[1]
    if op is Ops.CMPNE: return srcs[0] != srcs[1]
    if op is Ops.AND: return np.bitwise_and(srcs[0], srcs[1])
    if op is Ops.OR: return np.bitwise_or(srcs[0], srcs[1])
    if op is Ops.XOR: return np.bitwise_xor(srcs[0], srcs[1])
    if op is Ops.SHL: return np.left_shift(srcs[0], srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.SHR: return np.right_shift(srcs[0], srcs[1]).astype(_np_dtype(out_dt))
    if op is Ops.WHERE: return np.where(srcs[0], srcs[1], srcs[2]).astype(_np_dtype(out_dt))
    if op is Ops.MULACC: return (srcs[0] * srcs[1] + srcs[2]).astype(_np_dtype(out_dt))
    if op is Ops.THREEFRY: return _threefry2x32(srcs[0], srcs[1])
  raise NotImplementedError(f"sim ALU op {op}")

def pack_tiled(arr:np.ndarray, tl:TileLayout|None, poison:bool=True) -> np.ndarray:
  """Pack a logical NumPy array into a 1D physical tiled DRAM buffer, optionally poisoning all padding lanes."""
  if tl is None: return arr.reshape(-1).copy()
  a = arr.reshape(tl.logical_shape)
  if tl.perm: a = a.transpose(tl.perm)
  a = a.reshape(tl.view_shape)
  if poison:
    fill = np.nan if np.issubdtype(a.dtype, np.floating) else (0x7F if a.dtype == np.int8 else 0x5A5A5A5A if a.dtype == np.int32 else 0)
    padded = np.full(tl.padded_view, fill, dtype=a.dtype)
  else:
    padded = np.zeros(tl.padded_view, dtype=a.dtype)
  padded[tuple(slice(0, d) for d in tl.view_shape)] = a
  *bs, rt, ct, r, tc = tl.phys_shape
  nb = len(bs)
  perm = (*range(nb), nb, nb + 2, nb + 1, nb + 3)
  return padded.reshape((*bs, rt, r, ct, tc)).transpose(perm).reshape(-1).copy()

def unpack_tiled(raw:np.ndarray, tl:TileLayout|None, shape:tuple[int, ...]) -> np.ndarray:
  """Unpack a 1D physical tiled DRAM buffer back into a logical NumPy array."""
  if tl is None: return raw.reshape(shape).copy()
  nb = len(tl.phys_shape) - 4
  perm = (*range(nb), nb, nb + 2, nb + 1, nb + 3)
  arr = raw.reshape(tl.phys_shape).transpose(perm).reshape(tl.padded_view)[tuple(slice(0, d) for d in tl.view_shape)]
  if tl.perm:
    pshape = tuple(tl.logical_shape[i] for i in tl.perm)
    arr = arr.reshape(pshape).transpose(tuple(np.argsort(tl.perm)))
  return arr.reshape(shape).copy()

def eval_uop_sink(sink:UOp, bufs:dict[int, np.ndarray], scalar_args:dict[int, int]) -> None:
  """Execute a plain kernel SINK, with one NumPy axis per RANGE and one flat array per buffer PARAM."""
  cache: dict[UOp, LaneVal] = {}
  written: set[int] = set()
  kernel = getattr(sink.arg, "name", None) or sink.key.hex()[:12]

  def access(idx:UOp, *values:LaneVal):
    if idx.op is not Ops.INDEX or len(idx.src) != 2 or idx.src[0].op is not Ops.PARAM: raise NotImplementedError(f"eval_uop_sink: {idx.op}")
    param, off = idx.src
    buf = bufs[slot:=param.arg.slot]
    # A bare Invalid has no numeric offset, and its validity mask is false.
    offset = value(UOp.const(0) if off.is_invalid else off.get_idx())
    (offsets, valid, *data), axes = _align([offset, value(off.get_valid()), *values])
    indices = offsets[valid]
    if len(indices):
      assert indices.min() >= 0 and indices.max() < len(buf), f"{kernel} PARAM {slot} OOB: {indices.min()}..{indices.max()} for {len(buf)} elements"
    return buf, indices, valid, data, axes

  def value(u:UOp) -> LaneVal:
    if u in cache: return cache[u]
    if u.op is Ops.CONST:
      res = LaneVal(np.asarray(u.arg, dtype=_np_dtype(u.dtype)), ())
    elif u.op is Ops.PARAM and u.arg.addrspace is AddrSpace.ALU:
      res = LaneVal(np.asarray(scalar_args[u.arg.slot], dtype=_np_dtype(u.dtype)), ())
    elif u.op is Ops.RANGE:
      res = LaneVal(np.arange(u.src[0].arg, dtype=_np_dtype(u.dtype)), (u,))
    elif u.op is Ops.INDEX:
      buf, indices, valid, _, axes = access(u)
      arr = np.zeros(valid.shape, dtype=buf.dtype)
      if len(indices):
        if any(np.shares_memory(buf, bufs[s]) for s in written): raise NotImplementedError(f"eval_uop_sink: {u.op} after STORE to the same buffer")
        arr[valid] = buf[indices]
      res = LaneVal(arr, axes)
    elif u.op in (Ops.CAST, Ops.BITCAST):
      v = value(u.src[0])
      dt = _np_dtype(u.dtype)
      res = LaneVal(v.arr.astype(dt) if u.op is Ops.CAST else v.arr.view(dt), v.axes)
    elif u.op is Ops.REDUCE:
      op = u.arg[0]
      if op not in GroupOp.Reduce or any(r.op is not Ops.RANGE for r in u.src[1:]): raise NotImplementedError(f"eval_uop_sink: {u.op}")
      (arr, *_), axes = _align([value(s) for s in u.src])
      positions = tuple(axes.index(r) for r in u.src[1:])
      remaining = tuple(r for r in axes if r not in u.src[1:])
      if any(arr.shape[i] == 0 for i in positions):
        shape = tuple(arr.shape[axes.index(r)] for r in remaining)
        out = np.full(shape, identity_element(op, u.dtype), dtype=None if u.dtype is dtypes.weakint else _np_dtype(u.dtype))
      else:
        reduce = {Ops.ADD: np.add, Ops.MUL: np.multiply, Ops.MAX: np.maximum}[op].reduce
        out = reduce(arr, axis=positions, dtype=_np_dtype(u.dtype))
      res = LaneVal(out, remaining)
    elif u.op in GroupOp.ALU:
      arrs, axes = _align([value(s) for s in u.src])
      res = LaneVal(_eval_alu(u.op, arrs, u.dtype), axes)
    else: raise NotImplementedError(f"eval_uop_sink: {u.op}")
    cache[u] = res
    return res

  if sink.op is not Ops.SINK: raise NotImplementedError(f"eval_uop_sink: {sink.op}")
  structure = (Ops.END, Ops.NOOP, Ops.SINK)
  supported = GroupOp.Elementwise | {Ops.RANGE, Ops.CONST, Ops.REDUCE, Ops.STORE, Ops.INDEX, *structure}
  # PARAM sources describe buffer shapes, not executable values.
  topo = sink.toposort(gate=lambda x: x.op is not Ops.PARAM)
  for u in topo:
    if u.op not in supported or (u.op is Ops.RANGE and u.src[0].op is not Ops.CONST): raise NotImplementedError(f"eval_uop_sink: {u.op}")
  # Even a scalar store independent of its enclosing RANGE has no iterations inside a zero-trip END.
  if empty := {u for u in topo if u.op is Ops.RANGE and u.src[0].arg == 0}:
    topo = sink.toposort(gate=lambda x: x.op is not Ops.PARAM and not (x.op is Ops.END and empty.intersection(x.src[1:])))
  for u in topo:
    if u.op in structure:
      for s in u.src:
        if s.op not in (*structure, Ops.STORE): value(s)
    elif u.op is Ops.STORE:
      if len(u.src) != 2: raise NotImplementedError(f"eval_uop_sink: {u.op}")
      dest, src = u.src
      buf, indices, valid, (arr,), _ = access(dest, value(src))
      vals = arr[valid]
      if len(indices):
        order = np.argsort(indices)
        dup = indices[order[1:]] == indices[order[:-1]]
        assert np.array_equal(vals[order[1:][dup]], vals[order[:-1][dup]], equal_nan=True), f"{kernel} PARAM {dest.src[0].arg.slot}: racing writes"
        buf[indices] = vals
        written.add(dest.src[0].arg.slot)
      cache.clear()

def sim_tt_sink(tt_sink:UOp, bufs:dict[int, np.ndarray], scalar_args:dict[int, int]|None=None) -> None:
  """Execute a Stage-3 TTOps SINK directly against raw 1D physical buffers in `bufs` (in-place)."""
  scalar_args = scalar_args or {}

  def eval_uop(u:UOp, env:dict[UOp, int], cache:dict[UOp, LaneVal]) -> LaneVal:
    if u in cache: return cache[u]
    if u.op is Ops.CONST:
      res = LaneVal(np.asarray(u.arg, dtype=_np_dtype(u.dtype)), ())
    elif u.op is Ops.PARAM:
      assert u.arg.slot in scalar_args, f"missing scalar arg for slot {u.arg.slot}"
      res = LaneVal(np.asarray(scalar_args[u.arg.slot], dtype=_np_dtype(u.dtype)), ())
    elif u.op is Ops.RANGE:
      if u.axis_type is AxisType.UPCAST:
        res = LaneVal(np.arange(int(u.vmax) + 1, dtype=_np_dtype(u.dtype)), (u,))
      else:
        res = LaneVal(np.asarray(env[u], dtype=_np_dtype(u.dtype)), ())
    elif u.op is Ops.CAST:
      v = eval_uop(u.src[0], env, cache)
      res = LaneVal(v.arr.astype(_np_dtype(u.dtype)), v.axes)
    elif u.op is Ops.BITCAST:
      v = eval_uop(u.src[0], env, cache)
      res = LaneVal(v.arr.view(_np_dtype(u.dtype)), v.axes)
    elif u.op is Ops.CALL and u.body.op is Ops.NATIVE:
      code = u.body.arg.code
      if isinstance(code, TTLoad):
        _, off_u, gate_u = u.src[1:]
        buf = bufs[code.slot]
        if code.op is TTOps.TILE_LOAD:
          gv = eval_uop(gate_u, env, cache)
          tr, tc = code.shape
          batch_lanes = code.lanes[:-2]
          bshape = tuple(int(r.vmax) + 1 for r in batch_lanes)
          assert set(gv.axes) <= set(batch_lanes), f"TILE_LOAD gate axes {gv.axes} not subset of {batch_lanes}"
          if not batch_lanes:
            if bool(gv.arr):
              ov = eval_uop(off_u, env, cache)
              assert not ov.axes, "TILE_LOAD offset must match batch_lanes"
              base = int(ov.arr)
              assert 0 <= base and base + tr * tc <= len(buf), f"TILE_LOAD OOB: {base}+{tr*tc} > {len(buf)}"
              res = LaneVal(buf[base:base + tr * tc].reshape(tr, tc).copy(), code.lanes)
            else:
              res = LaneVal(np.zeros((tr, tc), dtype=buf.dtype), code.lanes)
          else:
            g_arr = _reorder(gv, batch_lanes).astype(bool)
            out = np.zeros((*bshape, tr, tc), dtype=buf.dtype)
            if np.any(g_arr):
              ov = eval_uop(off_u, env, cache)
              bases = _reorder(ov, batch_lanes).astype(np.int64)
              for idx in itertools.product(*(range(s) for s in bshape)):
                if not g_arr[idx]: continue
                b = int(bases[idx])
                assert 0 <= b and b + tr * tc <= len(buf), f"TILE_LOAD OOB: {b}+{tr*tc} > {len(buf)}"
                out[idx] = buf[b:b + tr * tc].reshape(tr, tc)
            res = LaneVal(out, code.lanes)
        elif code.op is TTOps.ROW_LOAD:
          gv = eval_uop(gate_u, env, cache)
          tc = code.shape[1]
          batch_lanes = code.lanes[:-1]
          bshape = tuple(int(r.vmax) + 1 for r in batch_lanes)
          assert set(gv.axes) <= set(batch_lanes), f"ROW_LOAD gate axes {gv.axes} not subset of {batch_lanes}"
          if not batch_lanes:
            if bool(gv.arr):
              ov = eval_uop(off_u, env, cache)
              assert not ov.axes, "ROW_LOAD offset must match batch_lanes"
              base = int(ov.arr)
              assert 0 <= base and base + tc <= len(buf), f"ROW_LOAD OOB: {base}+{tc} > {len(buf)}"
              res = LaneVal(buf[base:base + tc].copy(), code.lanes)
            else:
              res = LaneVal(np.zeros((tc,), dtype=buf.dtype), code.lanes)
          else:
            g_arr = _reorder(gv, batch_lanes).astype(bool)
            out = np.zeros((*bshape, tc), dtype=buf.dtype)
            if np.any(g_arr):
              ov = eval_uop(off_u, env, cache)
              bases = _reorder(ov, batch_lanes).astype(np.int64)
              for idx in itertools.product(*(range(s) for s in bshape)):
                if not g_arr[idx]: continue
                b = int(bases[idx])
                assert 0 <= b and b + tc <= len(buf), f"ROW_LOAD OOB: {b}+{tc} > {len(buf)}"
                out[idx] = buf[b:b + tc]
            res = LaneVal(out, code.lanes)
        elif code.op is TTOps.SCALAR_LOAD:
          gv = eval_uop(gate_u, env, cache)
          assert not gv.axes, "SCALAR_LOAD gate must be lane-free"
          if bool(gv.arr):
            ov = eval_uop(off_u, env, cache)
            assert not ov.axes, "SCALAR_LOAD offset must be lane-free"
            base = int(ov.arr)
            assert 0 <= base < len(buf), f"SCALAR_LOAD OOB: {base} >= {len(buf)}"
            res = LaneVal(np.asarray(buf[base], dtype=buf.dtype), ())
          else:
            res = LaneVal(np.asarray(0, dtype=buf.dtype), ())
        elif code.op is TTOps.GATHER_LOAD:
          ov = eval_uop(off_u, env, cache)
          gv = eval_uop(gate_u, env, cache)
          (oa, ga), axes = _align([ov, gv])
          ga_b = ga.astype(bool)
          out = np.zeros(oa.shape, dtype=buf.dtype)
          if np.any(ga_b):
            valid_idx = oa[ga_b].astype(np.int64)
            assert np.all((0 <= valid_idx) & (valid_idx < len(buf))), f"GATHER_LOAD OOB: {valid_idx.min()}..{valid_idx.max()} vs {len(buf)}"
            out[ga_b] = buf[valid_idx]
          res = LaneVal(out, axes)
        else:
          raise NotImplementedError(code.op)
      elif isinstance(code, TTMatmul):
        lhs_u, rhs_u, gate_u, *k_outer = u.src[1:]
        acc: np.ndarray|None = None
        acc_axes: tuple[UOp, ...] = ()
        k_bounds = [range(int(r.vmax) + 1) for r in k_outer]
        for k_vals in (itertools.product(*k_bounds) if k_outer else [()]):
          inner_env = {**env, **dict(zip(k_outer, k_vals))}
          icache: dict[UOp, LaneVal] = {}
          gv = eval_uop(gate_u, inner_env, icache)
          if not gv.axes and not bool(gv.arr): continue
          lv = eval_uop(lhs_u, inner_env, icache)
          rv = eval_uop(rhs_u, inner_env, icache)
          (la, ra, ga), all_axes = _align([lv, rv, gv])
          prod_arr = np.where(ga.astype(bool), la * ra, np.asarray(0, dtype=_np_dtype(u.dtype)))
          if code.k_lane is not None and code.k_lane in all_axes:
            k_pos = all_axes.index(code.k_lane)
            part = np.sum(prod_arr, axis=k_pos, dtype=_np_dtype(u.dtype))
            out_axes = all_axes[:k_pos] + all_axes[k_pos + 1:]
          else:
            part, out_axes = prod_arr.astype(_np_dtype(u.dtype)), all_axes
          if acc is None:
            acc, acc_axes = part.copy(), out_axes
          else:
            acc = (acc + part).astype(_np_dtype(u.dtype))
        if acc is None:
          # Zero iterations (e.g. all taps masked out): derive output lane axes from lhs/rhs
          out_axes = tuple(sorted((r for r in (set(lhs_u.ranges) | set(rhs_u.ranges))
                                   if r.axis_type is AxisType.UPCAST and r is not code.k_lane), key=lambda r: r.arg))
          acc = np.zeros(tuple(int(r.vmax) + 1 for r in out_axes), dtype=_np_dtype(u.dtype))
          acc_axes = out_axes
        res = LaneVal(acc, acc_axes)
      elif isinstance(code, TTReduce):
        val_u, *outer_r = u.src[1:]
        acc = None
        acc_axes = ()
        r_bounds = [range(int(r.vmax) + 1) for r in outer_r]
        for r_vals in (itertools.product(*r_bounds) if outer_r else [()]):
          inner_env = {**env, **dict(zip(outer_r, r_vals))}
          icache = {}
          vv = eval_uop(val_u, inner_env, icache)
          red_positions = tuple(vv.axes.index(a) for a in code.lane_axes if a in vv.axes)
          if red_positions:
            if code.reduce_op is Ops.ADD: part = np.sum(vv.arr, axis=red_positions, dtype=_np_dtype(u.dtype))
            elif code.reduce_op is Ops.MAX: part = np.max(vv.arr, axis=red_positions)
            elif code.reduce_op is Ops.MUL: part = np.prod(vv.arr, axis=red_positions, dtype=_np_dtype(u.dtype))
            else: raise NotImplementedError(code.reduce_op)
            out_axes = tuple(a for i, a in enumerate(vv.axes) if i not in red_positions)
          else:
            part, out_axes = vv.arr.astype(_np_dtype(u.dtype)), vv.axes
          if acc is None:
            acc, acc_axes = part.copy(), out_axes
          else:
            if code.reduce_op is Ops.ADD: acc = (acc + part).astype(_np_dtype(u.dtype))
            elif code.reduce_op is Ops.MAX: acc = np.maximum(acc, part)
            elif code.reduce_op is Ops.MUL: acc = (acc * part).astype(_np_dtype(u.dtype))
        if acc is None:
          res = LaneVal(np.asarray(identity_element(code.reduce_op, u.dtype), dtype=_np_dtype(u.dtype)), ())
        else:
          res = LaneVal(acc, acc_axes)
      else:
        raise NotImplementedError(f"unknown TTOps call {code}")
    else:
      svals = [eval_uop(s, env, cache) for s in u.src]
      arrs, axes = _align(svals)
      res = LaneVal(_eval_alu(u.op, arrs, u.dtype), axes)
    cache[u] = res
    return res

  def exec_store(node:UOp, env:dict[UOp, int]):
    if node.op is Ops.END:
      rngs = [r for r in node.src[1:] if r.op is Ops.RANGE]
      for vals in itertools.product(*(range(int(r.vmax) + 1) for r in rngs)):
        exec_store(node.src[0], {**env, **dict(zip(rngs, vals))})
      return
    if node.op is Ops.SINK:
      for s in node.src: exec_store(s, env)
      return
    assert node.op is Ops.CALL and node.body.op is Ops.NATIVE and isinstance(st := node.body.arg.code, TTStore), f"unexpected sink item {node.op}"
    _, off_u, val_u, gate_u = node.src[1:]
    cache: dict[UOp, LaneVal] = {}
    buf = bufs[st.slot]
    vv = eval_uop(val_u, env, cache)
    gv = eval_uop(gate_u, env, cache)
    if st.op is TTOps.TILE_STORE:
      assert not gv.axes and bool(gv.arr), "TILE_STORE must be unmasked"
      ov = eval_uop(off_u, env, cache)
      assert not ov.axes, "TILE_STORE offset must be lane-free"
      base, (tr, tc) = int(ov.arr), st.shape
      assert 0 <= base and base + tr * tc <= len(buf), f"TILE_STORE OOB: {base}+{tr*tc} > {len(buf)}"
      buf[base:base + tr * tc] = _reorder(vv, st.lanes).astype(buf.dtype).reshape(-1)
    elif st.op is TTOps.ROW_STORE:
      assert not gv.axes and bool(gv.arr), "ROW_STORE must be unmasked"
      ov = eval_uop(off_u, env, cache)
      assert not ov.axes, "ROW_STORE offset must be lane-free"
      base, tc = int(ov.arr), st.shape[1]
      assert 0 <= base and base + tc <= len(buf), f"ROW_STORE OOB: {base}+{tc} > {len(buf)}"
      buf[base:base + tc] = _reorder(vv, st.lanes).astype(buf.dtype).reshape(-1)
    elif st.op is TTOps.SCALAR_STORE:
      assert not gv.axes, "SCALAR_STORE gate must be lane-free"
      if bool(gv.arr):
        ov = eval_uop(off_u, env, cache)
        assert not ov.axes and not vv.axes, "SCALAR_STORE must be lane-free"
        base = int(ov.arr)
        assert 0 <= base < len(buf), f"SCALAR_STORE OOB: {base} >= {len(buf)}"
        buf[base] = vv.arr.astype(buf.dtype)
    elif st.op is TTOps.RMW_STORE:
      ov = eval_uop(off_u, env, cache)
      assert not ov.axes, "RMW_STORE offset must be lane-free"
      base, (tr, tc) = int(ov.arr), st.shape
      assert 0 <= base and base + tr * tc <= len(buf), f"RMW_STORE OOB: {base}+{tr*tc} > {len(buf)}"
      cur = buf[base:base + tr * tc].reshape(tr, tc)
      val_a = _reorder(vv, st.lanes).astype(buf.dtype)
      gate_a = _reorder(gv, st.lanes).astype(bool)
      buf[base:base + tr * tc] = np.where(gate_a, val_a, cur).reshape(-1)
    elif st.op is TTOps.SCATTER_STORE:
      ov = eval_uop(off_u, env, cache)
      (oa, va, ga), _ = _align([ov, vv, gv])
      mask = ga.astype(bool)
      if np.any(mask):
        idx = oa[mask].astype(np.int64)
        assert np.all((0 <= idx) & (idx < len(buf))), f"SCATTER_STORE OOB: {idx.min()}..{idx.max()} vs {len(buf)}"
        buf[idx] = va[mask].astype(buf.dtype)
    else:
      raise NotImplementedError(st.op)

  for item in tt_sink.src:
    exec_store(item, {})
