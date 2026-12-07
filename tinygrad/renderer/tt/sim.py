"""Reference numpy evaluator for plain tinygrad kernel SINKs (`eval_uop_sink`): one numpy axis per RANGE, NaN-poisoned tiled buffers."""
from __future__ import annotations
import itertools, random
import numpy as np
from dataclasses import dataclass
from tinygrad.dtype import AddrSpace, DType, dtypes, _to_np_dtype
from tinygrad.uop import GroupOp, Ops
from tinygrad.uop.ops import AxisType, UOp, identity_element
from tinygrad.codegen.tile import TileLayout

@dataclass
class LaneVal:
  arr: np.ndarray
  axes: tuple[UOp, ...]  # the RANGEs matching arr.shape, in order

def _align(vals:list[LaneVal]) -> tuple[list[np.ndarray], tuple[UOp, ...]]:
  """Broadcast a list of LaneVals to the union of their RANGE axes."""
  axes = tuple(sorted({a for v in vals for a in v.axes}, key=lambda r: r.arg))
  if not axes: return [v.arr for v in vals], ()
  shape = tuple(int(a.vmax) + 1 for a in axes)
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

def eval_uop_sink(sink:UOp, bufs:dict[int, np.ndarray], scalar_args:dict[int, int], *, role_seed:int|None=None) -> None:
  """Execute a plain kernel SINK, with one NumPy axis per RANGE and one flat array per buffer PARAM."""
  cache: dict[UOp, LaneVal] = {}
  written: set[int] = set()
  kernel = getattr(sink.arg, "name", None) or sink.key.hex()[:12]

  temps: dict[UOp, np.ndarray] = {}
  coords: dict[UOp, int] = {}
  def access(idx:UOp, *values:LaneVal):
    if idx.op is not Ops.INDEX or len(idx.src) != 2: raise NotImplementedError(f"eval_uop_sink: {idx.op}")
    param, off = idx.src
    while param.op is Ops.AFTER: param = param.src[0]
    slot = param.arg.slot
    buf = temps[param] if param.op is Ops.BUFFER else bufs[slot]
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
      if u in coords: res = LaneVal(np.asarray(coords[u]), ())
      else: res = LaneVal(np.arange(u.src[0].arg, dtype=_np_dtype(u.dtype)), (u,))
    elif u.op is Ops.INDEX and u.src[0].op is Ops.STAGE: res = value(u.src[0].src[0])
    elif u.op is Ops.INDEX:
      buf, indices, valid, _, axes = access(u)
      arr = np.zeros(valid.shape, dtype=buf.dtype)
      if len(indices):
        if not temps and any(np.shares_memory(buf, bufs[s]) for s in written):
          raise NotImplementedError(f"eval_uop_sink: {u.op} after STORE to the same buffer")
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
  # A worker owns its local and register files. AFTER sequences their writes, END runs its LOOPs in order.
  # Resident ranges are array dimensions. A register update can address the same accumulator from every resident K tile.
  if buffers := [b for b in sink.toposort() if b.op is Ops.BUFFER]:
    def store(st:UOp):
      dst, expr = st.src
      cache.clear()
      if expr.op in GroupOp.Reduce and dst in expr.src:
        contribution = expr.src[int(expr.src[0] is dst)]
        buf, indices, valid, (arr,), _ = access(dst, value(contribution))
        {Ops.ADD:np.add, Ops.MAX:np.maximum, Ops.MUL:np.multiply}[expr.op].at(buf, indices, arr[valid])
      else:
        buf, indices, valid, (arr,), _ = access(dst, value(expr))
        buf[indices] = arr[valid]
    def iterations(axes):
      return itertools.product(*(range(r.src[0].arg) for r in axes))
    globals_ = tuple(r for r in sink.toposort() if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL)
    from tinygrad.renderer.tt.roles import role_schedule, RING_DEPTH
    schedule = role_schedule(sink) if role_seed is not None else None
    rng = random.Random(role_seed)
    for core in iterations(globals_):
      coords.update(zip(globals_, core))
      visited: dict[UOp, tuple[int, ...]] = {}
      for b in buffers:
        dt = _np_dtype(b.dtype)
        temps[b] = np.full(b.max_numel(), np.nan if np.issubdtype(dt, np.floating) else 0, dtype=dt)
      def execute(u:UOp):
        key = tuple(coords[r] for r in u.ranges if r.axis_type is AxisType.LOOP)
        if visited.get(u) == key: return
        visited[u] = key
        if u.op is Ops.END:
          loops = tuple(r for r in u.src[1:] if r.axis_type is AxisType.LOOP)
          for step in iterations(loops):
            coords.update(zip(loops, step))
            execute(u.src[0])
          for r in loops: del coords[r]
        else:
          for src in u.src: execute(src)
          if u.op is Ops.STORE: store(u)
      if schedule is None:
        execute(sink)
        continue
      # Different versions of an L1 window occupy different ring slots. Src and Dst are single-buffered.
      slots = {b:[v.copy() for _ in range(RING_DEPTH if b.addrspace is AddrSpace.LOCAL else 1)] for b,v in temps.items()}
      published, released = dict.fromkeys(buffers,0), dict.fromkeys(buffers,0)
      def actions(program):
        for flat, step in enumerate(iterations(schedule.loops)):
          for ins in program:
            if flat % ins.period == ins.phase: yield ins, flat//ins.period, step
      threads = [actions(p) for p in schedule.programs.values()]
      heads = [next(t,None) for t in threads]
      bindings: list[dict[UOp,np.ndarray]] = [{} for _ in threads]
      while any(heads):
        ready = [i for i,h in enumerate(heads) if h is not None and
                 (h[0].op != "wait" or published[h[0].node] > h[1]) and
                 (h[0].op != "reserve" or released[h[0].node] + len(slots[h[0].node]) > h[1])]
        assert ready, f"deadlocked TT roles at {[(h[0].op,h[1],h[2]) if h else None for h in heads]}"
        i = rng.choice(ready)
        head = heads[i]
        assert head is not None
        ins, version, step = head
        b = ins.node
        if ins.op == "store":
          coords.update(zip(schedule.loops, step))
          temps.update(bindings[i])
          store(b)
        elif ins.op in ("wait","reserve"): bindings[i][b] = slots[b][version % len(slots[b])]
        elif ins.op == "publish":
          assert published[b] == version
          published[b] += 1
        elif ins.op == "release":
          assert released[b] == version
          released[b] += 1
        heads[i] = next(threads[i],None)
      assert published == released, "unconsumed TT handoff"
    return
  structure = (Ops.END, Ops.NOOP, Ops.SINK)
  supported = GroupOp.Elementwise | {Ops.RANGE, Ops.CONST, Ops.REDUCE, Ops.STORE, Ops.INDEX, Ops.STAGE, *structure}
  # PARAM sources describe buffer shapes, not executable values.
  topo = sink.toposort(gate=lambda x: x.op is not Ops.PARAM)
  for u in topo:
    if u.op not in supported or (u.op is Ops.RANGE and u.src[0].op is not Ops.CONST): raise NotImplementedError(f"eval_uop_sink: {u.op}")
    if any(s.op is Ops.STAGE for s in u.src):
      if u.op is not Ops.INDEX or u.src[0].op is not Ops.STAGE or u.src[1:] != u.src[0].src[1:] or any(r.op is not Ops.RANGE for r in u.src[1:]):
        raise NotImplementedError("eval_uop_sink: non-identity STAGE")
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
