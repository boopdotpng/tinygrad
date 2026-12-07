# flake8: noqa: E702
"""Stage tiled loads, computation, and stores into synchronized firmware role graphs."""
from __future__ import annotations
import itertools, math
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import ceildiv, prod
from tinygrad.uop import FastEnum, auto
from tinygrad.uop.ops import AxisType, Ops, UOp, UPat, PatternMatcher, graph_rewrite, NativeInfo
from tinygrad.renderer.tt.isa import ins, immediate
from tinygrad.runtime.autogen.tt import cfg, hw, tensix
from tinygrad.renderer.tt.dst import ByteRings, DstLayout, DST_HALF_SLOTS, Ring, config, alloc_dst
from tinygrad.renderer.tt.rv32 import RVOps, S0, _cc
from tinygrad.renderer.tt.sfpu import SFPUOps, build_sfpu_program, compile_sfpu_dag, param_word, _op_src

FMT_MAP: dict[DType, cfg.DataFormat] = {
  dtypes.float32: cfg.DataFormat.FLOAT32, dtypes.float16: cfg.DataFormat.FLOAT16, dtypes.bfloat16: cfg.DataFormat.FLOAT16_B,
  dtypes.int16: cfg.DataFormat.UINT16, dtypes.uint16: cfg.DataFormat.UINT16,
  dtypes.int32: cfg.DataFormat.INT32, dtypes.uint32: cfg.DataFormat.FLOAT32, dtypes.bool: cfg.DataFormat.FLOAT16_B,
}
MOP_CFG_BASE = 0xFFB80000
SEM_UNP_FREE, SEM_MATH_PACK, SEM_UNP_DONE = 0, 1, 2
RING_DEPTH = 4  # 4-slot byte rings: keeps 3-4 async batched DMA transactions in flight

def _async_tid(batch:UOp) -> UOp: return (batch & (RING_DEPTH-1)) + 4  # firmware reserves tids 0..3

def _dep_tok(dep:UOp|None) -> tuple[UOp, ...]: return (UOp(Ops.NOOP, src=(dep,)),) if dep is not None else ()

def _tt_word(w:UOp, dep:UOp|None=None) -> UOp:
  if (p:=param_word(w)) is not None:  # runtime scalar SFPLOADI: imm16 = one half of kernargs[slot], pushed through INSTRN_BUF
    val = UOp.ins(RVOps.LW, (S0, _cc(8 * p[0])), dtypes.uint32)
    return _push_tt_reg(immediate(w) | ((val >> _cc(p[1])) & _cc(0xFFFF) if p[1] else val & _cc(0xFFFF)), dep)
  return UOp.ins(w.body.arg.code, _dep_tok(dep), dtypes.void)

def _tt_seq(words:list[UOp], dep:UOp|None=None) -> UOp:
  for w in words: dep = _tt_word(w, dep)
  assert dep is not None
  return dep

def _push_tt_reg(reg:UOp, dep:UOp|None=None) -> UOp:
  return UOp.ins(RVOps.TT_PUSH_REG, (reg, *_dep_tok(dep)), dtypes.void)

def _kapi(entry:int, args:tuple[UOp, ...], dep:UOp|None=None) -> UOp:
  return UOp.ins(RVOps.CALL_KAPI, (_cc(entry), *args, *_dep_tok(dep)), dtypes.void)

def _lw_abs(addr:int, dep:UOp|None=None) -> UOp:
  return UOp.ins(RVOps.LW_ABS, (_cc(addr), *_dep_tok(dep)), dtypes.int32)

def _sw_abs(val:UOp, addr:int, dep:UOp|None=None) -> UOp:
  return UOp.ins(RVOps.SW_ABS, (val, _cc(addr), *_dep_tok(dep)), dtypes.void)

def _fence(dep:UOp|None=None) -> UOp:
  return UOp.ins(RVOps.FENCE, _dep_tok(dep), dtypes.void)

def _wait_ring(addr:int, min_val:UOp, dep:UOp|None, uid:itertools.count) -> UOp:
  """Spin-wait until `*(u32*)addr >= min_val` (monotonically increasing byte counter in GP_L1 window)."""
  loop = UOp.range(UOp(Ops.NOOP).after(dep) if dep is not None else UOp(Ops.NOOP), next(uid), dtype=dtypes.void)
  f0 = _fence(loop)
  cur = _lw_abs(addr, f0)
  return cur.backedge(loop, (cur - min_val) < _cc(0))

def _wait_ring_space(rd_addr:int, wr_bytes:UOp, ring_bytes:int, dep:UOp|None, uid:itertools.count) -> UOp:
  """Compare the outstanding byte count modulo 2**32 against the logical capacity."""
  loop = UOp.range(UOp(Ops.NOOP).after(dep) if dep is not None else UOp(Ops.NOOP), next(uid), dtype=dtypes.void)
  f0 = _fence(loop)
  rd = _lw_abs(rd_addr, f0)
  return rd.backedge(loop, (wr_bytes - rd).cast(dtypes.uint32) >= ring_bytes)

def _runtime_dma_addr(l1_addr:UOp, gpr:int, dep:UOp|None=None) -> UOp:
  """Emit SETDMAREG(2*gpr, lo16) and SETDMAREG(2*gpr+1, hi16) for `(l1_addr >> 4) - 1` via INSTRN_BUF push."""
  a16 = (l1_addr >> _cc(4)) - _cc(1)
  lo = ((a16 & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2 * gpr))
  hi = (((a16 >> _cc(16)) & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2 * gpr + 1))
  dep = _push_tt_reg(lo, dep)
  return _push_tt_reg(hi, dep)

def _consume(val:UOp) -> UOp: return UOp.ins(RVOps.ANDI, (val, _cc(0)), dtypes.int32)

def _write_mop_cfg(words:tuple[int|UOp, ...], dep:UOp|None=None) -> UOp:
  """Sync MOP expander via PC_BUF+8, write 9 MOP_CFG words at 0xFFB80000, and fence."""
  dep = _consume(_lw_abs(hw.PC_BUF + 8, dep))
  for i, w in enumerate(words): dep = _sw_abs(immediate(w), MOP_CFG_BASE + 4 * i, dep)
  return _fence(dep)

def _record_replay(body:list[UOp], dep:UOp|None=None, start:int=0) -> UOp:
  """Record `body` into TRISC replay buffer (pushed via INSTRN_BUF store, never fused .ttinsn per FPU.md)."""
  dep = _push_tt_reg(immediate(ins(tensix.REPLAY, start=start, length=len(body), execute=0, record=1)), dep)
  for w in body: dep = _tt_word(w, dep)
  return dep

@dataclass
class TileAccess:
  dtype: DType
  base_elem: UOp       # scalar element offset (in param's flat storage) for tile start
  is_bcast: bool       # True if scalar-broadcast (independent of all UPCAST ranges)
  chunk_elems: int     # contiguous elements per DMA chunk (= tile_elems when fully contiguous)
  strided_rows: int    # number of strided DMA chunks per tile (= 1 when fully contiguous)
  row_stride_elems: int  # element stride between consecutive DMA chunks (0 when strided_rows == 1)

def _const_int(u:UOp) -> int|None:
  while u.op is Ops.CAST: u = u.src[0]
  return int(u.arg) if u.op is Ops.CONST else None

def _is_divisible(u:UOp, d:int) -> bool:
  if d <= 1: return True
  while u.op in (Ops.CAST, Ops.AFTER): u = u.src[0]
  if u.op is Ops.CONST: return int(u.arg) % d == 0
  if u.op is Ops.ADD: return all(_is_divisible(s, d) for s in u.src)
  if u.op is Ops.SUB: return all(_is_divisible(s, d) for s in u.src)
  if u.op is Ops.SHL and (sh := _const_int(u.src[1])) is not None:
    return (1 << sh) % d == 0 or _is_divisible(u.src[0], d // math.gcd(d, 1 << sh))
  if u.op is Ops.MUL: return any((c := _const_int(s)) is not None and (c % d == 0 or _is_divisible(u.src[1 - i], d // math.gcd(d, abs(c))))
                                 for i, s in enumerate(u.src))
  if u.op is Ops.WHERE: return _is_divisible(u.src[1], d) and _is_divisible(u.src[2], d)
  return u.divides(d) is not None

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

def _analyze_index(idx_uop:UOp, upcasts:list[UOp], canonical_order:list[UOp]|None=None) -> tuple[UOp, bool, int, int, int, list[UOp]]:
  """Return `(base_elem, is_bcast, chunk_elems, strided_rows, row_stride_elems, canonical_upcasts)`."""
  up_set = set(upcasts)
  used_ups = _direct_upcasts(idx_uop, up_set)
  base = idx_uop.substitute({r: _cc(0) for r in upcasts}).simplify()
  # simplify also rewrites a runtime loop bound (e.g. start_pos+1) inside its RANGE. Keep the kernel's RANGE so loops still substitute.
  if (moved:={s:r for r in idx_uop.ranges if (s:=r.replace(src=tuple(x.simplify() for x in r.src))) is not r}): base = base.substitute(moved)
  if not used_ups: return base, True, 1, 1, 0, upcasts
  # Extract exact constant stride for each UPCAST range
  strides: dict[UOp, int] = {r: 0 for r in upcasts}
  for term in idx_uop.split_uop(Ops.ADD):
    t_ups = _direct_upcasts(term, up_set)
    if not t_ups: continue
    if len(t_ups) != 1: raise NotImplementedError(f"non-linear tile index term {term}")
    r = t_ups[0]
    if term is r: st = 1
    elif term.op is Ops.MUL and r in term.src:
      cs = [_const_int(s) for s in term.src if s is not r]
      if len(cs) != 1 or cs[0] is None: raise NotImplementedError(f"non-const tile stride {term}")
      st = cs[0]
    elif term.op is Ops.SHL and term.src[0] is r and (sh := _const_int(term.src[1])) is not None:
      st = 1 << sh
    else: raise NotImplementedError(f"non-affine tile stride term {term} on {r}")
    strides[r] += st
  # Order UPCAST ranges from innermost (stride 1) to outermost, matching canonical_order when provided
  order = canonical_order if canonical_order is not None else sorted(upcasts, key=lambda r: (strides[r], r.arg[1]))
  ordered = [(int(r.vmax) + 1, strides[r]) for r in order]
  # Merge contiguous inner dimensions starting from stride 1
  chunk, i = 1, 0
  while i < len(ordered) and ordered[i][1] == chunk:
    chunk *= ordered[i][0]
    i += 1
  if i == len(ordered): return base, False, chunk, 1, 0, order
  if i == len(ordered) - 1 and ordered[i][1] > 0:
    return base, False, chunk, ordered[i][0], ordered[i][1], order
  raise NotImplementedError(f"unsupported multi-strided tile layout {ordered} for {idx_uop}")

def _elem_bytes(dt:DType) -> int: return max(2,dt.itemsize)

def _input_bytes(dt:DType) -> int: return 4 if dt is dtypes.bool else max(2,dt.itemsize)

def _storage_fmt(dt:DType) -> cfg.DataFormat:
  if dt not in FMT_MAP: raise NotImplementedError(f"unsupported TT storage dtype {dt}")
  return FMT_MAP[dt]

def _l1_load(addr:UOp, dt:DType, dep:UOp) -> UOp:
  op = {1:RVOps.LB if dt in dtypes.sints else RVOps.LBU, 2:RVOps.LH if dt in dtypes.sints else RVOps.LHU, 4:RVOps.LW}[dt.itemsize]
  return UOp.ins(op, (addr, _cc(0), *_dep_tok(dep)), dt)

def _l1_store(addr:UOp, val:UOp, size:int, dep:UOp) -> UOp:
  return UOp.ins({1:RVOps.SB, 2:RVOps.SH, 4:RVOps.SW}[size], (addr, val, _cc(0), *_dep_tok(dep)), dtypes.void)

def _scalar_dma(mem:UOp, idx:UOp, dep:UOp, scratch:int, val:UOp|None=None, niu:int=0) -> tuple[UOp, UOp]:
  # NoC transfers require matching address low bits. Place a scalar at its offset within a private cache line.
  size = mem.dtype.itemsize
  off = idx * _cc(size)
  local = _cc(scratch) + (off & _cc(63))
  if val is not None: dep = _fence(_l1_store(local, val, size, dep))
  dma = _kapi(hw.KAPI_DMA, (off, S0 + _cc(8 * mem.arg.slot), local, _cc(size), _cc(0), _cc(int(val is not None)), _cc(niu)), dep)
  return dma, local

def scalar_kernel(sink:UOp) -> UOp:
  from tinygrad.codegen.late.linearizer import linearize
  dep = _kapi(hw.KAPI_NOC_INIT, (_cc(0),))
  scratch = hw.CTRL_BASE + hw.CTRL_MAX
  next_local = scratch+64
  local:dict[UOp,int] = {}
  vals:dict[UOp,UOp] = {}
  uid = itertools.count(9000)
  for u in linearize(sink):
    args = tuple(vals.get(x,x) for x in u.src)
    if u.op is Ops.BUFFER:
      local[u] = next_local
      next_local += ceildiv(u.max_numel()*u.dtype.itemsize,4)*4
      if next_local > hw.L1_SIZE: raise MemoryError("scalar buffers exceed worker L1")
    elif u.op is Ops.AFTER: vals[u] = args[0]
    elif u.op is Ops.RANGE:
      dep = vals[u] = UOp.range(args[0].after(dep),next(uid),AxisType.LOOP,dtype=u.dtype)
    elif u.op is Ops.END: dep = dep.end(args[1])
    elif u.op is Ops.IF: dep = vals[u] = UOp(Ops.IF,src=(args[0].after(dep),))
    elif u.op is Ops.ENDIF: dep = UOp(Ops.ENDIF,src=(args[0],dep))
    elif u.op in (Ops.LOAD,Ops.STORE):
      mem,idx = args[0].src
      gate = None
      if u.op is Ops.STORE and len(args) > 2:
        dep = gate = UOp(Ops.IF,src=(args[2].after(dep),))
      if u.op is Ops.LOAD and len(args) > 1: idx = args[2].where(idx,idx.const_like(0))
      if mem in local:
        addr = _cc(local[mem])+idx*mem.dtype.itemsize
        dep = _l1_load(addr,mem.dtype,dep) if u.op is Ops.LOAD else _l1_store(addr,args[1],mem.dtype.itemsize,dep)
      else:
        dep, addr = _scalar_dma(mem,idx,dep,scratch,None if u.op is Ops.LOAD else args[1])
        if u.op is Ops.LOAD: dep = _l1_load(addr,mem.dtype,dep)
      if u.op is Ops.LOAD: vals[u] = args[2].where(dep,args[1]) if len(args)>1 else dep
      if gate is not None: dep = UOp(Ops.ENDIF,src=(gate,dep))
    elif u.op is not Ops.SINK: vals[u] = u.replace(src=args)
  return UOp.sink(dep)

@lru_cache(maxsize=256)
def sfpu_program(sfpu_st:UOp, spill_base:int, n_faces:int, n_footprints:int) -> tuple[tuple[list[UOp],list[UOp],int],int]:
  raw_sfpu = compile_sfpu_dag(sfpu_st.sink(), spill_base_row=spill_base, spill_rows=2)
  spill_end = max((u.body.arg.code.field("addr") + n_faces*8 for u in raw_sfpu
                   if u.body.arg.code.op in (tensix.TensixOp.SFPLOAD, tensix.TensixOp.SFPSTORE)
                   and u.body.arg.code.field("format") == tensix.SfpuFormat.INT32 and u.body.arg.code.field("addr") >= spill_base), default=0)
  return build_sfpu_program(raw_sfpu,n_footprints),spill_end

def _tile_operands(st:UOp) -> list[UOp]:
  # Traverse value operands only. A RANGE or SPECIAL used as data is a BRISC-generated tile.
  leaves:dict[UOp,None] = {}
  @lru_cache(None)
  def index_value(x:UOp) -> bool:
    if x.op in (Ops.RANGE,Ops.SPECIAL,Ops.CONST): return True
    return x.dtype in (*dtypes.ints,dtypes.weakint,dtypes.bool) and x.op not in (Ops.LOAD,Ops.BUFFER,Ops.PARAM,Ops.AFTER,Ops.CALL) and all(
      index_value(src) for src in x.src)
  def visit(x:UOp) -> bool:
    if x.op not in (Ops.LOAD, Ops.RANGE, Ops.SPECIAL):
      if x.dtype not in (dtypes.int32,dtypes.uint32,dtypes.bool) or not index_value(x) or not x.op_in_backward_slice_with_self(Ops.RANGE,Ops.SPECIAL):
        return True
    leaves[x] = None
    return False
  st.src[1].toposort(gate=visit)
  return list(leaves)

def _dst_key(x:UOp) -> UOp:
  return x.src[0].src[0].without_after if x.op in (Ops.LOAD,Ops.STORE) and x.src[0].addrspace is AddrSpace.REG else x

def _dst_dtype(dt:DType) -> DType:
  if dt is dtypes.bool: return dtypes.float32
  if dt in (dtypes.int8,dtypes.uint8): return dtypes.uint16
  return dt if dt not in dtypes.weaks else dtypes.int32

def plan_tiles(st:UOp, rings:ByteRings, uid:itertools.count, guards:tuple[UOp,...]=(),
               shared:DstLayout|None=None, lanes:list[UOp]|None=None) -> TileLayout:
  # Partition ranges: UPCAST (in-tile), LOOP/WEAK (outer tile loops), SPECIAL (cores)
  all_ranges = [r for r in st.toposort() if r in st.ranges]
  upcasts = lanes if lanes is not None else [r for r in all_ranges if r.axis_type is AxisType.UPCAST]
  loops = [r for r in all_ranges if r.axis_type not in (AxisType.UPCAST, AxisType.GLOBAL)]

  tile_elems = prod(int(r.vmax) + 1 for r in upcasts) if upcasts else 1
  if tile_elems > 256:
    raise NotImplementedError(f"unsupported TT tile size {tile_elems}")
  n_faces = ceildiv(tile_elems, 128)  # 1 face = 8x16 = 128 elems; 2 faces = 16x16 = 256 elems
  # SFPU footprint = 4 rows x 8 even OR 8 odd cols; every <=4 rows (<=64 elems) needs BOTH even and odd footprints

  # Analyze output store & distinct input loads
  def access(u:UOp, order:list[UOp]|None=None):
    mem, idx = u.src[0].src
    try: base, bc, chunk, rows, stride, canon = _analyze_index(idx, upcasts, order)
    except NotImplementedError: base, bc, chunk, rows, stride, canon = _cc(0), False, 0, 0, 0, order or upcasts
    # Rows can go directly into packed L1 when both ends have the same low address bits on every DMA.
    aligned = _is_divisible(base, 64 // mem.dtype.itemsize) or ((base * _cc(mem.dtype.itemsize)) & _cc(63)).simplify().vmax == 0
    staged_dtype = mem.dtype.itemsize == 1
    if idx.op_in_backward_slice_with_self(Ops.LOAD): bc,rows = False,0
    if (bc and tile_elems > 1) or len(u.src) > (2 if u.op is Ops.STORE else 1) or not aligned or staged_dtype or (
      rows > 1 and (stride-chunk)*mem.dtype.itemsize % 64): rows = 0
    return TileAccess(mem.dtype, base, bc, chunk, rows, stride), canon

  out_acc, canon_ups = access(st, lanes)
  loads = _tile_operands(st)
  in_accs = {u:access(u, canon_ups)[0] if u.op is Ops.LOAD else TileAccess(dtypes.int32, _cc(0), False, 0, 0, 0) for u in loads if _dst_key(u) is u}

  # Check if innermost loop can be cleanly batched (for >=4 KiB async NoC DMA transfers)
  # Each tile in Dst is `tile_elems` elements; batching `batch` tiles per ring slot amortizes both NoC RTT and ring sync
  out_tile_bytes = tile_elems * _elem_bytes(out_acc.dtype)
  max_in_bytes = max((tile_elems * _input_bytes(a.dtype) for a in in_accs.values()), default=out_tile_bytes)
  max_tile_bytes = max(out_tile_bytes, max_in_bytes)
  has_strided = out_acc.strided_rows != 1 or any(a.strided_rows != 1 for a in in_accs.values())
  batch = 1
  if shared is None and not guards and not has_strided and len(loops) == 1 and loops[0].src[0].without_after.op in (Ops.CONST, Ops.CAST):
    n_iter = int(loops[0].vmax) + 1
    # Check if every access steps linearly by `tile_elems` along `loops[0]`
    r0 = loops[0]
    linear_ok = True
    for a in [out_acc, *in_accs.values()]:
      step = (a.base_elem.substitute({r0: _cc(1)}) - a.base_elem.substitute({r0: _cc(0)})).simplify()
      if not ((step.op is Ops.CONST and step.arg == tile_elems) or
              (step.op is Ops.CAST and step.src[0].op is Ops.CONST and step.src[0].arg == tile_elems)):
        linear_ok = False; break
    if linear_ok:
      target_b = max(1, min(4096 // max(max_tile_bytes, 64), 8))
      for cand in range(target_b, 0, -1):
        sizes = [out_tile_bytes, *(tile_elems * _input_bytes(a.dtype) for a in in_accs.values())]
        if n_iter % cand == 0 and all(cand * size % 64 == 0 for size in sizes):
          batch = cand; break

  # A face reserves one or two physical slots according to its Dst storage format.
  dst_items: list[tuple[object, int, tuple[object, ...], bool]] = []
  for ld in loads: dst_items.append((ld, n_faces, (), False))
  dst_items.append((st, n_faces, tuple(loads), False))
  formats = {u:_dst_dtype(u.dtype if u is not st else out_acc.dtype) for u in [*loads,st]}
  dst_alloc = alloc_dst(dst_items, formats=formats) if shared is None else DstLayout(
    {u:shared.slots[_dst_key(u)] for u in formats},formats,shared.peak_slots,False)

  sfpu_subs = {ld: UOp.ins(SFPUOps.LOAD, (dst_alloc.buffer(ld, n_faces),), ld.dtype if ld.dtype not in dtypes.weaks else dtypes.int32)
               for ld in loads}
  for ld,v in sfpu_subs.items():
    if ld.dtype in (dtypes.int8,dtypes.int16):
      high = UOp.ins(SFPUOps.SHL,(v,_cc(16)),dtypes.int32)
      sfpu_subs[ld] = UOp.ins(SFPUOps.SAR,(high,_cc(16)),ld.dtype)
  sfpu_val = st.src[1].substitute(sfpu_subs)
  if out_acc.dtype in (dtypes.bfloat16,dtypes.float16):
    if sfpu_val.op is Ops.CAST and sfpu_val.src[0].dtype in dtypes.floats: sfpu_val = sfpu_val.src[0]
    sfpu_val = UOp.ins(SFPUOps.ROUND_BF16 if out_acc.dtype is dtypes.bfloat16 else SFPUOps.ROUND_F16, (_op_src(sfpu_val),), out_acc.dtype)
  sfpu_st = UOp.ins(SFPUOps.STORE, (_op_src(sfpu_val), dst_alloc.buffer(st, n_faces)), dtypes.void)
  spill_base = ceildiv(dst_alloc.peak_slots, 2) * 8
  n_footprints = 2 * ceildiv(tile_elems, 64)
  _, spill_end = sfpu_program(sfpu_st,spill_base,n_faces,n_footprints)
  peak = max(dst_alloc.peak_slots, ceildiv(spill_end,8)*2)
  if peak > DST_HALF_SLOTS*2: raise MemoryError(f"SFPU tile and spills need {peak} Dst slots")
  dst_alloc = replace(dst_alloc, peak_slots=peak, double_buf=dst_alloc.double_buf and peak <= DST_HALF_SLOTS and
                      not (spill_end and dst_alloc.width(st) == 1))

  # Allocate 4-slot byte-based L1 circular buffers (pad slots so PACR 64-elem / UNPACR granules never overrun next slot)
  in_rings: dict[UOp, Ring] = {ld: rings.alloc(batch * tile_elems * _input_bytes(in_accs[ld].dtype), depth=RING_DEPTH) for ld in in_accs}
  out_ring = rings.alloc(max(batch * out_tile_bytes, 64 * _elem_bytes(out_acc.dtype)), depth=RING_DEPTH)

  return TileLayout(st, loops, tile_elems, canon_ups, in_accs, out_acc, batch, in_rings, out_ring, rings, dst_alloc, sfpu_st, spill_base, uid)

@dataclass
class TileLayout:
  st: UOp
  loops: list[UOp]
  tile_elems: int
  canon_ups: list[UOp]
  in_accs: dict[UOp, TileAccess]
  out_acc: TileAccess
  batch: int
  in_rings: dict[UOp, Ring]
  out_ring: Ring
  rings: ByteRings
  dst_alloc: DstLayout
  sfpu_store: UOp
  spill_base: int
  uid: itertools.count

  store_gate: UOp|None = None
  resident_inputs: bool = False

  @property
  def loads(self): return self.in_accs.keys()
  @property
  def n_footprints(self) -> int: return 2 * ceildiv(self.tile_elems, 64)
  @property
  def out_tile_bytes(self) -> int: return self.tile_elems * _elem_bytes(self.out_acc.dtype)
  @property
  def double_buf(self) -> bool: return self.dst_alloc.double_buf
  def sfpu_program(self, store:UOp):
    return sfpu_program(store,self.spill_base,ceildiv(self.tile_elems,128),self.n_footprints)[0]

  @property
  def total_batches(self) -> int: return prod(int(r.vmax)+1 for r in self.loops) // self.batch

  @cached_property
  def ring_inputs(self) -> dict[UOp,UOp]: return {ring.buffer:ld for ld,ring in self.in_rings.items()}

  @cached_property
  def unpack_config(self):
    fields = {ld:_unpack_fields(self,ld) for ld in self.loads}
    values:dict[cfg.Field,set[int]] = {}
    for _,sets in fields.values():
      for setting in sets: values.setdefault(setting.field,set()).add(setting.value)
    invariant = list(dict.fromkeys(s for _,sets in fields.values() for s in sets if len(values[s.field]) == 1))
    dynamic = {ld:(i,[s for s in sets if len(values[s.field]) > 1]) for ld,(i,sets) in fields.items()}
    return invariant, dynamic

  def stage_lanes(self, u:UOp, local:UOp, deps:UOp, smap:dict[UOp,UOp], write:bool=False) -> UOp:
    scratch = self.rings.data + (64 if write else 0)
    if not write and u.op is Ops.LOAD and len(u.src)==1 and len(self.canon_ups)==1 and self.tile_elems%16==0 and u.dtype.itemsize in (2,4):
      mem,idx = u.src[0].src
      lane = self.canon_ups[0]
      base = idx.substitute({lane:_cc(0)}).simplify()
      varying = [t for t in idx.split_uop(Ops.ADD) if lane in t.ranges]
      if len(varying)==1 and (row:=varying[0]).op is Ops.AND and row.src[0] is lane and _const_int(row.src[1])==15 and \
         _is_divisible(base,16) and not base.op_in_backward_slice_with_self(Ops.LOAD):
        size = 16*u.dtype.itemsize
        off = idx.substitute({**smap,lane:_cc(0)})*u.dtype.itemsize
        tmp = _cc(scratch)+(off & 63)
        dep = _kapi(hw.KAPI_DMA,(off,S0+8*mem.arg.slot,tmp,_cc(size),_cc(0),_cc(0),_cc(0)),deps)
        dep = _kapi(hw.KAPI_L1_COPY,(local,tmp,_cc(size),_cc(1),_cc(0)),dep)
        return _kapi(hw.KAPI_L1_COPY,(local+size,local,_cc(size),_cc(self.tile_elems//16-1),_cc(size)),dep)
    broadcast = None
    if not write and u.op is Ops.LOAD and (acc:=self.in_accs[u]).is_bcast and not u.src[0].src[1].op_in_backward_slice_with_self(Ops.LOAD):
      mem = u.src[0].src[0]
      off = acc.base_elem.substitute(smap)
      if len(u.src) > 1: off = (off.cast(dtypes.uint32) < mem.numel()).where(off,off.const_like(0))
      dma,ptr = _scalar_dma(mem,off,deps,scratch)
      deps = broadcast = _l1_load(ptr,mem.dtype,dma)
    lane = UOp.range(_cc(self.tile_elems).after(deps), next(self.uid), AxisType.LOOP, dtype=dtypes.int32)
    subs = smap.copy()
    div = 1
    for r in self.canon_ups:
      size = int(r.vmax)+1
      subs[r] = lane.alu(Ops.TRUNCDIV, _cc(div)).alu(Ops.TRUNCMOD, _cc(size)).cast(r.dtype)
      div *= size
    def subst(x:UOp): return x.substitute(subs)
    dep = lane
    if u.op not in (Ops.LOAD,Ops.STORE):
      value = subst(u)
      if u.dtype is dtypes.bool: value = value.where(_cc(0x3f800000),_cc(0))
      return _l1_store(local + lane*4,value,4,dep).end(lane)
    mem, idx = u.src[0].src
    dt = mem.dtype
    # An indirect gather or scatter can read more than one index level before issuing the data transfer.
    operands = [idx,*u.src[2:]]
    for ld in UOp.sink(*operands).toposort(gate=lambda x: x.op not in (Ops.RANGE,Ops.SPECIAL)):
      if ld.op is not Ops.LOAD: continue
      ptr,*mask = ld.src
      src,sub_idx = ptr.src
      offset = subst(sub_idx)
      if mask: offset = subst(mask[1]).where(offset,offset.const_like(0))
      dma,ptr_addr = _scalar_dma(src,offset,dep,scratch,niu=int(write))
      dep = _l1_load(ptr_addr,src.dtype,dma)
      subs[ld] = subst(mask[1]).where(dep,subst(mask[0])) if mask else dep
    off = subst(idx)
    size = _elem_bytes(dt) if write else _input_bytes(dt)
    addr = local + lane * size
    if write:
      val = _l1_load(addr, dtypes.uint16 if dt.itemsize == 1 else dt, dep)
      if dt is dtypes.bool: val = val.ne(0).cast(dtypes.uint8)
      if len(u.src) > 2:
        cond = UOp.range(subst(u.src[2]).cast(dtypes.int32).after(dep), next(self.uid), AxisType.LOOP)
        dep = cond
      dep, _ = _scalar_dma(mem, off, dep, scratch, val, 1)
      if len(u.src) > 2: dep = dep.end(cond)
    else:
      if len(u.src) > 1: off = subst(u.src[2]).where(off, off.const_like(0))
      if broadcast is None:
        dma, ptr = _scalar_dma(mem, off, dep, scratch)
        val = _l1_load(ptr, dt, dma)
      else: val, dma = broadcast, dep
      if len(u.src) > 1:
        alt = subst(u.src[1])
        val = subst(u.src[2]).where(val.bitcast({1:dtypes.uint8, 2:dtypes.uint16, 4:dtypes.uint32}[dt.itemsize]),
                                    alt.bitcast({1:dtypes.uint8, 2:dtypes.uint16, 4:dtypes.uint32}[dt.itemsize]).simplify())
      if dt is dtypes.bool: val = val.ne(0).where(_cc(0x3f800000), _cc(0))
      dep = _l1_store(addr, val, size, dma)
    return dep.end(lane)


class TTOps(FastEnum):
  DMA_LOAD = auto(); DMA_BCAST = auto(); DMA_STAGE = auto(); UNPACK_DST = auto()
  SFPU_EXEC = auto(); PACK = auto(); DMA_STORE = auto()
  RING_WAIT = auto(); RING_SPACE = auto(); RING_PUBLISH = auto(); RING_RELEASE = auto()
  SEM_WAIT = auto(); SEM_POST = auto(); SEM_GET = auto()
  SETUP = auto(); TILE_DRAIN = auto(); BATCH_DRAIN = auto(); DMA_READ_WAIT = auto(); DMA_ACK_WAIT = auto(); FENCE = auto()

_OWNER = {TTOps.DMA_LOAD:"brisc", TTOps.DMA_BCAST:"brisc", TTOps.DMA_STAGE:"brisc", TTOps.UNPACK_DST:"trisc0",
          TTOps.SFPU_EXEC:"trisc1", TTOps.PACK:"trisc2", TTOps.DMA_STORE:"ncrisc"}

def tile_graph(layout:TileLayout, guards:tuple[UOp,...]=(), *, enclosed:bool=False) -> UOp:
  """A ring transfer spans a batch, while each Dst edge carries one tile."""
  faces = ceildiv(layout.tile_elems,128)
  # Outer DMA batches and the inner compute tiles have different lifetimes.
  outer = [UOp.range(_cc((int(r.vmax)+1)//(layout.batch if i==0 else 1)),next(layout.uid),AxisType.LOOP)
           for i,r in enumerate(layout.loops)] if not enclosed else []
  indices = {r:(b*layout.batch if i==0 and layout.batch > 1 else b) for i,(r,b) in enumerate(zip(layout.loops,outer))}
  tile = UOp.range(_cc(layout.batch),next(layout.uid),AxisType.LOOP) if layout.batch > 1 else _cc(0)
  unpacked = []
  control = tuple(UOp(Ops.IF,src=(g.src[0].substitute(indices),)) for g in guards)
  for ld,acc in layout.in_accs.items():
    op = TTOps.DMA_BCAST if acc.is_bcast else TTOps.DMA_STAGE if not acc.strided_rows else TTOps.DMA_LOAD
    local = layout.in_rings[ld].buffer
    param = ld.src[0].src[0] if ld.op is Ops.LOAD else UOp(Ops.NOOP)
    offset = acc.base_elem.substitute(indices)*_cc(acc.dtype.itemsize)
    dma = UOp.ins(op, (local,param,offset,*outer,*control), dtypes.void)
    unpacked.append(UOp.ins(TTOps.UNPACK_DST, (layout.dst_alloc.buffer(ld,faces),local,dma,tile), dtypes.void))
  dst = layout.dst_alloc.buffer(layout.st,faces)
  math = UOp.ins(TTOps.SFPU_EXEC, (dst,layout.sfpu_store,*unpacked,*control,tile), dtypes.void)
  if _dst_key(layout.st) is not layout.st: return math.sink()
  pack = UOp.ins(TTOps.PACK, (layout.out_ring.buffer,dst,math,tile), dtypes.void)
  offset = layout.out_acc.base_elem.substitute(indices)*_cc(layout.out_acc.dtype.itemsize)
  store = UOp.ins(TTOps.DMA_STORE, (layout.st.src[0].src[0],offset,pack.end(tile) if layout.batch > 1 else pack,*outer), dtypes.void)
  for r in reversed(outer): store = store.end(r)
  for g in reversed(control): store = UOp(Ops.ENDIF,src=(g,store))
  return store.sink()

def _unpack_fields(l:TileLayout, ld:UOp) -> tuple[int,list[cfg.Set]]:
  up, acc, row = cfg.UNPACK[0], l.in_accs[ld], l.dst_alloc.row(ld)
  sz, piece = _input_bytes(acc.dtype), l.tile_elems
  fmt = (cfg.DataFormat.FLOAT32 if acc.dtype is dtypes.bool else cfg.DataFormat.UINT16) if sz != acc.dtype.itemsize else _storage_fmt(acc.dtype)
  out = fmt if l.dst_alloc.width(ld) == 1 else cfg.DataFormat.FLOAT32
  halves = 1 + int(l.double_buf)
  ctx = (list(l.loads).index(ld) * halves) % 4
  sets = [up.in_fmt(fmt), up.out_fmt(out), up.y_dim(1), up.z_dim(1), up.x_dim(piece),
          up.transpose(0), up.lf8_e4m3(0), up.override_fmt(1), up.row_stride(16*sz), up.face_stride(piece*sz),
          up.add_dst_addr_cntr(1)]
  for h in range(halves):
    i = ctx + h
    sets.extend([up.disable_zero_compress[i](1), up.context_in_fmt[i](fmt), up.context_out_fmt[i](out), up.unpack_to_dst[i](1),
                 up.tile_x_dim[i](piece), up.dst_addr[i](64 + (row + h*512//l.dst_alloc.width(ld))*16)])
  return ctx,sets

@dataclass
class Selection:
  layout: TileLayout
  dep: UOp
  flat: UOp
  tile: UOp
  smap: dict[UOp,UOp]

  @property
  def half(self): return (self.flat*_cc(self.layout.batch)+self.tile) & _cc(1)

def _stream_fill(ext:UOp, off:UOp, dst:UOp, size:int, rows:int, stride:int, along_x:bool, members:int, state:int, dep:UOp) -> UOp:
  coord = _lw_abs(hw.CORE_NOC)
  # Worker x coordinates skip columns 8 and 9. Firmware NoC rectangles forward across the gap.
  leader = (coord & ~63) + 1 if along_x else (coord & 63) + 2*64
  end = leader + (members-1 + (2 if members > 7 else 0) if along_x else (members-1)*64)
  return _kapi(hw.KAPI_STREAM_FILL,(ext,off,dst,_cc(size | rows<<24),_cc(state),(leader<<12)|end,leader,
                                    _cc(members<<24 | RING_DEPTH<<16 | stride)),dep)

def _dma_load(ctx:Selection, x:UOp) -> UOp:
  l, br_dep, br_flat, br_smap = ctx.layout, ctx.dep, ctx.flat, ctx.smap
  ld = ctx.layout.ring_inputs[x.src_without_body[0]]
  acc, rg = l.in_accs[ld], l.in_rings[ld]
  nbytes = l.batch*l.tile_elems*_input_bytes(acc.dtype)
  slot_idx = br_flat & _cc(RING_DEPTH - 1)
  l1_dst = rg.address + slot_idx * _cc(rg.slot_bytes)
  _,param,byte_off = x.src_without_body
  ext_ptr = S0 + _cc(8 * param.arg.slot) if ld.op is Ops.LOAD else S0
  tid = _async_tid(br_flat)
  # Issue async NoC0 DRAM read (contiguous or 2D strided row-gather into packed L1 tile)
  if acc.strided_rows == 0: br_dep = l.stage_lanes(ld, l1_dst, br_dep, br_smap)
  elif acc.strided_rows == 1:
    br_dep = _kapi(hw.KAPI_DMA, (byte_off, ext_ptr, l1_dst, _cc(nbytes), tid, _cc(0), _cc(0)), br_dep)
  else:
    chk_b, rstr_b = acc.chunk_elems * _input_bytes(acc.dtype), acc.row_stride_elems * _input_bytes(acc.dtype)
    sr = UOp.range(_cc(acc.strided_rows).after(br_dep), next(l.uid), AxisType.LOOP)
    br_dep = _kapi(hw.KAPI_DMA, (byte_off + sr * _cc(rstr_b), ext_ptr, l1_dst + sr * _cc(chk_b), _cc(chk_b), tid, _cc(0), _cc(0)), sr).end(sr)
  return br_dep

def _unpack(ctx:Selection, x:UOp) -> UOp:
  l, t0_dep = ctx.layout, ctx.dep
  ld = ctx.layout.ring_inputs[x.src_without_body[1]]
  rg, piece, up = l.in_rings[ld], l.tile_elems, cfg.UNPACK[0]
  i, fields = l.unpack_config[1][ld]
  if fields: t0_dep = _tt_word(config(*fields, pre_stall=(tensix.Stall.SYNC,tensix.Wait.UNPACK0)), t0_dep)
  l1_src = rg.address + (ctx.flat & _cc(RING_DEPTH-1))*rg.slot_bytes + ctx.tile*(piece*_input_bytes(l.in_accs[ld].dtype))
  t0_dep = _runtime_dma_addr(l1_src, 4, t0_dep)
  t0_dep = _tt_seq([
    ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON | tensix.Wait.UNPACK0),
    ins(tensix.WRCFG, gpr=4, wide=0, word=up.base_addr[i].word),
    *([] if not (l.double_buf) else [ins(tensix.WRCFG, gpr=4, wide=0, word=up.base_addr[i+1].word)]),
    ins(tensix.NOP), ins(tensix.NOP),
    ins(tensix.SETADCXX, counters=tensix.Adc.UNPACK0, x_end=piece - 1, x_start=0),
    ins(tensix.SETADCZW, counters=tensix.Adc.UNPACK0, mask=0xF),
    ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG),
  ], t0_dep)
  unpack = ins(tensix.UNPACR, unpacker=0, ctx=i, steps=0x11, per_ctx=1, last=1)
  if l.double_buf: t0_dep = _push_tt_reg(immediate(unpack) | (ctx.half << _cc(10)), t0_dep)
  else: t0_dep = _tt_word(unpack, t0_dep)
  return t0_dep

def _math_setup(layout:TileLayout, start:UOp, store:UOp, init_sem:bool=True) -> UOp:
  sfpu_prologue, sfpu_replay, _ = layout.sfpu_program(store)

  init: list[UOp] = []
  init.append(config(cfg.MATH.fp32_dst_acc(1), cfg.MATH.sfpu_fp32_acc(1), cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32)))
  if init_sem: init.append(ins(tensix.SEMINIT, max=2 if layout.double_buf else 1, init=0, sems=1 << SEM_MATH_PACK))
  init.append(ins(tensix.SETRWC, mask=0xF))
  init.extend(sfpu_prologue)
  dep = _tt_seq(init, start)
  # Record SFPU body + INCRWC(dst=2) into REPLAY buffer and configure TRISC1 MOP Template 1 ONCE before loop
  use_sfpu_mop = len(sfpu_replay) <= 32
  if use_sfpu_mop:
    dep = _record_replay(sfpu_replay, dep)
    rep_exec = ins(tensix.REPLAY, start=0, length=len(sfpu_replay), execute=0, record=0)
    nop = ins(tensix.NOP)
    dep = _write_mop_cfg((1, layout.n_footprints, nop, nop, nop, rep_exec, nop, rep_exec, rep_exec), dep)
  return dep

def _math(ctx:Selection,x:UOp) -> UOp:
  layout, dep = ctx.layout, ctx.dep
  _, sfpu_replay, sfpu_epi_nops = layout.sfpu_program(x.src_without_body[1])
  use_sfpu_mop = len(sfpu_replay) <= 32
  if layout.double_buf:
    offset = ctx.half << _cc(9 if layout.dst_alloc.width(layout.st) == 1 else 8)
    dep = _push_tt_reg(immediate(ins(tensix.SETC16,word=cfg.THREAD.dst_offset.word)) | offset,dep)
  else:
    dep = _tt_word(ins(tensix.SETC16, word=cfg.THREAD.dst_offset.word, value=0), dep)

  dep = _tt_word(ins(tensix.SETRWC, mask=0xF), dep)
  if use_sfpu_mop:
    dep = _tt_word(ins(tensix.MOP, template=1), dep)
  else:
    fp_r = UOp.range(_cc(layout.n_footprints).after(dep), next(layout.uid), AxisType.LOOP)
    dep = _tt_seq(sfpu_replay[:-1] + [ins(tensix.STALLWAIT, stall=tensix.Stall.MATH, wait=tensix.Wait.SFPU), sfpu_replay[-1]], fp_r).end(fp_r)
  if sfpu_epi_nops: dep = _tt_seq([ins(tensix.SFPNOP)] * sfpu_epi_nops, dep)
  return dep

def _pack_setup(layout:TileLayout, start:UOp, from_fp32:bool=False) -> UOp:
  pk, pc = cfg.PACK, cfg.PACK.ctx[0]
  width = 4 if from_fp32 else layout.dst_alloc.width(layout.st)*2
  dst_dt = layout.dst_alloc.dtypes[layout.st]
  in_fmt = _storage_fmt(dst_dt) if width == 2 else cfg.DataFormat.FLOAT32
  out_fmt = cfg.DataFormat.UINT16 if layout.out_acc.dtype.itemsize == 1 else _storage_fmt(layout.out_acc.dtype)
  init: list[UOp] = []
  init.append(config(pc.disable_zero_compress(1), pc.in_fmt(in_fmt),
                pc.out_fmt(out_fmt), pk.lf8_e4m3(0), pc.exp_section_size(0),
                pc.l1_acc(0), pc.disable_pack_zero_flags(0), pk.read_32b(int(width == 4)),
                pk.y_stride(16 * width), pk.z_stride(256 * width), pk.w_stride(1024 * width),
                pc.pack_per_xy_plane(0), pc.pack_reads_per_xy_plane(16),
                pk.edge_mask[0](0xFFFF), pk.edge_mode(0), pk.row_set_select(0), pk.row_set_mapping[0](0),
                pre_stall=(tensix.Stall.CFG, tensix.Wait.PACK0)))
  m = cfg.PACK_ADDR_MOD
  init.append(config(m[0].ysrc_incr(4), m[0].ydst_incr(4), m[1].ysrc_clear(1), m[1].ydst_clear(1), m[1].zsrc_clear(1)))
  dep = _tt_seq(init, start)
  n_pacr = max(1, ceildiv(layout.tile_elems, 64))
  if n_pacr >= 2:
    nop = ins(tensix.NOP)
    p_step, p_last = ins(tensix.PACR, addr_mod=0, last=0), ins(tensix.PACR, addr_mod=1, last=1)
    dep = _write_mop_cfg((1, n_pacr, nop, nop, nop, p_step, nop, p_last, p_last), dep)
  return dep

def _pack(ctx:Selection,out_row:int|UOp) -> UOp:
  layout, dep = ctx.layout, ctx.dep
  pc, n_pacr = cfg.PACK.ctx[0], ceildiv(layout.tile_elems,64)
  if isinstance(out_row,UOp):
    for dim,value in ((3,out_row>>6),(1,out_row&63)):
      dep = _push_tt_reg(immediate(ins(tensix.SETADC,counters=tensix.Adc.PACK,dim=dim))+value,dep)
  else:
    if layout.double_buf:
      half2 = ctx.half
      # SETADC W = (out_row // 64) + half2 * 4 (half 0: W=0..3, half 1: W=4..7)
      w_base = ins(tensix.SETADC, counters=tensix.Adc.PACK, channel=0, dim=3, value=out_row // 64)
      dep = _push_tt_reg(immediate(w_base) + (half2 << _cc(3 if layout.dst_alloc.width(layout.st) == 1 else 2)), dep)
    else:
      dep = _tt_word(ins(tensix.SETADC, counters=tensix.Adc.PACK, channel=0, dim=3, value=out_row // 64), dep)
    dep = _tt_word(ins(tensix.SETADC, counters=tensix.Adc.PACK, channel=0, dim=1, value=out_row % 64), dep)
  slot2 = ctx.flat & _cc(RING_DEPTH - 1)
  l1_out = layout.out_ring.address + slot2 * _cc(layout.out_ring.slot_bytes) + ctx.tile * layout.out_tile_bytes
  dep = _runtime_dma_addr(l1_out, 6, dep)
  dep = _tt_seq([
    ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON | tensix.Wait.PACK0),
    ins(tensix.WRCFG, gpr=6, wide=0, word=pc.l1_dest_addr.word),
    ins(tensix.NOP), ins(tensix.NOP),
    ins(tensix.SETADCXX, counters=tensix.Adc.PACK, x_end=15, x_start=0),
    ins(tensix.SETADCXY, counters=tensix.Adc.PACK, mask=0x9),
    ins(tensix.SETADCZW, counters=tensix.Adc.PACK, mask=0x5),
    ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.PACK0),
    ins(tensix.MOP, template=1) if n_pacr >= 2 else ins(tensix.PACR, addr_mod=1, last=1),
    ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.PACK0),
  ], dep)
  return dep

def _dma_store(ctx:Selection,x:UOp) -> UOp:
  layout, dep, flat, smap = ctx.layout, ctx.dep, ctx.flat, ctx.smap
  batch_out_bytes = layout.batch*layout.out_tile_bytes
  nc_slot = flat & _cc(RING_DEPTH-1)
  nc_l1 = layout.out_ring.address + nc_slot * _cc(layout.out_ring.slot_bytes)
  param,nc_off = x.src_without_body
  nc_ext = S0 + _cc(8 * param.arg.slot)
  nc_tid = _async_tid(flat)
  gate = None
  if layout.store_gate is not None: dep = gate = UOp(Ops.IF,src=(layout.store_gate.substitute(smap).after(dep),))
  # Async NoC1 write (contiguous or 2D strided row-scatter)! Wait only for writes to leave L1 (`writes=1`) before freeing ring slot
  if layout.out_acc.strided_rows == 0: dep = layout.stage_lanes(layout.st, nc_l1, dep, smap, write=True)
  elif layout.out_acc.strided_rows == 1:
    dep = _kapi(hw.KAPI_DMA, (nc_off, nc_ext, nc_l1, _cc(batch_out_bytes), nc_tid, _cc(1), _cc(1)), dep)
  else:
    elem_bytes = _elem_bytes(layout.out_acc.dtype)
    chk_b, rstr_b = layout.out_acc.chunk_elems * elem_bytes, layout.out_acc.row_stride_elems * elem_bytes
    sr = UOp.range(_cc(layout.out_acc.strided_rows).after(dep), next(layout.uid), AxisType.LOOP)
    dep = _kapi(hw.KAPI_DMA, (nc_off + sr * _cc(rstr_b), nc_ext, nc_l1 + sr * _cc(chk_b), _cc(chk_b), nc_tid, _cc(1), _cc(1)), sr).end(sr)
  if gate is not None: dep = UOp(Ops.ENDIF,src=(gate,dep))
  dep = _kapi(hw.KAPI_DMA_WAIT, (nc_tid, _cc(1), _cc(1)), dep)
  return dep

def _ring_sync(ctx:Selection, x:UOp):
  op, (ptr, size) = x.body.arg.code, x.src_without_body
  nbytes, addr = _const_int(size), _const_int(ptr)
  assert nbytes is not None and addr is not None
  if op is TTOps.RING_SPACE: return _wait_ring_space(addr,ctx.flat*nbytes,RING_DEPTH*nbytes,ctx.dep,ctx.layout.uid)
  mark = (ctx.flat+1)*nbytes
  if op is TTOps.RING_WAIT: return _wait_ring(addr,mark,ctx.dep,ctx.layout.uid)
  return _sw_abs(mark,addr,ctx.dep)

def _sem_sync(ctx:Selection, x:UOp):
  mask, *args = [_const_int(s) for s in x.src_without_body]
  assert mask is not None
  if x.body.arg.code is TTOps.SEM_WAIT: return _tt_word(ins(tensix.SEMWAIT, sems=mask, stall=args[0], cond=args[1]),ctx.dep)
  return _tt_word(ins(tensix.SEMPOST if x.body.arg.code is TTOps.SEM_POST else tensix.SEMGET, sems=mask),ctx.dep)

def _pattern(op:TTOps): return UPat(Ops.CALL,src=(UPat(Ops.NATIVE,arg=NativeInfo(op)),),allow_any_len=True,name="x")

def _unpack_setup(ctx:Selection, init_sem:bool=True) -> UOp:
  l = ctx.layout
  return _tt_seq([*([ins(tensix.SEMINIT,max=1+int(l.double_buf),sems=(1<<SEM_UNP_FREE)|(1<<SEM_UNP_DONE))] if init_sem else []),
                  config(cfg.THREAD.srca_override_addr(0)),config(*l.unpack_config[0],pre_stall=(tensix.Stall.SYNC,tensix.Wait.UNPACK0))],ctx.dep)

def _drain(ctx:Selection, unit:int) -> UOp: return _tt_word(ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=unit),ctx.dep)

_SYNC = PatternMatcher([(_pattern(op), _ring_sync) for op in (TTOps.RING_SPACE,TTOps.RING_WAIT,TTOps.RING_PUBLISH,TTOps.RING_RELEASE)] +
                       [(_pattern(op), _sem_sync) for op in (TTOps.SEM_WAIT,TTOps.SEM_POST,TTOps.SEM_GET)] + [
                         (_pattern(TTOps.BATCH_DRAIN),lambda ctx,x: _consume(_lw_abs(hw.PC_BUF+4,ctx.dep))),
                         (_pattern(TTOps.FENCE),lambda ctx,x: _fence(ctx.dep))])
_ISEL = {
  "brisc":PatternMatcher([(_pattern(op),_dma_load) for op in (TTOps.DMA_LOAD,TTOps.DMA_BCAST,TTOps.DMA_STAGE)] + [
    (_pattern(TTOps.SETUP),lambda ctx,x: _kapi(hw.KAPI_NOC_INIT,(_cc(0),),ctx.dep)),
    (_pattern(TTOps.DMA_READ_WAIT),lambda ctx,x: _kapi(hw.KAPI_DMA_WAIT,(_async_tid(ctx.flat),_cc(0),_cc(0)),ctx.dep))]),
  "trisc0":PatternMatcher([(_pattern(TTOps.UNPACK_DST),_unpack),
                           (_pattern(TTOps.SETUP),lambda ctx,x: _unpack_setup(ctx)),
                           (_pattern(TTOps.TILE_DRAIN),lambda ctx,x: _drain(ctx,tensix.Wait.UNPACK0))]),
  "trisc1":PatternMatcher([(_pattern(TTOps.SFPU_EXEC),_math),
                           (_pattern(TTOps.SETUP),lambda ctx,x: _math_setup(ctx.layout,ctx.dep,x.src_without_body[0])),
                           (_pattern(TTOps.TILE_DRAIN),lambda ctx,x: _drain(ctx,tensix.Wait.MATH|tensix.Wait.SFPU))]),
  "trisc2":PatternMatcher([(_pattern(TTOps.PACK),lambda ctx,x: _pack(ctx,x.src_without_body[1].arg.slot)),
                           (_pattern(TTOps.SETUP),lambda ctx,x: _pack_setup(ctx.layout,ctx.dep))]),
  "ncrisc":PatternMatcher([(_pattern(TTOps.DMA_STORE),_dma_store),
                           (_pattern(TTOps.SETUP),lambda ctx,x: _kapi(hw.KAPI_NOC_INIT,(_cc(1),),ctx.dep)),
                           (_pattern(TTOps.DMA_ACK_WAIT),lambda ctx,x: _kapi(hw.KAPI_DMA_WAIT,(*x.src_without_body,_cc(2),_cc(1)),ctx.dep))]),
}

def _sync(op:TTOps,*args:int): return UOp.ins(op,tuple(map(_cc,args)),dtypes.void)

def project(graph:UOp, l:TileLayout, role:str, start:UOp|None, enclosing:dict[UOp,UOp]|None=None, batch_index:UOp|None=None) -> UOp|None:
  """Project operations and crossing edges onto a role, coalescing Dst handoffs per tile and ring handoffs per batch."""
  ops = {x:_OWNER[x.body.arg.code] for x in graph.toposort() if x.op is Ops.CALL and x.body.arg.code in _OWNER}
  body = [x for x,owner in ops.items() if owner == role]
  if not body: return start
  before:list[UOp] = []
  after:list[UOp] = []
  tile_before:list[UOp] = []
  tile_after:list[UOp] = []
  local = {ring.buffer:(ring,l.batch*l.tile_elems*_input_bytes(l.in_accs[ld].dtype)) for ld,ring in l.in_rings.items()}
  local[l.out_ring.buffer] = (l.out_ring,l.batch*l.out_tile_bytes)
  def add(seq, op, *args):
    u = _sync(op,*args)
    if u not in seq: seq.append(u)
  for consumer, dst in ops.items():
    for edge in consumer.src_without_body:
      producer = edge.src[0] if edge.op is Ops.END else edge
      if producer not in ops or (src:=ops[producer]) == dst: continue
      if src=="brisc" and l.resident_inputs: continue
      buf = producer.src_without_body[0]
      if buf.addrspace is AddrSpace.LOCAL:
        ring, size = local[buf]
        if role == src:
          add(before,TTOps.RING_SPACE,ring.rd_ptr,size)
          add(after,TTOps.RING_PUBLISH,ring.wr_ptr,size)
        if role == dst:
          add(before,TTOps.RING_WAIT,ring.wr_ptr,size)
          add(after,TTOps.RING_RELEASE,ring.rd_ptr,size)
      else:
        assert buf.addrspace is AddrSpace.REG
        done = 1 << (SEM_UNP_DONE if src == "trisc0" else SEM_MATH_PACK)
        free = (1 << SEM_UNP_FREE) if src == "trisc0" else done
        if role == src:
          stall = tensix.Stall.UNPACK if src == "trisc0" else tensix.Stall.MATH | tensix.Stall.SFPU
          add(tile_before,TTOps.SEM_WAIT,free,stall|tensix.Stall.SYNC,tensix.SemWait.STALL_ON_MAX)
          if free != done: add(tile_after,TTOps.SEM_POST,free)
          add(tile_after,TTOps.SEM_POST,done)
        if role == dst:
          stall = tensix.Stall.MATH|tensix.Stall.SFPU if dst == "trisc1" else tensix.Stall.TDMA|tensix.Stall.PACK
          add(tile_before,TTOps.SEM_WAIT,done,stall|tensix.Stall.SYNC,tensix.SemWait.STALL_ON_ZERO)
          if dst == "trisc1": add(tile_before,TTOps.SEM_GET,done)
          else: add(tile_after,TTOps.SEM_GET,done | ((1<<SEM_UNP_FREE) if l.loads and enclosing is None else 0))
          if enclosing is not None and dst == "trisc1": add(tile_after,TTOps.SEM_GET,free)
  ctx = Selection(l,start if start is not None else UOp(Ops.NOOP),_cc(0),_cc(0),{})
  indices:dict[UOp,UOp] = {}
  def emit(seq):
    for x in seq:
      # The role owns its dependency token. Crossing data dependencies have become sync instructions.
      args = x.src_without_body
      if x in ops: args = tuple(s.substitute(indices) for s in args[:3 if role == "brisc" else 2])
      scope = UOp(Ops.NOOP,src=(ctx.dep,ctx.flat,ctx.tile,*ctx.smap.values()))
      ctx.dep = UOp.ins(x.body.arg.code, (scope,*args), dtypes.void)
  setup_args = (body[0].src_without_body[1],) if role == "trisc1" else ()
  loops:list[UOp] = []
  predicates:list[UOp] = []
  batched = False
  if enclosing is not None:
    indices.update(enclosing)
    ctx.smap.update(enclosing)
    for r,nr in enclosing.items(): ctx.flat = ctx.flat*(int(r.vmax)+1)+nr
    if batch_index is not None: ctx.flat = batch_index
    if batch_index is None:
      if role == "trisc1": ctx.dep = _math_setup(l,ctx.dep,body[0].src_without_body[1],False)
      if role == "trisc0": ctx.dep = _unpack_setup(ctx,False)
      if role == "trisc2": ctx.dep = _pack_setup(l,ctx.dep)
    emit(before)
  else:
    emit([UOp.ins(TTOps.SETUP,setup_args,dtypes.void)])
    region = graph.src[0]
    while region.op is Ops.ENDIF:
      guard,region = region.src
      predicates.append(guard.src[0])
    while region.op is Ops.END:
      r = region.src[1]
      nr = r.replace(src=(r.src[0].after(ctx.dep),))
      indices[r] = nr
      original = l.loops[len(loops)]
      ctx.smap[original] = nr*l.batch if not loops and l.batch > 1 else nr
      ctx.flat = ctx.flat*(int(r.vmax)+1)+nr
      loops.append(nr)
      ctx.dep, region = nr, region.src[0]
    emit(before)
    pack_end = region.src_without_body[2]
    batched = pack_end.op is Ops.END and any(pack_end.src[1] in x.src_without_body for x in body)
    if batched:
      inner = pack_end.src[1]
      ctx.dep = ctx.tile = inner.replace(src=(inner.src[0].after(ctx.dep),))
  emit(tile_before)
  guards = []
  for predicate in predicates:
    gate = UOp(Ops.IF,src=(predicate.substitute(indices).after(ctx.dep),))
    guards.append(gate)
    ctx.dep = gate
  emit(body)
  for gate in reversed(guards): ctx.dep = UOp(Ops.ENDIF,src=(gate,ctx.dep))
  if tile_after and role in ("trisc0","trisc1"): emit([_sync(TTOps.TILE_DRAIN)])
  emit(tile_after)
  if batched: ctx.dep = ctx.dep.end(ctx.tile)
  if role in ("trisc0","trisc2"): emit([_sync(TTOps.BATCH_DRAIN)])
  def publish(index):
    ctx.flat = index
    emit([_sync(TTOps.DMA_READ_WAIT),*after,_sync(TTOps.FENCE)])
  if enclosing is not None:
    if role == "brisc": publish(ctx.flat)
    elif after: emit([*after,_sync(TTOps.FENCE)])
    if role == "ncrisc" and batch_index is None: emit([UOp.ins(TTOps.DMA_ACK_WAIT,(_async_tid(ctx.flat),),dtypes.void)])
    return ctx.dep
  lag = min(l.total_batches,RING_DEPTH)-1
  if role == "brisc":
    if l.total_batches >= RING_DEPTH:
      gate = UOp.range((ctx.flat >= lag).cast(dtypes.int32).after(ctx.dep),next(l.uid),AxisType.LOOP)
      ctx.dep = gate
      publish(ctx.flat-lag)
      ctx.dep = ctx.dep.end(gate)
  elif after:
    emit([*after,_sync(TTOps.FENCE)])
  for r in reversed(loops): ctx.dep = ctx.dep.end(r)
  if role == "brisc":
    count = lag if l.total_batches >= RING_DEPTH else l.total_batches
    for n in range(l.total_batches-count,l.total_batches): publish(_cc(n))
  if role == "ncrisc":
    for slot in range(min(l.total_batches,RING_DEPTH)): emit([UOp.ins(TTOps.DMA_ACK_WAIT,(_async_tid(_cc(slot)),),dtypes.void)])
  return ctx.dep

def _select_tile_op(ctx, x:UOp):
  l, patterns = ctx
  scope,*args = x.src_without_body
  dep,flat,tile,*indices = scope.src
  state = Selection(l,dep,flat,tile,dict(zip(l.loops,indices)))
  return patterns.rewrite(UOp.ins(x.body.arg.code,tuple(args),dtypes.void),state)

def select_role(role:str, graph:UOp, layout:TileLayout) -> UOp:
  patterns = _ISEL[role]+_SYNC
  return graph_rewrite(graph,_SELECT,ctx=(layout,patterns),name=f"{role} tile isel",bottom_up=True)

_SELECT = PatternMatcher([(_pattern(op),_select_tile_op) for op in TTOps])

def start_enclosed_role(role:str) -> UOp:
  dep = UOp(Ops.NOOP)
  if role in ("brisc","ncrisc"): return _kapi(hw.KAPI_NOC_INIT,(_cc(int(role=="ncrisc")),))
  if role == "trisc0": return _tt_word(ins(tensix.SEMINIT,max=1,sems=(1<<SEM_UNP_FREE)|(1<<SEM_UNP_DONE)),dep)
  if role == "trisc1": return _tt_word(ins(tensix.SEMINIT,max=1,sems=1<<SEM_MATH_PACK),dep)
  return dep

def _accumulator_kernel(sink:UOp) -> tuple[dict[str,UOp],int]:
  from tinygrad.codegen.late.linearizer import linearize
  from tinygrad.renderer.tt import ROLES
  ordered = linearize(sink)
  # Dependency edges on loop bounds have served their purpose once the statement order is fixed.
  clean = {r:r.replace(src=(r.src[0].without_after,)) for r in ordered if r.op is Ops.RANGE}
  # A residual UPCAST closed by an accumulator update is horizontal. Iterate it on the worker
  # just like an outer reduce range so each SFPU lane retains its own output element.
  updates = [u for u in ordered if u.op is Ops.STORE and _dst_key(u) is not u]
  init_ranges:dict[UOp,set[UOp]] = {}
  reduced:set[UOp] = set()
  for st in updates:
    reduced.update(set(st.ranges) - init_ranges.setdefault(_dst_key(st),set(st.ranges)))
  lanes = [clean[r] for r in reversed(ordered) if r.op is Ops.RANGE and r.axis_type is AxisType.UPCAST and r not in reduced]
  faces = ceildiv(prod(int(r.vmax)+1 for r in lanes),128)
  rings,uid = ByteRings(),itertools.count(9000)
  scopes:dict[UOp,int] = {}
  statements:list[tuple[UOp,list[UOp]]] = []
  intervals:list[tuple[int,int]] = []
  guards:list[UOp] = []
  for u in ordered:
    if u.op is Ops.IF: guards.append(u)
    elif u.op is Ops.ENDIF: guards.remove(u.src[0])
    elif u.op is Ops.RANGE and clean[u] not in lanes: scopes[u] = len(statements)
    elif u.op is Ops.END and u.src[1] in scopes: intervals.append((scopes.pop(u.src[1]),len(statements)-1))
    elif u.op is Ops.STORE:
      st = u.substitute(clean)
      ix,value,*masks = st.src
      masks.extend(g.src[0].substitute(clean) for g in guards)
      if masks:
        gate = masks[0]
        for cond in masks[1:]: gate = gate & cond
        st = ix.store(gate.where(value,ix.load())) if _dst_key(st) is not st else st.replace(src=(ix,value,gate))
      statements.append((st,[clean[r] for r in scopes]))
  # Streaming inputs and pack destinations may be accessed asynchronously on other processors.
  # Keep those separate from the math-owned accumulator region, where ordinary loop liveness applies.
  stream_keys = list(dict.fromkeys(x for st,_ in statements for x in [*_tile_operands(st),st] if _dst_key(x) is x))
  formats = {x:_dst_dtype(x.src[0].dtype if x.op is Ops.STORE else x.dtype) for x in stream_keys}
  items:list[tuple[UOp,int,tuple[UOp,...],bool]] = [(x,faces,(),False) for x in stream_keys]
  for st,_ in statements:
    key = _dst_key(st)
    operands = tuple(_dst_key(x) for x in _tile_operands(st))
    define = key not in formats
    formats[key] = _dst_dtype(st.src[0].dtype)
    items.append((key,faces if define else 0,operands+(key,),define))
  items.append((sink,0,tuple(stream_keys),False))
  shared = alloc_dst(items,loops=[(len(stream_keys)+a,len(stream_keys)+b) for a,b in intervals],formats=formats)
  stages = []
  for st,loops in statements:
    layout = plan_tiles(st,rings,uid,shared=shared,lanes=lanes)
    layout.loops = loops
    stages.append((layout,tile_graph(layout,enclosed=True)))
  if rings.data + 128 > hw.L1_SIZE: raise MemoryError("TT rings and DMA scratch exceed worker L1")
  streams = {}
  for role in ROLES:
    dep = start_enclosed_role(role)
    stack:dict[UOp,UOp] = {}
    active = False
    for l,graph in stages:
      if role in ("brisc","trisc0") and not l.loads: continue
      if role in ("trisc2","ncrisc") and _dst_key(l.st) is not l.st: continue
      active = True
      common = next((i for i,(a,b) in enumerate(zip(stack,l.loops)) if a is not b),min(len(stack),len(l.loops)))
      for r in reversed(list(stack)[common:]): dep = dep.end(stack.pop(r))
      for r in l.loops[common:]:
        dep = stack[r] = UOp.range(r.src[0].without_after.substitute(stack).after(dep),next(uid),AxisType.LOOP,dtype=r.dtype)
      projected = project(graph,l,role,dep,stack)
      assert projected is not None
      dep = select_role(role,projected,l)
    for r in reversed(stack.values()): dep = dep.end(r)
    if active: streams[role] = dep.sink()
  return streams,rings.ctrl_bytes

# Nonconstant alternate values are math operands. The data mover still masks the access itself.
_MASKED_LOAD = PatternMatcher([
  (UPat(Ops.LOAD,src=(UPat.var("ptr"),UPat.var("alt"),UPat.var("gate"))),
   lambda ptr,alt,gate: gate.where(ptr.load(alt.const_like(0),gate),alt) if alt.op is not Ops.CONST and
   not (alt.op is Ops.CAST and alt.src[0].op is Ops.CONST) else None),
])

def stage_kernel(sink:UOp) -> tuple[dict[str, UOp], int]:
  """Project a tiled kernel into its active firmware roles."""
  sink = graph_rewrite(sink,_MASKED_LOAD,name="TT masked load operands")
  stores = [u for u in sink.toposort() if u.op is Ops.STORE]
  from tinygrad.renderer.tt.wmma import MatrixProduct, matrix_kernel
  if products:=[u for u in sink.toposort() if u.op is Ops.CALL and isinstance(u.body.arg.code,MatrixProduct)]:
    assert len(stores) == len(products) == 1
    return matrix_kernel(stores[0],products[0])
  if any(u.op in (Ops.WMMA, Ops.REDUCE) for u in sink.toposort()):
    raise NotImplementedError("expected scalarized reductions before TT tile selection")
  if stores and all(u.dtype not in dtypes.floats and u.op is not Ops.CALL for u in sink.toposort()):
    return {"brisc": scalar_kernel(sink)}, 0
  if any(u.op is Ops.BUFFER for u in sink.toposort()): return _accumulator_kernel(sink)
  from tinygrad.renderer.tt import ROLES
  rings, uid = ByteRings(), itertools.count(9000)
  guards:dict[UOp,tuple[UOp,...]] = {}
  if any(u.op is Ops.IF for u in sink.toposort()):
    from tinygrad.codegen.late.linearizer import linearize
    stack:list[UOp] = []
    for u in linearize(sink):
      if u.op is Ops.IF: stack.append(u)
      elif u.op is Ops.ENDIF: stack.remove(u.src[0])
      elif u.op is Ops.STORE: guards[u] = tuple(stack)
  plans = [plan_tiles(st,rings,uid,guards.get(st,())) for st in stores]
  if rings.data + 128 > hw.L1_SIZE: raise MemoryError("TT rings and DMA scratch exceed worker L1")
  # Each scatter drains its acknowledged DRAM writes before the next output can start.
  phase = rings.alloc_ctrl(4) if len(plans) > 1 else 0
  streams:dict[str,UOp] = {}
  program = UOp.sink(*(tile_graph(plan,guards.get(plan.st,())).src[0] for plan in plans))
  for i,(plan,region) in enumerate(zip(plans,program.src)):
    graph = region.sink()
    for role in ROLES:
      if role in ("brisc", "trisc0") and not plan.loads: continue
      dep = streams.get(role)
      if i and role != "ncrisc": dep = _wait_ring(phase, _cc(i), dep, uid)
      dep = project(graph,plan,role,dep)
      assert dep is not None
      dep = select_role(role,dep,plan)
      if role == "ncrisc" and i+1 < len(plans): dep = _fence(_sw_abs(_cc(i+1), phase, dep))
      streams[role] = dep
  return {role:dep.sink() for role,dep in streams.items()}, rings.ctrl_bytes
