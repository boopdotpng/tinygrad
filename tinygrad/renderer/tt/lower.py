# flake8: noqa: E702
"""Stage tiled loads, computation, and stores into synchronized firmware role graphs."""
from __future__ import annotations
import itertools
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import ceildiv, prod
from tinygrad.uop import FastEnum, auto
from tinygrad.uop.ops import AxisType, Ops, UOp, UPat, PatternMatcher, graph_rewrite, NativeInfo
from tinygrad.renderer.tt.access import AccessKind, AccessPattern, analyze_access, const_int, is_divisible, linear_step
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
  cur = _lw_abs(addr, _fence(loop))
  return cur.backedge(loop, (cur - min_val) < _cc(0))

def _wait_ring_space(rd_addr:int, wr_bytes:UOp, ring_bytes:int, dep:UOp|None, uid:itertools.count) -> UOp:
  """Compare the outstanding byte count modulo 2**32 against the logical capacity."""
  loop = UOp.range(UOp(Ops.NOOP).after(dep) if dep is not None else UOp(Ops.NOOP), next(uid), dtype=dtypes.void)
  rd = _lw_abs(rd_addr, _fence(loop))
  return rd.backedge(loop, (wr_bytes - rd).cast(dtypes.uint32) >= ring_bytes)

def _runtime_dma_addr(l1_addr:UOp, gpr:int, dep:UOp|None=None) -> UOp:
  """Emit SETDMAREG(2*gpr, lo16) and SETDMAREG(2*gpr+1, hi16) for `(l1_addr >> 4) - 1` via INSTRN_BUF push."""
  a16 = (l1_addr >> _cc(4)) - _cc(1)
  lo = ((a16 & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2 * gpr))
  hi = (((a16 >> _cc(16)) & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2 * gpr + 1))
  return _push_tt_reg(hi, _push_tt_reg(lo, dep))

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

def _elem_bytes(dt:DType) -> int: return max(2, dt.itemsize)
def _input_bytes(dt:DType) -> int: return 4 if dt is dtypes.bool else max(2, dt.itemsize)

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

def emit_window_dma(param:UOp, pat:AccessPattern, win_l1:int, smap:dict[UOp, UOp], dep:UOp) -> UOp:
  """Issue one bulk 64B-aligned NoC0 DMA loading `pat`'s L1 window into `win_l1`."""
  assert pat.window_base is not None
  byte_off = pat.window_base.substitute(smap) * _cc(pat.dtype.itemsize)
  dma_len: UOp = _cc(pat.window_bytes)
  if pat.clamp_buf_bytes > 0:
    rem = _cc(pat.clamp_buf_bytes) - byte_off
    dma_len = (rem < dma_len).where(rem, dma_len)
    gate = UOp(Ops.IF, src=((dma_len > _cc(0)).after(dep),))
    dma = _kapi(hw.KAPI_DMA, (byte_off, S0 + _cc(8 * param.arg.slot), _cc(win_l1), dma_len, _cc(0), _cc(0), _cc(0)), gate)
    return UOp(Ops.ENDIF, src=(gate, dma))
  return _kapi(hw.KAPI_DMA, (byte_off, S0 + _cc(8 * param.arg.slot), _cc(win_l1), dma_len, _cc(0), _cc(0), _cc(0)), dep)

def _lower_scalar_role(sink:UOp) -> UOp:
  """Lower an integer-only / scalar kernel to BRISC RV32 + KAPI_DMA without invoking SFPU/TRISCs."""
  from tinygrad.codegen.late.linearizer import linearize
  dep = _kapi(hw.KAPI_NOC_INIT, (_cc(0),))
  scratch = hw.CTRL_BASE + hw.CTRL_MAX
  next_local = scratch + 64
  local: dict[UOp, int] = {}
  vals: dict[UOp, UOp] = {}
  uid = itertools.count(9000)
  for u in linearize(sink):
    args = tuple(vals.get(x, x) for x in u.src)
    if u.op is Ops.BUFFER:
      local[u] = next_local
      next_local += ceildiv(u.max_numel() * u.dtype.itemsize, 4) * 4
      if next_local > hw.L1_SIZE: raise MemoryError("scalar buffers exceed worker L1")
    elif u.op is Ops.AFTER: vals[u] = args[0]
    elif u.op is Ops.RANGE: dep = vals[u] = UOp.range(args[0].after(dep), next(uid), AxisType.LOOP, dtype=u.dtype)
    elif u.op is Ops.END: dep = dep.end(args[1])
    elif u.op is Ops.IF: dep = vals[u] = UOp(Ops.IF, src=(args[0].after(dep),))
    elif u.op is Ops.ENDIF: dep = UOp(Ops.ENDIF, src=(args[0], dep))
    elif u.op in (Ops.LOAD, Ops.STORE):
      mem, idx = args[0].src
      gate = None
      if u.op is Ops.STORE and len(args) > 2: dep = gate = UOp(Ops.IF, src=(args[2].after(dep),))
      if u.op is Ops.LOAD and len(args) > 1: idx = args[2].where(idx, idx.const_like(0))
      if mem in local:
        addr = _cc(local[mem]) + idx * mem.dtype.itemsize
        dep = _l1_load(addr, mem.dtype, dep) if u.op is Ops.LOAD else _l1_store(addr, args[1], mem.dtype.itemsize, dep)
      else:
        dep, addr = _scalar_dma(mem, idx, dep, scratch, None if u.op is Ops.LOAD else args[1])
        if u.op is Ops.LOAD: dep = _l1_load(addr, mem.dtype, dep)
      if u.op is Ops.LOAD: vals[u] = args[2].where(dep, args[1]) if len(args) > 1 else dep
      if gate is not None: dep = UOp(Ops.ENDIF, src=(gate, dep))
    elif u.op is not Ops.SINK: vals[u] = u.replace(src=args)
  return UOp.sink(dep)

@lru_cache(maxsize=256)
def sfpu_program(sfpu_st:UOp, spill_base:int, n_faces:int, n_footprints:int) -> tuple[tuple[list[UOp], list[UOp], int], int]:
  raw_sfpu = compile_sfpu_dag(sfpu_st.sink(), spill_base_row=spill_base, spill_rows=2)
  spill_end = max((u.body.arg.code.field("addr") + n_faces*8 for u in raw_sfpu
                   if u.body.arg.code.op in (tensix.TensixOp.SFPLOAD, tensix.TensixOp.SFPSTORE)
                   and u.body.arg.code.field("format") == tensix.SfpuFormat.INT32 and u.body.arg.code.field("addr") >= spill_base), default=0)
  return build_sfpu_program(raw_sfpu, n_footprints), spill_end

def _tile_operands(st:UOp) -> list[UOp]:
  # Traverse value operands only. A RANGE or SPECIAL used as data is a BRISC-generated tile.
  leaves: dict[UOp, None] = {}
  @lru_cache(None)
  def index_value(x:UOp) -> bool:
    if x.op in (Ops.RANGE, Ops.SPECIAL, Ops.CONST): return True
    return x.dtype in (*dtypes.ints, dtypes.weakint, dtypes.bool) and x.op not in (Ops.LOAD, Ops.BUFFER, Ops.PARAM, Ops.AFTER, Ops.CALL) and all(
      index_value(src) for src in x.src)
  def visit(x:UOp) -> bool:
    if x.op not in (Ops.LOAD, Ops.RANGE, Ops.SPECIAL):
      if x.dtype not in (dtypes.int32, dtypes.uint32, dtypes.bool) or not index_value(x) or not x.op_in_backward_slice_with_self(Ops.RANGE, Ops.SPECIAL):
        return True
    leaves[x] = None
    return False
  st.src[1].toposort(gate=visit)
  return list(leaves)

def _dst_key(x:UOp) -> UOp:
  if x.op in (Ops.LOAD, Ops.STORE) and x.src[0].addrspace is AddrSpace.REG:
    return x.src[0].src[0].without_after if x.src[0].op is Ops.INDEX else x.src[0].without_after
  return x

def _dst_dtype(dt:DType) -> DType:
  if dt is dtypes.bool: return dtypes.float32
  if dt in (dtypes.int8, dtypes.uint8): return dtypes.uint16
  return dt if dt not in dtypes.weaks else dtypes.int32

def plan_tiles(st:UOp, rings:ByteRings, uid:itertools.count, guards:tuple[UOp, ...]=(),
               shared:DstLayout|None=None, lanes:list[UOp]|None=None,
               loops_override:list[UOp]|None=None) -> TileLayout:
  # Partition ranges: UPCAST (in-tile), LOOP/WEAK (outer tile loops), SPECIAL (cores)
  all_ranges = [r for r in st.toposort() if r in st.ranges]
  upcasts = lanes if lanes is not None else [r for r in all_ranges if r.axis_type is AxisType.UPCAST]
  loops = loops_override if loops_override is not None else [r for r in all_ranges if r.axis_type not in (AxisType.UPCAST, AxisType.GLOBAL)]

  tile_elems = prod(int(r.vmax) + 1 for r in upcasts) if upcasts else 1
  if tile_elems > 256: raise NotImplementedError(f"unsupported TT tile size {tile_elems}")
  n_faces = ceildiv(tile_elems, 128)  # 1 face = 8x16 = 128 elems; 2 faces = 16x16 = 256 elems

  # Classify output store & distinct input loads via unified AccessPattern classifier
  out_acc = analyze_access(st, upcasts, canonical_order=lanes, loops=loops) if _dst_key(st) is st \
    else AccessPattern(st.src[0].dtype, AccessKind.SCALAR, _cc(0), tuple(lanes or upcasts))
  canon_ups = list(out_acc.canon_ups)
  loads = _tile_operands(st)
  in_accs: dict[UOp, AccessPattern] = {}
  l1_windows: dict[UOp, int] = {}
  for u in loads:
    if _dst_key(u) is not u: continue
    if u.op is Ops.LOAD:
      pat = analyze_access(u, upcasts, canonical_order=canon_ups, loops=loops)
      if pat.kind is AccessKind.L1_WINDOW:
        # Reserve headroom for tile rings & scratch before allocating static L1 window
        if rings.data + pat.window_bytes + 131072 <= hw.L1_SIZE:
          l1_windows[u] = rings.alloc_raw(pat.window_bytes)
        else:
          pat = AccessPattern(pat.dtype, AccessKind.GATHER, _cc(0), pat.canon_ups, tile_gate=pat.tile_gate)
      in_accs[u] = pat
    else:
      in_accs[u] = AccessPattern(dtypes.int32, AccessKind.GATHER, _cc(0), tuple(canon_ups))

  # Check if innermost loop can be cleanly batched (for >=4 KiB async NoC DMA transfers)
  out_tile_bytes = tile_elems * _elem_bytes(out_acc.dtype)
  max_in_bytes = max((tile_elems * _input_bytes(a.dtype) for a in in_accs.values()), default=out_tile_bytes)
  max_tile_bytes = max(out_tile_bytes, max_in_bytes)
  has_non_contig = (out_acc.kind is not AccessKind.CONTIG or out_acc.tile_gate is not None or
                    any(a.kind is not AccessKind.CONTIG or a.tile_gate is not None for a in in_accs.values()))
  batch = 1
  if shared is None and not guards and not has_non_contig and len(loops) == 1 and loops[0].src[0].without_after.op in (Ops.CONST, Ops.CAST):
    n_iter = int(loops[0].vmax) + 1
    r0 = loops[0]
    if all(linear_step(a.base_elem, r0) == tile_elems for a in [out_acc, *in_accs.values()]):
      target_b = max(1, min(4096 // max(max_tile_bytes, 64), 8))
      sizes = [out_tile_bytes, *(tile_elems * _input_bytes(a.dtype) for a in in_accs.values())]
      for cand in range(target_b, 0, -1):
        if n_iter % cand == 0 and all(cand * size % 64 == 0 for size in sizes):
          batch = cand; break

  # A face reserves one or two physical slots according to its Dst storage format.
  dst_items: list[tuple[object, int, tuple[object, ...], bool]] = [(ld, n_faces, (), False) for ld in loads]
  dst_items.append((st, n_faces, tuple(loads), False))
  formats = {u: _dst_dtype(u.dtype if u is not st else out_acc.dtype) for u in [*loads, st]}
  dst_alloc = alloc_dst(dst_items, formats=formats) if shared is None else DstLayout(
    {u: shared.slots[_dst_key(u)] for u in formats}, formats, shared.peak_slots, False)

  sfpu_subs = {ld: UOp.ins(SFPUOps.LOAD, (dst_alloc.buffer(ld, n_faces),), ld.dtype if ld.dtype not in dtypes.weaks else dtypes.int32)
               for ld in loads}
  for ld, v in sfpu_subs.items():
    if ld.dtype in (dtypes.int8, dtypes.int16):
      sfpu_subs[ld] = UOp.ins(SFPUOps.SAR, (UOp.ins(SFPUOps.SHL, (v, _cc(16)), dtypes.int32), _cc(16)), ld.dtype)
  sfpu_val = st.src[1].substitute(sfpu_subs)
  if out_acc.dtype in (dtypes.bfloat16, dtypes.float16):
    if sfpu_val.op is Ops.CAST and sfpu_val.src[0].dtype in dtypes.floats: sfpu_val = sfpu_val.src[0]
    sfpu_val = UOp.ins(SFPUOps.ROUND_BF16 if out_acc.dtype is dtypes.bfloat16 else SFPUOps.ROUND_F16, (_op_src(sfpu_val),), out_acc.dtype)
  sfpu_st = UOp.ins(SFPUOps.STORE, (_op_src(sfpu_val), dst_alloc.buffer(st, n_faces)), dtypes.void)
  spill_base = ceildiv(dst_alloc.peak_slots, 2) * 8
  n_footprints = 2 * ceildiv(tile_elems, 64)
  _, spill_end = sfpu_program(sfpu_st, spill_base, n_faces, n_footprints)
  peak = max(dst_alloc.peak_slots, ceildiv(spill_end, 8) * 2)
  if peak > DST_HALF_SLOTS * 2: raise MemoryError(f"SFPU tile and spills need {peak} Dst slots")
  dst_alloc = replace(dst_alloc, peak_slots=peak, double_buf=dst_alloc.double_buf and peak <= DST_HALF_SLOTS and
                      not (spill_end and dst_alloc.width(st) == 1))

  # Allocate 4-slot byte-based L1 circular buffers (pad slots so PACR 64-elem / UNPACR granules never overrun next slot)
  in_rings: dict[UOp, Ring] = {ld: rings.alloc(batch * tile_elems * _input_bytes(in_accs[ld].dtype), depth=RING_DEPTH) for ld in in_accs}
  out_ring = rings.alloc(max(batch * out_tile_bytes, 64 * _elem_bytes(out_acc.dtype)), depth=RING_DEPTH)

  layout = TileLayout(st, loops, tile_elems, canon_ups, in_accs, out_acc, batch, in_rings, out_ring, rings, dst_alloc, sfpu_st, spill_base, uid)
  layout.l1_windows = l1_windows
  if out_acc.is_bulk and out_acc.tile_gate is not None: layout.store_gate = out_acc.tile_gate
  return layout

@dataclass
class TileLayout:
  st: UOp
  loops: list[UOp]
  tile_elems: int
  canon_ups: list[UOp]
  in_accs: dict[UOp, AccessPattern]
  out_acc: AccessPattern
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
  l1_windows: dict[UOp, int] = None  # type: ignore[assignment]
  hoisted_windows: set[UOp] = None   # type: ignore[assignment]

  def __post_init__(self):
    if self.l1_windows is None: self.l1_windows = {}
    if self.hoisted_windows is None: self.hoisted_windows = set()

  @property
  def loads(self): return self.in_accs.keys()
  @property
  def n_footprints(self) -> int: return 2 * ceildiv(self.tile_elems, 64)
  @property
  def out_tile_bytes(self) -> int: return self.tile_elems * _elem_bytes(self.out_acc.dtype)
  @property
  def double_buf(self) -> bool: return self.dst_alloc.double_buf
  def sfpu_program(self, store:UOp):
    return sfpu_program(store, self.spill_base, ceildiv(self.tile_elems, 128), self.n_footprints)[0]
  @property
  def total_batches(self) -> int: return prod(int(r.vmax) + 1 for r in self.loops) // self.batch
  @cached_property
  def ring_inputs(self) -> dict[UOp, UOp]: return {ring.buffer: ld for ld, ring in self.in_rings.items()}

  @cached_property
  def unpack_config(self):
    fields = {ld: _unpack_fields(self, ld) for ld in self.loads}
    values: dict[cfg.Field, set[int]] = {}
    for _, sets in fields.values():
      for setting in sets: values.setdefault(setting.field, set()).add(setting.value)
    invariant = list(dict.fromkeys(s for _, sets in fields.values() for s in sets if len(values[s.field]) == 1))
    dynamic = {ld: (i, [s for s in sets if len(values[s.field]) > 1]) for ld, (i, sets) in fields.items()}
    return invariant, dynamic

  def stage_lanes(self, u:UOp, local:UOp, deps:UOp, smap:dict[UOp, UOp], write:bool=False) -> UOp:
    scratch = self.rings.data + (64 if write else 0)
    if write:
      return stage_tile_store(u, local, deps, smap, self.uid, scratch, self.tile_elems, self.canon_ups)
    acc = self.in_accs[u]
    return stage_tile_load(u, acc, local, deps, smap, self.uid, scratch, self.tile_elems, self.canon_ups,
                           win_l1=self.l1_windows.get(u), win_hoisted=u in self.hoisted_windows)

def stage_tile_load(u:UOp, acc:AccessPattern, local:UOp, deps:UOp, smap:dict[UOp, UOp], uid:itertools.count,
                    scratch:int, tile_elems:int, canon_ups:list[UOp], *,
                    win_l1:int|None=None, win_hoisted:bool=False, dst_dtype:DType|None=None,
                    extra_mask:UOp|None=None) -> UOp:
  """Unified tile load staging into L1 `local`: handles CONTIG, STRIDED_2D, ROW_BCAST, BCAST, L1_WINDOW, GATHER, and GEN_TILE."""
  if u.op is Ops.LOAD and dst_dtype is None: dst_dtype = u.src[0].src[0].dtype
  # Fast path 0: bulk CONTIG / STRIDED_2D (used by WMMA general path when dtype matches and unmasked)
  if u.op is Ops.LOAD and extra_mask is None and len(u.src) == 1 and u.src[0].src[0].dtype == dst_dtype:
    mem = u.src[0].src[0]
    ext = S0 + _cc(8 * mem.arg.slot)
    if acc.kind is AccessKind.CONTIG:
      off = acc.base_elem.substitute(smap) * _cc(mem.dtype.itemsize)
      return _kapi(hw.KAPI_DMA, (off, ext, local, _cc(tile_elems * mem.dtype.itemsize), _cc(0), _cc(0), _cc(0)), deps)
    if acc.kind is AccessKind.STRIDED_2D:
      chk_b, rstr_b = acc.chunk_elems * mem.dtype.itemsize, acc.row_stride_elems * mem.dtype.itemsize
      off = acc.base_elem.substitute(smap) * _cc(mem.dtype.itemsize)
      sr = UOp.range(_cc(acc.strided_rows).after(deps), next(uid), AxisType.LOOP, dtype=dtypes.int32)
      return _kapi(hw.KAPI_DMA, (off + sr * _cc(rstr_b), ext, local + sr * _cc(chk_b), _cc(chk_b), _cc(0), _cc(0), _cc(0)), sr).end(sr)
  # Fast path 1: 1D row-broadcast (1 DMA + KAPI_L1_COPY repeat, zero lane loop!)
  if u.op is Ops.LOAD and acc.kind is AccessKind.ROW_BCAST and extra_mask is None and u.src[0].src[0].dtype == dst_dtype:
    mem = u.src[0].src[0]
    size = acc.chunk_elems * mem.dtype.itemsize
    off = acc.base_elem.substitute(smap) * _cc(mem.dtype.itemsize)
    tmp = _cc(scratch) + (off & _cc(63))
    dep = _kapi(hw.KAPI_DMA, (off, S0 + _cc(8 * mem.arg.slot), tmp, _cc(size), _cc(0), _cc(0), _cc(0)), deps)
    dep = _kapi(hw.KAPI_L1_COPY, (local, tmp, _cc(size), _cc(1), _cc(0)), dep)
    if acc.strided_rows > 1:
      dep = _kapi(hw.KAPI_L1_COPY, (local + _cc(size), local, _cc(size), _cc(acc.strided_rows - 1), _cc(size)), dep)
    return dep
  # Fast path 2: L1_WINDOW (load bulk window if not hoisted, then gather lanes directly from L1 SRAM!)
  if win_l1 is not None and not win_hoisted:
    deps = emit_window_dma(u.src[0].src[0], acc, win_l1, smap, deps)
  # Fast path 3: scalar broadcast (1 DMA before lane splat loop)
  broadcast = None
  if u.op is Ops.LOAD and acc.is_bcast and extra_mask is None and not u.src[0].src[1].op_in_backward_slice_with_self(Ops.LOAD):
    mem = u.src[0].src[0]
    off = acc.base_elem.substitute(smap)
    if len(u.src) > 1: off = (off.cast(dtypes.uint32) < mem.numel()).where(off, off.const_like(0))
    dma, ptr = _scalar_dma(mem, off, deps, scratch)
    deps = broadcast = _l1_load(ptr, mem.dtype, dma)

  lane = UOp.range(_cc(tile_elems).after(deps), next(uid), AxisType.LOOP, dtype=dtypes.int32)
  subs = smap.copy()
  div = 1
  for r in canon_ups:
    sz = int(r.vmax) + 1
    subs[r] = lane.alu(Ops.TRUNCDIV, _cc(div)).alu(Ops.TRUNCMOD, _cc(sz)).cast(r.dtype)
    div *= sz
  def subst(x:UOp): return x.substitute(subs)
  dep = lane
  if u.op is not Ops.LOAD:
    value = subst(u)
    if u.dtype is dtypes.bool: value = value.where(_cc(0x3f800000), _cc(0))
    return _l1_store(local + lane * 4, value, 4, dep).end(lane)
  mem, idx = u.src[0].src
  dt = mem.dtype
  assert dst_dtype is not None
  # Indirect gather: evaluate nested LOADs inside index/gate expressions
  if win_l1 is None:
    for ld in UOp.sink(idx, *u.src[2:], *((extra_mask,) if extra_mask is not None else ())).toposort(
        gate=lambda x: x.op not in (Ops.RANGE, Ops.SPECIAL)):
      if ld.op is not Ops.LOAD: continue
      ptr, *mask = ld.src
      src, sub_idx = ptr.src
      offset = subst(sub_idx)
      if mask: offset = subst(mask[1]).where(offset, offset.const_like(0))
      dma, ptr_addr = _scalar_dma(src, offset, dep, scratch, niu=0)
      dep = _l1_load(ptr_addr, src.dtype, dma)
      subs[ld] = subst(mask[1]).where(dep, subst(mask[0])) if mask else dep
  ld_mask = u.src[2] if len(u.src) > 2 else None
  full_mask = extra_mask if ld_mask is None else ld_mask if extra_mask is None else (extra_mask & ld_mask)
  valid = subst(full_mask) if full_mask is not None else None
  if win_l1 is not None:
    assert acc.rel_idx is not None
    rel = subst(acc.rel_idx)
    if valid is not None: rel = valid.where(rel, rel.const_like(0))
    val = _l1_load(_cc(win_l1) + rel * _cc(dt.itemsize), dt, dep)
    dma = val
  elif broadcast is not None:
    val, dma = broadcast, dep
  else:
    off = subst(idx)
    if valid is not None: off = valid.where(off, off.const_like(0))
    dma, ptr = _scalar_dma(mem, off, dep, scratch)
    val = _l1_load(ptr, dt, dma)
  ut = {1:dtypes.uint8, 2:dtypes.uint16, 4:dtypes.uint32}[dt.itemsize]
  if dt is not dst_dtype:
    from tinygrad.codegen.decomp.dtype import f2f
    from tinygrad.codegen.decomp.op import get_simplifying_rewrite_patterns
    val = graph_rewrite(f2f(val.bitcast(ut), dt, dst_dtype), get_simplifying_rewrite_patterns((Ops.SHR, Ops.AND)))
    if valid is not None: val = valid.where(val, val.const_like(0))
    return _l1_store(local + lane * _cc(dst_dtype.itemsize), val, dst_dtype.itemsize, dma).end(lane)
  if len(u.src) > 1:
    alt = subst(u.src[1])
    val = subst(u.src[2]).where(val.bitcast(ut), alt.bitcast(ut).simplify())
  elif valid is not None:
    val = valid.where(val.bitcast(ut), UOp.const(0, ut))
  if dt is dtypes.bool: val = val.ne(0).where(_cc(0x3f800000), _cc(0))
  size = _input_bytes(dt)
  return _l1_store(local + lane * size, val, size, dma).end(lane)

def stage_tile_store(u:UOp, local:UOp, deps:UOp, smap:dict[UOp, UOp], uid:itertools.count,
                     scratch:int, tile_elems:int, canon_ups:list[UOp]) -> UOp:
  """Per-lane scatter store from L1 `local` to DRAM."""
  lane = UOp.range(_cc(tile_elems).after(deps), next(uid), AxisType.LOOP, dtype=dtypes.int32)
  subs = smap.copy()
  div = 1
  for r in canon_ups:
    sz = int(r.vmax) + 1
    subs[r] = lane.alu(Ops.TRUNCDIV, _cc(div)).alu(Ops.TRUNCMOD, _cc(sz)).cast(r.dtype)
    div *= sz
  def subst(x:UOp): return x.substitute(subs)
  dep = lane
  mem, idx = u.src[0].src
  dt = mem.dtype
  for ld in UOp.sink(idx, *u.src[2:]).toposort(gate=lambda x: x.op not in (Ops.RANGE, Ops.SPECIAL)):
    if ld.op is not Ops.LOAD: continue
    ptr, *mask = ld.src
    src, sub_idx = ptr.src
    offset = subst(sub_idx)
    if mask: offset = subst(mask[1]).where(offset, offset.const_like(0))
    dma, ptr_addr = _scalar_dma(src, offset, dep, scratch, niu=1)
    dep = _l1_load(ptr_addr, src.dtype, dma)
    subs[ld] = subst(mask[1]).where(dep, subst(mask[0])) if mask else dep
  off = subst(idx)
  size = _elem_bytes(dt)
  val = _l1_load(local + lane * size, dtypes.uint16 if dt.itemsize == 1 else dt, dep)
  if dt is dtypes.bool: val = val.ne(0).cast(dtypes.uint8)
  if len(u.src) > 2:
    cond = UOp.range(subst(u.src[2]).cast(dtypes.int32).after(dep), next(uid), AxisType.LOOP)
    dep = cond
  dep, _ = _scalar_dma(mem, off, dep, scratch, val, 1)
  if len(u.src) > 2: dep = dep.end(cond)
  return dep.end(lane)


class TTOps(FastEnum):
  DMA_LOAD = auto(); DMA_BCAST = auto(); DMA_STAGE = auto(); UNPACK_DST = auto()
  SFPU_EXEC = auto(); PACK = auto(); DMA_STORE = auto()
  RING_WAIT = auto(); RING_SPACE = auto(); RING_PUBLISH = auto(); RING_RELEASE = auto()
  SEM_WAIT = auto(); SEM_POST = auto(); SEM_GET = auto()
  SETUP = auto(); TILE_DRAIN = auto(); BATCH_DRAIN = auto(); DMA_READ_WAIT = auto(); DMA_ACK_WAIT = auto(); FENCE = auto()

_OWNER = {TTOps.DMA_LOAD:"brisc", TTOps.DMA_BCAST:"brisc", TTOps.DMA_STAGE:"brisc", TTOps.UNPACK_DST:"trisc0",
          TTOps.SFPU_EXEC:"trisc1", TTOps.PACK:"trisc2", TTOps.DMA_STORE:"ncrisc"}

def tile_graph(layout:TileLayout, guards:tuple[UOp, ...]=(), *, enclosed:bool=False) -> UOp:
  """A ring transfer spans a batch, while each Dst edge carries one tile."""
  faces = ceildiv(layout.tile_elems, 128)
  outer = [UOp.range(_cc((int(r.vmax) + 1) // (layout.batch if i == 0 else 1)), next(layout.uid), AxisType.LOOP)
           for i, r in enumerate(layout.loops)] if not enclosed else []
  indices = {r: (b * layout.batch if i == 0 and layout.batch > 1 else b) for i, (r, b) in enumerate(zip(layout.loops, outer))}
  tile = UOp.range(_cc(layout.batch), next(layout.uid), AxisType.LOOP) if layout.batch > 1 else _cc(0)
  unpacked = []
  control = tuple(UOp(Ops.IF, src=(g.src[0].substitute(indices),)) for g in guards)
  for ld, acc in layout.in_accs.items():
    op = TTOps.DMA_BCAST if acc.is_bcast else TTOps.DMA_LOAD if acc.is_bulk else TTOps.DMA_STAGE
    local = layout.in_rings[ld].buffer
    param = ld.src[0].src[0] if ld.op is Ops.LOAD else UOp(Ops.NOOP)
    offset = acc.base_elem.substitute(indices) * _cc(acc.dtype.itemsize)
    dma = UOp.ins(op, (local, param, offset, *outer, *control), dtypes.void)
    unpacked.append(UOp.ins(TTOps.UNPACK_DST, (layout.dst_alloc.buffer(ld, faces), local, dma, tile), dtypes.void))
  dst = layout.dst_alloc.buffer(layout.st, faces)
  math = UOp.ins(TTOps.SFPU_EXEC, (dst, layout.sfpu_store, *unpacked, *control, tile), dtypes.void)
  if _dst_key(layout.st) is not layout.st: return math.sink()
  pack = UOp.ins(TTOps.PACK, (layout.out_ring.buffer, dst, math, tile), dtypes.void)
  offset = layout.out_acc.base_elem.substitute(indices) * _cc(layout.out_acc.dtype.itemsize)
  store = UOp.ins(TTOps.DMA_STORE, (layout.st.src[0].src[0], offset, pack.end(tile) if layout.batch > 1 else pack, *outer), dtypes.void)
  for r in reversed(outer): store = store.end(r)
  for g in reversed(control): store = UOp(Ops.ENDIF, src=(g, store))
  return store.sink()

def _unpack_fields(l:TileLayout, ld:UOp) -> tuple[int, list[cfg.Set]]:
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
  return ctx, sets

@dataclass
class Selection:
  layout: TileLayout
  dep: UOp
  flat: UOp
  tile: UOp
  smap: dict[UOp, UOp]

  @property
  def half(self): return (self.flat * _cc(self.layout.batch) + self.tile) & _cc(1)

def _stream_fill(ext:UOp, off:UOp, dst:UOp, size:int, rows:int, stride:int, along_x:bool, members:int, state:int, dep:UOp) -> UOp:
  coord = _lw_abs(hw.CORE_NOC)
  # Worker x coordinates skip columns 8 and 9. Firmware NoC rectangles forward across the gap.
  leader = (coord & ~63) + 1 if along_x else (coord & 63) + 2*64
  end = leader + (members-1 + (2 if members > 7 else 0) if along_x else (members-1)*64)
  return _kapi(hw.KAPI_STREAM_FILL, (ext, off, dst, _cc(size | rows<<24), _cc(state), (leader<<12)|end, leader,
                                     _cc(members<<24 | RING_DEPTH<<16 | stride)), dep)

def _dma_load(ctx:Selection, x:UOp) -> UOp:
  l, br_dep, br_flat, br_smap = ctx.layout, ctx.dep, ctx.flat, ctx.smap
  ld = ctx.layout.ring_inputs[x.src_without_body[0]]
  acc, rg = l.in_accs[ld], l.in_rings[ld]
  nbytes = l.batch * l.tile_elems * _input_bytes(acc.dtype)
  slot_idx = br_flat & _cc(RING_DEPTH - 1)
  l1_dst = rg.address + slot_idx * _cc(rg.slot_bytes)
  _, param, byte_off = x.src_without_body
  ext_ptr = S0 + _cc(8 * param.arg.slot) if ld.op is Ops.LOAD else S0
  tid = _async_tid(br_flat)
  if not acc.is_bulk: br_dep = l.stage_lanes(ld, l1_dst, br_dep, br_smap)
  elif acc.kind is AccessKind.CONTIG:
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
  if fields: t0_dep = _tt_word(config(*fields, pre_stall=(tensix.Stall.SYNC, tensix.Wait.UNPACK0)), t0_dep)
  l1_src = rg.address + (ctx.flat & _cc(RING_DEPTH-1))*rg.slot_bytes + ctx.tile*(piece*_input_bytes(l.in_accs[ld].dtype))
  t0_dep = _runtime_dma_addr(l1_src, 4, t0_dep)
  t0_dep = _tt_seq([
    ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON | tensix.Wait.UNPACK0),
    ins(tensix.WRCFG, gpr=4, wide=0, word=up.base_addr[i].word),
    *([] if not l.double_buf else [ins(tensix.WRCFG, gpr=4, wide=0, word=up.base_addr[i+1].word)]),
    ins(tensix.NOP), ins(tensix.NOP),
    ins(tensix.SETADCXX, counters=tensix.Adc.UNPACK0, x_end=piece - 1, x_start=0),
    ins(tensix.SETADCZW, counters=tensix.Adc.UNPACK0, mask=0xF),
    ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG),
  ], t0_dep)
  unpack = ins(tensix.UNPACR, unpacker=0, ctx=i, steps=0x11, per_ctx=1, last=1)
  return _push_tt_reg(immediate(unpack) | (ctx.half << _cc(10)), t0_dep) if l.double_buf else _tt_word(unpack, t0_dep)

def _math_setup(layout:TileLayout, start:UOp, store:UOp, init_sem:bool=True) -> UOp:
  sfpu_prologue, sfpu_replay, _ = layout.sfpu_program(store)
  init: list[UOp] = [config(cfg.MATH.fp32_dst_acc(1), cfg.MATH.sfpu_fp32_acc(1), cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32))]
  if init_sem: init.append(ins(tensix.SEMINIT, max=2 if layout.double_buf else 1, init=0, sems=1 << SEM_MATH_PACK))
  init.append(ins(tensix.SETRWC, mask=0xF))
  init.extend(sfpu_prologue)
  dep = _tt_seq(init, start)
  if len(sfpu_replay) <= 32:
    dep = _record_replay(sfpu_replay, dep)
    rep_exec, nop = ins(tensix.REPLAY, start=0, length=len(sfpu_replay), execute=0, record=0), ins(tensix.NOP)
    dep = _write_mop_cfg((1, layout.n_footprints, nop, nop, nop, rep_exec, nop, rep_exec, rep_exec), dep)
  return dep

def _math(ctx:Selection, x:UOp) -> UOp:
  layout, dep = ctx.layout, ctx.dep
  _, sfpu_replay, sfpu_epi_nops = layout.sfpu_program(x.src_without_body[1])
  if layout.double_buf:
    offset = ctx.half << _cc(9 if layout.dst_alloc.width(layout.st) == 1 else 8)
    dep = _push_tt_reg(immediate(ins(tensix.SETC16, word=cfg.THREAD.dst_offset.word)) | offset, dep)
  else:
    dep = _tt_word(ins(tensix.SETC16, word=cfg.THREAD.dst_offset.word, value=0), dep)
  dep = _tt_word(ins(tensix.SETRWC, mask=0xF), dep)
  if len(sfpu_replay) <= 32:
    dep = _tt_word(ins(tensix.MOP, template=1), dep)
  else:
    fp_r = UOp.range(_cc(layout.n_footprints).after(dep), next(layout.uid), AxisType.LOOP)
    dep = _tt_seq(sfpu_replay[:-1] + [ins(tensix.STALLWAIT, stall=tensix.Stall.MATH, wait=tensix.Wait.SFPU), sfpu_replay[-1]], fp_r).end(fp_r)
  if sfpu_epi_nops: dep = _tt_seq([ins(tensix.SFPNOP)] * sfpu_epi_nops, dep)
  return dep

def _pack_setup(layout:TileLayout, start:UOp, from_fp32:bool=False) -> UOp:
  pk, pc = cfg.PACK, cfg.PACK.ctx[0]
  width = 4 if from_fp32 else layout.dst_alloc.width(layout.st) * 2
  dst_dt = layout.dst_alloc.dtypes[layout.st]
  in_fmt = _storage_fmt(dst_dt) if width == 2 else cfg.DataFormat.FLOAT32
  out_fmt = cfg.DataFormat.UINT16 if layout.out_acc.dtype.itemsize == 1 else _storage_fmt(layout.out_acc.dtype)
  m = cfg.PACK_ADDR_MOD
  init: list[UOp] = [
    config(pc.disable_zero_compress(1), pc.in_fmt(in_fmt), pc.out_fmt(out_fmt), pk.lf8_e4m3(0), pc.exp_section_size(0),
           pc.l1_acc(0), pc.disable_pack_zero_flags(0), pk.read_32b(int(width == 4)),
           pk.y_stride(16 * width), pk.z_stride(256 * width), pk.w_stride(1024 * width),
           pc.pack_per_xy_plane(0), pc.pack_reads_per_xy_plane(16),
           pk.edge_mask[0](0xFFFF), pk.edge_mode(0), pk.row_set_select(0), pk.row_set_mapping[0](0),
           pre_stall=(tensix.Stall.CFG, tensix.Wait.PACK0)),
    config(m[0].ysrc_incr(4), m[0].ydst_incr(4), m[1].ysrc_clear(1), m[1].ydst_clear(1), m[1].zsrc_clear(1)),
  ]
  dep = _tt_seq(init, start)
  n_pacr = max(1, ceildiv(layout.tile_elems, 64))
  if n_pacr >= 2:
    nop = ins(tensix.NOP)
    p_step, p_last = ins(tensix.PACR, addr_mod=0, last=0), ins(tensix.PACR, addr_mod=1, last=1)
    dep = _write_mop_cfg((1, n_pacr, nop, nop, nop, p_step, nop, p_last, p_last), dep)
  return dep

def _pack(ctx:Selection, out_row:int|UOp) -> UOp:
  layout, dep = ctx.layout, ctx.dep
  pc, n_pacr = cfg.PACK.ctx[0], ceildiv(layout.tile_elems, 64)
  if isinstance(out_row, UOp):
    for dim, value in ((3, out_row >> 6), (1, out_row & 63)):
      dep = _push_tt_reg(immediate(ins(tensix.SETADC, counters=tensix.Adc.PACK, dim=dim)) + value, dep)
  else:
    if layout.double_buf:
      w_base = ins(tensix.SETADC, counters=tensix.Adc.PACK, channel=0, dim=3, value=out_row // 64)
      dep = _push_tt_reg(immediate(w_base) + (ctx.half << _cc(3 if layout.dst_alloc.width(layout.st) == 1 else 2)), dep)
    else:
      dep = _tt_word(ins(tensix.SETADC, counters=tensix.Adc.PACK, channel=0, dim=3, value=out_row // 64), dep)
    dep = _tt_word(ins(tensix.SETADC, counters=tensix.Adc.PACK, channel=0, dim=1, value=out_row % 64), dep)
  slot2 = ctx.flat & _cc(RING_DEPTH - 1)
  l1_out = layout.out_ring.address + slot2 * _cc(layout.out_ring.slot_bytes) + ctx.tile * layout.out_tile_bytes
  dep = _runtime_dma_addr(l1_out, 6, dep)
  return _tt_seq([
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

def _dma_store(ctx:Selection, x:UOp) -> UOp:
  layout, dep, flat, smap = ctx.layout, ctx.dep, ctx.flat, ctx.smap
  batch_out_bytes = layout.batch * layout.out_tile_bytes
  nc_slot = flat & _cc(RING_DEPTH - 1)
  nc_l1 = layout.out_ring.address + nc_slot * _cc(layout.out_ring.slot_bytes)
  param, nc_off = x.src_without_body
  nc_ext = S0 + _cc(8 * param.arg.slot)
  nc_tid = _async_tid(flat)
  gate = None
  if layout.store_gate is not None: dep = gate = UOp(Ops.IF, src=(layout.store_gate.substitute(smap).after(dep),))
  if not layout.out_acc.is_bulk: dep = layout.stage_lanes(layout.st, nc_l1, dep, smap, write=True)
  elif layout.out_acc.kind is AccessKind.CONTIG:
    dep = _kapi(hw.KAPI_DMA, (nc_off, nc_ext, nc_l1, _cc(batch_out_bytes), nc_tid, _cc(1), _cc(1)), dep)
  else:
    elem_bytes = _elem_bytes(layout.out_acc.dtype)
    chk_b, rstr_b = layout.out_acc.chunk_elems * elem_bytes, layout.out_acc.row_stride_elems * elem_bytes
    sr = UOp.range(_cc(layout.out_acc.strided_rows).after(dep), next(layout.uid), AxisType.LOOP)
    dep = _kapi(hw.KAPI_DMA, (nc_off + sr * _cc(rstr_b), nc_ext, nc_l1 + sr * _cc(chk_b), _cc(chk_b), nc_tid, _cc(1), _cc(1)), sr).end(sr)
  dep = _kapi(hw.KAPI_DMA_WAIT, (nc_tid, _cc(1), _cc(1)), dep)
  if gate is not None: dep = UOp(Ops.ENDIF, src=(gate, dep))
  return dep

def _ring_sync(ctx:Selection, x:UOp):
  op, (ptr, size) = x.body.arg.code, x.src_without_body
  nbytes, addr = const_int(size), const_int(ptr)
  assert nbytes is not None and addr is not None
  if op is TTOps.RING_SPACE: return _wait_ring_space(addr, ctx.flat * nbytes, RING_DEPTH * nbytes, ctx.dep, ctx.layout.uid)
  mark = (ctx.flat + 1) * nbytes
  if op is TTOps.RING_WAIT: return _wait_ring(addr, mark, ctx.dep, ctx.layout.uid)
  return _sw_abs(mark, addr, ctx.dep)

def _sem_sync(ctx:Selection, x:UOp):
  mask, *args = [const_int(s) for s in x.src_without_body]
  assert mask is not None
  if x.body.arg.code is TTOps.SEM_WAIT: return _tt_word(ins(tensix.SEMWAIT, sems=mask, stall=args[0], cond=args[1]), ctx.dep)
  return _tt_word(ins(tensix.SEMPOST if x.body.arg.code is TTOps.SEM_POST else tensix.SEMGET, sems=mask), ctx.dep)

def _pattern(op:TTOps): return UPat(Ops.CALL, src=(UPat(Ops.NATIVE, arg=NativeInfo(op)),), allow_any_len=True, name="x")

def _unpack_setup(ctx:Selection, init_sem:bool=True) -> UOp:
  l = ctx.layout
  return _tt_seq([*([ins(tensix.SEMINIT, max=1 + int(l.double_buf), sems=(1 << SEM_UNP_FREE) | (1 << SEM_UNP_DONE))] if init_sem else []),
                  config(cfg.THREAD.srca_override_addr(0)), config(*l.unpack_config[0], pre_stall=(tensix.Stall.SYNC, tensix.Wait.UNPACK0))], ctx.dep)

def _drain(ctx:Selection, unit:int) -> UOp: return _tt_word(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=unit), ctx.dep)

_SYNC = PatternMatcher([(_pattern(op), _ring_sync) for op in (TTOps.RING_SPACE, TTOps.RING_WAIT, TTOps.RING_PUBLISH, TTOps.RING_RELEASE)] +
                       [(_pattern(op), _sem_sync) for op in (TTOps.SEM_WAIT, TTOps.SEM_POST, TTOps.SEM_GET)] + [
                         (_pattern(TTOps.BATCH_DRAIN), lambda ctx, x: _consume(_lw_abs(hw.PC_BUF + 4, ctx.dep))),
                         (_pattern(TTOps.FENCE), lambda ctx, x: _fence(ctx.dep))])
_ISEL = {
  "brisc": PatternMatcher([(_pattern(op), _dma_load) for op in (TTOps.DMA_LOAD, TTOps.DMA_BCAST, TTOps.DMA_STAGE)] + [
    (_pattern(TTOps.SETUP), lambda ctx, x: _kapi(hw.KAPI_NOC_INIT, (_cc(0),), ctx.dep)),
    (_pattern(TTOps.DMA_READ_WAIT), lambda ctx, x: _kapi(hw.KAPI_DMA_WAIT, (_async_tid(ctx.flat), _cc(0), _cc(0)), ctx.dep))]),
  "trisc0": PatternMatcher([(_pattern(TTOps.UNPACK_DST), _unpack),
                            (_pattern(TTOps.SETUP), lambda ctx, x: _unpack_setup(ctx)),
                            (_pattern(TTOps.TILE_DRAIN), lambda ctx, x: _drain(ctx, tensix.Wait.UNPACK0))]),
  "trisc1": PatternMatcher([(_pattern(TTOps.SFPU_EXEC), _math),
                            (_pattern(TTOps.SETUP), lambda ctx, x: _math_setup(ctx.layout, ctx.dep, x.src_without_body[0])),
                            (_pattern(TTOps.TILE_DRAIN), lambda ctx, x: _drain(ctx, tensix.Wait.MATH | tensix.Wait.SFPU))]),
  "trisc2": PatternMatcher([(_pattern(TTOps.PACK), lambda ctx, x: _pack(ctx, x.src_without_body[1].arg.slot)),
                            (_pattern(TTOps.SETUP), lambda ctx, x: _pack_setup(ctx.layout, ctx.dep))]),
  "ncrisc": PatternMatcher([(_pattern(TTOps.DMA_STORE), _dma_store),
                            (_pattern(TTOps.SETUP), lambda ctx, x: _kapi(hw.KAPI_NOC_INIT, (_cc(1),), ctx.dep)),
                            (_pattern(TTOps.DMA_ACK_WAIT), lambda ctx, x: _kapi(hw.KAPI_DMA_WAIT, (*x.src_without_body, _cc(2), _cc(1)), ctx.dep))]),
}

def _sync(op:TTOps, *args:int): return UOp.ins(op, tuple(map(_cc, args)), dtypes.void)

def project(graph:UOp, l:TileLayout, role:str, start:UOp|None, enclosing:dict[UOp, UOp]|None=None, batch_index:UOp|None=None) -> UOp|None:
  """Project operations and crossing edges onto a role, coalescing Dst handoffs per tile and ring handoffs per batch."""
  ops = {x: _OWNER[x.body.arg.code] for x in graph.toposort() if x.op is Ops.CALL and x.body.arg.code in _OWNER}
  body = [x for x, owner in ops.items() if owner == role]
  if not body: return start
  before: list[UOp] = []
  after: list[UOp] = []
  tile_before: list[UOp] = []
  tile_after: list[UOp] = []
  local = {ring.buffer: (ring, l.batch * l.tile_elems * _input_bytes(l.in_accs[ld].dtype)) for ld, ring in l.in_rings.items()}
  local[l.out_ring.buffer] = (l.out_ring, l.batch * l.out_tile_bytes)
  def add(seq, op, *args):
    u = _sync(op, *args)
    if u not in seq: seq.append(u)
  for consumer, dst in ops.items():
    for edge in consumer.src_without_body:
      producer = edge.src[0] if edge.op is Ops.END else edge
      if producer not in ops or (src := ops[producer]) == dst: continue
      if src == "brisc" and l.resident_inputs: continue
      buf = producer.src_without_body[0]
      if buf.addrspace is AddrSpace.LOCAL:
        ring, size = local[buf]
        if role == src:
          add(before, TTOps.RING_SPACE, ring.rd_ptr, size)
          add(after, TTOps.RING_PUBLISH, ring.wr_ptr, size)
        if role == dst:
          add(before, TTOps.RING_WAIT, ring.wr_ptr, size)
          add(after, TTOps.RING_RELEASE, ring.rd_ptr, size)
      else:
        assert buf.addrspace is AddrSpace.REG
        done = 1 << (SEM_UNP_DONE if src == "trisc0" else SEM_MATH_PACK)
        free = (1 << SEM_UNP_FREE) if src == "trisc0" else done
        if role == src:
          stall = tensix.Stall.UNPACK if src == "trisc0" else tensix.Stall.MATH | tensix.Stall.SFPU
          add(tile_before, TTOps.SEM_WAIT, free, stall | tensix.Stall.SYNC, tensix.SemWait.STALL_ON_MAX)
          if free != done: add(tile_after, TTOps.SEM_POST, free)
          add(tile_after, TTOps.SEM_POST, done)
        if role == dst:
          stall = tensix.Stall.MATH | tensix.Stall.SFPU if dst == "trisc1" else tensix.Stall.TDMA | tensix.Stall.PACK
          add(tile_before, TTOps.SEM_WAIT, done, stall | tensix.Stall.SYNC, tensix.SemWait.STALL_ON_ZERO)
          if dst == "trisc1": add(tile_before, TTOps.SEM_GET, done)
          else: add(tile_after, TTOps.SEM_GET, done | ((1 << SEM_UNP_FREE) if l.loads and enclosing is None else 0))
          if enclosing is not None and dst == "trisc1": add(tile_after, TTOps.SEM_GET, free)
  ctx = Selection(l, start if start is not None else UOp(Ops.NOOP), _cc(0), _cc(0), {})
  indices: dict[UOp, UOp] = {}
  def emit(seq):
    for x in seq:
      args = x.src_without_body
      if x in ops: args = tuple(s.substitute(indices) for s in args[:3 if role == "brisc" else 2])
      scope = UOp(Ops.NOOP, src=(ctx.dep, ctx.flat, ctx.tile, *ctx.smap.values()))
      ctx.dep = UOp.ins(x.body.arg.code, (scope, *args), dtypes.void)
  setup_args = (body[0].src_without_body[1],) if role == "trisc1" else ()
  loops: list[UOp] = []
  predicates: list[UOp] = []
  batched = False
  if enclosing is not None:
    indices.update(enclosing)
    ctx.smap.update(enclosing)
    for r, nr in enclosing.items(): ctx.flat = ctx.flat * (int(r.vmax) + 1) + nr
    if batch_index is not None: ctx.flat = batch_index
    if batch_index is None:
      if role == "trisc1": ctx.dep = _math_setup(l, ctx.dep, body[0].src_without_body[1], False)
      if role == "trisc0": ctx.dep = _unpack_setup(ctx, False)
      if role == "trisc2": ctx.dep = _pack_setup(l, ctx.dep)
    emit(before)
  else:
    emit([UOp.ins(TTOps.SETUP, setup_args, dtypes.void)])
    region = graph.src[0]
    while region.op is Ops.ENDIF:
      guard, region = region.src
      predicates.append(guard.src[0])
    # Collect loops from outermost to innermost so we can hoist L1_WINDOW DMAs cleanly
    raw_loops: list[UOp] = []
    while region.op is Ops.END:
      raw_loops.append(region.src[1])
      region = region.src[0]
    # Hoisted L1 windows on brisc: map depth -> list of (ld, pat, win_l1)
    hoist_at: dict[int, list[tuple[UOp, AccessPattern, int]]] = {}
    if role == "brisc" and l.l1_windows:
      for ld, win_l1 in l.l1_windows.items():
        pat = l.in_accs[ld]
        if pat.hoist_loops and len(pat.hoist_loops) <= len(raw_loops):
          hoist_at.setdefault(len(raw_loops) - len(pat.hoist_loops), []).append((ld, pat, win_l1))
          l.hoisted_windows.add(ld)
    for depth, r in enumerate(raw_loops):
      for ld, pat, win_l1 in hoist_at.get(depth, ()):
        ctx.dep = emit_window_dma(ld.src[0].src[0], pat, win_l1, ctx.smap, ctx.dep)
      nr = r.replace(src=(r.src[0].after(ctx.dep),))
      indices[r] = nr
      original = l.loops[depth]
      ctx.smap[original] = nr * l.batch if not loops and l.batch > 1 else nr
      ctx.flat = ctx.flat * (int(r.vmax) + 1) + nr
      loops.append(nr)
      ctx.dep = nr
    emit(before)
    pack_end = region.src_without_body[2]
    batched = pack_end.op is Ops.END and any(pack_end.src[1] in x.src_without_body for x in body)
    if batched:
      inner = pack_end.src[1]
      ctx.dep = ctx.tile = inner.replace(src=(inner.src[0].after(ctx.dep),))
  emit(tile_before)
  guards = []
  for predicate in predicates:
    gate = UOp(Ops.IF, src=(predicate.substitute(indices).after(ctx.dep),))
    guards.append(gate)
    ctx.dep = gate
  emit(body)
  for gate in reversed(guards): ctx.dep = UOp(Ops.ENDIF, src=(gate, ctx.dep))
  if tile_after and role in ("trisc0", "trisc1"): emit([_sync(TTOps.TILE_DRAIN)])
  emit(tile_after)
  if batched: ctx.dep = ctx.dep.end(ctx.tile)
  if role in ("trisc0", "trisc2"): emit([_sync(TTOps.BATCH_DRAIN)])
  def publish(index):
    ctx.flat = index
    emit([_sync(TTOps.DMA_READ_WAIT), *after, _sync(TTOps.FENCE)])
  if enclosing is not None:
    if role == "brisc": publish(ctx.flat)
    elif after: emit([*after, _sync(TTOps.FENCE)])
    if role == "ncrisc" and batch_index is None: emit([UOp.ins(TTOps.DMA_ACK_WAIT, (_async_tid(ctx.flat),), dtypes.void)])
    return ctx.dep
  lag = min(l.total_batches, RING_DEPTH) - 1
  if role == "brisc":
    if l.total_batches >= RING_DEPTH:
      gate = UOp.range((ctx.flat >= lag).cast(dtypes.int32).after(ctx.dep), next(l.uid), AxisType.LOOP)
      ctx.dep = gate
      publish(ctx.flat - lag)
      ctx.dep = ctx.dep.end(gate)
  elif after:
    emit([*after, _sync(TTOps.FENCE)])
  for r in reversed(loops): ctx.dep = ctx.dep.end(r)
  if role == "brisc":
    count = lag if l.total_batches >= RING_DEPTH else l.total_batches
    for n in range(l.total_batches - count, l.total_batches): publish(_cc(n))
  if role == "ncrisc":
    for slot in range(min(l.total_batches, RING_DEPTH)): emit([UOp.ins(TTOps.DMA_ACK_WAIT, (_async_tid(_cc(slot)),), dtypes.void)])
  return ctx.dep

def _select_tile_op(ctx, x:UOp):
  l, patterns = ctx
  scope, *args = x.src_without_body
  dep, flat, tile, *indices = scope.src
  state = Selection(l, dep, flat, tile, dict(zip(l.loops, indices)))
  return patterns.rewrite(UOp.ins(x.body.arg.code, tuple(args), dtypes.void), state)

_SELECT = PatternMatcher([(_pattern(op), _select_tile_op) for op in TTOps])

def select_role(role:str, graph:UOp, layout:TileLayout) -> UOp:
  return graph_rewrite(graph, _SELECT, ctx=(layout, _ISEL[role] + _SYNC), name=f"{role} tile isel", bottom_up=True)

def start_enclosed_role(role:str) -> UOp:
  dep = UOp(Ops.NOOP)
  if role in ("brisc", "ncrisc"): return _kapi(hw.KAPI_NOC_INIT, (_cc(int(role == "ncrisc")),))
  if role == "trisc0": return _tt_word(ins(tensix.SEMINIT, max=1, sems=(1 << SEM_UNP_FREE) | (1 << SEM_UNP_DONE)), dep)
  if role == "trisc1": return _tt_word(ins(tensix.SEMINIT, max=1, sems=1 << SEM_MATH_PACK), dep)
  return dep

def _lower_multi_stage(sink:UOp) -> tuple[dict[str, UOp], int]:
  """Unified multi-stage / accumulator lowerer with hoisted L1_WINDOW support."""
  from tinygrad.codegen.late.linearizer import linearize
  from tinygrad.renderer.tt import ROLES
  ordered = linearize(sink)
  clean = {r: r.replace(src=(r.src[0].without_after,)) for r in ordered if r.op is Ops.RANGE}
  updates = [u for u in ordered if u.op is Ops.STORE and _dst_key(u) is not u]
  init_ranges: dict[UOp, set[UOp]] = {}
  reduced: set[UOp] = set()
  for st in updates:
    reduced.update(set(st.ranges) - init_ranges.setdefault(_dst_key(st), set(st.ranges)))
  lanes = [clean[r] for r in reversed(ordered) if r.op is Ops.RANGE and r.axis_type is AxisType.UPCAST and r not in reduced]
  faces = ceildiv(prod(int(r.vmax) + 1 for r in lanes), 128)
  rings, uid = ByteRings(), itertools.count(9000)
  scopes: dict[UOp, int] = {}
  statements: list[tuple[UOp, list[UOp]]] = []
  intervals: list[tuple[int, int]] = []
  guards: list[UOp] = []
  for u in ordered:
    if u.op is Ops.IF: guards.append(u)
    elif u.op is Ops.ENDIF: guards.remove(u.src[0])
    elif u.op is Ops.RANGE and clean[u] not in lanes: scopes[u] = len(statements)
    elif u.op is Ops.END and u.src[1] in scopes: intervals.append((scopes.pop(u.src[1]), len(statements) - 1))
    elif u.op is Ops.STORE:
      st = u.substitute(clean)
      ix, value, *masks = st.src
      masks.extend(g.src[0].substitute(clean) for g in guards)
      if masks:
        gate = masks[0]
        for cond in masks[1:]: gate = gate & cond
        st = ix.store(gate.where(value, ix.load())) if _dst_key(st) is not st else st.replace(src=(ix, value, gate))
      statements.append((st, [clean[r] for r in scopes]))
  stream_keys = list(dict.fromkeys(x for st, _ in statements for x in [*_tile_operands(st), st] if _dst_key(x) is x))
  formats = {x: _dst_dtype(x.src[0].dtype if x.op is Ops.STORE else x.dtype) for x in stream_keys}
  items: list[tuple[UOp, int, tuple[UOp, ...], bool]] = [(x, faces, (), False) for x in stream_keys]
  for st, _ in statements:
    key = _dst_key(st)
    operands = tuple(_dst_key(x) for x in _tile_operands(st))
    define = key not in formats
    formats[key] = _dst_dtype(st.src[0].dtype)
    items.append((key, faces if define else 0, operands + (key,), define))
  items.append((sink, 0, tuple(stream_keys), False))
  shared = alloc_dst(items, loops=[(len(stream_keys) + a, len(stream_keys) + b) for a, b in intervals], formats=formats)
  stages = []
  for st, loops in statements:
    layout = plan_tiles(st, rings, uid, shared=shared, lanes=lanes, loops_override=loops)
    stages.append((layout, tile_graph(layout, enclosed=True)))
  if rings.data + 128 > hw.L1_SIZE: raise MemoryError("TT rings and DMA scratch exceed worker L1")
  streams = {}
  for role in ROLES:
    dep = start_enclosed_role(role)
    stack: dict[UOp, UOp] = {}
    active = False
    for l, graph in stages:
      if role in ("brisc", "trisc0") and not l.loads: continue
      if role in ("trisc2", "ncrisc") and _dst_key(l.st) is not l.st: continue
      active = True
      common = next((i for i, (a, b) in enumerate(zip(stack, l.loops)) if a is not b), min(len(stack), len(l.loops)))
      for r in reversed(list(stack)[common:]): dep = dep.end(stack.pop(r))
      # Plan L1_WINDOW hoisting across newly opened loops on brisc (e.g. Conv2d 5x5 channel load outside kH, kW!)
      hoist_at: dict[int, list[tuple[UOp, AccessPattern, int]]] = {}
      if role == "brisc" and l.l1_windows:
        for ld, win_l1 in l.l1_windows.items():
          pat = l.in_accs[ld]
          depth = len(l.loops) - len(pat.hoist_loops)
          if pat.hoist_loops and depth >= common:
            hoist_at.setdefault(depth, []).append((ld, pat, win_l1))
            l.hoisted_windows.add(ld)
      for depth in range(common, len(l.loops)):
        for ld, pat, win_l1 in hoist_at.get(depth, ()):
          dep = emit_window_dma(ld.src[0].src[0], pat, win_l1, stack, dep)
        r = l.loops[depth]
        dep = stack[r] = UOp.range(r.src[0].without_after.substitute(stack).after(dep), next(uid), AxisType.LOOP, dtype=r.dtype)
      projected = project(graph, l, role, dep, stack)
      assert projected is not None
      dep = select_role(role, projected, l)
    for r in reversed(stack.values()): dep = dep.end(r)
    if active: streams[role] = dep.sink()
  return streams, rings.ctrl_bytes

# Nonconstant alternate values are math operands. The data mover still masks the access itself.
_MASKED_LOAD = PatternMatcher([
  (UPat(Ops.LOAD, src=(UPat.var("ptr"), UPat.var("alt"), UPat.var("gate"))),
   lambda ptr, alt, gate: gate.where(ptr.load(alt.const_like(0), gate), alt) if alt.op is not Ops.CONST and
   not (alt.op is Ops.CAST and alt.src[0].op is Ops.CONST) else None),
])

def stage_kernel(sink:UOp) -> tuple[dict[str, UOp], int]:
  """Lower a TT kernel SINK into its active firmware role UOp graphs."""
  sink = graph_rewrite(sink, _MASKED_LOAD, name="TT masked load operands")
  stores = [u for u in sink.toposort() if u.op is Ops.STORE]
  if any(u.op is Ops.WMMA for u in sink.toposort()):
    from tinygrad.renderer.tt.wmma import matrix_kernel
    return matrix_kernel(sink)
  if any(u.op is Ops.REDUCE for u in sink.toposort()):
    raise NotImplementedError("expected lowered reductions before TT tile selection")
  if stores and all(u.dtype not in dtypes.floats and u.op is not Ops.CALL for u in sink.toposort()):
    return {"brisc": _lower_scalar_role(sink)}, 0
  if any(u.op is Ops.BUFFER for u in sink.toposort()): return _lower_multi_stage(sink)
  from tinygrad.renderer.tt import ROLES
  rings, uid = ByteRings(), itertools.count(9000)
  guards: dict[UOp, tuple[UOp, ...]] = {}
  if any(u.op is Ops.IF for u in sink.toposort()):
    from tinygrad.codegen.late.linearizer import linearize
    stack: list[UOp] = []
    for u in linearize(sink):
      if u.op is Ops.IF: stack.append(u)
      elif u.op is Ops.ENDIF: stack.remove(u.src[0])
      elif u.op is Ops.STORE: guards[u] = tuple(stack)
  plans = [plan_tiles(st, rings, uid, guards.get(st, ())) for st in stores]
  if rings.data + 128 > hw.L1_SIZE: raise MemoryError("TT rings and DMA scratch exceed worker L1")
  phase = rings.alloc_ctrl(4) if len(plans) > 1 else 0
  streams: dict[str, UOp] = {}
  program = UOp.sink(*(tile_graph(plan, guards.get(plan.st, ())).src[0] for plan in plans))
  for i, (plan, region) in enumerate(zip(plans, program.src)):
    graph = region.sink()
    for role in ROLES:
      if role in ("brisc", "trisc0") and not plan.loads: continue
      dep = streams.get(role)
      if i and role != "ncrisc": dep = _wait_ring(phase, _cc(i), dep, uid)
      dep = project(graph, plan, role, dep)
      assert dep is not None
      dep = select_role(role, dep, plan)
      if role == "ncrisc" and i + 1 < len(plans): dep = _fence(_sw_abs(_cc(i + 1), phase, dep))
      streams[role] = dep
  return {role: dep.sink() for role, dep in streams.items()}, rings.ctrl_bytes
