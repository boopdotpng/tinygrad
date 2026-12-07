# flake8: noqa: E702
"""Stages 5-6: place a staged kernel's tile math in Dst, then split it into the five per-core RISC-V programs.

Stage 5 is a graph rewrite: every tile operand read from L1 is staged into Dst (AddrSpace.REG, the unpacker), and the value a
STORE writes is staged back into L1 (the packer). After it, every edge between two address spaces is one engine:
  GLOBAL -> LOCAL  brisc   (NoC read into an L1 ring slot)
  LOCAL  -> REG    trisc0  (unpack into Dst)
  REG ALU          trisc1  (SFPU)
  REG    -> LOCAL  trisc2  (pack into an L1 ring slot)
  LOCAL  -> GLOBAL ncrisc  (NoC write)
Stage 6 gives each core the kernel's LOOP nest and emits, per tile, the engine it owns plus the handoffs on its edges: L1 ring
counters between a NoC core and a TRISC, Tensix semaphores between the TRISCs (the hardware sequences are the ones the previous
TT lowering ran on Blackhole).
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import ceildiv, prod
from tinygrad.uop.ops import AxisType, Ops, StageOpts, UOp, graph_rewrite
from tinygrad.uop.symbolic import sym
from tinygrad.renderer.tt.isa import ins, immediate
from tinygrad.renderer.tt.dst import alloc_dst, config, DstLayout
from tinygrad.renderer.tt.rv32 import RVOps, S0, _cc
from tinygrad.renderer.tt.sfpu import SFPUOps, build_sfpu_program, compile_sfpu_dag, param_word, _op_src
from tinygrad.runtime.autogen.tt import cfg, hw, tensix

ROLES = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")
RING_DEPTH = 4
MOP_CFG_BASE = 0xFFB80000
SEM_UNP_FREE, SEM_MATH_PACK, SEM_UNP_DONE = 0, 1, 2
FMT: dict[DType, cfg.DataFormat] = {dtypes.float32: cfg.DataFormat.FLOAT32, dtypes.float16: cfg.DataFormat.FLOAT16,
                                    dtypes.bfloat16: cfg.DataFormat.FLOAT16_B, dtypes.int32: cfg.DataFormat.INT32}

def _lanes(u:UOp) -> tuple[UOp, ...]: return tuple(sorted((r for r in u.ranges if r.axis_type is AxisType.UPCAST), key=lambda r: r.axis_id))
def _staged(x:UOp, space:AddrSpace) -> bool: return x.op is Ops.INDEX and x.src[0].op is Ops.STAGE and x.src[0].arg.addrspace is space
def _restage(x:UOp, space:AddrSpace) -> UOp: return x.stage(*(ls:=_lanes(x)), arg=StageOpts(None, space)).index(*ls)

# **** stage 5: tile math in Dst ****

def tt_stage5_dst(sink:UOp) -> UOp:
  """Unpack every L1 tile operand of a STORE's value into Dst and pack the value back into L1 for the NoC write."""
  def place(st:UOp) -> UOp|None:
    idx, val = st.src[0], st.src[1]
    if idx.src[0].op is not Ops.PARAM: return None
    # placed already: the value is packed from Dst (a copy's value is an L1 tile of a global read, which still needs placing)
    if _staged(val, AddrSpace.LOCAL) and not (val.src[0].src[0].op is Ops.INDEX and val.src[0].src[0].src[0].op is Ops.PARAM): return None
    if any(u.op is Ops.REDUCE for u in val.toposort()): raise NotImplementedError("TT stage 5: reductions")
    operands = [u for u in val.toposort() if _staged(u, AddrSpace.LOCAL)]
    return st.replace(src=(idx, _restage(val.substitute({u:_restage(u, AddrSpace.REG) for u in operands}, walk=True), AddrSpace.LOCAL), *st.src[2:]))
  stores = [u for u in sink.toposort() if u.op is Ops.STORE]
  return sink.substitute({st:new for st in stores if (new:=place(st)) is not None}, name="tt stage5 dst", walk=True)

# **** stage 6: per-core programs ****

@dataclass(frozen=True)
class Ring:
  addr: int; slot_bytes: int; wr: int; rd: int  # data in L1, and the produced / consumed tile counters in the control region

class L1Plan:
  def __init__(self): self.data, self.ctrl = hw.CTRL_BASE + hw.CTRL_MAX, hw.CTRL_BASE
  def ring(self, slot_bytes:int) -> Ring:
    slot_bytes = ceildiv(max(slot_bytes, 64), 64) * 64
    r = Ring(self.data, slot_bytes, self.ctrl, self.ctrl + 32)
    self.data, self.ctrl = self.data + RING_DEPTH * slot_bytes, self.ctrl + 64
    if self.data > hw.L1_SIZE or self.ctrl > hw.CTRL_BASE + hw.CTRL_MAX: raise MemoryError("TT rings exceed worker L1")
    return r
  @property
  def ctrl_bytes(self) -> int: return ceildiv(self.ctrl - hw.CTRL_BASE, 64) * 64

@dataclass(frozen=True)
class Transfer:
  """A tile moving between a global buffer and an L1 ring slot. With `tile` it is one contiguous NoC transfer from `offset` (in bytes),
  otherwise one small transfer per lane at `offset` (in elements, a function of the lanes) where `valid` holds."""
  slot: int; dtype: DType; offset: UOp; valid: UOp; ring: Ring; tile: bool

def _transfer(idx:UOp, lanes:tuple[UOp, ...], ring:Ring) -> Transfer:
  """`lanes` are the kernel's tile lanes, row-major in L1. A tile is contiguous when the index is `base + row*cols + col`."""
  off, valid = idx.src[1].get_idx(), idx.src[1].get_valid()
  base = graph_rewrite(off.substitute({r:r.const_like(0) for r in lanes}), sym)
  # contiguous: every lane appears once, as a term `lane*stride` of the offset's sum, with its row-major stride in the tile
  coef: dict[UOp, int] = {}
  for term in off.split_uop(Ops.ADD):
    lane, c = (term.src[0], term.src[1]) if term.op is Ops.MUL else (term, term.const_like(1))
    if lane in lanes and c.op is Ops.CONST: coef[lane] = coef.get(lane, 0) + c.arg
    elif any(r in lanes for r in term.ranges): coef[lanes[0]] = -1  # a lane inside some other term: not a plain stride
  strides = {r:prod(int(q.vmax)+1 for q in lanes[i+1:]) for i, r in enumerate(lanes)}
  if set(_lanes(idx)) == set(lanes) and not any(r in lanes for r in valid.ranges) and coef == strides:
    return Transfer(idx.src[0].arg.slot, idx.dtype, base * idx.dtype.itemsize, valid, ring, True)
  return Transfer(idx.src[0].arg.slot, idx.dtype, off, valid, ring, False)

# --- instruction helpers (each threads a dependency token so the per-core graph keeps program order) ---
def _dep(dep:UOp|None) -> tuple[UOp, ...]: return (UOp(Ops.NOOP, src=(dep,)),) if dep is not None else ()
def _word(w:UOp, dep:UOp|None=None) -> UOp:
  if (p:=param_word(w)) is not None:  # runtime scalar SFPLOADI: imm16 = one half of kernargs[slot], pushed through INSTRN_BUF
    val = UOp.ins(RVOps.LW, (S0, _cc(8 * p[0])), dtypes.uint32)
    return _push(immediate(w) | ((val >> _cc(p[1])) & _cc(0xFFFF) if p[1] else val & _cc(0xFFFF)), dep)
  return UOp.ins(w.body.arg.code, _dep(dep), dtypes.void)
def _seq(words:list[UOp], dep:UOp|None=None) -> UOp:
  for w in words: dep = _word(w, dep)
  assert dep is not None
  return dep
def _push(reg:UOp, dep:UOp|None=None) -> UOp: return UOp.ins(RVOps.TT_PUSH_REG, (reg, *_dep(dep)), dtypes.void)
def _kapi(entry:int, args:tuple[UOp, ...], dep:UOp|None=None) -> UOp: return UOp.ins(RVOps.CALL_KAPI, (_cc(entry), *args, *_dep(dep)), dtypes.void)
def _lw_abs(addr:int, dep:UOp|None=None) -> UOp: return UOp.ins(RVOps.LW_ABS, (_cc(addr), *_dep(dep)), dtypes.int32)
def _sw_abs(val:UOp, addr:int, dep:UOp|None=None) -> UOp: return UOp.ins(RVOps.SW_ABS, (val, _cc(addr), *_dep(dep)), dtypes.void)
def _fence(dep:UOp|None=None) -> UOp: return UOp.ins(RVOps.FENCE, _dep(dep), dtypes.void)
def _consume(val:UOp) -> UOp: return UOp.ins(RVOps.ANDI, (val, _cc(0)), dtypes.int32)

class Program:
  """One core's program as a dependency chain, with its own loop ids."""
  def __init__(self, uid:itertools.count): self.dep, self.uid = UOp(Ops.NOOP), uid
  def __call__(self, dep:UOp) -> UOp: self.dep = dep; return dep
  def spin(self, cond_fn) -> None:
    """Re-read until cond_fn(value) is false: `loop: v = load; if cond(v) goto loop`."""
    loop = UOp.range(UOp(Ops.NOOP).after(self.dep), next(self.uid), dtype=dtypes.void)
    cur, cond = cond_fn(loop)
    self.dep = cur.backedge(loop, cond)
  def wait_count(self, addr:int, at_least:UOp) -> None:  # the counter at addr reaches at_least (mod 2**32)
    self.spin(lambda loop: (cur:=_lw_abs(addr, _fence(loop)), (cur - at_least) < _cc(0)))
  def wait_space(self, rd:int, produced:UOp) -> None:  # fewer than RING_DEPTH tiles are in flight
    self.spin(lambda loop: (cur:=_lw_abs(rd, _fence(loop)), (produced - cur).cast(dtypes.uint32) >= _cc(RING_DEPTH)))
  def publish(self, addr:int, count:UOp) -> None: self(_fence(_sw_abs(count, addr, _fence(self.dep))))
  def sem(self, op, mask:int, **kw) -> None: self(_word(ins(op, sems=mask, **kw), self.dep))

def _mop_cfg(words:tuple[int|UOp, ...], dep:UOp) -> UOp:
  """Sync the MOP expander via PC_BUF+8, write the 9 MOP_CFG words, and fence."""
  dep = _consume(_lw_abs(hw.PC_BUF + 8, dep))
  for i, w in enumerate(words): dep = _sw_abs(immediate(w), MOP_CFG_BASE + 4 * i, dep)
  return _fence(dep)

def _record_replay(body:list[UOp], dep:UOp) -> UOp:
  dep = _push(immediate(ins(tensix.REPLAY, start=0, length=len(body), execute=0, record=1)), dep)
  for w in body: dep = _word(w, dep)
  return dep

def _dma_reg(l1_addr:UOp, gpr:int, dep:UOp) -> UOp:
  """SETDMAREG the 16-byte L1 address `(l1_addr >> 4) - 1` into GPR pair (2*gpr, 2*gpr+1) for a WRCFG."""
  a16 = (l1_addr >> _cc(4)) - _cc(1)
  lo = ((a16 & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2 * gpr))
  hi = (((a16 >> _cc(16)) & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2 * gpr + 1))
  return _push(hi, _push(lo, dep))

@dataclass
class TileKernel:
  """What stage 6 reads off a stage-5 elementwise kernel."""
  loops: list[UOp]          # sequential tile loops, outermost first
  cores: dict[UOp, str]     # GLOBAL range -> SPECIAL name
  lanes: tuple[UOp, ...]    # the tile's lanes, row-major in L1
  inputs: list[tuple[UOp, Transfer]]  # (the REG-staged operand, its NoC read)
  output: Transfer
  value: UOp                # the tile math over REG-staged operands
  @property
  def n(self) -> int: return prod(int(r.vmax)+1 for r in self.lanes)

def read_kernel(sink:UOp, l1:L1Plan) -> TileKernel:
  stores = [u for u in sink.toposort() if u.op is Ops.STORE]
  if len(stores) != 1: raise NotImplementedError("TT stage 6: one STORE per kernel")
  st = stores[0]
  for r in sink.toposort():
    if r.op is Ops.RANGE and r.axis_type not in (AxisType.LOOP, AxisType.GLOBAL, AxisType.UPCAST):
      raise NotImplementedError(f"TT stage 6: {r.axis_type} range")
  ends = [u for u in sink.toposort() if u.op is Ops.END]
  loops = [r for e in ends for r in e.src[1:] if r.op is Ops.RANGE and r.axis_type is AxisType.LOOP]
  glob = sorted((r for r in sink.toposort() if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL), key=lambda r: r.axis_id, reverse=True)
  # the output's lanes in the order of their strides in the stored buffer: the L1 tile is row-major in them
  idx = st.src[0].src[1].get_idx()
  def stride(r:UOp) -> int: return int(graph_rewrite(idx.substitute({r:r.const_like(1)}) - idx.substitute({r:r.const_like(0)}), sym).vmin)
  lanes = tuple(sorted(_lanes(st.src[0]), key=stride, reverse=True))
  if prod(int(r.vmax)+1 for r in lanes) > 256: raise NotImplementedError("TT stage 6: tiles over 256 elements")
  packed = st.src[1]
  assert _staged(packed, AddrSpace.LOCAL), "stage 5 packs every stored value"
  value = packed.src[0].src[0]
  n = prod(int(r.vmax)+1 for r in lanes)
  inputs = []
  for u in value.toposort():
    if _staged(u, AddrSpace.REG):
      l1_tile = u.src[0].src[0]
      assert _staged(l1_tile, AddrSpace.LOCAL)
      ld = l1_tile.src[0].src[0]
      inputs.append((u, _transfer(ld, lanes, l1.ring(n * ld.dtype.itemsize))))
  if len(inputs) > 4: raise NotImplementedError("TT stage 6: more than 4 tile operands")
  return TileKernel(loops, {r:f"gidx{i}" for i, r in enumerate(glob)}, lanes, inputs, _transfer(st.src[0], lanes, l1.ring(n * st.src[0].dtype.itemsize)),
                    value)

def _unpack_sets(n:int, i:int, dt:DType, row:int) -> list[cfg.Set]:
  up, sz = cfg.UNPACK[0], dt.itemsize
  fmt = FMT[dt]
  out = fmt if dt.itemsize < 4 else cfg.DataFormat.FLOAT32
  return [up.in_fmt(fmt), up.out_fmt(out), up.y_dim(1), up.z_dim(1), up.x_dim(n), up.transpose(0), up.lf8_e4m3(0),
          up.override_fmt(1), up.row_stride(16*sz), up.face_stride(n*sz), up.add_dst_addr_cntr(1),
          up.disable_zero_compress[i](1), up.context_in_fmt[i](fmt), up.context_out_fmt[i](out), up.unpack_to_dst[i](1),
          up.tile_x_dim[i](n), up.dst_addr[i](64 + row*16)]

_LW = {4: RVOps.LW, 2: RVOps.LHU}
_SW = {4: RVOps.SW, 2: RVOps.SH}

def lower_roles(sink:UOp) -> tuple[dict[str, UOp], int]:
  """Stage 6: the five per-core programs of a stage-5 kernel, and the control bytes the firmware zeroes after it."""
  l1, uid = L1Plan(), itertools.count(9000)
  k = read_kernel(sink, l1)
  n, faces = k.n, ceildiv(k.n, 128)
  scratch = {role: l1.ring(64).addr for role in ("brisc", "ncrisc")}  # an aligned staging line for per-lane transfers
  dst_dt = lambda dt: dtypes.float32 if dt in dtypes.floats else dtypes.int32
  dst = alloc_dst([*((u, faces, (), False) for u, _ in k.inputs), (k.value, faces, tuple(u for u, _ in k.inputs), False)],
                  formats={**{u:dst_dt(u.dtype) for u, _ in k.inputs}, k.value:dst_dt(k.output.dtype)})
  dst = DstLayout(dst.slots, dst.dtypes, dst.peak_slots, False)
  # the SFPU program of one tile
  if any(u.op is Ops.RANGE for u in k.value.toposort(gate=lambda x: not _staged(x, AddrSpace.REG))):
    raise NotImplementedError(f"TT stage 6: tile math uses an index: {k.value}")
  sfpu_val = k.value.substitute({u:UOp.ins(SFPUOps.LOAD, (dst.buffer(u, faces),), u.dtype) for u, _ in k.inputs})
  sfpu_st = UOp.ins(SFPUOps.STORE, (_op_src(sfpu_val), dst.buffer(k.value, faces)), dtypes.void)
  footprints = 2 * ceildiv(n, 64)
  prologue, replay, epi_nops = build_sfpu_program(compile_sfpu_dag(sfpu_st.sink(), spill_base_row=ceildiv(dst.peak_slots, 2)*8, spill_rows=2),
                                                  footprints)
  out_row = dst.row(k.value)
  progs = {}
  for role in ROLES:
    p = Program(uid)
    # setup
    if role in ("brisc", "ncrisc"): p(_kapi(hw.KAPI_NOC_INIT, (_cc(int(role == "ncrisc")),)))
    elif role == "trisc0":
      p(_seq([ins(tensix.SEMINIT, max=1, sems=(1 << SEM_UNP_FREE) | (1 << SEM_UNP_DONE)), config(cfg.THREAD.srca_override_addr(0))], p.dep))
    elif role == "trisc1":
      p(_seq([config(cfg.MATH.fp32_dst_acc(1), cfg.MATH.sfpu_fp32_acc(1), cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32)),
              ins(tensix.SEMINIT, max=1, init=0, sems=1 << SEM_MATH_PACK), ins(tensix.SETRWC, mask=0xF), *prologue], p.dep))
      if len(replay) <= 32:
        p(_record_replay(replay, p.dep))
        rep, nop = ins(tensix.REPLAY, start=0, length=len(replay), execute=0, record=0), ins(tensix.NOP)
        p(_mop_cfg((1, footprints, nop, nop, nop, rep, nop, rep, rep), p.dep))
    elif role == "trisc2":
      pk, pc, m = cfg.PACK, cfg.PACK.ctx[0], cfg.PACK_ADDR_MOD
      width = dst.width(k.value) * 2
      in_fmt = FMT[dst.dtypes[k.value]] if width == 2 else cfg.DataFormat.FLOAT32
      p(_seq([config(pc.disable_zero_compress(1), pc.in_fmt(in_fmt), pc.out_fmt(FMT[k.output.dtype]), pk.lf8_e4m3(0), pc.exp_section_size(0),
                     pc.l1_acc(0), pc.disable_pack_zero_flags(0), pk.read_32b(int(width == 4)), pk.y_stride(16 * width),
                     pk.z_stride(256 * width), pk.w_stride(1024 * width), pc.pack_per_xy_plane(0), pc.pack_reads_per_xy_plane(16),
                     pk.edge_mask[0](0xFFFF), pk.edge_mode(0), pk.row_set_select(0), pk.row_set_mapping[0](0),
                     pre_stall=(tensix.Stall.CFG, tensix.Wait.PACK0)),
              config(m[0].ysrc_incr(4), m[0].ydst_incr(4), m[1].ysrc_clear(1), m[1].ydst_clear(1), m[1].zsrc_clear(1))], p.dep))
      if (npacr := ceildiv(n, 64)) >= 2:
        nop = ins(tensix.NOP)
        p(_mop_cfg((1, npacr, nop, nop, nop, ins(tensix.PACR, addr_mod=0, last=0), nop, ins(tensix.PACR, addr_mod=1, last=1),
                    ins(tensix.PACR, addr_mod=1, last=1)), p.dep))
    # the tile loop nest
    subs: dict[UOp, UOp] = {r:r.replace(op=Ops.SPECIAL, arg=name) for r, name in k.cores.items()}
    flat: UOp = _cc(0)
    opened = []
    for r in k.loops:
      nr = UOp.range(r.src[0].after(p.dep), next(uid), AxisType.LOOP, dtype=r.dtype)
      subs[r], flat, p.dep = nr, flat * (int(r.vmax)+1) + nr, nr
      opened.append(nr)
    slot, done = flat & _cc(RING_DEPTH - 1), flat + _cc(1)
    def slot_addr(ring:Ring) -> UOp: return _cc(ring.addr) + slot * _cc(ring.slot_bytes)
    def gated(cond:UOp, body) -> None:
      if cond.op is Ops.CONST and cond.arg is True: return body()
      g = p(UOp(Ops.IF, src=(cond.after(p.dep),)))
      body()
      p(UOp(Ops.ENDIF, src=(g, p.dep)))
    def lane_loop(t:Transfer, body) -> None:
      """Per lane: its element offset and validity, with the lanes taken from a counter over the row-major tile."""
      lane = UOp.range(_cc(n).after(p.dep), next(uid), AxisType.LOOP, dtype=dtypes.int32)
      ls, div = dict(subs), 1
      for r in reversed(k.lanes):
        ls[r] = (lane // _cc(div) % _cc(int(r.vmax)+1)).cast(r.dtype)
        div *= int(r.vmax)+1
      p.dep = lane
      body(lane, t.offset.substitute(ls), t.valid.substitute(ls))
      p.dep = p.dep.end(lane)
    def read(t:Transfer) -> None:
      ext, sz = S0 + _cc(8*t.slot), t.dtype.itemsize
      if t.tile: return gated(t.valid.substitute(subs), lambda: p(_kapi(hw.KAPI_DMA, (t.offset.substitute(subs), ext, slot_addr(t.ring),
                                                                                    _cc(n * sz), _cc(0), _cc(0), _cc(0)), p.dep)))
      def body(lane, off, valid):
        off_b = valid.where(off, off.const_like(0)) * _cc(sz)
        line = _cc(scratch["brisc"]) + (off_b & _cc(63))
        dma = _kapi(hw.KAPI_DMA, (off_b, ext, line, _cc(sz), _cc(0), _cc(0), _cc(0)), p.dep)
        val = UOp.ins(_LW[sz], (line, _cc(0), *_dep(dma)), dtypes.int32)
        # padding lanes may hold garbage (only their address is clamped). Masking the loaded value with a WHERE would also let
        # symbolic simplify the NoC read under the condition and duplicate it.
        p(UOp.ins(_SW[sz], (slot_addr(t.ring) + lane * _cc(sz), val, _cc(0), *_dep(val)), dtypes.void))
      lane_loop(t, body)
    def write(t:Transfer) -> None:
      ext, sz = S0 + _cc(8*t.slot), t.dtype.itemsize
      if t.tile:
        return gated(t.valid.substitute(subs), lambda: (p(_kapi(hw.KAPI_DMA, (t.offset.substitute(subs), ext, slot_addr(t.ring), _cc(n * sz),
                                                                             _cc(4), _cc(1), _cc(1)), p.dep)),
                                                       p(_kapi(hw.KAPI_DMA_WAIT, (_cc(4), _cc(1), _cc(1)), p.dep))))
      def body(lane, off, valid):
        def store():
          off_b = off * _cc(sz)
          line = _cc(scratch["ncrisc"]) + (off_b & _cc(63))
          val = UOp.ins(_LW[sz], (slot_addr(t.ring) + lane * _cc(sz), _cc(0), *_dep(p.dep)), dtypes.int32)
          p(_fence(UOp.ins(_SW[sz], (line, val, _cc(0), *_dep(val)), dtypes.void)))
          p(_kapi(hw.KAPI_DMA, (off_b, ext, line, _cc(sz), _cc(0), _cc(1), _cc(1)), p.dep))
        gated(valid, store)
      lane_loop(t, body)
    if role == "brisc":
      for _, t in k.inputs:
        p.wait_space(t.ring.rd, flat)
        read(t)
      for _, t in k.inputs: p.publish(t.ring.wr, done)
    elif role == "trisc0":
      for _, t in k.inputs: p.wait_count(t.ring.wr, done)
      p.sem(tensix.SEMWAIT, 1 << SEM_UNP_FREE, stall=tensix.Stall.UNPACK | tensix.Stall.SYNC, cond=tensix.SemWait.STALL_ON_MAX)
      for i, (u, t) in enumerate(k.inputs):
        p(_word(config(*_unpack_sets(n, i, t.dtype, dst.row(u)), pre_stall=(tensix.Stall.SYNC, tensix.Wait.UNPACK0)), p.dep))
        p(_dma_reg(slot_addr(t.ring), 4, p.dep))
        p(_seq([ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON | tensix.Wait.UNPACK0),
                ins(tensix.WRCFG, gpr=4, wide=0, word=cfg.UNPACK[0].base_addr[i].word), ins(tensix.NOP), ins(tensix.NOP),
                ins(tensix.SETADCXX, counters=tensix.Adc.UNPACK0, x_end=n - 1, x_start=0),
                ins(tensix.SETADCZW, counters=tensix.Adc.UNPACK0, mask=0xF),
                ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG),
                ins(tensix.UNPACR, unpacker=0, ctx=i, steps=0x11, per_ctx=1, last=1)], p.dep))
      p(_word(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.UNPACK0), p.dep))
      p.sem(tensix.SEMPOST, 1 << SEM_UNP_FREE); p.sem(tensix.SEMPOST, 1 << SEM_UNP_DONE)
      p(_consume(_lw_abs(hw.PC_BUF + 4, p.dep)))  # drain the Tensix pipe before the ring slots are released
      for _, t in k.inputs: p.publish(t.ring.rd, done)
    elif role == "trisc1":
      p.sem(tensix.SEMWAIT, 1 << SEM_UNP_DONE, stall=tensix.Stall.MATH | tensix.Stall.SFPU | tensix.Stall.SYNC, cond=tensix.SemWait.STALL_ON_ZERO)
      p.sem(tensix.SEMGET, 1 << SEM_UNP_DONE)
      p.sem(tensix.SEMWAIT, 1 << SEM_MATH_PACK, stall=tensix.Stall.MATH | tensix.Stall.SFPU | tensix.Stall.SYNC, cond=tensix.SemWait.STALL_ON_MAX)
      p(_seq([ins(tensix.SETC16, word=cfg.THREAD.dst_offset.word, value=0), ins(tensix.SETRWC, mask=0xF)], p.dep))
      if len(replay) <= 32: p(_word(ins(tensix.MOP, template=1), p.dep))
      else:
        fp = UOp.range(_cc(footprints).after(p.dep), next(uid), AxisType.LOOP)
        p(_seq(replay[:-1] + [ins(tensix.STALLWAIT, stall=tensix.Stall.MATH, wait=tensix.Wait.SFPU), replay[-1]], fp).end(fp))
      if epi_nops: p(_seq([ins(tensix.SFPNOP)] * epi_nops, p.dep))
      p(_word(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.MATH | tensix.Wait.SFPU), p.dep))
      p.sem(tensix.SEMPOST, 1 << SEM_MATH_PACK)
    elif role == "trisc2":
      t = k.output
      p.wait_space(t.ring.rd, flat)
      p.sem(tensix.SEMWAIT, 1 << SEM_MATH_PACK, stall=tensix.Stall.TDMA | tensix.Stall.PACK | tensix.Stall.SYNC, cond=tensix.SemWait.STALL_ON_ZERO)
      p(_seq([ins(tensix.SETADC, counters=tensix.Adc.PACK, channel=0, dim=3, value=out_row // 64),
              ins(tensix.SETADC, counters=tensix.Adc.PACK, channel=0, dim=1, value=out_row % 64)], p.dep))
      p(_dma_reg(slot_addr(t.ring), 6, p.dep))
      p(_seq([ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON | tensix.Wait.PACK0),
              ins(tensix.WRCFG, gpr=6, wide=0, word=cfg.PACK.ctx[0].l1_dest_addr.word), ins(tensix.NOP), ins(tensix.NOP),
              ins(tensix.SETADCXX, counters=tensix.Adc.PACK, x_end=15, x_start=0), ins(tensix.SETADCXY, counters=tensix.Adc.PACK, mask=0x9),
              ins(tensix.SETADCZW, counters=tensix.Adc.PACK, mask=0x5), ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.PACK0),
              ins(tensix.MOP, template=1) if ceildiv(n, 64) >= 2 else ins(tensix.PACR, addr_mod=1, last=1),
              ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.PACK0)], p.dep))
      p.sem(tensix.SEMGET, (1 << SEM_MATH_PACK) | (1 << SEM_UNP_FREE))
      p(_consume(_lw_abs(hw.PC_BUF + 4, p.dep)))
      p.publish(t.ring.wr, done)
    elif role == "ncrisc":
      t = k.output
      p.wait_count(t.ring.wr, done)
      write(t)
      p.publish(t.ring.rd, done)
    for r in reversed(opened): p.dep = p.dep.end(r)
    progs[role] = lower_scalar(p.dep.sink())
  return progs, l1.ctrl_bytes

def lower_scalar(prog:UOp) -> UOp:
  """The late passes full_rewrite_to_sink runs before instruction selection, for a core program's integer address math."""
  from tinygrad.uop.weak import pm_lower_weak, pm_commit_weak, pm_cast_const
  from tinygrad.uop.symbolic import symbolic, symbolic_simple
  from tinygrad.codegen.decomp.op import get_late_rewrite_patterns, get_simplifying_rewrite_patterns
  from tinygrad.codegen.late.coalesce import indexing_simplify
  from tinygrad.renderer.tt import TTRenderer
  ops = tuple(TTRenderer.code_for_op.keys())
  prog = graph_rewrite(prog, pm_lower_weak+indexing_simplify, name="tt core: lower index dtypes")
  prog = graph_rewrite(prog, symbolic, name="tt core: symbolic")
  decomp = symbolic_simple+get_simplifying_rewrite_patterns(ops)
  prog = graph_rewrite(prog, decomp, name="tt core: early decompositions")
  prog = graph_rewrite(prog, decomp+get_late_rewrite_patterns(ops, False)+pm_commit_weak, name="tt core: late decompositions")
  return graph_rewrite(prog, pm_cast_const, name="tt core: cast consts", walk=True)
