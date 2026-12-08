# flake8: noqa: E702
"""Place and materialize register and L1 windows, then schedule their STOREs on the five worker RISCs."""
from __future__ import annotations
import itertools
from dataclasses import dataclass
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.helpers import ceildiv, prod, round_up
from tinygrad.uop.ops import AxisType, GroupOp, Ops, StageOpts, UOp, graph_rewrite, identity_element
from tinygrad.renderer.tt.isa import ins, immediate
from tinygrad.renderer.tt.dst import alloc_dst, config
from tinygrad.renderer.tt.rv32 import RVOps, S0, _cc
from tinygrad.renderer.tt.vector import vector_program
from tinygrad.renderer.tt.sfpu import SFPUOps, build_sfpu_program, compile_sfpu_dag, fix_sfpu_hazards, param_word, scalar_word, byte_pairs, dst_load, dst_store
from tinygrad.runtime.autogen.tt import cfg, hw, tensix

ROLES = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")
RING_DEPTH = 4
UNPACK_CHUNK = 1024
SCRATCH_BYTES = 2 * 64  # the two NoC transfer lines
PACK_TAIL_BYTES = RING_DEPTH * 3*16*4  # maximum space after a short final tile in each output slot
FMT: dict[DType, cfg.DataFormat] = {dtypes.float32: cfg.DataFormat.FLOAT32, dtypes.float16: cfg.DataFormat.FLOAT16,
                                    dtypes.bfloat16: cfg.DataFormat.FLOAT16_B, dtypes.int32: cfg.DataFormat.INT32,
                                    dtypes.uint32: cfg.DataFormat.INT32, dtypes.int16: cfg.DataFormat.UINT16,
                                    dtypes.uint16: cfg.DataFormat.UINT16, **{dt:cfg.DataFormat.INT8 for dt in (dtypes.bool,dtypes.int8,dtypes.uint8)}}

def _lanes(u:UOp) -> tuple[UOp, ...]: return tuple(sorted((r for r in u.ranges if r.axis_type is AxisType.UPCAST), key=lambda r: r.axis_id))
def lane_order(idx:UOp) -> tuple[UOp, ...]:
  """The lanes of an INDEX, outermost first: in the order its elements are laid out in memory."""
  off = idx.src[1].get_idx()
  def stride(r): return (off.substitute({r:r.const_like(1)})-off.substitute({r:r.const_like(0)})).simplify().vmin
  return tuple(sorted(_lanes(idx),key=stride,reverse=True))
def _staged(x:UOp, space:AddrSpace) -> bool: return x.op is Ops.INDEX and x.src[0].op is Ops.STAGE and x.src[0].arg.addrspace is space
@dataclass(frozen=True)
class RegisterStage(StageOpts):
  register: str = "Dst"

def _restage(x:UOp, opts:StageOpts, axes:tuple[UOp, ...]) -> UOp: return x.stage(*axes, arg=opts).index(*axes)

def tt_stage5_dst(sink:UOp) -> UOp:
  from tinygrad.renderer.tt.lower import index_stride, matrix_contraction, stage_axes, strip_operand
  def place(st:UOp) -> UOp:
    idx, val = st.src[:2]
    if _staged(val, AddrSpace.LOCAL) and not (val.src[0].src[0].op is Ops.INDEX and val.src[0].src[0].src[0].op is Ops.PARAM): return st
    dst = RegisterStage(None, AddrSpace.REG)
    def unpack(x:UOp, reg:RegisterStage, guards:list[UOp]) -> UOp:
      subs = {}
      for ld in x.toposort():
        if not _staged(ld, AddrSpace.LOCAL): continue
        stage, *axes = ld.src
        read = stage.src[0]
        off = read.src[1]
        for guard in guards: off = off.get_idx().valid(off.get_valid() & guard)
        tile = _restage(read.replace(src=(read.src[0], off)), stage.arg, tuple(axes))
        subs[ld] = _restage(tile, reg, tuple(axes))
      return x.substitute(subs, walk=True)
    subs = {}
    for red in val.toposort():
      if red.op is not Ops.REDUCE or not matrix_contraction(red): continue
      body, guards = red.src[0], []
      while body.op in (Ops.CAST, Ops.WHERE):
        if body.op is Ops.WHERE: guards.append(body.src[0])
        body = body.src[int(body.op is Ops.WHERE)]
      # The operand with the most contiguous output lane only it reads (N) is the right matrix, read through SrcA (as lower.matrix_lanes).
      excl = [r for r in _lanes(idx) if (r in body.src[0].ranges) != (r in body.src[1].ranges)]
      n = min(excl, key=lambda r:s if (s:=index_stride(idx, r)) is not None and s > 0 else 1 << 62, default=None)
      operands = []
      for i,x in enumerate(body.src):
        reg = "SrcA" if (n in x.ranges if n is not None else i == 1) else "SrcB"
        # The unpacker converts between float formats, and a zero gate on one operand is its INDEX's own valid.
        x, own = strip_operand(x)
        operands.append(unpack(x, RegisterStage(None, AddrSpace.REG, register=reg), guards+own))
      term = operands[0]*operands[1]
      subs[red] = red.replace(src=(term.cast(red.src[0].dtype), *red.src[1:]))
    val = val.substitute(subs, walk=True)
    # Only the remaining direct L1 reads need a Dst unpack (an operand can feed both math units).
    val = _place_dst_reads(val, dst)
    return st.replace(src=(idx, _restage(val, StageOpts(None, AddrSpace.LOCAL), stage_axes(idx)), *st.src[2:]))
  return sink.substitute({u:place(u) for u in sink.toposort() if u.op is Ops.STORE}, name="tt stage5 placement", walk=True)

def _place_dst_reads(val:UOp, dst:RegisterStage) -> UOp:
  memo: dict[UOp, UOp] = {}
  def visit(x:UOp) -> UOp:
    if x not in memo:
      if _staged(x, AddrSpace.REG): memo[x] = x
      elif _staged(x, AddrSpace.LOCAL): memo[x] = _restage(x, dst, x.src[0].src[1:])
      else: memo[x] = x.replace(src=tuple(map(visit, x.src)))
    return memo[x]
  return visit(val)

def tt_stage6_materialize(sink:UOp) -> UOp:
  """An AFTER carries a tile's defining STORE. Its END closes the resident axes, leaving the window's outer iterations live."""
  from tinygrad.renderer.tt.lower import stage_axes
  slots = itertools.count()
  def buffer(dtype, axes, space, name):
    size, offset = 1, UOp.const(0)
    for r in axes:
      size *= int(r.vmax)+1
      offset = offset*(int(r.vmax)+1) + r
    return UOp.placeholder((size,), dtype, next(slots), space, name), offset
  subs: dict[UOp, UOp] = {}
  topo = sink.toposort()
  dests = {u.src[1].src[0]:u.src[0] for u in topo if u.op is Ops.STORE and u.src[1].op is Ops.INDEX and u.src[1].src[0].op is Ops.STAGE}
  def unpacked_as_is(stage:UOp, val:UOp) -> bool:
    """A tile unpacked into Dst is packed straight back only if its lanes are in the output's order, and it is not bytes (bytes
    leave Dst as the pairs TRISC1 makes). Otherwise TRISC1 copies it: a lane permutation moves in that copy."""
    if not (val.op is Ops.INDEX and val.src[0].addrspace is AddrSpace.REG and val.dtype.itemsize > 1): return False
    reads = [x for x in stage.src[0].toposort() if x.op is Ops.INDEX and x.src[0].op is Ops.PARAM]
    return stage not in dests or (len(reads) == 1 and lane_order(reads[0]) == lane_order(dests[stage]))
  # A reduction restarts at every iteration of the loops around the STOREs using it, also those its value does not depend on.
  outer: dict[UOp, set[UOp]] = {}
  for st in (u for u in topo if u.op is Ops.STORE):
    for red in (u for u in st.src[1].toposort() if u.op is Ops.REDUCE):
      outer.setdefault(red, set()).update(r for r in st.ranges if r.op is Ops.RANGE and r.axis_type is AxisType.LOOP)
  for u in topo:
    if u.op is Ops.INDEX and u.src[0].op is Ops.STAGE:
      stage, axes = u.src[0], u.src[1:]
      assert axes == stage.src[1:]
      val, opts = subs[stage.src[0]], stage.arg
      # A packed value is a Dst tile TRISC1 writes, unless it was unpacked as is.
      if opts.addrspace is AddrSpace.LOCAL and not (stage.src[0].op is Ops.INDEX and stage.src[0].src[0].op is Ops.PARAM) and \
          not unpacked_as_is(stage, val):
        dst, off = buffer(val.dtype, axes, AddrSpace.REG, "Dst")
        val = dst.after(dst.index(off).store(val).end(*axes)).index(off)
      buf, off = buffer(val.dtype, axes, opts.addrspace, getattr(opts, "register", None))
      subs[u] = buf.after(buf.index(off).store(val).end(*axes)).index(off)
    elif u.op is Ops.REDUCE:
      axes = stage_axes(u)
      acc, off = buffer(u.dtype, axes, AddrSpace.REG, "Dst")
      init = acc.after(*(r for r in dict.fromkeys([*u.ranges, *sorted(outer.get(u, ()), key=lambda r:r.axis_id)]) if r not in axes)) \
                .index(off).store(UOp.const(identity_element(u.arg[0], u.dtype), u.dtype))
      dst = acc.after(init.end(*axes)).index(off)
      lanes = tuple(r for r in u.src[1:] if r.axis_type is AxisType.UPCAST)
      term = subs[u.src[0]]
      if lanes: term = term.reduce(*lanes, arg=u.arg)
      update = dst.store(dst.alu(u.arg[0], term)).end(*(r for r in u.src[1:] if r not in lanes), *axes)
      subs[u] = acc.after(update).index(off)
    else: subs[u] = u.replace(src=tuple(subs[s] for s in u.src))
  return subs[sink]

@dataclass(frozen=True)
class RoleOp:
  op: str
  node: UOp
  period: int  # consecutive flat steps sharing one logical window
  phase: int   # first or last use within the window

@dataclass
class RoleSchedule:
  loops: tuple[UOp, ...]
  programs: dict[str, list[RoleOp]]

def value_indices(expr:UOp) -> list[UOp]:
  if expr.op is Ops.INDEX: return [expr]
  return list(dict.fromkeys(s for u in expr.toposort(gate=lambda x:x.op is not Ops.INDEX) for s in u.src if s.op is Ops.INDEX))

def role_schedule(sink:UOp) -> RoleSchedule:
  """Project the STORE DAG onto the five RISCs. All roles advance the same output-major, K-minor counter."""
  topo = sink.toposort()
  stores = [s for s in topo if s.op is Ops.STORE]
  updates = {s for s in stores if s.src[1].op in GroupOp.Reduce and s.src[0] in s.src[1].src}
  reduction = {r for e in topo if e.op is Ops.END and e.src[0] in updates for r in e.src[1:]}
  loops = tuple(sorted((r for r in topo if r.op is Ops.RANGE and r.axis_type is AxisType.LOOP), key=lambda r:(r in reduction, r.axis_id)))
  def period(ranges):
    length = 1
    for r in reversed(loops):
      if r in ranges: break
      length *= int(r.vmax)+1
    return length
  programs: dict[str, list[RoleOp]] = {role:[] for role in ROLES}
  read, dst, owner, spans = {}, {}, {}, {}
  finish: dict[UOp,bool] = {}
  for s in stores:
    dest, expr = s.src
    dst[s] = b = dest.buf_uop
    read[s] = list(dict.fromkeys(v.buf_uop for v in value_indices(expr) if v.buf_uop is not b and v.buf_uop.op is Ops.BUFFER))
    owner[s] = ("ncrisc" if b.addrspace is AddrSpace.GLOBAL else
                ("brisc" if expr.op is Ops.INDEX and expr.addrspace is AddrSpace.GLOBAL else "trisc2") if b.addrspace is AddrSpace.LOCAL else
                "trisc0" if expr.op is Ops.INDEX and expr.addrspace is AddrSpace.LOCAL else "trisc1")
    finish[s] = s not in updates and any(finish[t] or t in updates for t in stores if t in finish and dst[t] in read[s])
    spans[s] = period(s.ranges)
  def phase(s): return spans[s]-1 if finish[s] else 0
  before: dict[UOp, list[RoleOp]] = {s:[] for s in stores}
  after: dict[UOp, list[RoleOp]] = {s:[] for s in stores}
  for b in dict.fromkeys(dst.values()):
    writers = [s for s in stores if dst[s] is b]
    readers = [s for s in stores if b in read[s] and owner[s] != owner[writers[0]]]
    if not readers: continue
    assert len({owner[s] for s in readers}) == len({owner[s] for s in writers}) == 1
    # The accumulator's lifetime begins at init and ends after the last update.
    span = spans[writers[0]]
    def lifetime(users):
      assert all(span % spans[s] == 0 for s in users)
      return min((phase(s), stores.index(s), s) for s in users), max((span-spans[s]+phase(s), stores.index(s), s) for s in users)
    (first,_,w0),(last,_,w1) = lifetime(writers)
    before[w0].append(RoleOp("reserve", b, span, first))
    after[w1].append(RoleOp("publish", b, span, last))
    (first,_,r0),(last,_,r1) = lifetime(readers)
    before[r0].append(RoleOp("wait", b, span, first))
    after[r1].append(RoleOp("release", b, span, last))
  for s in stores: programs[owner[s]].extend((*before[s], RoleOp("store", s, spans[s], phase(s)), *after[s]))
  return RoleSchedule(loops, programs)

# **** stage 6: per-core programs ****

def ring_bytes(n:int) -> int: return RING_DEPTH * round_up(max(1, n), 64)

@dataclass(frozen=True)
class Ring:
  addr: int; slot_bytes: int; wr: int; rd: int  # data in L1, and the produced / consumed tile counters in the control region

class L1Plan:
  def __init__(self): self.data, self.ctrl = hw.CTRL_BASE + hw.CTRL_MAX, hw.CTRL_BASE
  def control(self, size:int) -> int:
    start = round_up(self.ctrl,16)
    self.ctrl = start + size
    if self.ctrl > hw.CTRL_BASE + hw.CTRL_MAX: raise MemoryError("TT synchronization exceeds worker control region")
    return start
  def ring(self, slot_bytes:int) -> Ring:
    slot_bytes = ring_bytes(slot_bytes) // RING_DEPTH
    ctrl = self.control(64)
    r = Ring(self.data, slot_bytes, ctrl, ctrl + 32)
    self.data += RING_DEPTH * slot_bytes
    if self.data > hw.L1_SIZE - SCRATCH_BYTES or self.ctrl > hw.CTRL_BASE + hw.CTRL_MAX: raise MemoryError("TT rings exceed worker L1")
    return r
  @property
  def ctrl_bytes(self) -> int: return ceildiv(self.ctrl - hw.CTRL_BASE, 64) * 64

def affine_strides(expr:UOp, axes:tuple[UOp,...]) -> dict[UOp,int]|None:
  """The stride of each axis (zero when absent) if every term of the sum that uses an axis is exactly linear in that one axis."""
  coef = dict.fromkeys(axes, 0)
  for term in expr.split_uop(Ops.ADD):
    used = [a for a in axes if a in term.ranges]
    if not used: continue
    if len(used) > 1 or coef[r:=used[0]]: return None
    def at(k:int) -> int|None:
      v = term.substitute({r:r.const_like(k)}).simplify()
      return int(v.vmin) if v.vmin == v.vmax else None
    c = at(1)
    if c is None or any(at(k) != k*c for k in {0, 2, int(r.vmax)}): return None
    coef[r] = c
  return coef

def contiguous_base(off:UOp, lanes:tuple[UOp,...]) -> UOp|None:
  if affine_strides(off, lanes) != {r:prod(int(q.vmax)+1 for q in lanes[i+1:]) for i, r in enumerate(lanes)}: return None
  return off.substitute({r:r.const_like(0) for r in lanes}).simplify()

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
  def loop(self, count:int|UOp, body):
    if isinstance(count,int) and count == 1: return body(_cc(0))
    bound = _cc(count) if isinstance(count,int) else count
    r = self(UOp.range(bound.after(self.dep),next(self.uid),AxisType.LOOP,dtype=dtypes.int32))
    body(r)
    self(self.dep.end(r))
  def gate(self, cond, body):
    if cond.vmin == cond.vmax:
      if cond.vmin: body()
    else: self.loop(cond.cast(dtypes.int32),lambda _:body())
  def issue(self, ops, flat, emit):
    for op in ops: self.gate((flat%op.period).eq(op.phase),lambda:emit(op,flat//op.period))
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

def _dma_reg(l1_addr:UOp, gpr:int, dep:UOp) -> UOp:
  """SETDMAREG the 16-byte L1 address `(l1_addr >> 4) - 1` into GPR pair (2*gpr, 2*gpr+1) for a WRCFG."""
  a16 = (l1_addr >> _cc(4)) - _cc(1)
  lo = ((a16 & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2 * gpr))
  hi = (((a16 >> _cc(16)) & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2 * gpr + 1))
  return _push(hi, _push(lo, dep))

def _unpack_sets(n:int, i:int, dt:DType, row:int) -> list[cfg.Set]:
  up, sz = cfg.UNPACK[0], dt.itemsize
  fmt = FMT[dt]
  out = fmt if dt.itemsize < 4 else cfg.DataFormat.FLOAT32
  return [up.in_fmt(fmt), up.out_fmt(out), up.y_dim(1), up.z_dim(1), up.x_dim(n), up.transpose(0), up.lf8_e4m3(0),
          up.override_fmt(1), up.row_stride(16*sz), up.face_stride(n*sz), up.add_dst_addr_cntr(1),
          up.disable_zero_compress[i](1), up.context_in_fmt[i](fmt), up.context_out_fmt[i](out), up.unpack_to_dst[i](1),
          up.tile_x_dim[i](n), up.dst_addr[i](64 + row*16), cfg.MATH.srca_unsigned(int(sz == 1))]

_LW = {4: RVOps.LW, 2: RVOps.LHU, 1: RVOps.LBU}
_SW = {4: RVOps.SW, 2: RVOps.SH, 1: RVOps.SB}

def _pack_config(dt, reg_dt=dtypes.float):
  pk, pc, m = cfg.PACK, cfg.PACK.ctx[0], cfg.PACK_ADDR_MOD
  row = 4 if reg_dt.itemsize == 4 else 2  # bytes of a Dst datum: narrow integers sit in 16-bit rows
  # Bytes leave Dst as pairs in the 16-bit datums of even columns (see sfpu.dst_store): pack those as UINT16, the rest dropped.
  pairs = dt.itemsize == 1
  assert not pairs or reg_dt == dtypes.uint16, f"TT packs {dt} only from byte pairs, not {reg_dt}"
  return [config(pc.disable_zero_compress(1),pc.in_fmt(FMT[reg_dt] if row==2 else cfg.DataFormat.FLOAT32),
                 pc.out_fmt(cfg.DataFormat.UINT16 if pairs else FMT[dt]),pc.downsample_mask(0x5555 if pairs else 0xffff),
                 pk.lf8_e4m3(0),pk.read_unsigned(0),pk.read_int8(0),
                 pc.exp_section_size(0),pc.l1_acc(0),pc.disable_pack_zero_flags(0),pk.read_32b(int(row==4)),
                 pk.y_stride(16*row),pk.z_stride(256*row),
                 pk.w_stride(1024*row),pc.pack_per_xy_plane(0),pc.pack_reads_per_xy_plane(16),pk.edge_mask[0](0xffff),pk.edge_mode(0),
                 pk.row_set_select(0),pk.row_set_mapping[0](0),pre_stall=(tensix.Stall.CFG,tensix.Wait.PACK0)),
          config(m[0].ysrc_incr(4),m[0].ydst_incr(4),m[1].ysrc_clear(1),m[1].ydst_clear(1),m[1].zsrc_clear(1))]

def _pack(p, row, addr, rows):
  """Pack `rows` Dst rows from `row` (an int, or known at runtime) to L1 `addr`."""
  if isinstance(row, int):
    p(_seq([ins(tensix.SETADC,counters=tensix.Adc.PACK,dim=3,value=row//64),ins(tensix.SETADC,counters=tensix.Adc.PACK,dim=1,value=row%64)],p.dep))
  else:
    p(_push(immediate(ins(tensix.SETADC,counters=tensix.Adc.PACK,dim=3)) | (row >> _cc(6)),p.dep))
    p(_push(immediate(ins(tensix.SETADC,counters=tensix.Adc.PACK,dim=1)) | (row & _cc(63)),p.dep))
  p(_dma_reg(addr,6,p.dep))
  p(_seq([ins(tensix.STALLWAIT,stall=tensix.Stall.CFG,wait=tensix.Wait.THCON|tensix.Wait.PACK0),
             ins(tensix.WRCFG,gpr=6,word=cfg.PACK.ctx[0].l1_dest_addr.word),ins(tensix.NOP),ins(tensix.NOP),
             ins(tensix.SETADCXX,counters=tensix.Adc.PACK,x_end=15),ins(tensix.SETADCXY,counters=tensix.Adc.PACK,mask=9),
             ins(tensix.SETADCZW,counters=tensix.Adc.PACK,mask=5),ins(tensix.STALLWAIT,stall=tensix.Stall.CFG,wait=tensix.Wait.PACK0),
             *[ins(tensix.PACR,addr_mod=0) for _ in range(ceildiv(rows,4)-1)],ins(tensix.PACR,addr_mod=1,last=1),
             ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.PACK0)],p.dep))

# Typical cycles a firmware call blocks its RISC (boop-docs noc: a synchronous DRAM transfer, a multicast fill and its credits).
KAPI_CYCLES = {hw.KAPI_DMA:300, hw.KAPI_STREAM_FILL:2500}

def riscv_work(prog:UOp) -> int:
  """Upper estimate of the RISC-V instructions a role runs per launch: each node once per iteration of its enclosing loops."""
  def trips(r:UOp) -> int: return int(r.vmax)+1 if r.dtype is not dtypes.void else 1
  def cost(u:UOp) -> int:
    if u.op is not Ops.CALL: return 0
    return KAPI_CYCLES.get(int(u.src[1].vmin), 100) if u.body.arg.code is RVOps.CALL_KAPI else 1
  return sum(c*prod(trips(r) for r in u.ranges) for u in prog.toposort() if (c:=cost(u)))

# **** values of an SFPU program: Dst tiles, lane coordinates and per-step scalars ****

IOTA = "iota"  # the Dst key of the lane index tile

def value_ranges(expr:UOp) -> set[UOp]:
  """The RANGEs a STORE uses as data (not only to address its INDEXes)."""
  return {u for u in expr.toposort(gate=lambda x:x.op is not Ops.INDEX) if u.op is Ops.RANGE}

def lane_values(value:UOp, lanes:tuple[UOp, ...], iota:UOp|None, scalars:list[UOp], varying:frozenset[UOp]=frozenset()) -> UOp:
  """Replace the lane coordinates in `value` with arithmetic on the Dst iota, and every integer subexpression that is the same in
  all lanes of a step (loop counters, core coordinates, kernel params) with a step scalar TRISC1 pushes."""
  strides = {r:prod(int(q.vmax)+1 for q in lanes[i+1:]) for i,r in enumerate(lanes)}
  kind: dict[UOp, int] = {}  # 0: constant, 1: uniform over a step's lanes, 2: varies by lane
  for u in value.toposort():
    if u.op is Ops.RANGE: kind[u] = 2 if u in strides or u in varying else 1
    elif u.op is Ops.SPECIAL: kind[u] = 1
    elif u.op is Ops.CALL: kind[u] = 2
    else: kind[u] = max((kind[s] for s in u.src), default=0)
  def coord(r:UOp) -> UOp:
    assert iota is not None
    st, sz = strides[r], int(r.vmax)+1
    c = iota >> _cc(st.bit_length()-1) if st & (st-1) == 0 else iota // _cc(st)
    if st*sz < 1 << 31: c = c & _cc(sz-1) if sz & (sz-1) == 0 else c % _cc(sz)
    return c if r.dtype in (dtypes.int32, *dtypes.weaks) else c.cast(r.dtype)
  memo: dict[UOp, UOp] = {}
  def rw(u:UOp) -> UOp:
    if u in memo: return memo[u]
    if u.op is Ops.INDEX: return u
    if kind[u] == 1 and (u.dtype in dtypes.ints or u.dtype in dtypes.weaks or u.dtype is dtypes.bool):
      if u not in scalars: scalars.append(u)
      ret = UOp.ins(SFPUOps.LOADS, (_cc(scalars.index(u)),), dtypes.bool if u.dtype is dtypes.bool else
                    dtypes.int32 if u.dtype in dtypes.weaks else u.dtype)
    elif u.op is Ops.RANGE and u in strides: ret = coord(u)
    elif kind[u] == 0 or u.op is Ops.CALL: ret = u
    else: ret = u.replace(src=tuple(rw(s) for s in u.src))
    memo[u] = ret
    return ret
  return rw(value)

def scalar_bits(v:UOp) -> UOp:
  """A step scalar as the 32 bits its SFPU lanes hold: integers as is, booleans as the 1.0 the SFPU comparisons produce."""
  if v.dtype is dtypes.bool: return v.where(_cc(0x3f800000), _cc(0))
  return v if v.dtype is dtypes.int32 else v.cast(dtypes.int32)

def _seq_bound(p, words:list[UOp], vals:list[UOp]) -> None:
  """Push SFPU words, filling each step scalar SFPLOADI with its half of the value."""
  for w in words:
    if (t:=scalar_word(w)) is None:
      p(_word(w,p.dep))
      continue
    k, sh = t
    v = vals[k] >> _cc(sh) if sh else vals[k]
    p(_push(immediate(w) | (v & _cc(0xFFFF)), p.dep))

def iota_words(row:int, footprints:int) -> list[UOp]:
  """Write each lane's element index into Dst from `row`. Unpack lays elements out row-major in rows of 16, and an SFPU
  footprint f holds rows 4*(f>>1)..+3 at column parity f&1, so lane L (lane_x2 = 2L) of footprint f is element
  lane_x2 + 64*(f>>1) + (f&1)."""
  body = []
  for f in range(footprints):
    body += [ins(tensix.SFPLOADI, lreg=0, mode=tensix.LoadImm.USHORT, imm=64*(f>>1)+(f&1)),
             ins(tensix.SFPIADD, src=tensix.LReg.LANE_X2, dest=0, mode=4),
             ins(tensix.SFPSTORE, lreg=0, format=tensix.SfpuFormat.INT32, addr=row+2*f)]
  return [ins(tensix.SETC16,word=cfg.THREAD.dst_offset.word,value=0), ins(tensix.SETRWC,mask=15), *fix_sfpu_hazards(body),
          ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.SFPU)]

def check_dst_rows(words:list[UOp]) -> None:
  """32-bit SFPLOAD/SFPSTORE address 512 Dst rows; spills past them would wrap onto live values."""
  wide = (tensix.SfpuFormat.FP32, tensix.SfpuFormat.INT32, tensix.SfpuFormat.DEFAULT)
  if any((c:=w.body.arg.code).op.name in ("SFPLOAD","SFPSTORE") and c.field("format") in wide and c.field("addr") >= 512 for w in words):
    raise MemoryError("TT SFPU program spills past the end of Dst")

def emit_roles(sink, schedule, l1, setup, step):
  """Every RISC advances the same flat output-major loop. Instruction selection only supplies the role's work at one step."""
  from tinygrad.renderer.tt.lower import grid_axes
  from tinygrad.renderer.tt import KernelBudget, MAX_RISCV_WORK
  uid, progs = itertools.count(9000), {}
  for role in ROLES:
    p = Program(uid)
    setup(role,p)
    def iteration(flat):
      subs = {r:r.replace(op=Ops.SPECIAL,arg=f"gidx{i}") for i,r in enumerate(grid_axes(sink))}
      div = 1
      for r in reversed(schedule.loops):
        subs[r] = (flat//div % (int(r.vmax)+1)).cast(r.dtype)
        div *= int(r.vmax)+1
      step(role,p,flat,subs)
    p.loop(prod(int(r.vmax)+1 for r in schedule.loops),iteration)
    progs[role] = lower_scalar(p.dep.sink())
  work = {role:riscv_work(prog) for role,prog in progs.items()}
  if max(work.values()) > MAX_RISCV_WORK: raise KernelBudget(f"TT kernel would run {work} RISC-V instructions per core, over {MAX_RISCV_WORK}")
  return progs,l1.ctrl_bytes

def lower_roles(sink:UOp) -> tuple[dict[str, UOp], int]:
  from tinygrad.renderer.tt.matrix import emit_matrix
  from tinygrad.renderer.tt.lower import grid_axes
  schedule = role_schedule(sink)
  if any(u.op is Ops.BUFFER and u.arg.name in ("SrcA","SrcB") for u in sink.toposort()): return emit_matrix(sink,schedule)
  stores = {role:[op.node for op in ops if op.op=="store"] for role,ops in schedule.programs.items()}
  lanes = lane_order
  # Every output (e.g. the words of a decomposed wide integer) is written in the same lanes: the SFPU programs evaluate them alike.
  outs = {st.src[1].buf_uop:st.src[0] for st in stores["ncrisc"]}
  out_axes = lanes(stores["ncrisc"][0].src[0])
  if any(lanes(dest) != out_axes for dest in outs.values()): raise NotImplementedError("TT SFPU outputs in different lanes")
  n = prod(int(r.vmax)+1 for r in out_axes)
  l1 = L1Plan()
  idxs = {st.src[0].buf_uop:st.src[1] for st in stores["brisc"]} | outs
  axes = {b:lanes(idx) for b,idx in idxs.items()}
  rings = {b:l1.ring(max(64 if b in outs else 1,b.max_numel())*b.dtype.itemsize) for b in idxs}
  grid = grid_axes(sink)
  streams = {b:l1.control(64) for b in idxs if b not in outs and any(r not in idxs[b].ranges for r in grid)}
  # An unpacked operand can span multiple output windows. Keep it disjoint from Dst values owned by math and pack.
  regs = tuple(dict.fromkeys(st.src[0].buf_uop for role in ("trisc0","trisc1") for st in stores[role]))
  faces = ceildiv(n,128)
  # Dst holds a tile in the lane order its mover used: an unpacked operand its DRAM layout's, a computed value the output's.
  unpacked = {st.src[0].buf_uop:axes[st.src[1].buf_uop] for st in stores["trisc0"]}
  # Resident tiles smaller than a footprint group (64 datums) start at the next group, where an SFPLOAD can address them.
  tile_stride = {b:(t, round_up(t,64) if t % 64 and b.max_numel() > t else t)
                 for b,ln in unpacked.items() if (t:=prod(int(r.vmax)+1 for r in ln))}
  numel = {b:max(n,b.max_numel()//tile_stride[b][0]*tile_stride[b][1] if b in tile_stride else b.max_numel()) for b in regs}
  formats = {b:b.dtype if b.dtype.itemsize<4 else dtypes.float if b.dtype in dtypes.floats else dtypes.int for b in regs}
  # bytes TRISC1 writes are byte pairs in 16-bit datums (sfpu.dst_store)
  formats.update({b:dtypes.uint16 for st in stores["trisc1"] if (b:=st.src[0].buf_uop).dtype.itemsize == 1})
  # Lane coordinates used as values, and lane reductions, read a Dst iota TRISC1 writes once. Every step's values share it.
  scalars: list[UOp] = []
  def data_lanes(idx:UOp) -> tuple[UOp, ...]:
    if idx.buf_uop in unpacked: return unpacked[idx.buf_uop]
    return out_axes if set(own:=lanes(idx)) == set(out_axes) else own
  # A value that reduces, a STORE repeated over resident (WEAK) positions, or one reading an operand in other lanes than the output's
  # (a broadcast, or a permutation the vector program regathers) is evaluated footprint by footprint.
  reducing = {st for st in stores["trisc1"] if any(u.op is Ops.REDUCE for u in st.src[1].toposort()) or
              any(r.op is Ops.RANGE and r.axis_type is AxisType.WEAK for r in st.ranges) or
              any(data_lanes(v) != out_axes for v in value_indices(st.src[1]))}
  lane_used = bool(reducing) or any(r in out_axes for st in stores["trisc1"] for r in value_ranges(st.src[1]))
  live = (*regs, IOTA) if lane_used else regs
  # the iota covers the largest layout a vector program evaluates in: at most all lanes its value and reductions use
  def lane_span(st:UOp) -> int:
    value = st.src[1].toposort(gate=lambda x:x.op is not Ops.INDEX)
    return prod(int(r.vmax)+1 for r in {r for u in value for r in (u.src[1:] if u.op is Ops.REDUCE else (u,) if u.op is Ops.RANGE else ())
                                        if r.axis_type is AxisType.UPCAST} | set(lane_order(st.src[0])) |
                {r for v in value_indices(st.src[1]) for r in data_lanes(v)})
  if lane_used: formats[IOTA], numel[IOTA] = dtypes.int, max([n, *(t for t,_ in tile_stride.values()), *map(lane_span, reducing)])
  dst = alloc_dst([*((b,ceildiv(numel[b],128),(),False) for b in live),(sink,0,live,False)],formats=formats)
  sync = {b:(addr,addr+4) for b in regs if (addr:=l1.control(8))}
  programs = {}
  spill = ceildiv(dst.peak_slots,2)*8
  for st in stores["trisc1"]:
    expr = st.src[1]
    if st in reducing:
      unrolled = frozenset(r for u in expr.toposort() if u.op is Ops.REDUCE for r in u.src[1:])
      expr = lane_values(expr, (), None, scalars, varying=unrolled|{r for r in expr.toposort() if r.op is Ops.RANGE and
                                                                    r.axis_type in (AxisType.UPCAST, AxisType.WEAK)})
      prog, nfp = vector_program(st.replace(src=(st.src[0],expr)), dst, data_lanes, dst.row(IOTA), tile_stride)
      programs[st] = (*build_sfpu_program(compile_sfpu_dag(prog,spill_base_row=spill,spill_rows=2),1), 1)
      check_dst_rows(programs[st][1])
      continue
    # Byte pairs combine both column parities of a footprint group: then each step evaluates a group, not a footprint.
    out_buf = st.src[0].buf_uop
    paired = [byte_pairs(dst.dtypes[b], b.dtype) for b in (out_buf, *(v.buf_uop for v in value_indices(expr)))]
    def evaluate(parity:int) -> UOp:
      def load(v:UOp) -> UOp:
        pair = byte_pairs(dst.dtypes[v.buf_uop], v.dtype)
        return dst_load(dst.buffer(v.buf_uop,faces,0 if pair else 2*parity),v.dtype,parity)
      iota = UOp.ins(SFPUOps.LOAD,(dst.buffer(IOTA,faces,2*parity),),dtypes.int32) if IOTA in dst.slots else None
      return lane_values(expr.substitute({v:load(v) for v in value_indices(expr)}), out_axes, iota, scalars)
    if any(paired):
      even, odd = evaluate(0), evaluate(1)
      target = dst.buffer(out_buf,faces)
      output = UOp.sink(dst_store(even,target,odd)) if paired[0] else UOp.sink(dst_store(even,target),dst_store(odd,dst.buffer(out_buf,faces,2)))
      programs[st] = (*build_sfpu_program(compile_sfpu_dag(output,spill_base_row=spill,spill_rows=2),ceildiv(n,64),4), ceildiv(n,64))
      continue
    output = dst_store(evaluate(0),dst.buffer(out_buf,faces))
    programs[st] = (*build_sfpu_program(compile_sfpu_dag(output.sink(),spill_base_row=spill,spill_rows=2),2*ceildiv(n,64)), 2*ceildiv(n,64))
  periods = {op.node:op.period for ops in schedule.programs.values() for op in ops if op.op=="publish"}
  # outputs of one format share a pack configuration, set once; otherwise each pack sets its own
  pack_formats = {(st.src[0].buf_uop.dtype, dst.dtypes[st.src[1].buf_uop]) for st in stores["trisc2"]}
  def setup(role,p):
    if role in ("brisc","ncrisc"): p(_kapi(hw.KAPI_NOC_INIT,(_cc(int(role=="ncrisc")),)))
    if role=="trisc0": p(_word(config(cfg.THREAD.srca_override_addr(0)),p.dep))
    if role=="trisc2" and len(pack_formats) == 1: p(_seq(_pack_config(*next(iter(pack_formats))),p.dep))
    if role=="trisc1":
      p(_word(config(cfg.MATH.fp32_dst_acc(1),cfg.MATH.sfpu_fp32_acc(1),cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32)),p.dep))
      if IOTA in dst.slots: p(_seq(iota_words(dst.row(IOTA),2*ceildiv(numel[IOTA],64)),p.dep))
  def step(role,p,flat,subs):
    def addr(b): return _cc(rings[b].addr)+(flat//periods[b] & (RING_DEPTH-1))*rings[b].slot_bytes
    def emit(op,version):
      b = op.node
      if op.op!="store":
        wr,rd = (rings[b].wr,rings[b].rd) if b in rings else sync[b]
        if op.op=="reserve":
          if b in rings: p.wait_space(rd,version)
          else: p.wait_count(rd,version)
        elif op.op=="wait": p.wait_count(wr,version+1)
        else: p.publish(wr if op.op=="publish" else rd,version+1)
        return
      dest,expr = b.src
      reg = dest.buf_uop
      if role in ("brisc","ncrisc"):
        buf = expr.buf_uop if role=="ncrisc" else reg
        local = dest if role=="brisc" else expr
        # Resident (WEAK) axes of a window are whole tiles it holds at once: move each at its place in the L1 slot.
        resident = tuple(sorted((r for r in idxs[buf].ranges if r.axis_type is AxisType.WEAK), key=lambda r:r.axis_id))
        # An address that reads data (a gather's indices) reads it from the L1 window this RISC filled earlier in the step. RISC-bound:
        # one load and one small DMA per lane, acceptable only for the fringe case of data-dependent addressing.
        def l1_read(u:UOp) -> UOp:
          b, o = u.buf_uop, u.src[1].get_idx()
          pos = o.substitute({r:r.const_like(0) for r in axes[b]})
          for i,r in enumerate(axes[b]): pos = pos + r*prod(int(q.vmax)+1 for q in axes[b][i+1:])
          load = {1:RVOps.LB, 2:RVOps.LH, 4:RVOps.LW} if b.dtype in dtypes.sints else {1:RVOps.LBU, 2:RVOps.LHU, 4:RVOps.LW}
          return UOp.ins(load[b.dtype.itemsize],(addr(b)+pos.cast(dtypes.int32)*b.dtype.itemsize,_cc(0),*_dep(p.dep)),dtypes.int32).cast(u.dtype)
        moved = idxs[buf].substitute({u:l1_read(u) for u in idxs[buf].toposort() if u is not idxs[buf] and u.op is Ops.INDEX and
                                      u.buf_uop.op is Ops.BUFFER and u.buf_uop.addrspace is AddrSpace.LOCAL})
        def tile(i):
          coords = lane_coords(resident,i) if resident else {}
          off = local.src[1].get_idx().substitute({**{r:r.const_like(0) for r in axes[buf]},**coords})
          move_tile(p,moved,axes[buf],subs|coords,addr(buf)+off*buf.dtype.itemsize,grid,streams.get(buf),buf in outs)
        return p.loop(prod(int(r.vmax)+1 for r in resident),tile)
      if role=="trisc0":
        src = expr.buf_uop
        base,sz = addr(src),src.dtype.itemsize
        count = numel[reg]
        # One UNPACR moves at most UNPACK_CHUNK datums (its x counter is 11 bits). Small resident tiles go one per footprint group.
        tile,stride = tile_stride.get(reg,(count,count))
        pieces = [(c0,c0,min(UNPACK_CHUNK,count-c0)) for c0 in range(0,count,UNPACK_CHUNK)] if tile == stride else \
                 [(t*tile,t*stride,tile) for t in range(reg.max_numel()//tile)]
        for c0,d0,m in pieces:
          p(_word(config(*_unpack_sets(m,0,src.dtype,dst.row(reg)+d0//16),pre_stall=(tensix.Stall.SYNC,tensix.Wait.UNPACK0)),p.dep))
          p(_dma_reg(base+c0*sz,4,p.dep))
          p(_seq([ins(tensix.STALLWAIT,stall=tensix.Stall.CFG,wait=tensix.Wait.THCON|tensix.Wait.UNPACK0),
                  ins(tensix.WRCFG,gpr=4,word=cfg.UNPACK[0].base_addr[0].word),ins(tensix.NOP),ins(tensix.NOP),
                  ins(tensix.SETADCXX,counters=tensix.Adc.UNPACK0,x_end=m-1),ins(tensix.SETADCZW,counters=tensix.Adc.UNPACK0,mask=15),
                  ins(tensix.STALLWAIT,stall=tensix.Stall.UNPACK,wait=tensix.Wait.TRISC_CFG),
                  ins(tensix.UNPACR,unpacker=0,steps=0x11,per_ctx=1,last=1),
                  ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.UNPACK0)],p.dep))
      elif role=="trisc1":
        pre,body,nops,nfp = programs[b]
        vals = [scalar_bits(s.substitute(subs)) for s in scalars]
        p(_seq([ins(tensix.SETC16,word=cfg.THREAD.dst_offset.word,value=0),ins(tensix.SETRWC,mask=15)],p.dep))
        _seq_bound(p,pre,vals)
        p.loop(nfp,lambda _:_seq_bound(p,[*body[:-1],ins(tensix.STALLWAIT,stall=tensix.Stall.MATH,wait=tensix.Wait.SFPU),body[-1]],vals))
        p(_seq([*[ins(tensix.SFPNOP)]*nops,ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.MATH|tensix.Wait.SFPU)],p.dep))
      else:
        if len(pack_formats) > 1: p(_seq(_pack_config(reg.dtype,dst.dtypes[expr.buf_uop]),p.dep))
        _pack(p,dst.row(expr.buf_uop),addr(reg),ceildiv(n,16))
      p(_consume(_lw_abs(hw.PC_BUF+4,p.dep)))
    p.issue(schedule.programs[role],flat,emit)
  return emit_roles(sink,schedule,l1,setup,step)

def lane_coords(axes, lane):
  coords, div = {}, 1
  for r in reversed(axes):
    size = int(r.vmax)+1
    coords[r] = (lane//div%size).cast(r.dtype)
    div *= size
  return coords

def move_tile(p, idx, lanes, subs, loc, grid, stream, write):
  """Move one face between its compact L1 slot and the physical DRAM layout. Invalid input lanes produce zero."""
  off, valid = idx.src[1].get_idx(),idx.src[1].get_valid()
  count = prod(int(r.vmax)+1 for r in lanes)
  sz, ext = idx.dtype.itemsize, S0+_cc(8*idx.src[0].arg.slot)
  def dma(byte_off, addr, size):
    if stream is not None: return stream_fill(p,grid,idx,stream,ext,byte_off,addr,_cc(size))
    p(_kapi(hw.KAPI_DMA,(byte_off,ext,addr,_cc(size),_cc(0),_cc(int(write)),_cc(int(write))),p.dep))
  def lane(i):
    coords = subs|lane_coords(lanes,i)
    element = off.substitute(coords)
    byte_off, allowed = element*sz, valid.substitute(coords) & (element>=0) & (element<idx.src[0].storage_numel())
    line = _cc(hw.L1_SIZE-(64 if write else 128))+(byte_off & 63)
    if write:
      def put():
        val = UOp.ins(_LW[sz],(loc+i*sz,_cc(0),*_dep(p.dep)),dtypes.int32)
        p(_fence(UOp.ins(_SW[sz],(line,val,_cc(0)),dtypes.void)))
        dma(byte_off,line,sz)
      return p.gate(allowed,put)
    p.gate(allowed,lambda:dma(byte_off,line,sz))
    val = UOp.ins(_LW[sz],(line,_cc(0),*_dep(p.dep)),dtypes.int32)
    p(UOp.ins(_SW[sz],(loc+i*sz,val & -allowed.cast(dtypes.int32),_cc(0)),dtypes.void))
  base = contiguous_base(off, lanes)
  # A whole-face transfer keeps the DRAM address's low bits in L1 (64B congruence on reads, 16B on writes): one whose start isn't
  # provably aligned (an untiled buffer, a slice) goes lane by lane through the aligned transfer line.
  if base is None or (write and any(r in valid.ranges for r in lanes)) or ((base*sz) % (16 if write else 64)).simplify().vmax != 0:
    return p.loop(count,lane)
  # Simplify the base before inserting program counters: their dependency chains contain side effects.
  start = base.substitute(subs)
  if write: return p.gate(valid.substitute(subs),lambda:dma(start*sz,loc,count*sz))
  inside = (start>=0) & (start+count<=idx.src[0].storage_numel())
  # A flat allocation can end partway through a face; its live prefix still has to be gathered.
  p.gate(inside.logical_not(),lambda:p.loop(count,lane))
  def read_face():
    p.gate(valid.substitute(subs) if not any(r in valid.ranges for r in lanes) else _cc(1),lambda:dma(start*sz,loc,count*sz))
    if valid.vmin: return
    def mask(i):
      allowed = valid.substitute(subs|lane_coords(lanes,i))
      p.gate(allowed.logical_not(),lambda:p(UOp.ins(_SW[sz],(loc+i*sz,_cc(0),_cc(0),*_dep(p.dep)),dtypes.void)))
    p.loop(count,mask)
  p.gate(inside,read_face)

def move_rows(p, idx, byte_off, loc, rows, size, stride, grid, stream, write):
  """Move `rows` runs of `size` bytes that are `stride` apart in DRAM and adjacent in L1."""
  ext, size = S0+_cc(8*idx.src[0].arg.slot), _cc(size) if isinstance(size,int) else size
  if stream is not None: return stream_fill(p,grid,idx,stream,ext,byte_off,loc,size,rows,stride)
  p.loop(rows,lambda r:p(_kapi(hw.KAPI_DMA,(byte_off+r*stride,ext,loc+r*size,size,_cc(0),_cc(int(write)),_cc(int(write))),p.dep)))

def stream_fill(p,grid,idx,state,ext,byte_off,dst,size,rows=1,stride=0):
  missing = [r for r in grid if r not in idx.ranges]
  along_x = len(grid)==2 and grid[0] in missing
  along_y = len(grid)==1 or grid[1] in missing
  coord = _lw_abs(hw.CORE_NOC)
  nx = int(grid[0].vmax)+1 if along_x else 1
  ny = (_cc(int(grid[1].vmax)+1 if along_y else 1) if len(grid)==2 else (_cc(int(grid[0].vmax)+1)-_lw_abs(hw.CORE_X)*10).minimum(_cc(10)))
  leader = (_cc(1) if along_x else coord & 63) + (_cc(128) if along_y else coord & ~63)
  end = leader + nx-1 + (2 if nx>7 else 0) + (ny-1)*64
  # One credit per fill: the leader reads the next fill once every member has asked for it, whichever ring slot it lands in.
  p(_kapi(hw.KAPI_STREAM_FILL,(ext,byte_off,dst,rows*(1<<24)+size,_cc(state),(leader<<12)|end,leader,((ny*nx)<<24)|_cc(1<<16|stride//64)),p.dep))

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
