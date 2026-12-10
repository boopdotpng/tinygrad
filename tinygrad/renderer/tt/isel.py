"""Step 9: per-role instruction selection for synchronized tile ops.

Every TRISC's program is its tile and channel ops in the graph's order (`ops.role_programs`), inside the LOOP ranges and
under the tile-level gate of the op they belong to. Each op selects to a fixed short sequence of RV32 / Tensix words;
nothing here decides schedule, placement or synchronization. The resources the words name (L1 circular buffers, Dst
rows, counters, semaphores) are derived from the graph by `allocate`, the way `add_local_buffer` sizes a GPU's locals.
BRISC / NCRISC get no code: they run the firmware's stream engine from the table `streams.py` derives."""
from __future__ import annotations
import functools, itertools, math, operator, struct
from dataclasses import dataclass, field
from math import prod
from tinygrad.codegen.opt import KernelOptError
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ceildiv, round_up
from tinygrad.renderer.tt.dst import config
from tinygrad.renderer.tt.isa import ins, immediate, modify
from tinygrad.renderer.tt.lower import is_block, trips
from tinygrad.renderer.tt.ops import (Channel, ChannelInstruction, TTOps, code, const_arg, event_owner, role_programs, tile_gate, tile_ins,
                                      tile_operands)
from tinygrad.renderer.tt.rv32 import GATE, RVOps, _cc
from tinygrad.renderer.tt.tiles import FMT, _pack_config, _unpack_sets
from tinygrad.runtime.autogen.tt import cfg, hw, tensix
from tinygrad.uop.ops import AxisType, GroupOp, Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.weak import commit_weak_consts, pm_commit_weak, pm_lower_weak

ROLES = ("trisc0", "trisc1", "trisc2")
CB_DEPTH = 3            # every L1 CB has 3 slots: the stream engine fills i+1 and i+2 while the TRISCs drain slot i
DST_DEPTH = 2           # a Dst channel alternates the two Dst halves
def channel_depth(kind:str) -> int: return CB_DEPTH if kind == "CB" else DST_DEPTH
DST_HALF_ROWS = 256     # fp32 Dst rows in each half; Dst channels alternate halves like their CBs alternate slots
L1_DATA = hw.CTRL_BASE + hw.CTRL_MAX
L1_END = hw.L1_SIZE - 128
SEMS = 8

# ---- resources (step 3: derived, never chosen) ----

@dataclass
class Resources:
  l1: dict[UOp, int] = field(default_factory=dict)          # IN/FILL/PACK -> L1 address of its CB's slot 0
  slot: dict[UOp, int] = field(default_factory=dict)        # IN/FILL/PACK -> bytes per slot (a block's tiles, back to back)
  dst: dict[UOp, int] = field(default_factory=dict)         # UNPACK(dst)/FPU/SFPU -> first Dst row in each half
  counters: dict[Channel, int] = field(default_factory=dict)  # CB channel -> ctrl address of its full count (free count +32)
  sems: dict[Channel, int] = field(default_factory=dict)    # Dst channel -> Tensix semaphore
  # the loops a buffer (CB slot, Dst rows) is indexed by: its producer's loops that every consumer also runs in. A producer that
  # accumulates over loops its consumers don't run in (a reduction) fills one slot across them. Never the block range: a slot
  # and a Dst half hold the whole block.
  loops: dict[UOp, tuple[UOp, ...]] = field(default_factory=dict)
  dst_rows: int = 0         # Dst rows of one tile's values; tile b of a block starts b*dst_stride rows into the half
  dst_stride: int = 0
  ctrl_bytes: int = 0
  block: UOp|None = None    # the block range (`lower.block_range`), if the kernel is blocked

def tile_bytes(x:UOp, dtype) -> int: return round_up(prod(tile_ins(x).shape)*dtype.itemsize, 64)
def tile_rows(x:UOp) -> int: return round_up(ceildiv(prod(tile_ins(x).shape), 16), 8)

def cb_dtype(x:UOp):
  """The dtype an L1 tile is stored in: an IN's buffer's, a FILL's constant's, a PACK's."""
  return x.src_without_body[0].dtype if tile_ins(x).op in (TTOps.IN, TTOps.FILL) else x.dtype

def op_loops(x:UOp) -> tuple[UOp, ...]: return tuple(sorted((r for r in x.ranges if r.axis_type is AxisType.LOOP), key=lambda r:r.axis_id))
def blocked(x:UOp) -> int:
  """Tiles per block of op `x`: its block range's size, 1 if it runs once per block (or the kernel isn't blocked)."""
  return next((int(r.vmax)+1 for r in op_loops(x) if is_block(r)), 1)

def consumers(sink:UOp) -> dict[UOp, list[UOp]]:
  out: dict[UOp, list[UOp]] = {}
  for x in sink.toposort():
    if tile_ins(x) is None: continue
    for a in x.src_without_body:
      for p in tile_operands(a): out.setdefault(p, []).append(x)
  return out

def allocate(sink:UOp) -> Resources:
  res = Resources()
  l1 = L1_DATA
  users = consumers(sink)
  sfpu = False
  for x in sink.toposort():
    if (i:=tile_ins(x)) is None: continue
    if res.block is None: res.block = next((r for r in op_loops(x) if is_block(r)), None)
    res.loops[x] = tuple(r for r in op_loops(x) if all(r in c.ranges for c in users.get(x, [])) and not is_block(r))
    if i.op in (TTOps.IN, TTOps.FILL, TTOps.PACK):
      # a block's tiles sit back to back in the slot, as the stream engine moves them (one chunk each)
      if (B:=blocked(x)) > 1 and (prod(i.shape)*cb_dtype(x).itemsize) % 64: raise KernelOptError("TT block of tiles not 64-byte aligned")
      if (pad:=unaligned_read(x)) and B > 1: raise KernelOptError("TT block of reads at a 64-byte phase")
      res.l1[x], res.slot[x] = l1, B*tile_bytes(x, cb_dtype(x)) + GRANULE*pad
      l1 += CB_DEPTH*res.slot[x]
    elif i.op in (TTOps.FPU, TTOps.SFPU) or (i.op is TTOps.UNPACK and i.mode == "dst"):
      # whole 16-row faces: ZEROACC clears Dst a face at a time
      res.dst[x], res.dst_rows = res.dst_rows, res.dst_rows+round_up(tile_rows(x), 16)
      sfpu |= i.op is TTOps.SFPU
  if l1 > L1_END: raise KernelOptError(f"TT circular buffers need {l1-L1_DATA} bytes of L1, {L1_END-L1_DATA} available")
  # an SFPU program spills right after its tile's values (`sfpu_program`): each tile of a block keeps a face for it
  B = 1 if res.block is None else int(res.block.vmax)+1
  res.dst_stride = res.dst_rows + (16 if sfpu and B > 1 else 0)
  if B*res.dst_stride > DST_HALF_ROWS: raise KernelOptError(f"TT Dst values need {B}x{res.dst_stride} rows per half, {DST_HALF_ROWS} available")
  channels = dict.fromkeys(c.channel for x in sink.toposort() if isinstance(c:=code(x), ChannelInstruction))
  for ch in channels:
    if ch.kind == "CB": res.counters[ch] = hw.CTRL_BASE + 64*len(res.counters)
    else: res.sems[ch] = len(res.sems)
  if len(res.sems) > SEMS: raise KernelOptError(f"TT kernel needs {len(res.sems)} Tensix semaphores, {SEMS} exist")
  res.ctrl_bytes = 64*len(res.counters)
  if res.ctrl_bytes > hw.CTRL_MAX: raise KernelOptError("TT channel counters exceed the control region")
  return res

# ---- a role program as a dependency chain of words ----

def _dep(dep:UOp) -> tuple[UOp, ...]: return (UOp(Ops.NOOP, src=(dep,)),)

class Chain:
  """One role's program: each side effect (a Tensix word, a store, a spin) depends on the one before it, the role's ordering token.
  A loop's RANGE stays pure (its source is only its bound) while the program is built, so selection may simplify and substitute
  addresses over it freely; the body's first token is NOOP(token, RANGE) and its END closes it. `control_flow` then orders each
  RANGE after the token it was opened at, the way tinygrad's `add_control_flow` does, as the last step."""
  def __init__(self, uid:itertools.count): self.dep, self.uid = UOp(Ops.NOOP), uid
  def open(self, rng:UOp) -> UOp:
    self.dep = UOp(Ops.NOOP, src=(self.dep, rng))
    return rng
  def __call__(self, u:UOp) -> UOp:
    self.dep = u
    return u
  def word(self, w:UOp) -> UOp: return self(UOp.ins(w.body.arg.code, _dep(self.dep), dtypes.void))
  def words(self, *ws:UOp):
    for w in ws: self.word(w)
  def push(self, value:UOp) -> UOp: return self(UOp.ins(RVOps.TT_PUSH_REG, (value, *_dep(self.dep)), dtypes.void))
  def kapi(self, entry:int, *args) -> UOp:
    return self(UOp.ins(RVOps.CALL_KAPI, (_cc(entry), *(a if isinstance(a, UOp) else _cc(a) for a in args), *_dep(self.dep)), dtypes.void))
  def lw(self, addr:int) -> UOp: return UOp.ins(RVOps.LW_ABS, (_cc(addr), *_dep(self.dep)), dtypes.int32)
  def fence(self) -> UOp: return self(UOp.ins(RVOps.FENCE, _dep(self.dep), dtypes.void))
  def sw(self, value:UOp, addr:int) -> UOp: return self(UOp.ins(RVOps.SW_ABS, (value, _cc(addr), *_dep(self.dep)), dtypes.void))
  def tensix_idle(self):
    """Block the RISC until every Tensix instruction it issued has completed (a read of its PC buffer)."""
    self(UOp.ins(RVOps.ANDI, (self.lw(hw.PC_BUF+4), _cc(0)), dtypes.int32))
  def spin(self, addr:int, done):
    """Re-read the word at `addr` until done(value)."""
    loop = self.open(UOp.loop(next(self.uid)))
    self.fence()
    cur = self.lw(addr)
    self.dep = cur.backedge(loop, done(cur).logical_not())
  def loop(self, bound:UOp|int, axis_type=AxisType.LOOP) -> UOp:
    return self.open(UOp.range(_cc(bound) if isinstance(bound, int) else bound, next(self.uid), axis_type, dtype=dtypes.int32))
  def gate(self, cond:UOp) -> UOp|None:
    """Run the words until the matching `end` only if `cond`: a 0/1-trip RANGE tagged `GATE`, so the linearizer scopes the values
    inside it like a loop's, which RV32 renders as one branch around the body (no counter). None if `cond` is always true."""
    if (c:=const_arg(cond)) is not None and c: return None
    r = UOp.range(cond.cast(dtypes.int32), next(self.uid), dtype=dtypes.int32)
    return self.open(r.replace(arg=(*r.arg, GATE)))
  def end(self, r:UOp|None):
    if r is not None: self(self.dep.end(r))
  def l1_reg(self, addr:UOp, gpr:int):
    """An L1 address as the unpacker/packer config takes it: in 16-byte units, minus one."""
    self.dma_reg((addr >> _cc(4)) - _cc(1), gpr)
  def dma_reg(self, value:UOp, gpr:int):
    """Tensix GPR pair (2*gpr, 2*gpr+1) = value, through two SETDMAREG pushes."""
    self.push(((value & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2*gpr)))
    self.push((((value >> _cc(16)) & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2*gpr+1)))

def loop_bound(r:UOp, subs:dict) -> UOp:
  """A graph loop's trip count on this core (`lower.trips`), as the int32 a program loop counts to."""
  return _cc(int(t.arg)) if (t:=trips(r, subs)).op is Ops.CONST else t.cast(dtypes.int32)

def imm_word(factory, value:UOp, **fields) -> UOp: return immediate(ins(factory, **fields)) | value

# ---- per-op selection ----

@dataclass
class Step:
  """What an op's words may read: the chain, the open loops and the derived resources."""
  p: Chain
  open_loops: list[tuple[UOp, UOp]]  # (original range, this program's loop variable), outermost first
  subs: dict        # original ranges -> this program's ranges and core coordinates
  res: Resources
  def iter(self, loops) -> UOp:
    """The flat iteration of `loops` (a subset of the open loops), in nest order."""
    i = _cc(0)
    for o,n in self.open_loops:
      if o in loops: i = i*self.trips(o) + n
    return i
  def trips(self, o:UOp) -> UOp: return loop_bound(o, self.subs)
  def tile(self, x:UOp) -> UOp:
    """Which tile of its block op `x` is at (0 outside a block)."""
    return self.subs[self.res.block] if blocked(x) > 1 else _cc(0)
  def slot(self, x:UOp) -> UOp:
    """L1 address of the tile `x` (an IN / FILL / PACK) holds at this step: its slot, then the tile within the block."""
    return _cc(self.res.l1[x]) + (self.iter(self.res.loops[x]) % _cc(CB_DEPTH)) * self.res.slot[x] + self.tile(x) * tile_bytes(x, cb_dtype(x))
  def dst_base(self, x:UOp) -> UOp:
    """Dst row the values of `x`'s tile start at: its half (the buffer's step), then the tile within the block. The math thread's
    Dst offset (SETC16) is read as an instruction leaves the thread (tt-isa SETC16.md), so it can change per tile."""
    return (self.iter(self.res.loops[x]) & _cc(1)) * DST_HALF_ROWS + self.tile(x) * self.res.dst_stride

# the units each TRISC issues to (ops.issuers)
UNIT_STALL = {"trisc0":tensix.Stall.UNPACK|tensix.Stall.SYNC, "trisc1":tensix.Stall.MATH|tensix.Stall.SFPU|tensix.Stall.SYNC,
              "trisc2":tensix.Stall.PACK|tensix.Stall.SYNC}
UNIT_WAIT = {"trisc0":tensix.Wait.UNPACK0|tensix.Wait.UNPACK1, "trisc1":tensix.Wait.MATH|tensix.Wait.SFPU, "trisc2":tensix.Wait.PACK0}

def select_event(s:Step, x:UOp, i:UOp):
  """`i` is the channel's iteration: the flat iteration of the buffer's loops."""
  e: ChannelInstruction = code(x)
  ch, p = e.channel, s.p
  producer = e.free == (e.op is TTOps.WAIT)  # the producer waits for a free slot and signals a full one
  if ch.kind == "CB":
    full = s.res.counters[ch]
    if e.op is TTOps.WAIT:
      if producer: p.spin(full+32, lambda v: (v - i) >= _cc(1-CB_DEPTH))
      else: p.spin(full, lambda v: (v - i) >= _cc(1))
    else:
      if e.role in UNIT_WAIT:
        p.word(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=UNIT_WAIT[e.role]))
        p.tensix_idle()
      p.fence()
      p.sw(i + _cc(1), full if producer else full+32)
      p.fence()
    return
  sems = 1 << s.res.sems[ch]
  if e.op is TTOps.WAIT:
    p.word(ins(tensix.SEMWAIT, stall=UNIT_STALL[e.role], sems=sems, cond=tensix.SemWait.STALL_ON_MAX if producer else tensix.SemWait.STALL_ON_ZERO))
  else:
    p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=UNIT_WAIT[e.role]), ins(tensix.SEMPOST if producer else tensix.SEMGET, sems=sems))

GRANULE = 64  # the stream engine moves aligned 64-byte granules: a smaller read lands at its offset within one

def unaligned_read(x:UOp) -> bool:
  """An IN whose byte offset isn't provably a multiple of 64: the engine lands its data at that 64-byte phase in the slot (a slice
  at an element offset, a row vector smaller than a granule), so the slot has a granule to spare and the unpack reads at the phase."""
  if tile_ins(x).op is not TTOps.IN: return False
  phase = (x.src_without_body[1] % GRANULE).simplify()
  return not (phase.op is Ops.CONST and phase.arg == 0)

def fill_values(x:UOp) -> list:
  """The datums of a constant tile, row-major over its lanes: its value at each lane coordinate (`lower.lane_tile`)."""
  value, *axes = x.src_without_body
  if (c:=const_arg(value)) is not None: return [c]*prod(tile_ins(x).shape)
  out = []
  for coord in itertools.product(*(range(n) for n in tile_ins(x).shape)):
    if (c:=const_arg(v:=value.substitute({r:r.const_like(i) for r, i in zip(axes, coord)}).simplify())) is None:
      raise KernelOptError(f"TT constant tile not constant at {coord}: {v}")
    out.append(c)
  return out

def select_fill(s:Step, x:UOp):
  """A constant tile: trisc0, which unpacks it, stores it into its slot."""
  dt, base = cb_dtype(x), s.slot(x)
  if dt.itemsize != 4: raise KernelOptError(f"TT constant tile of {dt}")
  for k, c in enumerate(fill_values(x)):
    word = _cc(struct.unpack("<I", struct.pack("<f", float(c)) if dtypes.is_float(dt) else struct.pack("<i", int(c)))[0])
    s.p(UOp.ins(RVOps.SW, (base, word, _cc(4*k), *_dep(s.p.dep)), dtypes.void))
  s.p.fence()

def cb_data(s:Step, cb:UOp) -> tuple[UOp, UOp]:
  """(16-byte aligned L1 address, first datum past it) of a CB slot's data. An unaligned read's datums sit at its 64-byte phase in
  the slot; the unpacker's base address is in 16-byte units, so the rest of the phase is the X counter's start (FirstDatum adds
  ADC X, tt-isa UNPACR_Regular.md)."""
  if not unaligned_read(cb): return s.slot(cb), _cc(0)
  a = s.slot(cb) + (cb.src_without_body[1].substitute(s.subs) & _cc(GRANULE-1))
  return a & _cc(~15), (a & _cc(15)) // _cc(cb_dtype(cb).itemsize)

def set_x_range(p:Chain, counters, x0:UOp, n:int):
  """The unpacker's X range: n datums from datum x0 of its base address."""
  if x0.op is Ops.CONST and x0.arg == 0: p.word(ins(tensix.SETADCXX, counters=counters, x_end=n-1))
  else: p.push(imm_word(tensix.SETADCXX, ((x0 + _cc(n-1)) << _cc(10)) | x0, counters=counters))

def l1_tile_index(s:Step, cb:UOp) -> UOp|None:
  """Which tile of CB `cb`'s ring this step's tile is (slot * B + tile in block), for an unpacker / packer that addresses L1 by
  its W counter from a base set once: the tiles must sit back to back, whole 64-byte multiples (`allocate`). None for a small
  read at its granule phase or a tile that isn't a 64-byte multiple: those set the address per tile (WRCFG)."""
  n = prod(tile_ins(cb).shape)*cb_dtype(cb).itemsize
  if n % GRANULE or unaligned_read(cb): return None
  return (s.iter(s.res.loops[cb]) % _cc(CB_DEPTH)) * _cc(s.res.slot[cb] // n) + s.tile(cb)

def l1_base(addr:int) -> int: return (addr >> 4) - 1   # an L1 address as the unpacker/packer base config takes it

SRCB_COL_ROW = 16  # TRNSPSRCB transposes SrcB rows 16..31: a column-broadcast operand is unpacked there

def unpack_ab_config(unit:int, n:int, dt, row:int=0, transpose:bool=False) -> list[UOp]:
  up, fmt = cfg.UNPACK[unit], FMT[dt]
  src_fmt = cfg.DataFormat.TF32 if dt is dtypes.float else fmt
  if unit == 1 and row and dt not in (dtypes.float, dtypes.half, dtypes.bfloat16): raise KernelOptError(f"TT SrcB row offset for {dt}")
  fields = [up.in_fmt(fmt), up.out_fmt(src_fmt), up.x_dim(n), up.y_dim(1), up.z_dim(1), up.override_fmt(1), up.transpose(int(transpose)),
            up.lf8_e4m3(0), up.row_stride(16*dt.itemsize), up.face_stride(n*dt.itemsize), up.context_in_fmt[0](fmt),
            up.context_out_fmt[0](src_fmt), up.disable_zero_compress[0](1), up.unpack_to_dst[0](0)]
  if unit == 0: fields += [up.add_dst_addr_cntr(1), up.tile_x_dim[0](n), up.dst_addr[0](64), cfg.MATH.srca_fmt(src_fmt)]
  else: fields += [cfg.MATH.srcb_fmt(src_fmt), up.out_base(row*16*(4 if dt is dtypes.float else 2))]
  words = [config(*fields, pre_stall=(tensix.Stall.SYNC, (tensix.Wait.UNPACK0, tensix.Wait.UNPACK1)[unit]))]
  return words + [config(cfg.THREAD.srca_override_addr(1))] if unit == 0 else words

def lane_prefix(mask:UOp, lane:UOp) -> UOp:
  """How many lanes from 0 a mask keeps, for a mask that keeps a prefix of `lane` (a padded tile's valid lanes)."""
  n, size = _cc(int(lane.vmax)+1), int(lane.vmax)+1
  for c in mask.split_uop(Ops.AND):
    if any(r.axis_type is AxisType.UPCAST and r is not lane for r in c.ranges): continue  # another lane's clause
    if lane not in c.ranges: k = c.where(_cc(size), _cc(0))
    elif c.op is Ops.CMPLT and lane not in c.src[1].ranges:
      a0, d = c.src[0].substitute({lane:lane.const_like(0)}).simplify(), (c.src[0].substitute({lane:lane.const_like(1)})-c.src[0].substitute({lane:lane.const_like(0)})).simplify()
      if d.op is not Ops.CONST or d.arg <= 0: raise KernelOptError("TT unpack mask is not a lane prefix")
      k = ((c.src[1] - a0 + (d.arg-1)) // d.arg).maximum(0)
    else: raise KernelOptError("TT unpack mask is not a lane prefix")
    n = k.minimum(n)
  return n.minimum(_cc(size)).cast(dtypes.int32)

def select_unpack(s:Step, x:UOp):
  i, p = tile_ins(x), s.p
  value = x.src_without_body[0]
  (src,) = tile_operands(value)
  n, dt = prod(i.shape), cb_dtype(src)
  if i.mode in ("srca", "srcb"):
    unit = int(i.mode == "srcb")
    p.words(*unpack_ab_config(unit, n, dt, SRCB_COL_ROW if i.bcast == "col" else 0, i.transpose))
    adc = (tensix.Adc.UNPACK0, tensix.Adc.UNPACK1)[unit]
    if value.op is not Ops.WHERE and (w:=l1_tile_index(s, src)) is not None:
      # the tile's L1 address is the CB's base (config, set once) + W tiles: the input address generator reads W * x_dim datums
      unit_wait = (tensix.Wait.UNPACK0, tensix.Wait.UNPACK1)[unit]
      p.words(config(cfg.UNPACK[unit].base_addr[0](l1_base(s.res.l1[src])), pre_stall=(tensix.Stall.SYNC, unit_wait)),
              ins(tensix.SETADCZW, counters=adc, mask=15))
      p.push(imm_word(tensix.SETADC, w, counters=adc, channel=0, dim=3))
      x0 = _cc(0)
    else:
      addr, x0 = cb_data(s, src)
      p.l1_reg(addr, 4+unit)
      p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON|tensix.Wait.UNPACK0|tensix.Wait.UNPACK1),
              ins(tensix.WRCFG, gpr=4+unit, word=cfg.UNPACK[unit].base_addr[0].word), ins(tensix.NOP), ins(tensix.NOP),
              ins(tensix.SETADCZW, counters=adc, mask=15))
    if value.op is Ops.WHERE:
      if unaligned_read(src): raise KernelOptError("TT masked unpack of a read at a 64-byte phase")
      return masked_unpack(s, x, value, n, dt)
    set_x_range(p, adc, x0, n)
    p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG),
            ins(tensix.UNPACR, unpacker=unit, steps=1-unit, per_ctx=1, set_dvalid=1, last=1))
    return
  if value.op is Ops.WHERE: raise KernelOptError("TT masked unpack to Dst")
  # Unpacker 0 writes the tile straight into Dst rows (fp32 keeps every bit; SrcA would round it to TF32).
  dst_word = cfg.UNPACK[0].dst_addr[0].word
  p.words(config(*_unpack_sets(n, 0, dt, 0), pre_stall=(tensix.Stall.SYNC, tensix.Wait.UNPACK0)), config(cfg.THREAD.srca_override_addr(0)))
  if (w:=l1_tile_index(s, src)) is not None:
    p.word(config(cfg.UNPACK[0].base_addr[0](l1_base(s.res.l1[src])), pre_stall=(tensix.Stall.SYNC, tensix.Wait.UNPACK0)))
    p.dma_reg(_cc(64) + (s.dst_base(x) + _cc(s.res.dst[x])) * 16, 6)
    p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON|tensix.Wait.UNPACK0),
            ins(tensix.WRCFG, gpr=6, word=dst_word), ins(tensix.NOP), ins(tensix.NOP),
            ins(tensix.SETADCXX, counters=tensix.Adc.UNPACK0, x_end=n-1), ins(tensix.SETADCZW, counters=tensix.Adc.UNPACK0, mask=15))
    p.push(imm_word(tensix.SETADC, w, counters=tensix.Adc.UNPACK0, channel=0, dim=3))
  else:
    addr, x0 = cb_data(s, src)
    p.l1_reg(addr, 4)
    p.dma_reg(_cc(64) + (s.dst_base(x) + _cc(s.res.dst[x])) * 16, 6)
    p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON|tensix.Wait.UNPACK0),
            ins(tensix.WRCFG, gpr=4, word=cfg.UNPACK[0].base_addr[0].word), ins(tensix.WRCFG, gpr=6, word=dst_word),
            ins(tensix.NOP), ins(tensix.NOP))
    set_x_range(p, tensix.Adc.UNPACK0, x0, n)
    p.word(ins(tensix.SETADCZW, counters=tensix.Adc.UNPACK0, mask=15))
  p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG),
          ins(tensix.UNPACR, unpacker=0, steps=0x11, per_ctx=1, last=1), ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.UNPACK0))

def masked_unpack(s:Step, x:UOp, value:UOp, n:int, dt):
  """A SrcA unpack whose padded lanes read as the reduction's identity: fill the bank with it (0 or -inf), then unpack only the
  valid lanes, a prefix of the tile's rows and of its columns. Whole rows are one short unpack; a prefix of columns is one unpack
  per row (16 datums apart in L1 and in SrcA, so with a transpose the rows land as columns)."""
  i, p, (mask, _, ident) = tile_ins(x), s.p, value.src
  if i.mode != "srca" or (fill:=const_arg(ident)) not in (0.0, -math.inf): raise KernelOptError(f"TT masked {i.mode} unpack filling {fill}")
  axes = [r for r in x.src_without_body[1:] if r.op is Ops.RANGE and r.axis_type is AxisType.UPCAST]
  row_lane, col_lane = (axes[0], axes[1]) if len(axes) == 2 else (None, axes[0])
  rows, cols = (i.shape[0], i.shape[1]) if len(i.shape) == 2 else (1, i.shape[0])
  if any(r not in axes for r in mask.ranges if r.axis_type is AxisType.UPCAST): raise KernelOptError("TT unpack mask over another lane")
  m = mask.substitute(s.subs).simplify()
  nr = lane_prefix(m, row_lane) if row_lane is not None and row_lane in mask.ranges else _cc(rows)
  nc = lane_prefix(m, col_lane) if col_lane in mask.ranges else _cc(cols)
  # a whole face needs no fill; a smaller tile always does (the pool reads every row of the face)
  whole = (nr.eq(rows) & nc.eq(cols)) if rows*cols == 256 else UOp.const(False, dtypes.bool)
  full = s.p.gate(whole)
  p.words(ins(tensix.SETADCXX, counters=tensix.Adc.UNPACK0, x_end=n-1), ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG),
          ins(tensix.UNPACR, unpacker=0, steps=1, per_ctx=1, set_dvalid=1, last=1))
  p.end(full)
  part = s.p.gate(whole.logical_not())
  p.word(ins(tensix.UNPACR_NOP, unpacker=0, bank_clear=1, fill_neg_inf=int(fill == -math.inf), mode=1))
  if col_lane not in mask.ranges and not i.transpose:
    p.push(imm_word(tensix.SETADCXX, (nr*_cc(cols) - _cc(1)) << _cc(10), counters=tensix.Adc.UNPACK0))
    p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG),
            ins(tensix.UNPACR, unpacker=0, steps=1, per_ctx=1, set_dvalid=1, last=1))
  else:
    p.words(config(cfg.UNPACK[0].x_dim(cols), cfg.UNPACK[0].tile_x_dim[0](cols), pre_stall=(tensix.Stall.SYNC, tensix.Wait.UNPACK0)),
            ins(tensix.SETADCXY, counters=tensix.Adc.UNPACK0, mask=15))
    p.push(imm_word(tensix.SETADCXX, (nc - _cc(1)) << _cc(10), counters=tensix.Adc.UNPACK0))
    p.word(ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG))
    r = p.loop(nr - _cc(1))
    p.word(ins(tensix.UNPACR, unpacker=0, steps=0x44, per_ctx=1, last=1))
    p.end(r)
    p.words(ins(tensix.UNPACR, unpacker=0, steps=0x44, per_ctx=1, set_dvalid=1, last=1), ins(tensix.SETADCXY, counters=tensix.Adc.UNPACK0, mask=15),
            # both branches leave the unpacker configured alike (the config tracker emits only changes)
            config(cfg.UNPACK[0].x_dim(n), cfg.UNPACK[0].tile_x_dim[0](n), pre_stall=(tensix.Stall.SYNC, tensix.Wait.UNPACK0)))
  p.end(part)

_AM = cfg.ADDR_MOD
def math_config(srcb_step:int) -> tuple[UOp, ...]:
  """Dst format and the ELW address modes. SrcB returns to its carriage-return row (where the block starts) between fidelity
  phases; a row or scalar broadcast reads the same SrcB row for every block (srcb_step 0)."""
  return (config(cfg.MATH.fp32_dst_acc(1), cfg.MATH.sfpu_fp32_acc(1), cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32)),
          # 1: next 8 rows of both sources and Dst. 2: next fidelity phase over the same rows. 3: the block's last phase done.
          config(_AM[1].srca_incr(8), _AM[1].srcb_incr(srcb_step), _AM[1].srcb_cr(0), _AM[1].dst_incr(8),
                 _AM[2].srca_clear(1), _AM[2].srcb_incr(0), _AM[2].srcb_cr(1), _AM[2].dst_cr(1), _AM[2].fidelity_incr(1),
                 _AM[3].srca_clear(1), _AM[3].srcb_incr(0), _AM[3].srcb_cr(1), _AM[3].dst_incr(8), _AM[3].dst_c_to_cr(1),
                 _AM[3].fidelity_clear(1)))
MATH_CONFIG = math_config(8)
ELW = {"ELWADD":tensix.ELWADD, "ELWSUB":tensix.ELWSUB, "ELWMUL":tensix.ELWMUL}
# ELWMUL multiplies the TF32 mantissas in four fidelity phases (HiFi4), each adding into Dst; ADD/SUB need one pass
PHASES = {"ELWADD":1, "ELWSUB":1, "ELWMUL":4}
BCAST = {"":tensix.Broadcast.NONE, "row":tensix.Broadcast.ROW, "col":tensix.Broadcast.COLUMN, "scalar":tensix.Broadcast.SCALAR}

# 4: no counter moves. 5: the next fidelity phase over the same rows. 6: fidelity back to phase 0.
POOL_CONFIG = config(_AM[4].srca_incr(0), _AM[4].dst_incr(0), _AM[5].srca_incr(0), _AM[5].dst_incr(0), _AM[5].fidelity_incr(1),
                     _AM[6].srca_incr(0), _AM[6].dst_incr(0), _AM[6].fidelity_clear(1))

def select_pool(s:Step, x:UOp):
  """GAPOOL / GMPOOL of SrcA by the ones row in SrcB into Dst row `dst`, accumulated over the reduce loops the op ends. The
  first iteration seeds the row: zero for a sum, SrcA's row 0 (always a valid lane) for a max. With SrcB = 1.0 exactly, GAPOOL
  needs the two fidelity phases that cover SrcA's mantissa (SrcB has no low bits)."""
  i, p, dst = tile_ins(x), s.p, s.res.dst[x]
  acc = [r for r in x.src_without_body if r.op is Ops.RANGE]
  p.words(MATH_CONFIG[0], POOL_CONFIG)
  p.push(imm_word(tensix.SETC16, s.dst_base(x), word=cfg.THREAD.dst_offset.word))
  p.words(ins(tensix.SETRWC, mask=15), ins(tensix.STALLWAIT, stall=tensix.Stall.MATH, wait=tensix.Wait.SRCA_VLD|tensix.Wait.SRCB_VLD))
  first = functools.reduce(operator.and_, [s.subs[r].eq(0) for r in acc], UOp.const(True, dtypes.bool)).simplify()
  g = p.gate(first)
  if i.mode == "GAPOOL": p.word(ins(tensix.ZEROACC, mode=0, fp32=1, addr_mod=4, where=dst))
  else: p.word(ins(tensix.MOVA2D, src=0, addr_mod=4, rows=0, dst=dst))
  p.end(g)
  if i.mode == "GAPOOL": p.words(ins(tensix.GAPOOL, mode=1, addr_mod=5, dst=dst), ins(tensix.GAPOOL, release=3, mode=1, addr_mod=6, dst=dst))
  else: p.word(ins(tensix.GMPOOL, release=3, addr_mod=4, dst=dst))

def select_movb2d(s:Step, x:UOp):
  """A broadcast SrcB operand copied into Dst: MOVB2D broadcasts SrcB's row 0 to 8 Dst rows (row, scalar), or moves 4 rows of a
  column-0 broadcast at a time (col: the row vector TRNSPSRCB turned into column 0 of rows 16..31). SrcB is then released."""
  p, dst = s.p, s.res.dst[x]
  bcast = tile_ins(tile_operands(x.src_without_body[0])[0]).bcast
  p.words(MATH_CONFIG[0], POOL_CONFIG)
  p.push(imm_word(tensix.SETC16, s.dst_base(x), word=cfg.THREAD.dst_offset.word))
  p.words(ins(tensix.SETRWC, mask=15), ins(tensix.STALLWAIT, stall=tensix.Stall.MATH, wait=tensix.Wait.SRCB_VLD))
  rows = tile_rows(x)
  if bcast == "col":
    p.word(ins(tensix.TRNSPSRCB))
    p.words(*[ins(tensix.MOVB2D, src=SRCB_COL_ROW+r, addr_mod=4, mode=0b101, dst=dst+r) for r in range(0, rows, 4)])
  else: p.words(*[ins(tensix.MOVB2D, src=0, addr_mod=4, mode=0b010|int(bcast == "scalar"), dst=dst+r) for r in range(0, rows, 8)])
  p.word(ins(tensix.SETRWC, release=2, mask=0))

def select_mova2d(s:Step, x:UOp):
  """A (transposed) SrcA tile copied into Dst, 8 rows per MOVA2D; SrcA is then released."""
  p, dst = s.p, s.res.dst[x]
  p.words(MATH_CONFIG[0], POOL_CONFIG)
  p.push(imm_word(tensix.SETC16, s.dst_base(x), word=cfg.THREAD.dst_offset.word))
  p.words(ins(tensix.SETRWC, mask=15), ins(tensix.STALLWAIT, stall=tensix.Stall.MATH, wait=tensix.Wait.SRCA_VLD),
          *[ins(tensix.MOVA2D, src=r, addr_mod=4, rows=2, dst=dst+r) for r in range(0, tile_rows(x), 8)], ins(tensix.SETRWC, release=1, mask=0))

def select_fpu(s:Step, x:UOp):
  i, p = tile_ins(x), s.p
  if i.mode in ("GAPOOL", "GMPOOL"): return select_pool(s, x)
  if i.mode == "MOVB2D": return select_movb2d(s, x)
  if i.mode == "MOVA2D": return select_mova2d(s, x)
  if i.mode not in ELW: raise NotImplementedError(f"TT FPU {i.mode}")
  bcast = tile_ins(tile_operands(x.src_without_body[1])[0]).bcast
  p.words(*math_config(0 if bcast in ("row", "scalar") else 8))
  # the Dst offset moves per Dst half only: changing it per tile inside a block gives zeros (boop-docs PIPE.md "Legality"), so a
  # block's tile is the ELW dst field and the ZEROACC face, built at runtime
  half = (s.iter(s.res.loops[x]) & _cc(1)) * DST_HALF_ROWS
  row = _cc(s.res.dst[x]) + s.tile(x) * s.res.dst_stride
  p.push(imm_word(tensix.SETC16, half, word=cfg.THREAD.dst_offset.word))
  p.words(ins(tensix.SETRWC, mask=15), ins(tensix.STALLWAIT, stall=tensix.Stall.MATH, wait=tensix.Wait.SRCA_VLD|tensix.Wait.SRCB_VLD))
  if bcast == "col":
    # the row vector sits in SrcB row 16: transpose it into column 0 of rows 16..31, and start SrcB (and its carriage return)
    # there (SETRWC/INCRWC fields are 4 bits wide: two steps of 8)
    p.words(ins(tensix.TRNSPSRCB), ins(tensix.SETRWC, srcb=8, mask=2), ins(tensix.INCRWC, srcb=8, cr=2))
  blocks, phases = tile_rows(x)//8, PHASES[i.mode]
  # ELWMUL adds every fidelity phase into Dst: its faces start cleared (an undefined Dst row reads as zero)
  def word(w:UOp, value:UOp):   # a constant word, or the word with its row field filled in at runtime
    if value.op is Ops.CONST: p.word(modify(w, **{"where" if w.body.arg.code.op is tensix.TensixOp.ZEROACC else "dst": value.arg}))
    else: p.push(immediate(w) | value)
  if i.mode == "ELWMUL":
    for f in range(ceildiv(tile_rows(x), 16)): word(ins(tensix.ZEROACC, mode=1, fp32=1, addr_mod=0), (row // _cc(16) + _cc(f)).simplify())
  for ph in range(phases):
    for b in range(blocks):
      last = b == blocks-1
      mod = 1 if not last else 1 if phases == 1 else 2 if ph < phases-1 else 3
      word(ins(ELW[i.mode], release=3 if last and ph == phases-1 else 0, broadcast=BCAST[bcast], addr_mod=mod), row.simplify())

# How an SFPU reduction combines lanes: the native cross-lane op (sfpu.LANE_REDUCE kind) and the identity's raw bits. SFPSWAP's
# max compares the raw words as sign-magnitude integers: right for floats and for 1.0/0 bools; a two's complement int is mapped to
# sign-magnitude order first (`sm_order`, its own inverse).
def lane_kind(op:Ops, dt) -> tuple[str, int]:
  if op is Ops.ADD and dt in dtypes.ints: return "iadd", 0
  if op is Ops.ADD: return "add", 0
  if op is Ops.MUL and (dtypes.is_float(dt) or dt is dtypes.bool): return "mul", 0x3f800000
  if op is Ops.MAX: return "max", 0xffffffff   # the least sign-magnitude word
  raise KernelOptError(f"TT SFPU {op.name} lane reduction of {dt}")

def sm_order(v:UOp, dt) -> UOp:
  """An int in LRegs as a word whose sign-magnitude order is the int's order (an involution)."""
  if dt is dtypes.uint32: v = v ^ v.const_like(-2**31)      # unsigned order as two's complement order
  elif dt not in dtypes.sints: return v                     # narrower unsigned ints load non-negative: already in order
  return v ^ ((v >> v.const_like(31)) & v.const_like(0x7fffffff))

def lane_reduce_dag(op:Ops, dt, shape:tuple[int, ...], reduced:tuple[bool, ...], src_row:int, out_row:int) -> UOp:
  """The SFPU program reducing the lanes `reduced` of a Dst tile (row-major lanes `shape`, 16 datums a Dst row) into a tile of the
  kept lanes at `out_row`. An SFPU load is a footprint: 4 Dst rows of 8 even (or odd) columns, lane 8i+j = row i, column 2j+p.
  - every lane reduced: combine the footprints, the 4 rows (ROWS4) and the 8 lanes (LANES8): the scalar lands in column 0;
  - the row lane: combine the footprints of each column parity, then ROWS4: a row of the column results;
  - the column lane (rows kept): LANES8 leaves row i's result in all its lanes; each output column c = 2j+p takes row c%4 of
    footprint group c//4 (a lane mask), and ROWS4 moves it up into row 0."""
  from tinygrad.renderer.tt.sfpu import LANE_REDUCE, L_LANE_X2, SFPUOps, dst_load, dst_store, _sfpu_const_uop
  kind, ident = lane_kind(op, dt)
  ld = dtypes.int32 if dt in dtypes.ints else dtypes.float32   # bools are 1.0 / 0 words
  native = {"add":SFPUOps.FADD, "iadd":SFPUOps.IADD, "mul":SFPUOps.FMUL, "max":SFPUOps.FMAX}[kind]
  def buf(row:int) -> UOp: return UOp.placeholder((128,), dtypes.float, row, AddrSpace.REG, name="dst")
  def load(g:int, p:int) -> UOp:
    v = dst_load(buf(src_row + 4*g + 2*p), ld)
    return sm_order(v, dt) if kind == "max" and dt in dtypes.ints else v
  def comb(a:UOp, b:UOp) -> UOp: return UOp.ins(native, (a, b), ld)
  def lanes(v:UOp, how:str) -> UOp: return UOp.ins(LANE_REDUCE[(how, kind)], (v,), ld)
  def unmap(v:UOp) -> UOp: return sm_order(v, dt) if kind == "max" and dt in dtypes.ints else v
  identity = _sfpu_const_uop(UOp.const(ident, dtypes.uint32))
  lx = UOp.ins(SFPUOps.MOV, (L_LANE_X2,), dtypes.int32)   # 2*lane = 16*row + 2*(column // 2)
  def c(v:int) -> UOp: return UOp.const(v, dtypes.int32)
  def first_rows(v:UOp, rows:int) -> UOp:   # a footprint group past the tile's rows reads as the identity
    return v if rows >= 4 else UOp.ins(SFPUOps.WHERE, (lx < c(16*rows), v, identity), ld)
  if len(shape) == 1 and shape[0] == 16 and reduced == (True,): shape, reduced = (1, 16), (False, True)
  if len(shape) != 2 or shape[1] != 16: raise KernelOptError(f"TT SFPU lane reduction of a {shape} tile")
  if (rows:=shape[0]) > 16: raise KernelOptError(f"TT SFPU lane reduction of {rows} rows (its row results fill one Dst row)")
  groups = range((rows+3)//4)
  if reduced == (False, True):
    sums = [lanes(comb(load(g, 0), load(g, 1)), "lanes8") for g in groups]
    if rows == 1: return dst_store(unmap(sums[0]), buf(out_row)).sink()
    outs = []
    for p in (0, 1):
      # lane (i, j) of group g holds output column c = 4g+i; parity p's lane j takes c = 2j+p: 2j+p-i == 4g
      d = ((lx & c(15)) + c(p)).alu(Ops.SUB, lx >> c(4))
      acc = functools.reduce(comb, [UOp.ins(SFPUOps.WHERE, (d.eq(c(4*g)), v, identity), ld) for g, v in zip(groups, sums)])
      outs.append(dst_store(unmap(lanes(acc, "rows4")), buf(out_row + 2*p)))
    return UOp.sink(*outs)
  if reduced == (True, False):
    outs = [dst_store(unmap(lanes(first_rows(functools.reduce(comb, [load(g, p) for g in groups]), rows), "rows4")), buf(out_row + 2*p))
            for p in (0, 1)]
    return UOp.sink(*outs)
  if reduced == (True, True):
    v = first_rows(functools.reduce(comb, [comb(load(g, 0), load(g, 1)) for g in groups]), rows)
    return dst_store(unmap(lanes(lanes(v, "rows4"), "lanes8")), buf(out_row)).sink()
  raise KernelOptError(f"TT SFPU lane reduction of lanes {reduced}")

def lane_reduce_words(x:UOp, src_row:int, out_row:int, spill_row:int) -> list[UOp]:
  """The SFPU words of a lane reduction (`lane_reduce_dag`), rows relative to the Dst offset. Shared by isel and the cost model."""
  from tinygrad.renderer.tt.sfpu import compile_sfpu_dag, fix_sfpu_hazards
  red = x.src_without_body[0]
  (src,) = tile_operands(red.src[0])
  # which of the operand tile's lanes (row-major) are reduced: 'r' / 'k' per lane (`lower.place_reduce_sfpu`)
  reduced = tuple(c == "r" for c in tile_ins(x).mode.removeprefix("LANES_"))
  dag = lane_reduce_dag(red.arg[0], red.dtype, tile_ins(src).shape, reduced, src_row, out_row)
  dag = graph_rewrite(graph_rewrite(dag, pm_commit_weak, name="TT SFPU dtypes"), pm_lower_weak, name="TT SFPU weak dtypes")
  return fix_sfpu_hazards(compile_sfpu_dag(dag, spill_base_row=spill_row, spill_rows=2))

def select_lane_reduce(s:Step, x:UOp):
  p = s.p
  (src,) = tile_operands(x.src_without_body[0].src[0])
  p.words(*MATH_CONFIG)
  p.push(imm_word(tensix.SETC16, s.dst_base(x), word=cfg.THREAD.dst_offset.word))
  p.words(ins(tensix.SETRWC, mask=15), ins(tensix.STALLWAIT, stall=tensix.Stall.SFPU, wait=tensix.Wait.MATH),
          *lane_reduce_words(x, s.res.dst[src], s.res.dst[x], s.res.dst_rows),
          ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.MATH|tensix.Wait.SFPU))

ACC_X, ACC_A = 0, 512   # template Dst rows of an accumulator's operand and its tile: patched to their runtime rows

def acc_words(x:UOp, first:bool) -> list[UOp]:
  """The SFPU words of an accumulator step, one footprint at a time: the first iteration of the reduce loops copies the operand
  into the accumulator tile, the others combine it in (the SFPU ALU op of the dtype: an exact int add, max, ...). Rows are
  templates (operand at ACC_X, accumulator at ACC_A); `select_sfpu_acc` patches each load and store to its runtime row."""
  from tinygrad.renderer.tt.sfpu import compile_sfpu_dag, dst_load, dst_store, fix_sfpu_hazards
  op, dt = Ops[tile_ins(x).mode.removeprefix("ACC_")], x.dtype
  def buf(row:int) -> UOp: return UOp.placeholder((128,), dtypes.float, row, AddrSpace.REG, name="dst")
  out = []
  for f in range(2*ceildiv(prod(tile_ins(x).shape), 64)):
    off = 4*(f//2) + 2*(f%2)
    v = dst_load(buf(ACC_X+off), dt)
    if not first: v = dst_load(buf(ACC_A+off), dt).alu(op, v)
    out += compile_sfpu_dag(dst_store(v, buf(ACC_A+off)).sink(), spill_base_row=-1, spill_rows=0)
  if any(w.body.arg.code.op is tensix.TensixOp.SFPSTORE and w.body.arg.code.field("addr") < ACC_A for w in out):
    raise KernelOptError("TT SFPU accumulator spills")
  return fix_sfpu_hazards(out)

def select_sfpu_acc(s:Step, x:UOp):
  """An SFPU accumulator step. Its operand alternates Dst halves every reduce iteration while its tile stays in one (it ends the
  reduce loops), so the Dst offset is 0 and every load and store carries its runtime row, as the ELW dst field does."""
  p = s.p
  (src,) = tile_operands(x.src_without_body[0])
  acc = [r for r in x.src_without_body[1:] if r.op is Ops.RANGE]
  base = {ACC_X: s.dst_base(src) + _cc(s.res.dst[src]), ACC_A: s.dst_base(x) + _cc(s.res.dst[x])}
  p.words(*MATH_CONFIG)
  p.push(imm_word(tensix.SETC16, _cc(0), word=cfg.THREAD.dst_offset.word))
  p.words(ins(tensix.SETRWC, mask=15), ins(tensix.STALLWAIT, stall=tensix.Stall.SFPU, wait=tensix.Wait.MATH))
  first = functools.reduce(operator.and_, [s.subs[r].eq(0) for r in acc], UOp.const(True, dtypes.bool)).simplify()
  for cond, words in ((first, acc_words(x, True)), (first.logical_not(), acc_words(x, False))):
    g = p.gate(cond)
    for w in words:
      if w.body.arg.code.op in (tensix.TensixOp.SFPLOAD, tensix.TensixOp.SFPSTORE):
        a = w.body.arg.code.field("addr")
        t = ACC_A if a >= ACC_A else ACC_X
        p.push(immediate(modify(w, addr=0)) | (base[t] + _cc(a - t)).simplify())
      else: p.word(w)
    p.end(g)
  p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.MATH|tensix.Wait.SFPU))

def step_scalars(value:UOp) -> tuple[UOp, list[UOp]]:
  """The largest parts of an SFPU ALU DAG that depend only on loop and core indices (a loop index as a value, `16*t` of a padding
  mask): the same at every lane, different per step. Each becomes a step scalar (SFPUOps.LOADS k) that trisc1 computes and writes
  into the immediates of the SFPLOADIs that load it (`sfpu_word`). Lane-only parts are constant tiles (`lower.lane_tile`)."""
  from tinygrad.renderer.tt.sfpu import SFPUOps
  scalars: list[UOp] = []
  subs: dict[UOp, UOp] = {}
  @functools.cache
  def kinds(u:UOp) -> tuple[bool, bool]:   # (reads a loop or core index, reads a lane or a Dst value)
    if u.op is Ops.CALL: return False, True
    if u.op is Ops.RANGE and u.axis_type is AxisType.UPCAST: return False, True
    ks = [kinds(x) for x in u.src]
    return u.op is Ops.RANGE or any(k[0] for k in ks), any(k[1] for k in ks)
  def pure(u:UOp) -> bool: return kinds(u) == (True, False)
  seen: set[UOp] = set()
  def go(u:UOp):
    if u in seen or u.op is Ops.CALL: return
    seen.add(u)
    if pure(u):
      subs[u] = UOp.ins(SFPUOps.LOADS, (_cc(len(scalars)),), dtypes.int32 if u.dtype in dtypes.weaks else u.dtype)
      scalars.append(u)
    else:
      for x in u.src: go(x)
  go(value)
  return (value.substitute(subs) if subs else value), scalars

def scalar_bits(u:UOp) -> UOp:
  """A step scalar's 32-bit LReg word: two's complement ints, IEEE floats, a bool as 1.0 / 0 (the SFPU's convention)."""
  if u.dtype is dtypes.bool: return u.where(_cc(0x3f800000), _cc(0))
  if dtypes.is_float(u.dtype): return u.cast(dtypes.float32).bitcast(dtypes.int32)
  return u.cast(dtypes.int32)

def sfpu_word(s:Step, w:UOp, scalars:list[UOp]):
  """Emit an SFPU word; an SFPLOADI half of a step scalar gets its 16 bits at runtime."""
  from tinygrad.renderer.tt.sfpu import scalar_word
  if (t:=scalar_word(w)) is None: return s.p.word(w)
  k, sh = t
  s.p.push(immediate(w) | ((scalar_bits(scalars[k]).substitute(s.subs) >> _cc(sh)) & _cc(0xffff)).simplify())

def sfpu_program(x:UOp, leaf_row, out_row:int, spill_base_row:int) -> tuple[list[UOp], list[UOp], int, int, list[UOp]]:
  """The SFPU program of an SFPU tile op: (prologue, body run once per footprint, epilogue nops, footprints, step scalars).
  `leaf_row` gives the Dst row of each tile op the ALU DAG reads. Shared by isel and the cost model (which counts its words)."""
  from tinygrad.renderer.tt.sfpu import build_sfpu_program, compile_sfpu_dag, dst_load, dst_store, param_word, SFPU_ALU
  from tinygrad.codegen.decomp.op import get_simplifying_rewrite_patterns
  from tinygrad.uop.symbolic import symbolic_simple
  n = prod(tile_ins(x).shape)
  def dst(row:int) -> UOp: return UOp.placeholder((round_up(n, 128),), dtypes.float, row, AddrSpace.REG, name="dst")
  value = x.src_without_body[0]
  # the leaves of the ALU DAG are the Dst tiles unpacked for it (each behind the AFTER of its synchronization)
  leaves = {u for u in value.toposort(gate=lambda u: u.op not in (Ops.AFTER, Ops.END) and tile_ins(u) is None)
            for u in (u, *u.src) if u.op in (Ops.AFTER, Ops.END) or tile_ins(u) is not None}
  loads = {u:dst_load(dst(leaf_row(tile_operands(u)[0])), u.dtype) for u in leaves}
  value = value.substitute(loads, walk=True)
  value, scalars = step_scalars(value)
  if value.dtype in dtypes.weaks: value = value.ccast(x.dtype)
  # floor DIV/MOD (and the rest of what tinygrad's renderers rely on) in terms of the ops the SFPU selects, as `lower_scalar` does
  value = graph_rewrite(value, symbolic_simple+get_simplifying_rewrite_patterns(SFPU_ALU), name="TT SFPU decompositions")
  value = graph_rewrite(graph_rewrite(value, pm_commit_weak, name="TT SFPU dtypes"), pm_lower_weak, name="TT SFPU weak dtypes")
  value = graph_rewrite(value, pm_sfpu_consts, name="TT SFPU consts")
  dag = dst_store(value, dst(out_row)).sink()
  nfp = 2*ceildiv(n, 64)
  pre, body, nops = build_sfpu_program(compile_sfpu_dag(dag, spill_base_row=spill_base_row, spill_rows=2), nfp)
  if any(param_word(w) is not None for w in pre+body): raise NotImplementedError("TT SFPU kernel params")
  return pre, body, nops, nfp, scalars

def select_sfpu(s:Step, x:UOp):
  if tile_ins(x).mode.startswith("ACC_"): return select_sfpu_acc(s, x)
  if tile_ins(x).mode.startswith("LANES_"): return select_lane_reduce(s, x)
  p = s.p
  pre, body, nops, nfp, scalars = sfpu_program(x, s.res.dst.__getitem__, s.res.dst[x], s.res.dst_rows)
  p.words(*MATH_CONFIG)
  p.push(imm_word(tensix.SETC16, s.dst_base(x), word=cfg.THREAD.dst_offset.word))
  # the FPU and the SFPU run concurrently: an SFPU program reading a Dst value the FPU wrote waits for it (boop-docs FPU.md,
  # FPU_TO_SFPLOAD_GAP: no interlock between them)
  p.words(ins(tensix.SETRWC, mask=15), ins(tensix.STALLWAIT, stall=tensix.Stall.SFPU, wait=tensix.Wait.MATH))
  for w in pre: sfpu_word(s, w, scalars)
  r = p.loop(nfp)
  for w in body[:-1]: sfpu_word(s, w, scalars)
  p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.MATH, wait=tensix.Wait.SFPU), body[-1])
  p.end(r)
  p.words(*[ins(tensix.SFPNOP)]*nops, ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.MATH|tensix.Wait.SFPU))

def select_pack(s:Step, x:UOp):
  p, n = s.p, prod(tile_ins(x).shape)
  (src,) = tile_operands(x.src_without_body[0])
  # the ReLU stage is read as datums pass through the packer, not when a PACR starts: the write waits for the packer (tt-isa PACR.md)
  relu = config(cfg.MATH.relu_mode(int(tile_ins(x).relu)), pre_stall=(tensix.Stall.CFG, tensix.Wait.PACK0))
  p.words(*_pack_config(cb_dtype(x), dtypes.float), relu)
  row = s.dst_base(src) + _cc(s.res.dst[src])
  p.push(imm_word(tensix.SETADC, row >> _cc(6), counters=tensix.Adc.PACK, dim=3))
  p.push(imm_word(tensix.SETADC, row & _cc(63), counters=tensix.Adc.PACK, dim=1))
  if (w:=l1_tile_index(s, x)) is not None:
    # the L1 address is the CB's base (config, set once) + W * l1_w_stride bytes (boop-docs PIPE.md: no WRCFG and CFG stall per tile)
    p.words(config(cfg.PACK.ctx[0].l1_dest_addr(l1_base(s.res.l1[x])), cfg.PACK.l1_y_stride(0), cfg.PACK.l1_z_stride(0),
                   cfg.PACK.l1_w_stride(prod(tile_ins(x).shape)*cb_dtype(x).itemsize), pre_stall=(tensix.Stall.CFG, tensix.Wait.PACK0)))
    p.push(imm_word(tensix.SETADC, w, counters=tensix.Adc.PACK, channel=1, dim=3))
  else:
    # a tile that isn't a 64-byte multiple: its address per tile, W stays 0
    p.words(config(cfg.PACK.l1_w_stride(0), pre_stall=(tensix.Stall.CFG, tensix.Wait.PACK0)))
    p.l1_reg(s.slot(x), 6)
    p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON|tensix.Wait.PACK0),
            ins(tensix.WRCFG, gpr=6, word=cfg.PACK.ctx[0].l1_dest_addr.word), ins(tensix.NOP), ins(tensix.NOP))
  # exactly the tile's datums: a PACR reads 4 Dst rows of 16 unless its read mask says fewer, and a row packs the ADC X range,
  # so a tile smaller than 64 datums never writes past its slot (tt-isa PACR.md: rows=0 is 0b1111)
  rows = ceildiv(n, 16)
  p.words(ins(tensix.SETADCXX, counters=tensix.Adc.PACK, x_end=min(n, 16)-1), ins(tensix.SETADCXY, counters=tensix.Adc.PACK, mask=9),
          ins(tensix.SETADCZW, counters=tensix.Adc.PACK, mask=5),
          *([] if w is not None else [ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.PACK0)]),
          *[ins(tensix.PACR, addr_mod=0) for _ in range(ceildiv(rows, 4)-1)],
          ins(tensix.PACR, addr_mod=1, last=1, rows=(1 << (rows - 4*(ceildiv(rows, 4)-1))) - 1))
  # no drain here: the next pack's STALLWAIT(CFG, PACK0) guards its address, the channel signals drain before they post

def commit_bare_consts(u:UOp):
  """A bare (weak) const beside a concrete operand takes its dtype: the SFPU loads it as that format."""
  if not any(c.op is Ops.CONST and c.dtype in dtypes.weaks for c in u.src): return None
  # a WHERE's condition is not one of its values: its constants take the other value's dtype
  if (dt:=next((c.dtype for c in (u.src[1:] if u.op is Ops.WHERE else u.src) if c.dtype not in dtypes.weaks), None)) is None: return None
  return commit_weak_consts(u, dt)

pm_sfpu_consts = PatternMatcher([(UPat(GroupOp.ALU, name="u"), commit_bare_consts)])

SELECT = {TTOps.FILL:select_fill, TTOps.UNPACK:select_unpack, TTOps.FPU:select_fpu, TTOps.SFPU:select_sfpu, TTOps.PACK:select_pack}

# ---- assembling the five programs ----

def grid_axes(sink:UOp) -> tuple[UOp, ...]:
  return tuple(sorted({r for r in sink.toposort() if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL}, key=lambda r:r.axis_id))

def core_coords(sink:UOp) -> tuple[dict[UOp, UOp], int]:
  """Each GLOBAL range is the core's place along it: the cores are their row-major combination, one dense `core.id`."""
  axes = grid_axes(sink)
  cores = prod(int(r.vmax)+1 for r in axes)
  core = UOp.special(cores, "core.id")
  subs, stride = {}, 1
  for r in reversed(axes):
    subs[r] = ((core // stride) % (int(r.vmax)+1)).cast(r.dtype) if len(axes) > 1 else core.cast(r.dtype)
    stride *= int(r.vmax)+1
  return subs, cores

def place_events(program:list[UOp], owner:dict[UOp, UOp], ops:dict[bytes, UOp], res:Resources) -> list[tuple[UOp, list[UOp]]]:
  """Each item of a role program with the loops it runs in. A channel steps once per iteration of its buffer's loops, so an event of
  an op in more loops (the tiles of a block, an accumulator, a re-read loop-invariant tile) happens on their first (WAIT) or last
  (SIGNAL) iteration. When those loops are innermost the event runs outside them instead, before they open or after they end: within
  a run of items in one loop nest the moved WAITs come first and the moved SIGNALs last. Relative to its gated place a moved WAIT
  runs before the run's earlier items of the first iteration, a moved SIGNAL after its later items of the last one (DESIGN.md
  "Events outside loops" argues each case):
  - a free WAIT (a producer waiting for a slot) waits for a slot its own earlier signals filled: never stalled by what it skips;
  - a SIGNAL, full or free, only comes later: on a forward channel (stream engine -> trisc0 -> trisc1 -> trisc2 -> stream engine)
    the other end never waits for the rest of this role's iteration;
  - a full WAIT (a consumer waiting for data) skips earlier items of the iteration. On a CB the stream engine fills that never
    matters (the engine waits for nothing but free slots). On a TRISC's channel it stays in place, gated, when one of them is a
    SIGNAL or an FPU op reading SrcA/SrcB: trisc0 unpacks those and signals its Dst only after its whole block, and the two Src
    banks must drain meanwhile. Its producer is otherwise upstream and doesn't need them.
  PACK -> UNPACK CBs (trisc2 back to trisc0) are a cycle through the TRISCs: their events keep their place and their gate."""
  consumer = {code(e).channel:o for e,o in owner.items() if code(e).free != (code(e).op is TTOps.WAIT)}
  def forward(ch:Channel) -> bool:
    return not (ch.kind == "CB" and tile_ins(ops[ch.producer]).op is TTOps.PACK and tile_ins(consumer[ch]).op is TTOps.UNPACK)
  items: list[tuple[UOp, list[UOp], list[UOp]]] = []   # (item, its op's loops, the loops it runs in)
  for x in program:
    op = owner.get(x, x)
    need = list(op_loops(op))
    place = need
    if isinstance(e:=code(x), ChannelInstruction) and forward(e.channel):
      buf = res.loops[ops[e.channel.producer]]
      k = next((j for j,r in enumerate(need) if r not in buf), len(need))
      if all(r not in buf for r in need[k:]) and not any(r in tile_gate(op).ranges for r in need[k:]): place = need[:k]
    items.append((x, need, place))
  def reads_src(x:UOp) -> bool:
    return (i:=tile_ins(x)) is not None and i.op is TTOps.FPU and any((u:=tile_ins(p)).op is TTOps.UNPACK and u.mode in ("srca", "srcb")
                                                                    for a in x.src_without_body for p in tile_operands(a))
  out: list[tuple[UOp, list[UOp]]] = []
  i = 0
  while i < len(items):
    j = i
    while j < len(items) and items[j][1] == items[i][1]: j += 1
    run = items[i:j]
    for n, (x, need, place) in enumerate(run):
      e = code(x)
      full_wait = isinstance(e, ChannelInstruction) and e.op is TTOps.WAIT and not e.free and tile_ins(ops[e.channel.producer]).op is not TTOps.IN
      def skips(y:UOp) -> bool: return reads_src(y) or (isinstance(c:=code(y), ChannelInstruction) and c.op is TTOps.SIGNAL)
      if place != need and full_wait and any(skips(y) for y,_,_ in run[:n]):
        run[n] = (x, need, need)
    moved_wait = sorted([t for t in run if t[2] != t[1] and code(t[0]).op is TTOps.WAIT], key=lambda t:len(t[2]))
    moved_signal = sorted([t for t in run if t[2] != t[1] and code(t[0]).op is TTOps.SIGNAL], key=lambda t:-len(t[2]))
    out += [(x, place) for x,_,place in (*moved_wait, *(t for t in run if t[2] == t[1]), *moved_signal)]
    i = j
  return out

@dataclass(frozen=True)
class Issue:
  """A role graph's placeholder for one tile op or channel event: what it is, and the loops open around it (graph range -> this
  program's RANGE) with the substitutions its addresses take. `pm_isel` selects it to words."""
  x: UOp
  open_loops: tuple[tuple[UOp, UOp], ...]
  subs: tuple[tuple[UOp, UOp], ...]

def role_graph(program:list[UOp], owner:dict[UOp, UOp], ops:dict[bytes, UOp], res:Resources, cores:dict, uid) -> UOp:
  """A role's program as a graph, before selection: its items in order on the role's token, inside fresh RANGEs for the loops they
  run in and the gates they run under. Nothing here emits words but the program's prologue."""
  p = Chain(uid)
  for ch, sem in res.sems.items():  # the producer sizes its semaphore before its first post
    if any(isinstance(c:=code(x), ChannelInstruction) and c.channel == ch and c.op is TTOps.SIGNAL and not c.free for x in program):
      p.word(ins(tensix.SEMINIT, max=DST_DEPTH, init=0, sems=1 << sem))
  # each opening of a graph loop is a fresh RANGE of this program (a role may run one loop twice, after sibling loops)
  open_loops: list[tuple[UOp, UOp]] = []
  for x, need in place_events(program, owner, ops, res):
    op = owner.get(x, x)
    while open_loops and [o for o,_ in open_loops] != need[:len(open_loops)]: p.end(open_loops.pop()[1])
    for r in need[len(open_loops):]: open_loops.append((r, p.loop(loop_bound(r, cores))))
    subs = {**cores, **{o:n.cast(o.dtype) for o,n in open_loops}}
    gate = tile_gate(op).substitute(subs)
    if isinstance(e:=code(x), ChannelInstruction):
      # an event left inside loops its buffer isn't indexed by (`place_events`) runs on their first (WAIT) or last (SIGNAL) iteration
      buf = res.loops[ops[e.channel.producer]]
      edge = [(n, loop_bound(o, subs) - _cc(1)) for o,n in open_loops if o not in buf]
      at = (lambda n,_: n.eq(0)) if e.op is TTOps.WAIT else (lambda n,last: n.eq(last))
      gate = functools.reduce(operator.and_, [at(n, last) for n,last in edge], gate)
    g = p.gate(gate.simplify())
    p(UOp.ins(Issue(x, tuple(open_loops), tuple(subs.items())), (p.dep,), dtypes.void))
    p.end(g)
  while open_loops: p.end(open_loops.pop()[1])
  return p.dep.sink()

@dataclass
class IselContext:
  res: Resources
  ops: dict[bytes, UOp]   # channel producer key -> its op
  uid: itertools.count    # ids of the RANGEs selection opens (spins, an SFPU program's footprints)

def select_issue(ctx:IselContext, u:UOp) -> UOp|None:
  """Step 9 as a rewrite: an `Issue` becomes its op's words, on the token it was issued on."""
  if not isinstance(iss:=u.body.arg.code, Issue): return None
  p = Chain(ctx.uid)
  p.dep = u.src_without_body[0]
  s = Step(p, list(iss.open_loops), dict(iss.subs), ctx.res)
  if isinstance(e:=code(iss.x), ChannelInstruction): select_event(s, iss.x, s.iter(ctx.res.loops[ctx.ops[e.channel.producer]]))
  else: SELECT[tile_ins(iss.x).op](s, iss.x)
  return p.dep

pm_isel = PatternMatcher([(UPat(Ops.CALL, src=(UPat(Ops.NATIVE),), allow_any_len=True, name="u"), select_issue)])

def control_flow(sink:UOp) -> UOp:
  """Each RANGE after the token it was opened at (`Chain.open` made the body's token NOOP(token, RANGE)): its bound wrapped in AFTER,
  as `add_control_flow` orders sibling loops. Read off the finished graph, so it holds whatever selection rewrote."""
  opened = {u.src[1]:u.src[0] for u in sink.toposort() if u.op is Ops.NOOP and len(u.src) == 2 and u.src[1].op is Ops.RANGE}
  return sink.substitute({r:r.replace(src=(r.src[0].after(t),)) for r,t in opened.items()}, name="tt role control flow")

def select_roles(sink:UOp) -> tuple[dict[str, UOp], int, int]:
  res = allocate(sink)
  cores, ncores = core_coords(sink)
  owner, programs, uid = event_owner(sink), role_programs(sink), itertools.count(9000)
  # each channel's producer: the op that waits for a free slot and signals a full one
  ops = {e.channel.producer:owner[x] for x in owner if isinstance(e:=code(x), ChannelInstruction) and e.free == (e.op is TTOps.WAIT)}
  progs = {}
  for role in ROLES:
    if not (program:=programs.get(role)): continue
    graph = role_graph(program, owner, ops, res, cores, uid)
    selected = graph_rewrite(graph, pm_isel, ctx=IselContext(res, ops, uid), name=f"TT isel {role}")
    progs[role] = lower_scalar(control_flow(selected))
  return progs, res.ctrl_bytes, ncores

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
