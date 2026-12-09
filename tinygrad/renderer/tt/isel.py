"""Step 9: per-role instruction selection for synchronized tile ops.

Every role's program is its tile and channel ops in the graph's order (`ops.role_programs`), inside the LOOP ranges and
under the tile-level gate of the op they belong to. Each op selects to a fixed short sequence of RV32 / Tensix words;
nothing here decides schedule, placement or synchronization. The resources the words name (L1 circular buffers, Dst
rows, counters, semaphores) are derived from the graph by `allocate`, the way `add_local_buffer` sizes a GPU's locals."""
from __future__ import annotations
import itertools
from dataclasses import dataclass, field
from math import prod
from tinygrad.codegen.opt import KernelOptError
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ceildiv, round_up
from tinygrad.renderer.tt.dst import config
from tinygrad.renderer.tt.isa import ins, immediate
from tinygrad.renderer.tt.ops import (Channel, ChannelInstruction, TTOps, code, event_owner, role_programs, tile_gate, tile_ins,
                                      tile_operands)
from tinygrad.renderer.tt.rv32 import RVOps, S0, _cc
from tinygrad.renderer.tt.tiles import FMT, _pack_config, _unpack_sets
from tinygrad.runtime.autogen.tt import cfg, hw, tensix
from tinygrad.uop.ops import AxisType, GroupOp, Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.weak import commit_weak_consts, pm_commit_weak, pm_lower_weak

ROLES = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")
CB_DEPTH = 2            # every CB is double-buffered: the producer fills slot i+1 while the consumer drains slot i
DST_HALF_ROWS = 256     # fp32 Dst rows in each half; Dst channels alternate halves like their CBs alternate slots
L1_DATA = hw.CTRL_BASE + hw.CTRL_MAX
L1_END = hw.L1_SIZE - 128
SEMS = 8

# ---- resources (step 3: derived, never chosen) ----

@dataclass
class Resources:
  l1: dict[UOp, int] = field(default_factory=dict)          # READ/PACK -> L1 address of its CB's slot 0
  slot: dict[UOp, int] = field(default_factory=dict)        # READ/PACK -> bytes per slot
  dst: dict[UOp, int] = field(default_factory=dict)         # UNPACK(dst)/FPU/SFPU -> first Dst row in each half
  counters: dict[Channel, int] = field(default_factory=dict)  # CB channel -> ctrl address of its full count (free count +32)
  sems: dict[Channel, int] = field(default_factory=dict)    # Dst channel -> Tensix semaphore
  dst_rows: int = 0
  ctrl_bytes: int = 0

def tile_bytes(x:UOp, dtype) -> int: return round_up(prod(tile_ins(x).shape)*dtype.itemsize, 64)
def tile_rows(x:UOp) -> int: return round_up(ceildiv(prod(tile_ins(x).shape), 16), 8)

def cb_dtype(x:UOp):
  """The dtype an L1 tile is stored in: a READ's buffer's, a PACK's WRITE buffer's."""
  return x.src_without_body[0].dtype if tile_ins(x).op is TTOps.READ else x.dtype

def allocate(sink:UOp) -> Resources:
  res = Resources()
  l1 = L1_DATA
  for x in sink.toposort():
    if (i:=tile_ins(x)) is None: continue
    if i.op in (TTOps.READ, TTOps.PACK):
      res.l1[x], res.slot[x] = l1, tile_bytes(x, cb_dtype(x))
      l1 += CB_DEPTH*res.slot[x]
    elif i.op in (TTOps.FPU, TTOps.SFPU) or (i.op is TTOps.UNPACK and i.mode == "dst"):
      res.dst[x], res.dst_rows = res.dst_rows, res.dst_rows+tile_rows(x)
  if l1 > L1_END: raise KernelOptError(f"TT circular buffers need {l1-L1_DATA} bytes of L1, {L1_END-L1_DATA} available")
  if res.dst_rows > DST_HALF_ROWS: raise KernelOptError(f"TT Dst values need {res.dst_rows} rows per half, {DST_HALF_ROWS} available")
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
  """One role's program: each word depends on the one before it, so the linearizer keeps program order."""
  def __init__(self, uid:itertools.count): self.dep, self.uid = UOp(Ops.NOOP), uid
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
    loop = UOp.range(UOp(Ops.NOOP).after(self.dep), next(self.uid), dtype=dtypes.void)
    self.dep = loop
    self.fence()
    cur = self.lw(addr)
    self.dep = cur.backedge(loop, done(cur).logical_not())
  def loop(self, bound:UOp|int, axis_type=AxisType.LOOP) -> UOp:
    return self(UOp.range((_cc(bound) if isinstance(bound, int) else bound).after(self.dep), next(self.uid), axis_type, dtype=dtypes.int32))
  def end(self, r:UOp): self(self.dep.end(r))
  def l1_reg(self, addr:UOp, gpr:int):
    """An L1 address as the unpacker/packer config takes it: in 16-byte units, minus one."""
    self.dma_reg((addr >> _cc(4)) - _cc(1), gpr)
  def dma_reg(self, value:UOp, gpr:int):
    """Tensix GPR pair (2*gpr, 2*gpr+1) = value, through two SETDMAREG pushes."""
    self.push(((value & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2*gpr)))
    self.push((((value >> _cc(16)) & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2*gpr+1)))

def imm_word(factory, value:UOp, **fields) -> UOp: return immediate(ins(factory, **fields)) | value

# ---- per-op selection ----

@dataclass
class Step:
  """What an op's words may read: the chain, its loop iteration and the derived resources."""
  p: Chain
  i: UOp            # flat iteration of the op's LOOP ranges
  subs: dict        # original ranges -> this program's ranges and core coordinates
  res: Resources
  def slot(self, x:UOp) -> UOp: return _cc(self.res.l1[x]) + (self.i & _cc(CB_DEPTH-1)) * self.res.slot[x]
  def half(self) -> UOp: return (self.i & _cc(1)) * DST_HALF_ROWS

UNIT_STALL = {"trisc0":tensix.Stall.UNPACK|tensix.Stall.SYNC, "trisc1":tensix.Stall.MATH|tensix.Stall.SFPU|tensix.Stall.SYNC,
              "trisc2":tensix.Stall.PACK|tensix.Stall.SYNC}
UNIT_WAIT = {"trisc0":tensix.Wait.UNPACK0|tensix.Wait.UNPACK1, "trisc1":tensix.Wait.MATH|tensix.Wait.SFPU, "trisc2":tensix.Wait.PACK0}

def select_event(s:Step, x:UOp):
  e: ChannelInstruction = code(x)
  ch, p = e.channel, s.p
  producer = e.free == (e.op is TTOps.WAIT)  # the producer waits for a free slot and signals a full one
  if ch.kind == "CB":
    full = s.res.counters[ch]
    if e.op is TTOps.WAIT:
      if producer: p.spin(full+32, lambda v: (v - s.i) >= _cc(1-CB_DEPTH))
      else: p.spin(full, lambda v: (v - s.i) >= _cc(1))
    else:
      if e.role in UNIT_WAIT:
        p.word(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=UNIT_WAIT[e.role]))
        p.tensix_idle()
      p.fence()
      p.sw(s.i + _cc(1), full if producer else full+32)
      p.fence()
    return
  sems = 1 << s.res.sems[ch]
  if e.op is TTOps.WAIT:
    p.word(ins(tensix.SEMWAIT, stall=UNIT_STALL[e.role], sems=sems, cond=tensix.SemWait.STALL_ON_MAX if producer else tensix.SemWait.STALL_ON_ZERO))
  else:
    p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=UNIT_WAIT[e.role]), ins(tensix.SEMPOST if producer else tensix.SEMGET, sems=sems))

GRANULE = 64  # NoC transfers move whole aligned 64-byte granules: a smaller read fetches the granule holding it

def small_read(x:UOp) -> bool: return tile_ins(x).op is TTOps.READ and prod(tile_ins(x).shape)*cb_dtype(x).itemsize < GRANULE

def select_dma(s:Step, x:UOp):
  i, (buf, off, *_) = tile_ins(x), x.src_without_body
  write = i.op is TTOps.WRITE
  cb = tile_operands(x.src_without_body[3])[0] if write else x
  off = off.substitute(s.subs)
  if small_read(x): off = off & _cc(~(GRANULE-1))
  s.p.kapi(hw.KAPI_DMA, off, UOp.ins(RVOps.ADDI, (S0, _cc(8*buf.arg.slot)), dtypes.int32), s.slot(cb),
           s.res.slot[cb], 0, int(write), int(not write))

def cb_data(s:Step, cb:UOp) -> UOp:
  """L1 address of a CB slot's data: a small read's datums sit at their offset within the granule it fetched."""
  if small_read(cb): return s.slot(cb) + (cb.src_without_body[1].substitute(s.subs) & _cc(GRANULE-1))
  return s.slot(cb)

SRCB_COL_ROW = 16  # TRNSPSRCB transposes SrcB rows 16..31: a column-broadcast operand is unpacked there

def unpack_ab_config(unit:int, n:int, dt, row:int=0) -> list[UOp]:
  up, fmt = cfg.UNPACK[unit], FMT[dt]
  src_fmt = cfg.DataFormat.TF32 if dt is dtypes.float else fmt
  if unit == 1 and row and dt not in (dtypes.float, dtypes.half, dtypes.bfloat16): raise KernelOptError(f"TT SrcB row offset for {dt}")
  fields = [up.in_fmt(fmt), up.out_fmt(src_fmt), up.x_dim(n), up.y_dim(1), up.z_dim(1), up.override_fmt(1), up.transpose(0),
            up.lf8_e4m3(0), up.row_stride(16*dt.itemsize), up.face_stride(n*dt.itemsize), up.context_in_fmt[0](fmt),
            up.context_out_fmt[0](src_fmt), up.disable_zero_compress[0](1), up.unpack_to_dst[0](0)]
  if unit == 0: fields += [up.add_dst_addr_cntr(1), up.tile_x_dim[0](n), up.dst_addr[0](64), cfg.MATH.srca_fmt(src_fmt)]
  else: fields += [cfg.MATH.srcb_fmt(src_fmt), up.out_base(row*16*(4 if dt is dtypes.float else 2))]
  words = [config(*fields, pre_stall=(tensix.Stall.SYNC, (tensix.Wait.UNPACK0, tensix.Wait.UNPACK1)[unit]))]
  return words + [config(cfg.THREAD.srca_override_addr(1))] if unit == 0 else words

def select_unpack(s:Step, x:UOp):
  i, p = tile_ins(x), s.p
  (src,) = tile_operands(x.src_without_body[0])
  n, dt = prod(i.shape), cb_dtype(src)
  if i.mode in ("srca", "srcb"):
    unit = int(i.mode == "srcb")
    p.words(*unpack_ab_config(unit, n, dt, SRCB_COL_ROW if i.bcast == "col" else 0))
    p.l1_reg(cb_data(s, src), 4+unit)
    p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON|tensix.Wait.UNPACK0|tensix.Wait.UNPACK1),
            ins(tensix.WRCFG, gpr=4+unit, word=cfg.UNPACK[unit].base_addr[0].word), ins(tensix.NOP), ins(tensix.NOP),
            ins(tensix.SETADCXX, counters=(tensix.Adc.UNPACK0, tensix.Adc.UNPACK1)[unit], x_end=n-1),
            ins(tensix.SETADCZW, counters=(tensix.Adc.UNPACK0, tensix.Adc.UNPACK1)[unit], mask=15),
            ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG),
            ins(tensix.UNPACR, unpacker=unit, steps=1-unit, per_ctx=1, set_dvalid=1, last=1))
    return
  # Unpacker 0 writes the tile straight into Dst rows (fp32 keeps every bit; SrcA would round it to TF32).
  dst_word = cfg.UNPACK[0].dst_addr[0].word
  p.words(config(*_unpack_sets(n, 0, dt, 0), pre_stall=(tensix.Stall.SYNC, tensix.Wait.UNPACK0)), config(cfg.THREAD.srca_override_addr(0)))
  p.l1_reg(cb_data(s, src), 4)
  p.dma_reg(_cc(64) + (s.half() + _cc(s.res.dst[x])) * 16, 6)
  p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON|tensix.Wait.UNPACK0),
          ins(tensix.WRCFG, gpr=4, word=cfg.UNPACK[0].base_addr[0].word), ins(tensix.WRCFG, gpr=6, word=dst_word),
          ins(tensix.NOP), ins(tensix.NOP),
          ins(tensix.SETADCXX, counters=tensix.Adc.UNPACK0, x_end=n-1), ins(tensix.SETADCZW, counters=tensix.Adc.UNPACK0, mask=15),
          ins(tensix.STALLWAIT, stall=tensix.Stall.UNPACK, wait=tensix.Wait.TRISC_CFG),
          ins(tensix.UNPACR, unpacker=0, steps=0x11, per_ctx=1, last=1), ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.UNPACK0))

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

def select_fpu(s:Step, x:UOp):
  i, p = tile_ins(x), s.p
  if i.mode not in ELW: raise NotImplementedError(f"TT FPU {i.mode}")
  bcast = tile_ins(tile_operands(x.src_without_body[1])[0]).bcast
  p.words(*math_config(0 if bcast in ("row", "scalar") else 8))
  p.push(imm_word(tensix.SETC16, s.half(), word=cfg.THREAD.dst_offset.word))
  p.words(ins(tensix.SETRWC, mask=15), ins(tensix.STALLWAIT, stall=tensix.Stall.MATH, wait=tensix.Wait.SRCA_VLD|tensix.Wait.SRCB_VLD))
  if bcast == "col":
    # the row vector sits in SrcB row 16: transpose it into column 0 of rows 16..31, and start SrcB (and its carriage return)
    # there (SETRWC/INCRWC fields are 4 bits wide: two steps of 8)
    p.words(ins(tensix.TRNSPSRCB), ins(tensix.SETRWC, srcb=8, mask=2), ins(tensix.INCRWC, srcb=8, cr=2))
  blocks, phases = tile_rows(x)//8, PHASES[i.mode]
  for ph in range(phases):
    for b in range(blocks):
      last = b == blocks-1
      mod = 1 if not last else 1 if phases == 1 else 2 if ph < phases-1 else 3
      p.word(ins(ELW[i.mode], release=3 if last and ph == phases-1 else 0, broadcast=BCAST[bcast], addr_mod=mod, dst=s.res.dst[x]))

def select_sfpu(s:Step, x:UOp):
  from tinygrad.renderer.tt.sfpu import build_sfpu_program, compile_sfpu_dag, dst_load, dst_store, param_word, scalar_word
  p, n = s.p, prod(tile_ins(x).shape)
  def dst(row:int) -> UOp: return UOp.placeholder((round_up(n, 128),), dtypes.float, row, AddrSpace.REG, name="dst")
  value = x.src_without_body[0]
  # the leaves of the ALU DAG are the Dst tiles unpacked for it (each behind the AFTER of its synchronization)
  leaves = {u for u in value.toposort(gate=lambda u: u.op is not Ops.AFTER and tile_ins(u) is None)
            for u in (u, *u.src) if u.op is Ops.AFTER or tile_ins(u) is not None}
  loads = {u:dst_load(dst(s.res.dst[tile_operands(u)[0]]), u.dtype) for u in leaves}
  value = value.substitute(loads, walk=True)
  if value.dtype in dtypes.weaks: value = value.ccast(x.dtype)
  value = graph_rewrite(graph_rewrite(value, pm_commit_weak, name="TT SFPU dtypes"), pm_lower_weak, name="TT SFPU weak dtypes")
  value = graph_rewrite(value, pm_sfpu_consts, name="TT SFPU consts")
  dag = dst_store(value, dst(s.res.dst[x])).sink()
  nfp = 2*ceildiv(n, 64)
  pre, body, nops = build_sfpu_program(compile_sfpu_dag(dag, spill_base_row=s.res.dst_rows, spill_rows=2), nfp)
  if any(param_word(w) is not None or scalar_word(w) is not None for w in pre+body): raise NotImplementedError("TT SFPU kernel scalars")
  p.words(*MATH_CONFIG)
  p.push(imm_word(tensix.SETC16, s.half(), word=cfg.THREAD.dst_offset.word))
  p.words(ins(tensix.SETRWC, mask=15), *pre)
  r = p.loop(nfp)
  p.words(*body[:-1], ins(tensix.STALLWAIT, stall=tensix.Stall.MATH, wait=tensix.Wait.SFPU), body[-1])
  p.end(r)
  p.words(*[ins(tensix.SFPNOP)]*nops, ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.MATH|tensix.Wait.SFPU))

def select_pack(s:Step, x:UOp):
  p, n = s.p, prod(tile_ins(x).shape)
  (src,) = tile_operands(x.src_without_body[0])
  p.words(*_pack_config(cb_dtype(x), dtypes.float))
  row = s.half() + _cc(s.res.dst[src])
  p.push(imm_word(tensix.SETADC, row >> _cc(6), counters=tensix.Adc.PACK, dim=3))
  p.push(imm_word(tensix.SETADC, row & _cc(63), counters=tensix.Adc.PACK, dim=1))
  p.l1_reg(s.slot(x), 6)
  p.words(ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.THCON|tensix.Wait.PACK0),
          ins(tensix.WRCFG, gpr=6, word=cfg.PACK.ctx[0].l1_dest_addr.word), ins(tensix.NOP), ins(tensix.NOP),
          ins(tensix.SETADCXX, counters=tensix.Adc.PACK, x_end=15), ins(tensix.SETADCXY, counters=tensix.Adc.PACK, mask=9),
          ins(tensix.SETADCZW, counters=tensix.Adc.PACK, mask=5), ins(tensix.STALLWAIT, stall=tensix.Stall.CFG, wait=tensix.Wait.PACK0),
          *[ins(tensix.PACR, addr_mod=0) for _ in range(ceildiv(n, 64)-1)], ins(tensix.PACR, addr_mod=1, last=1),
          ins(tensix.STALLWAIT, stall=tensix.Stall.SYNC, wait=tensix.Wait.PACK0))

def commit_bare_consts(u:UOp):
  """A bare (weak) const beside a concrete operand takes its dtype: the SFPU loads it as that format."""
  if not any(c.op is Ops.CONST and c.dtype in dtypes.weaks for c in u.src): return None
  if (dt:=next((c.dtype for c in u.src if c.dtype not in dtypes.weaks), None)) is None: return None
  return commit_weak_consts(u, dt)

pm_sfpu_consts = PatternMatcher([(UPat(GroupOp.ALU, name="u"), commit_bare_consts)])

SELECT = {TTOps.READ:select_dma, TTOps.WRITE:select_dma, TTOps.UNPACK:select_unpack, TTOps.FPU:select_fpu, TTOps.SFPU:select_sfpu,
          TTOps.PACK:select_pack}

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

def emit_role(role:str, program:list[UOp], owner:dict[UOp, UOp], res:Resources, cores:dict, uid) -> UOp|None:
  if not program: return None
  p = Chain(uid)
  if role in ("brisc", "ncrisc"): p.kapi(hw.KAPI_NOC_INIT, int(role == "ncrisc"))
  for ch, sem in res.sems.items():  # the producer sizes its semaphore before its first post
    if any(isinstance(c:=code(x), ChannelInstruction) and c.channel == ch and c.op is TTOps.SIGNAL and not c.free for x in program):
      p.word(ins(tensix.SEMINIT, max=CB_DEPTH, init=0, sems=1 << sem))
  open_loops: list[tuple[UOp, UOp]] = []
  for x in program:
    op = owner.get(x, x)
    need = sorted((r for r in op.ranges if r.axis_type is AxisType.LOOP), key=lambda r:r.axis_id)
    while open_loops and [o for o,_ in open_loops] != need[:len(open_loops)]: p.end(open_loops.pop()[1])
    for r in need[len(open_loops):]: open_loops.append((r, p.loop(int(r.vmax)+1)))
    subs = {**cores, **{o:n.cast(o.dtype) for o,n in open_loops}}
    i = _cc(0)
    for o,n in open_loops: i = i*(int(o.vmax)+1) + n
    gate = tile_gate(op).substitute(subs).simplify()
    if gate.vmin != gate.vmax or not gate.vmin:
      g = p.loop(gate.cast(dtypes.int32))
    else: g = None
    s = Step(p, i, subs, res)
    if isinstance(code(x), ChannelInstruction): select_event(s, x)
    else: SELECT[tile_ins(x).op](s, x)
    if g is not None: p.end(g)
  while open_loops: p.end(open_loops.pop()[1])
  if role == "brisc": p.kapi(hw.KAPI_DMA_WAIT, 2, 2, 0)  # every write acknowledged before the kernel returns
  return lower_scalar(p.dep.sink())

def select_roles(sink:UOp) -> tuple[dict[str, UOp], int, int]:
  res = allocate(sink)
  cores, ncores = core_coords(sink)
  owner, programs, uid = event_owner(sink), role_programs(sink), itertools.count(9000)
  progs = {role:prog for role in ROLES if (prog:=emit_role(role, programs.get(role, []), owner, res, cores, uid)) is not None}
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
