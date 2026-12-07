# flake8: noqa: E702
"""Physical-slot Dst allocator, L1 byte-ring allocator, and field-level Tensix config StateTracker."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from tinygrad.uop.ops import UOp, Ops
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.renderer.tt.isa import ins
from tinygrad.runtime.autogen.tt import cfg, hw, tensix

DST_HALF_SLOTS = 64
DST_TOTAL_SLOTS = 128

@dataclass(frozen=True)
class DstLayout:
  slots: dict[Any, int]
  dtypes: dict[Any, DType]
  peak_slots: int
  double_buf: bool

  def row(self, value) -> int: return 8 * self.slots[value] // self.width(value)
  def width(self, value) -> int: return 2 if self.dtypes[value].itemsize == 4 else 1
  def buffer(self, value, faces:int) -> UOp:
    return UOp.placeholder((faces*128,), self.dtypes[value], self.row(value), AddrSpace.REG, name="dst")

def alloc_dst(items:list[tuple[Any, int, tuple[Any, ...], bool]], loops:list[tuple[int, int]]|None=None,
              formats:dict[Any,DType]|None=None) -> DstLayout:
  """Color live intervals in physical eight-row slots. Dst32b faces require even pairs."""
  first:dict[Any,int] = {}
  last:dict[Any,int] = {}
  sizes:dict[Any,int] = {}
  slots:dict[Any,int] = {}
  formats = formats if formats is not None else {v:dtypes.float32 for v,_,_,_ in items}
  for pos,(value,faces,reads,acc) in enumerate(items):
    for r in reads:
      if r in last: last[r] = max(last[r], pos)
    if faces:
      first[value] = last[value] = pos
      sizes[value] = faces * (2 if formats[value].itemsize == 4 else 1)
      if acc: last[value] = max((end for start,end in loops or () if start <= pos <= end), default=pos)
  for start,end in sorted(loops or (), reverse=True):
    for v in first:
      if first[v] < start <= last[v]: last[v] = max(last[v], end)
  active:list[tuple[int,int,int,int]] = []
  peak = 0
  for v,pos in first.items():
    width = 2 if formats[v].itemsize == 4 else 1
    # In-place same-width SFPU writes only overwrite the footprint already read.
    active = [interval for interval in active if interval[0] >= pos]
    size = sizes[v]
    def fits(s:int) -> bool:
      return all(s+size <= a or b <= s or (e == pos and w == width and s == a and s+size <= b) for e,a,b,w in active)
    slot = next((s for s in range(0,DST_TOTAL_SLOTS-size+1,width) if fits(s)),None)
    if slot is None: raise MemoryError("live Dst values exceed 128 physical slots")
    slots[v] = slot
    active.append((last[v], slot, slot+size, width))
    peak = max(peak, slot+size)
  mixed = len({formats[v].itemsize == 4 for v in slots}) > 1
  return DstLayout(slots, formats, peak, peak <= DST_HALF_SLOTS and not mixed)

# ---- Byte-based L1 circular buffer (ring) allocator ----

@dataclass(frozen=True)
class Ring:
  """Byte-addressed L1 circular buffer shared between two RISCs (e.g. BRISC->TRISC0 or TRISC2->NCRISC).
  Control block in hot GP_L1 window [CTRL_BASE, CTRL_BASE+0x1000) (zeroed by worker firmware after each kernel):
    ctrl + 0: wr_bytes (monotonic bytes published by producer)
    ctrl + 4: rd_bytes (monotonic bytes consumed by consumer)
    ctrl + 8: mcast/aux state (optional)
  """
  base: int        # L1 data start (64-byte aligned for DRAM C64)
  ctrl: int        # L1 control block in [CTRL_BASE, CTRL_BASE + CTRL_MAX)
  slot_bytes: int  # bytes per ring slot (64-byte aligned)
  depth: int       # number of slots (>= 2; power of 2 preferred)
  @property
  def ring_bytes(self) -> int: return self.slot_bytes * self.depth
  @property
  def buffer(self) -> UOp:
    return UOp.placeholder((self.ring_bytes,), dtypes.uint8, self.base, AddrSpace.LOCAL, name="ring")
  @property
  def address(self) -> UOp: return self.buffer.getaddr("TT").cast(dtypes.int32)

  @property
  def wr_ptr(self) -> int: return self.ctrl
  @property
  def rd_ptr(self) -> int: return self.ctrl + 4

def _align(x:int, a:int) -> int: return (x + a - 1) & ~(a - 1)

class ByteRings:
  def __init__(self):
    self.ctrl = hw.CTRL_BASE
    self.data = hw.CTRL_BASE + hw.CTRL_MAX
    self.rings: list[Ring] = []

  def alloc(self, slot_bytes:int, depth:int=4, ctrl_size:int=32) -> Ring:
    assert depth >= 2, "every ring must be at least double-buffered"
    sb = _align(max(slot_bytes, 64), 64)
    r = Ring(self.data, self.ctrl, sb, depth)
    self.ctrl += _align(ctrl_size, 32)
    self.data += r.ring_bytes
    if self.ctrl - hw.CTRL_BASE > hw.CTRL_MAX: raise MemoryError(f"ring control exceeds CTRL_MAX ({hw.CTRL_MAX} B)")
    if self.data > hw.L1_SIZE: raise MemoryError(f"rings end at {self.data:#x}, past worker L1 ({hw.L1_SIZE:#x})")
    self.rings.append(r)
    return r

  def alloc_ctrl(self, nbytes:int) -> int:
    addr = self.ctrl
    self.ctrl += _align(nbytes, 32)
    if self.ctrl - hw.CTRL_BASE > hw.CTRL_MAX: raise MemoryError(f"control region exceeds CTRL_MAX ({hw.CTRL_MAX} B)")
    return addr

  def alloc_raw(self, nbytes:int) -> int:
    addr = self.data
    self.data += _align(max(nbytes, 64), 64)
    if self.data > hw.L1_SIZE: raise MemoryError(f"L1 buffer ends at {self.data:#x}, past worker L1 ({hw.L1_SIZE:#x})")
    return addr

  @property
  def ctrl_bytes(self) -> int: return _align(self.ctrl - hw.CTRL_BASE, 64)

# ---- Field-level Tensix config StateTracker ----

_RMW_OPS = (tensix.RMWCIB0, tensix.RMWCIB1, tensix.RMWCIB2, tensix.RMWCIB3)

def rmw_words(*sets:cfg.Set) -> list[UOp]:
  by_byte: dict[tuple[int, int], list[int]] = {}
  for s in sets:
    f, mask, data = s.field, s.field.mask, s.bits
    for b in range(4):
      if (bm := (mask >> (8 * b)) & 0xFF):
        e = by_byte.setdefault((f.word, b), [0, 0])
        e[0] |= bm; e[1] |= (data >> (8 * b)) & 0xFF
  return [ins(_RMW_OPS[b], mask=m, data=d, word=w) for (w, b), (m, d) in sorted(by_byte.items())]

class StateTracker:
  """Tracks Tensix cfg (RMWCIB) and thread cfg (SETC16) fields across branches and loops, emitting only deltas."""
  def __init__(self, fix_stall:tuple[int, int]|None=None):
    self.cfg: dict[cfg.Field, tuple[int, int]] = {}
    self.thd: dict[cfg.Field, tuple[int, int]] = {}
    self.misc: dict[str, Any] = {}
    self.fix_stall = fix_stall
    self._ifs: list[list] = []
    self._loops: list[tuple[tuple, dict[str, set]]] = []

  def _dirty(self, kind:str, sets:tuple[cfg.Set, ...]) -> list[cfg.Set]:
    d, out = getattr(self, kind), []
    for s in sets:
      if (cur := d.get(s.field)) is not None and cur[0] == s.value:
        for depth, (_, relied) in enumerate(self._loops, 1):
          if cur[1] < depth: relied[kind].add(s.field)
      else: out.append(s)
    return out

  def set_cfg(self, out:list[UOp], *sets:cfg.Set, pre_stall:tuple[int, int]|None=None) -> bool:
    if not (dirty := self._dirty("cfg", sets)): return False
    if pre_stall is not None: out.append(ins(tensix.STALLWAIT, stall=pre_stall[0], wait=pre_stall[1]))
    out.extend(rmw_words(*dirty))
    for s in dirty: self.cfg[s.field] = (s.value, len(self._loops))
    return True

  def set_thd(self, out:list[UOp], *sets:cfg.Set) -> bool:
    if not (dirty := self._dirty("thd", sets)): return False
    for s in dirty: self.thd[s.field] = (s.value, len(self._loops))
    touched = {s.field.word for s in dirty}
    by_word: dict[int, int] = {}
    for f, (v, _) in list(self.thd.items()):
      if f.word not in touched: continue
      self.thd[f] = (v, len(self._loops))
      by_word[f.word] = by_word.get(f.word, 0) | (v << f.shift)
    for w, val in sorted(by_word.items()): out.append(ins(tensix.SETC16, word=w, value=val))
    return True

  def _snap(self) -> tuple: return dict(self.cfg), dict(self.thd), dict(self.misc)
  def _meet(self, other:tuple):
    def meet(a:dict, b:dict) -> dict: return {f: (x[0], min(x[1], y[1])) for f, x in a.items() if (y := b.get(f)) is not None and x[0] == y[0]}
    self.cfg, self.thd = meet(self.cfg, other[0]), meet(self.thd, other[1])
    self.misc = {k: v for k, v in self.misc.items() if k in other[2] and other[2][k] == v}

  def if_enter(self): self._ifs.append([self._snap(), None])
  def else_enter(self):
    top = self._ifs[-1]; top[1] = self._snap()
    self.cfg, self.thd, self.misc = (dict(x) for x in top[0])
  def if_exit(self):
    before, then_end = self._ifs.pop()
    self._meet(then_end if then_end is not None else before)

  def loop_enter(self, keep_misc:dict|None=None):
    self.misc = dict(keep_misc or {})
    self._loops.append((self._snap(), {"cfg": set(), "thd": set()}))
  def loop_back(self, out:list[UOp]):
    entry, relied = self._loops[-1]
    def fixes(cur:dict, ent:dict, fields:set) -> list[cfg.Set]:
      return [f(ent[f][0]) for f in sorted(fields, key=lambda f: (f.word, f.shift)) if f in ent and (f not in cur or cur[f][0] != ent[f][0])]
    if (fc := fixes(self.cfg, entry[0], relied["cfg"])): self.set_cfg(out, *fc, pre_stall=self.fix_stall)
    if (ft := fixes(self.thd, entry[1], relied["thd"])): self.set_thd(out, *ft)
  def loop_exit(self):
    entry, _ = self._loops.pop()
    self._meet(entry)

@dataclass(frozen=True)
class Configure:
  fields: tuple[cfg.Set, ...]
  stall: tuple[int, int]|None

def config(*fields:cfg.Set, pre_stall:tuple[int,int]|None=None) -> UOp:
  return UOp.ins(Configure(fields, pre_stall), (), dtypes.void)

def lower_config(stream:list[UOp]) -> list[UOp]:
  state, out = StateTracker(), list[UOp]()
  for u in stream:
    if u.op is Ops.RANGE: state.loop_enter()
    elif u.op is Ops.END:
      state.loop_back(out)
      state.loop_exit()
    elif u.op is Ops.BACKEDGE:
      state.loop_back(out)
      state.loop_exit()
    elif u.op is Ops.IF: state.if_enter()
    elif u.op is Ops.ENDIF: state.if_exit()
    if u.op is Ops.CALL and isinstance(op:=u.body.arg.code, Configure):
      if op.fields[0].field.space is cfg.Space.THREAD: state.set_thd(out, *op.fields)
      else:
        if op.stall is not None: state.fix_stall = op.stall
        state.set_cfg(out, *op.fields, pre_stall=op.stall)
    else: out.append(u)
  return out
