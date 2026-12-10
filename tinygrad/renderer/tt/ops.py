"""Select tile instructions from staged UOps and assign their issuing RISCs."""
import functools, itertools, operator
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from tinygrad.codegen.opt import KernelOptError
from tinygrad.dtype import dtypes
from tinygrad.helpers import dedup
from tinygrad.uop import FastEnum, GroupOp, Ops, auto
from tinygrad.uop.ops import AxisType, PatternMatcher, UOp, UPat, graph_rewrite

class TTOps(FastEnum):
  READ = auto(); MCAST = auto(); WRITE = auto(); UNPACK = auto(); FPU = auto(); SFPU = auto(); PACK = auto(); WAIT = auto(); SIGNAL = auto()

@dataclass(frozen=True)
class TileInstruction:
  op: TTOps
  shape: tuple[int, ...]
  mode: str = ""
  role: str = ""
  consumer: bytes = b""   # a SrcA/SrcB UNPACK feeds exactly one FPU op (`TileStage.consumer`)
  bcast: str = ""         # a SrcB UNPACK's broadcast: "", "row", "col" (a row vector transposed into column 0), "scalar"
  transpose: bool = False # a SrcA UNPACK transposes the tile
  runs: tuple[tuple[int, int], ...] = ()  # a gather READ: (first datum in the slot, datums) of each contiguous source run

issuers = {TTOps.READ:"ncrisc", TTOps.MCAST:"ncrisc", TTOps.WRITE:"brisc", TTOps.UNPACK:"trisc0",
           TTOps.FPU:"trisc1", TTOps.SFPU:"trisc1", TTOps.PACK:"trisc2"}

def tile_address(idx, axes):
  """(buffer, byte offset of the tile, tile-level gate). An in-tile gate would need a masked transfer: that is a storage
  bug upstream, never something a transfer patches."""
  if idx.src[0].op is not Ops.PARAM: raise KernelOptError("TT tile address needs PARAM")
  offset = idx.src[1]
  clauses = tuple(offset.get_valid().split_uop(Ops.AND)) if offset.op is Ops.WHERE else ()
  if any(r in axes for c in clauses for r in c.ranges): raise KernelOptError("TT masked partial-tile transfer")
  gate = functools.reduce(operator.and_, clauses) if clauses else UOp.const(True, dtypes.bool)
  if not contiguous(idx, axes): raise KernelOptError("TT transfer needs contiguous tile lanes")
  base = offset.get_idx().substitute({r:r.const_like(0) for r in axes}).simplify()
  return idx.src[0], (base*idx.dtype.itemsize).simplify(), gate

def contiguous(idx, axes) -> bool:
  """Whether the tile `idx` reads over `axes` (row-major) is one contiguous run of its buffer."""
  off = idx.src[1].get_idx()
  base = off.substitute({r:r.const_like(0) for r in axes}).simplify()
  lane = base.const_like(0)
  for r in axes: lane = lane * (int(r.vmax)+1) + r
  return Counter((base+lane).simplify().split_uop(Ops.ADD)) == Counter(off.simplify().split_uop(Ops.ADD))

GATHER_MAX_RUNS = 64  # a tile gathered from more runs than this is a transpose, not data movement: a named error

def gather_runs(idx, axes) -> tuple[tuple[tuple[int, int], ...], tuple[UOp, ...]]:
  """A tile whose datums aren't one contiguous run of its source (a slice off the tile grid, a flatten across tiles): the source
  offset of every datum, in the slot's row-major order, split into runs of consecutive datums. One transfer per run."""
  off = idx.src[1].get_idx()
  coords = list(itertools.product(*(range(int(r.vmax)+1) for r in axes)))
  addrs = [off.substitute({r:r.const_like(c) for r,c in zip(axes, cs)}).simplify() for cs in coords]
  runs: list[list] = []
  for i,a in enumerate(addrs):
    if runs and (d:=(a - runs[-1][2]).simplify()).op is Ops.CONST and d.arg == runs[-1][1]: runs[-1][1] += 1
    else: runs.append([i, 1, a])
  if len(runs) > GATHER_MAX_RUNS: raise KernelOptError(f"TT gather of {len(runs)} runs per tile")
  return tuple((d,n) for d,n,_ in runs), tuple((a*idx.dtype.itemsize).simplify() for *_,a in runs)

def const_arg(u:UOp):
  """The value of a constant (a concrete-dtype constant is a CAST of a weak CONST), else None."""
  if u.op is Ops.CAST and u.src[0].op is Ops.CONST: u = u.src[0]
  return u.arg if u.op is Ops.CONST else None

def select_stage(idx, st):
  value, *axes = st.src
  if tuple(axes) != idx.src[1:]: raise KernelOptError("TT non-identity stage index")
  shape = tuple(int(r.vmax)+1 for r in axes)
  mode, end = st.arg.engine, ()
  if mode == "read" and const_arg(value) is not None: op, args = TTOps.READ, (value,)   # a constant tile: the reader fills its slot
  elif mode == "read" and st.arg.bcast == "gather":
    if value.src[0].op is not Ops.PARAM: raise KernelOptError("TT tile address needs PARAM")
    if value.src[1].op is Ops.WHERE: raise KernelOptError("TT masked gather")
    runs, offs = gather_runs(value, axes)
    return UOp.ins(TileInstruction(TTOps.READ, shape, "gather", runs=runs), (value.src[0], *offs), idx.dtype)
  elif mode == "read": op, args = TTOps.READ, tile_address(value, axes)
  elif mode in ("srca","srcb","dst"): op, args = TTOps.UNPACK, (value, *axes)   # its lanes, row-major: a masked unpack reads them
  elif mode == "elw":
    op, args = TTOps.FPU, value.src
    mode = {Ops.ADD:"ELWADD", Ops.SUB:"ELWSUB", Ops.MUL:"ELWMUL"}[value.op]
  elif mode == "pool":
    # accumulates in Dst over the reduce loops, which it ends: its consumers run once per output tile
    end = value.src[1:]
    op, args = TTOps.FPU, (*value.src[0].src, *(r for r in end if r.axis_type is not AxisType.UPCAST))
    mode = {Ops.ADD:"GAPOOL", Ops.MAX:"GMPOOL"}[value.arg[0]]
  elif mode == "movb2d": op, args, mode = TTOps.FPU, (value,), "MOVB2D"
  elif mode == "mova2d": op, args, mode = TTOps.FPU, (value,), "MOVA2D"
  elif mode == "sfpu": op, args = TTOps.SFPU, (value,)
  elif mode == "pack": op, args = TTOps.PACK, (value,)
  else: raise KernelOptError(f"TT unknown stage engine {mode}")
  ret = UOp.ins(TileInstruction(op, shape, mode, consumer=st.arg.consumer, bcast=st.arg.bcast, transpose=st.arg.transpose), args, idx.dtype)
  return ret.end(*end) if end else ret

def select_write(idx, value):
  from tinygrad.renderer.tt.lower import storage_lanes
  axes = storage_lanes(idx)
  buf, off, gate = tile_address(idx, axes)
  return UOp.ins(TileInstruction(TTOps.WRITE, tuple(int(r.vmax)+1 for r in axes)), (buf, off, gate, value), dtypes.void)

pm_tile_ops = PatternMatcher([
  (UPat(Ops.INDEX, src=(UPat(Ops.STAGE, name="st"),), allow_any_len=True, name="idx"), select_stage),
  (UPat(Ops.INDEX, name="idx").store(UPat.var("value")), select_write),
])

def assign_role(x):
  if isinstance(i:=x.body.arg.code, TileInstruction) and not i.role:
    return UOp.ins(replace(i, role=issuers[i.op]), x.src_without_body, x.dtype)
  return None

pm_roles = PatternMatcher([(UPat(Ops.CALL, src=(UPat(Ops.NATIVE),), allow_any_len=True, name="x"), assign_role)])

def operands_in_consumer_loops(x):
  """A register value (SrcA/SrcB, or Dst, which alternates halves every iteration) lives for one iteration of the op that reads
  it, so its producer runs in that op's loops: a constant ones row, an operand a loop doesn't index, or a broadcast moved into
  Dst is produced again every iteration. A reduction's accumulator is the exception: its reader runs in fewer loops."""
  if (i:=tile_ins(x)) is None or i.op not in (TTOps.FPU, TTOps.SFPU): return None
  loops = [r for r in x.ranges if r.axis_type is not AxisType.UPCAST]
  def register(u):
    if (ui:=tile_ins(u)) is None: return False
    return ui.op in (TTOps.UNPACK, TTOps.SFPU) or (ui.op is TTOps.FPU and ui.mode not in ("GAPOOL", "GMPOOL"))
  widened = {u:UOp.ins(tile_ins(u), (*u.src_without_body, *missing), u.dtype) for a in x.src_without_body for u in tile_operands(a)
             if register(u) and (missing:=[r for r in loops if r not in u.ranges])}
  if not widened: return None
  return UOp.ins(i, tuple(a.substitute(widened) for a in x.src_without_body), x.dtype)

pm_operand_loops = PatternMatcher([(UPat(Ops.CALL, src=(UPat(Ops.NATIVE),), allow_any_len=True, name="x"), operands_in_consumer_loops)])

def lower_tile_ops(sink):
  sink = graph_rewrite(sink, pm_tile_ops, name="TT tile ops")
  return graph_rewrite(graph_rewrite(sink, pm_operand_loops, name="TT register operands in their reader's loops"), pm_roles, name="TT issuing roles")

@dataclass(frozen=True)
class Channel:
  kind: str
  producer: bytes
  consumer: bytes

@dataclass(frozen=True)
class ChannelInstruction:
  op: TTOps
  role: str
  channel: Channel
  free: bool

def tile_ins(x):
  return x.body.arg.code if x.op is Ops.CALL and x.body.op is Ops.NATIVE and isinstance(x.body.arg.code, TileInstruction) else None

def code(x):
  return x.body.arg.code if x.op is Ops.CALL and x.body.op is Ops.NATIVE else None

def tile_gate(x) -> UOp:
  """The tile-level valid of the step a tile op belongs to: READ/WRITE carry it, the rest inherit it from their operands."""
  ins = tile_ins(x)
  if ins.op is TTOps.READ and ins.mode == "read": return x.src_without_body[2] if len(x.src_without_body) > 2 else UOp.const(True, dtypes.bool)
  if ins.op is TTOps.READ: return UOp.const(True, dtypes.bool)  # a fill or a gather (no tile-level gate) runs every step
  if ins.op is TTOps.WRITE: return x.src_without_body[2]
  gates = dedup(tile_gate(p) for arg in x.src_without_body for p in tile_operands(arg))
  return functools.reduce(operator.and_, gates) if gates else UOp.const(True, dtypes.bool)

def tile_operands(arg):
  """The tile ops whose values `arg` (an operand of a tile op) reads: directly, or through an SFPU ALU DAG."""
  if tile_ins(arg) is not None: return [arg]
  if arg.op in (Ops.AFTER, Ops.END, Ops.REDUCE): return tile_operands(arg.src[0])
  if arg.op in GroupOp.ALU or arg.op in (Ops.CAST, Ops.BITCAST): return dedup(p for s in arg.src for p in tile_operands(s))
  return []

def role_programs(sink) -> dict[str, list[UOp]]:
  """A role's program: the tile and channel ops it issues, in a priority topological order of the graph (as tinygrad's
  linearizer orders a kernel): of the ops ready to issue, the one in the fewest loops first, so a loop-invariant tile (a
  constant, an operand a reduce loop doesn't index) is produced before the loops that consume it. An op's WAITs issue right
  before it and its SIGNALs right after it. Simulation and isel share it."""
  import heapq
  topo = sink.toposort()
  owner = event_owner(sink)
  waits: dict[UOp, list[UOp]] = defaultdict(list)
  signals: dict[UOp, list[UOp]] = defaultdict(list)
  for e,o in owner.items(): (waits if code(e).op is TTOps.WAIT else signals)[o].append(e)
  order = {x:i for i,x in enumerate(topo)}
  # SrcA and SrcB are FIFOs: the FPU takes their banks in the order trisc0 unpacked them, so an unpack into them is ordered as
  # the FPU op that consumes it
  fpu_of = {u:x for x in topo if (i:=tile_ins(x)) is not None and i.op is TTOps.FPU for a in x.src_without_body for u in tile_operands(a)
            if (ui:=tile_ins(u)) is not None and ui.op is TTOps.UNPACK and ui.mode in ("srca", "srcb")}
  def key(x):
    y = fpu_of.get(x, x)
    loops = tuple(sorted(r.arg for r in y.ranges if r.op is Ops.RANGE and r.axis_type is AxisType.LOOP))
    return (len(loops), loops, order[y], order[x])
  users: dict[UOp, list[UOp]] = defaultdict(list)
  for x in topo:
    for s in dict.fromkeys(x.src): users[s].append(x)
  # a CALL's body is not a node of the graph; an op's WAITs are issued with it, not before it
  deps = {x:len({s for s in x.src if s in order and s not in owner}) for x in topo}
  ready = [(key(x), x) for x in topo if deps[x] == 0 and x not in owner]
  heapq.heapify(ready)
  programs: dict[str, list[UOp]] = defaultdict(list)
  while ready:
    _, x = heapq.heappop(ready)
    issued = (*sorted(waits[x], key=order.get), x, *sorted(signals[x], key=order.get))
    for y in issued:
      if isinstance(ins:=code(y), (TileInstruction, ChannelInstruction)): programs[ins.role].append(y)
    for u in users[x]:
      if u in owner: continue   # events are not counted: they issue with their op
      deps[u] -= 1
      if deps[u] == 0: heapq.heappush(ready, (key(u), u))
  if sum(map(len, programs.values())) != sum(isinstance(code(x), (TileInstruction, ChannelInstruction)) for x in topo):
    raise RuntimeError("TT role programs lost an op")
  return programs

def event_owner(sink) -> dict[UOp, UOp]:
  """The tile op each WAIT (a source of it) or SIGNAL (after it) synchronizes: the event runs in its loops, under its gate."""
  owner = {}
  for x in sink.toposort():
    if tile_ins(x) is None: continue
    for s in x.src_without_body:
      if isinstance(code(s), ChannelInstruction): owner[s] = x
  for x in sink.toposort():
    if isinstance(code(x), ChannelInstruction) and code(x).op is TTOps.SIGNAL: owner[x] = x.src_without_body[0]
  return owner

def discover_edges(ctx, x):
  if (consumer:=tile_ins(x)) is None: return None
  for arg in x.src_without_body:
    for p in tile_operands(arg):
      prod = tile_ins(p)
      if prod.role == consumer.role or (prod.op is TTOps.UNPACK and prod.mode in ("srca","srcb")): continue
      kind = {(TTOps.READ,TTOps.UNPACK):"CB", (TTOps.PACK,TTOps.WRITE):"CB", (TTOps.READ,TTOps.WRITE):"CB", (TTOps.PACK,TTOps.UNPACK):"CB",
              (TTOps.UNPACK,TTOps.SFPU):"UNPACK_TO_DEST", (TTOps.FPU,TTOps.PACK):"MATH_PACK",
              (TTOps.SFPU,TTOps.PACK):"MATH_PACK"}.get((prod.op,consumer.op))
      if kind is None: raise KernelOptError(f"TT unsupported channel {prod.op} to {consumer.op}")
      ch = Channel(kind,p.key,x.key)
      ctx[p][ch] = True
      ctx[x][ch] = False

def synchronize(ctx, x):
  if x not in ctx: return None
  role = tile_ins(x).role
  def event(op, ch, free, *deps): return UOp.ins(ChannelInstruction(op,role,ch,free),deps,dtypes.void)
  waits = tuple(event(TTOps.WAIT,ch,free) for ch,free in ctx[x].items())
  issued = x.replace(src=(*x.src,*waits))
  return issued.after(*(event(TTOps.SIGNAL,ch,not free,issued) for ch,free in ctx[x].items()))

tile_pattern = UPat(Ops.CALL, src=(UPat(Ops.NATIVE),), allow_any_len=True, name="x")
pm_channels = PatternMatcher([(tile_pattern, discover_edges)])
pm_sync = PatternMatcher([(tile_pattern, synchronize)])

def insert_sync(sink):
  edges = defaultdict(dict)
  graph_rewrite(sink, pm_channels, ctx=edges, name="TT channels")
  return graph_rewrite(sink, pm_sync, ctx=edges, bottom_up=True, name="TT channel synchronization")

def verify_channels(sink, iterations:int, depth:int, seed:int=0):
  """Run one coroutine per issuer, using independent full/free credits on every channel."""
  import random
  if iterations < 1 or depth < 1: raise KernelOptError("TT invalid channel simulation bounds")
  # SrcA/SrcB hand over by hardware dvalid, which the FPU op reading them clears: one unpack per FPU read
  readers = Counter(p for x in sink.toposort() if (i:=tile_ins(x)) is not None and i.op is TTOps.FPU
                    for arg in x.src_without_body for p in tile_operands(arg))
  for x in sink.toposort():
    if (i:=tile_ins(x)) is not None and i.op is TTOps.UNPACK and i.mode in ("srca","srcb") and readers[x] != 1:
      raise KernelOptError(f"TT {i.mode} unpack read by {readers[x]} FPU ops, the FPU consumes it once")
  # and in the order trisc0 unpacked them
  programs = role_programs(sink)
  for port in ("srca", "srcb"):
    unpacked = [x for x in programs.get("trisc0", []) if (i:=tile_ins(x)) is not None and i.mode == port]
    consumed = [u for x in programs.get("trisc1", []) if (i:=tile_ins(x)) is not None and i.op is TTOps.FPU
                for a in x.src_without_body for u in tile_operands(a) if (ui:=tile_ins(u)) is not None and ui.mode == port]
    if unpacked != consumed: raise KernelOptError(f"TT {port} unpacks out of the FPU's order")
  initial = {}
  for node in sink.toposort():
    if isinstance(ins:=code(node), ChannelInstruction):
      initial[ins.channel,False], initial[ins.channel,True] = 0, depth
  credits = initial.copy()
  def run(program):
    for _ in range(iterations):
      for x in program:
        if isinstance(ins:=code(x), ChannelInstruction):
          key = ins.channel,ins.free
          if ins.op is TTOps.WAIT:
            while not credits[key]: yield False
            credits[key] -= 1
          else: credits[key] += 1
        yield True
  rng = random.Random(seed)
  roles = [run(program) for program in role_programs(sink).values()]
  while roles:
    rng.shuffle(roles)
    progress = False
    for role in roles.copy():
      advanced = next(role,None)
      if advanced is None: roles.remove(role)
      progress |= advanced is not False
    if not progress: raise KernelOptError("TT channel deadlock")
  if credits != initial: raise KernelOptError("TT unbalanced channel")
