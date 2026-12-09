"""Select tile instructions from staged UOps and assign their issuing RISCs."""
import functools, operator
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from tinygrad.codegen.opt import KernelOptError
from tinygrad.dtype import dtypes
from tinygrad.helpers import dedup
from tinygrad.uop import FastEnum, GroupOp, Ops, auto
from tinygrad.uop.ops import PatternMatcher, UOp, UPat, graph_rewrite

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
  base = offset.get_idx().substitute({r:r.const_like(0) for r in axes}).simplify()
  lane = base.const_like(0)
  for r in axes: lane = lane * (int(r.vmax)+1) + r
  linear = (base+lane).simplify()
  if Counter(linear.split_uop(Ops.ADD)) != Counter(offset.get_idx().simplify().split_uop(Ops.ADD)):
    raise KernelOptError("TT transfer needs contiguous tile lanes")
  return idx.src[0], (base*idx.dtype.itemsize).simplify(), gate

def select_stage(idx, st):
  value, *axes = st.src
  if tuple(axes) != idx.src[1:]: raise KernelOptError("TT non-identity stage index")
  shape = tuple(int(r.vmax)+1 for r in axes)
  mode = st.arg.engine
  if mode == "read": op, args = TTOps.READ, tile_address(value, axes)
  elif mode in ("srca","srcb","dst"): op, args = TTOps.UNPACK, (value,)
  elif mode == "elw":
    op, args = TTOps.FPU, value.src
    mode = {Ops.ADD:"ELWADD", Ops.SUB:"ELWSUB", Ops.MUL:"ELWMUL"}[value.op]
  elif mode == "sfpu": op, args = TTOps.SFPU, (value,)
  elif mode == "pack": op, args = TTOps.PACK, (value,)
  else: raise KernelOptError(f"TT unknown stage engine {mode}")
  return UOp.ins(TileInstruction(op, shape, mode, consumer=st.arg.consumer, bcast=st.arg.bcast), args, idx.dtype)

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

def lower_tile_ops(sink):
  return graph_rewrite(graph_rewrite(sink, pm_tile_ops, name="TT tile ops"), pm_roles, name="TT issuing roles")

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
  if ins.op is TTOps.READ: return x.src_without_body[2]
  if ins.op is TTOps.WRITE: return x.src_without_body[2]
  gates = dedup(tile_gate(p) for arg in x.src_without_body for p in tile_operands(arg))
  return functools.reduce(operator.and_, gates) if gates else UOp.const(True, dtypes.bool)

def tile_operands(arg):
  """The tile ops whose values `arg` (an operand of a tile op) reads: directly, or through an SFPU ALU DAG."""
  if tile_ins(arg) is not None: return [arg]
  if arg.op is Ops.AFTER: return tile_operands(arg.src[0])
  if arg.op in GroupOp.ALU or arg.op in (Ops.CAST, Ops.BITCAST): return dedup(p for s in arg.src for p in tile_operands(s))
  return []

def role_programs(sink) -> dict[str, list[UOp]]:
  """A role's program: the tile and channel ops it issues, in the graph's topological order. Simulation and isel share it."""
  programs: dict[str, list[UOp]] = defaultdict(list)
  for x in sink.toposort():
    if isinstance(ins:=code(x), (TileInstruction, ChannelInstruction)): programs[ins.role].append(x)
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
