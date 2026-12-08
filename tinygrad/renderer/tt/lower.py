import functools, itertools
from dataclasses import dataclass
from collections.abc import Iterable, Iterator
from typing import NamedTuple
from tinygrad.codegen import devectorizer2, pm_cast_float_alu
from tinygrad.codegen.decomp.op import get_simplifying_rewrite_patterns, get_late_rewrite_patterns
from tinygrad.codegen.decomp.dtype import pm_dtype_decomps
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.codegen.opt.postrange import Scheduler, split_targets
from tinygrad.codegen.simplify import pm_flatten_range, pm_reduce_unparented, mark_range_mod
from tinygrad.codegen.tile import apply_tile_layout, has_unsafe_val_op, row_tile, view_coords
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import DISABLE_FAST_IDIV, ceildiv, prod, round_up
from tinygrad.renderer.tt import TTRenderer
from tinygrad.renderer.tt.roles import ring_bytes, SCRATCH_BYTES, PACK_TAIL_BYTES
from tinygrad.runtime.autogen.tt import hw
from tinygrad.uop.ops import AxisType, BottomUpGate, KernelInfo, GroupOp, Ops, PatternMatcher, StageOpts, UOp, UPat, graph_rewrite, identity_element
from tinygrad.uop.symbolic import sym, symbolic_simple
from tinygrad.uop.weak import pm_cast_const, pm_commit_weak, pm_lower_weak

def merge_reduces(x:UOp, inner:UOp, outer:UOp, g:UOp|None=None, alt:UOp|None=None, y:UOp|None=None) -> UOp|None:
  if inner.arg != outer.arg or inner.arg[1] or inner.dtype != outer.dtype: return None
  # a sum scaled by a factor that does not vary along it: sum_o(y * sum_i x) = sum_{o,i}(x * y)
  if y is not None:
    if inner.arg[0] is not Ops.ADD or any(r in y.ranges for r in inner.src[1:]): return None
    x = x * y
  if g is not None and alt is not None:
    if alt.val != identity_element(inner.arg[0], x.dtype) or any(r in g.ranges for r in inner.src[1:]): return None
    x = g.where(x, alt)
  return outer.replace(src=(x, *inner.src[1:], *outer.src[1:]))

_inner = UPat.var("x").reduce(allow_any_len=True, name="inner")
pm_tt_logical = PatternMatcher([
  (_inner.reduce(allow_any_len=True, name="outer"), merge_reduces),
  (UPat.var("g").where(_inner, UPat.cvar("alt")).reduce(allow_any_len=True, name="outer"), merge_reduces),
  ((_inner*UPat.var("y")).reduce(allow_any_len=True, name="outer"), merge_reduces),
  (UPat.var("g").where(_inner*UPat.var("y"), UPat.cvar("alt")).reduce(allow_any_len=True, name="outer"), merge_reduces),
])

def tt_stage1(sink:UOp) -> UOp:
  return graph_rewrite(sink, sym + pm_reduce_unparented + pm_cast_float_alu + pm_tt_logical, name="tt stage1")

pm_mark_mod = PatternMatcher([(UPat(Ops.RANGE, name="r")%UPat.cvar("c"), mark_range_mod)])

def split_view_ranges(sink:UOp) -> UOp:
  """A flat range indexing a tiled buffer unravels into its view dims with // and %: split it there (as pm_split_ranges does), so each
  tile row and column has its own range."""
  for _ in range(8):
    coords = [c for u in sink.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and (tl:=u.src[0].arg.tile) is not None
              for c in view_coords(u.src[1], tl)]
    marks: dict[UOp, UOp|None] = {}
    graph_rewrite(UOp.sink(*coords), pm_mark_mod, ctx=marks, name="tt mark view ranges")
    if not marks: break
    subs = {k:k.replace(src=(k.src[0]//v,), arg=k.arg+(0,))*v + k.replace(src=(v,), arg=k.arg+(1,)) for k,v in marks.items() if v is not None}
    sink = graph_rewrite(sink.substitute(subs, extra_pm=pm_flatten_range), sym + pm_flatten_range, name="tt split view ranges")
  return sink

def keep_leaf(): raise BottomUpGate
pm_value_leaves = PatternMatcher([(UPat((Ops.INDEX, Ops.PARAM, Ops.RANGE)), keep_leaf)])
pm_fdiv = PatternMatcher([(UPat(Ops.FDIV, src=(UPat.var("a"), UPat.var("b"))), lambda a,b: a.div(b))])
pm_bare_read = PatternMatcher([
  (UPat(Ops.LOAD, src=(UPat(Ops.INDEX, name="idx"),)), lambda idx: idx),
  (UPat(Ops.AFTER, src=(UPat(Ops.STACK, src=()),), allow_any_len=True, name="group"), lambda group: UOp.sink(*group.src[1:])),
])

def lower_values(sink:UOp, ren:TTRenderer) -> UOp:
  # INDEX and RANGE identity is still needed by the scheduler. Only rewrite their consumers.
  ops = tuple(ren.code_for_op)
  early = get_simplifying_rewrite_patterns(ops)
  late = early + get_late_rewrite_patterns(ops, bool(DISABLE_FAST_IDIV)) + pm_fdiv
  sink = graph_rewrite(sink, pm_commit_weak, bpm=pm_value_leaves)
  sink = graph_rewrite(sink, pm_lower_weak, bpm=pm_value_leaves)
  sink = graph_rewrite(sink, symbolic_simple + late, bpm=pm_value_leaves, ctx=ren, name="tt value decompositions")
  if unsupported := {u.dtype for u in sink.toposort() if u.dtype in dtypes.all} - ren.supported_dtypes():
    if dtypes.double in unsupported: raise NotImplementedError("TT has no float64 decomposition")
    # The standard word-splitting rules consume explicit loads and split both storage and arithmetic.
    if any(r.op is Ops.REDUCE and r.dtype in unsupported for r in sink.toposort()):
      raise NotImplementedError("TT cannot decompose a wide accumulator before reduction lowering")
    sink = graph_rewrite(sink, pm_read_edges, ctx=lambda idx: idx.load())
    sink = graph_rewrite(sink, pm_dtype_decomps, ctx=ren)
    sink = graph_rewrite(sink, devectorizer2 + sym + pm_bare_read)
    # the word-split arithmetic divides and shifts by constants: decompose those like any value op
    sink = graph_rewrite(sink, symbolic_simple + late, bpm=pm_value_leaves, ctx=ren, name="tt word value decompositions")
  return graph_rewrite(sink, pm_cast_const, bpm=pm_value_leaves, name="tt value constants")

def pad_range(sched:Scheduler, rng:UOp, mult:int) -> UOp:
  """OptOps.PADTO without its work limit (a matrix lane pads a short axis to the whole face): the padded iterations read zeros,
  store nothing, and add the identity to their reductions."""
  if (n:=int(rng.vmax)+1) % mult == 0: return rng
  new = rng.replace(src=(rng.src[0].const_like(round_up(n, mult)),))
  valid = new < n
  def gate(b:UOp) -> UOp: return b.replace(src=(b.src[0], b.src[1].get_idx().valid(valid&b.src[1].get_valid())))
  subs = {rng:new, **{b:gate(b) for b in sched.bufs if rng in b.src[1].ranges}}
  for u in sched.ast.backward_slice:
    if u.op is Ops.STORE and rng in u.ranges and u.src[0].op is Ops.INDEX: subs[u] = u.replace(src=(gate(u.src[0]),)+u.src[1:])
  for r in sched.reduceops:
    if rng in r.src[1:]: subs[r] = r.replace(src=(valid.where(r.src[0], UOp.const(identity_element(r.arg[0], r.dtype), r.dtype)),)+r.src[1:])
  sched.ast = sched.ast.substitute(subs, name=f"tt pad {rng.axis_id} {mult}")
  return new

def contraction_operands(r:UOp) -> tuple[UOp, UOp]:
  body = r.src[0]
  while body.op in (Ops.CAST, Ops.WHERE): body = body.src[1] if body.op is Ops.WHERE else body.src[0]
  return body.src[0], body.src[1]

def is_zero(x:UOp) -> bool:
  while x.op is Ops.CAST: x = x.src[0]
  return x.op is Ops.CONST and float(x.arg) == 0

def strip_operand(x:UOp) -> tuple[UOp, list[UOp]]:
  """A matrix operand without float conversions (the unpacker's) and zero gates (which become the INDEX's own valid)."""
  gates = []
  while (x.op is Ops.CAST and dtypes.is_float(x.dtype) and dtypes.is_float(x.src[0].dtype)) or (x.op is Ops.WHERE and is_zero(x.src[2])):
    if x.op is Ops.WHERE: gates.append(x.src[0])
    x = x.src[1] if x.op is Ops.WHERE else x.src[0]
  return x, gates

def operand_index(x:UOp) -> UOp|None:
  """The one INDEX (of a buffer, or of its L1 stage) a matrix operand reads."""
  x = strip_operand(x)[0]
  return x if x.op is Ops.INDEX and x.src[0].op in (Ops.PARAM, Ops.STAGE) else None

def index_stride(idx:UOp, r:UOp) -> int|None:
  off = idx.src[1].get_idx()
  d = (off.substitute({r:r.const_like(1)}) - off.substitute({r:r.const_like(0)})).simplify()
  return int(d.arg) if d.op is Ops.CONST else None

def matrix_contraction(r:UOp) -> bool:
  """A contraction the FPU multiplies: both operands are reads (MVMUL takes SrcA and SrcB straight from the unpacker)."""
  return contraction(r) and all(operand_index(x) is not None for x in contraction_operands(r))

def matrix_lanes(ast:UOp) -> tuple[UOp|None, UOp|None, UOp]|None:
  """The (M, N, K) ranges of the face of a kernel's one contraction `out[M,N] = sum_K A[M,K] * B[K,N]`, or None if it has none.
  N is the output's most contiguous range read by only one operand (B, unpacked to SrcA), M the most contiguous one read only by
  the other, K the reduction range both read that is most contiguous in A. An output with no such range has no M or N lane."""
  topo = ast.toposort()
  reds, stores = [u for u in topo if u.op is Ops.REDUCE and matrix_contraction(u)], [u for u in topo if u.op is Ops.STORE]
  if len(reds) != 1 or len(stores) != 1: return None
  idxs = [operand_index(x) for x in contraction_operands(reds[0])]
  out = stores[0].src[0]
  def stride(idx:UOp, r:UOp) -> int: return s if (s:=index_stride(idx, r)) is not None and s > 0 else 1 << 62
  def only(i:int) -> list[UOp]: return [r for r in out.ranges if r.op is Ops.RANGE and r in idxs[i].ranges and r not in idxs[1-i].ranges]
  n = min(only(0)+only(1), key=lambda r:stride(out, r), default=None)
  bi = 1 if n is None or n in idxs[1].ranges else 0
  m = min(only(1-bi), key=lambda r:stride(out, r), default=None)
  ks = [r for r in reds[0].src[1:] if r in idxs[0].ranges and r in idxs[1].ranges]
  if not ks: return None
  return m, n, min(ks, key=lambda r:(stride(idxs[1-bi], r), -r.vmax))

def plan_matrix_lanes(sched:Scheduler) -> bool:
  """Make the lanes of a contraction exactly its matrix face: M rows (a power of two up to 16), 16 N columns and 16 K lanes,
  padding short axes. Every other range stays a resident or looped axis, whatever its storage tiling. A missing N is a
  broadcast lane only lane 0 of which is stored."""
  if (lanes:=matrix_lanes(sched.ast)) is None: return False
  m, n, k = lanes
  for rng, step in ((m, row_tile(int(m.vmax)+1, 16) if m is not None else 1), (n, 16), (k, 16)):
    if rng is None or step == 1: continue
    sched.shift_to(pad_range(sched, rng, step), step, AxisType.UPCAST)
  if n is None:
    n = UOp.range(16, next(sched.opt_range), AxisType.UPCAST)
    st = next(u for u in sched.ast.toposort() if u.op is Ops.STORE)
    idx = st.src[0].replace(src=(st.src[0].src[0], st.src[0].src[1].get_idx().valid(st.src[0].src[1].get_valid() & (n < 1))))
    new = st.replace(src=(idx, *st.src[1:]))
    if (end:=next((u for u in sched.ast.toposort() if u.op is Ops.END and u.src[0] is st), None)) is not None:
      sched.ast = sched.ast.substitute({end:end.replace(src=(new, *end.src[1:], n))})
    else: sched.ast = sched.ast.substitute({st:new.end(n)})
  return True

def loop_lanes(ast:UOp, steps:dict[UOp, int]) -> set[UOp]:
  """Output tile ranges that stay loops in a reduction: those its operand, read along a reduced tile range, does not depend on (the
  reduced value is the same at every position along them), and those the operand reads outside its own tile (its two most contiguous
  ranges). Either as lanes would gather the operand across output and reduced lanes, or hold many of its tiles in Dst at once."""
  topo = ast.toposort()
  out = {r for st in topo if st.op is Ops.STORE for r in st.src[0].ranges if r in steps}
  ret: set[UOp] = set()
  for red in (u for u in topo if u.op is Ops.REDUCE):
    lanes = {r for r in red.src[1:] if r in steps}
    for idx in (u for u in red.src[0].toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM):
      if not lanes & set(idx.ranges): continue
      own = sorted((r for r in idx.ranges if r in steps), key=lambda r:s if (s:=index_stride(idx, r)) is not None and s >= 0 else 1 << 62)
      ret |= (out - set(idx.ranges)) | (out & set(own[2:]))
  # A STORE whose tile ranges from several buffers would span more than four tiles keeps only its own two.
  for st in (u for u in topo if u.op is Ops.STORE and u.src[0].op is Ops.INDEX):
    rs = sorted((r for r in st.src[0].ranges if r in steps and r not in ret),
                key=lambda r:s if (s:=index_stride(st.src[0], r)) is not None else 1<<62)
    if prod(steps[r] for r in rs) > 4*256: ret |= set(rs[2:])
  return ret

def reduced_rows(ast:UOp, steps:dict[UOp, int]) -> set[UOp]:
  """The column ranges of a reduction's operands: SFPU lane reductions take whole 16-lane rows, so these pad to 16 lanes even where
  another buffer tiles them shorter."""
  return {r for red in ast.toposort() if red.op is Ops.REDUCE for idx in red.src[0].toposort()
          if idx.op is Ops.INDEX and idx.src[0].op is Ops.PARAM for r in idx.ranges if r in steps and index_stride(idx, r) == 1}

def tt_stage2(sink:UOp, ren:TTRenderer) -> UOp:
  sink = split_view_ranges(sink)
  tile_steps: dict[UOp, int] = {}
  sched = Scheduler(apply_tile_layout(sink, pad=True, tile_steps=tile_steps), ren)
  if not plan_matrix_lanes(sched):
    bcast, rows = loop_lanes(sched.ast, tile_steps), reduced_rows(sched.ast, tile_steps)
    for rng, step in tile_steps.items():
      if rng in rows and rng not in bcast: sched.shift_to(pad_range(sched, rng, 16), 16, AxisType.UPCAST)
      elif step > 1 and rng.src[0].op is Ops.CONST and rng.src[0].arg % step == 0 and rng not in bcast:
        sched.shift_to(rng, step, AxisType.UPCAST)
  # sym folds a one-tile outer RANGE to zero. Drop that constant from END and REDUCE range lists.
  return lower_values(graph_rewrite(sched.ast, sym + pm_flatten_range, name="tt stage2 sym"), ren)

# Range positions in a window are common output axes followed by reduction axes. A transfer describes
# one tile, the window axes indexing it, and the serial iterations outside those axes.
class Access(NamedTuple):
  per_tile: int
  axes: tuple[int, ...]
  outer: int

  def size(self, window:tuple[int, ...]) -> int: return self.per_tile * prod(window[i] for i in self.axes)
  def read_bytes(self, window:tuple[int,...], trips:tuple[int,...]) -> int:
    # Each step through the innermost changing axis visits a new window. Inner independent loops reuse that window.
    last = max((i for i in self.axes if trips[i] > 1), default=-1)
    return self.size(window) * self.outer * prod(trips[:last+1])

@dataclass(frozen=True)
class TTKernelInfo(KernelInfo):
  grid_axes: tuple[tuple[int, ...], ...] = ()            # GLOBAL range ids in hardware x,y order
  blocks: tuple[tuple[tuple[int, ...], int], ...] = ()   # remaining WEAK range id -> resident tiles

AICLK_GHZ = 1.35
DRAM_PAGE = 2048
# LAYOUT.md: one BRISC streaming 16 KiB pages. research.md: chip bandwidth at 14..138 readers (2 KiB pages).
DRAM_GBPS_BY_READERS = ((1, 63.2*AICLK_GHZ), (14, 426.7), (28, 448.1), (42, 493.2), (56, 496.5), (64, 503.1), (138, 506.0))
def dram_b_per_cyc(readers:int, banks:int=8) -> float:
  for (r0,b0),(r1,b1) in zip(DRAM_GBPS_BY_READERS, DRAM_GBPS_BY_READERS[1:]):
    if readers <= r1: return (b0 + (b1-b0)*(max(1, readers)-r0)/(r1-r0)) / AICLK_GHZ * banks/8
  return DRAM_GBPS_BY_READERS[-1][1] / AICLK_GHZ * banks/8

L1_BUDGET = hw.L1_SIZE - hw.CTRL_BASE - hw.CTRL_MAX - SCRATCH_BYTES - PACK_TAIL_BYTES
SLAB_TILES = 8  # blackhole-py-archive/examples/prefill/summa_projection.ttrv: SG = 8 K tiles per slab

def contraction(r:UOp) -> bool:
  if r.arg[0] is not Ops.ADD: return False
  def operand_indices(x:UOp) -> set[UOp]:
    return {u for u in x.toposort() if u.op is Ops.INDEX and any(k in u.ranges for k in r.src[1:])}
  body = r.src[0]
  while body.op in (Ops.CAST, Ops.WHERE):
    if body.op is Ops.WHERE and not (body.src[2].vmin == body.src[2].vmax == 0): return False
    body = body.src[1] if body.op is Ops.WHERE else body.src[0]
  if body.op is not Ops.MUL: return False
  a,b = map(operand_indices, body.src)
  return bool(a and b and a != b)

Grid = tuple[tuple[int, int], ...]

def grid_choices(sizes:tuple[int, ...], cols:int) -> Iterator[Grid]:
  def splits(limit:int): return [(i,g) for i,n in enumerate(sizes) for g in range(2, min(n,limit)+1)]
  yield ()
  yield from ((x,) for x in splits(cols*10-2))
  yield from ((x,y) for x in splits(cols-1) for y in splits(10) if x[0] != y[0])

def choose_grid(sizes:tuple[int, ...], nout:int, reads:tuple[Access,...], writes:tuple[Access,...], work:tuple[Access,...],
                blockable:frozenset[int], no_pad:frozenset[int], grids:Iterable[Grid], banks:int) -> tuple[Grid, tuple[int, ...]]:
  """Joint grid, output tile block and reduction slab search. Grid shapes use disjoint output axes."""
  ks = sizes[nout:]
  def widths(n:int): return sorted({n, *(1<<j for j in range(n.bit_length()))}, reverse=True)
  # A reduction axis is either resident whole (its operands are read once) or streamed in slabs of at most SLAB_TILES.
  # A reduction axis is resident whole only up to SLAB_TILES: its tiles are live in Dst at once.
  # Several reduction axes are resident together only while an operand's window along them stays within SLAB_TILES fp32 tiles (SFPU
  # programs hold it in Dst).
  slabs = list(itertools.product(*({n if n <= SLAB_TILES else d, d, 1} if (d:=next(d for d in widths(n) if d <= SLAB_TILES and
                                    (i not in no_pad or n%d == 0))) else {n} for i,n in enumerate(ks,nout))))
  def resident(ld:Access, window:tuple[int, ...]) -> bool:
    n = prod(window[i] for i in ld.axes if i >= nout)
    return n == 1 or (n <= SLAB_TILES and ld.per_tile * n <= SLAB_TILES*256*4)
  @functools.cache
  def windows(output:tuple[int, ...]):
    candidates = []
    blocks = [([d for d in widths(n) if d <= 16 and n%d == 0] if i in blockable else [1]) for i,n in enumerate(output)]
    # at most sixteen full fp32 accumulator tiles in one Dst half, and no smaller block than fits
    fit = [b for b in itertools.product(*blocks) if prod(b) <= 16]
    for block in (b for b in fit if prod(b) == max(map(prod, fit))):
      for slab in slabs:
        window = block+slab
        free = L1_BUDGET - sum(ring_bytes(ld.size(window)) for ld in reads+writes)
        if free < 0 or not all(resident(ld, window) for ld in reads): continue
        trips = tuple(n//d for n,d in zip(output,block)) + tuple(ceildiv(n,d) for n,d in zip(ks,slab))
        extent = tuple(d*t for d,t in zip(window,trips))
        local = tuple(ld.read_bytes(window, trips) for ld in reads)
        compute = sum(w.size(extent)*w.outer for w in work)/1024  # work is in MAC-equivalent cycles * 1024
        # One ring handoff per resident block/slab. Cost independent reductions separately.
        handoffs = sum(prod(trips[i] for i in w.axes) * w.outer for w in work if any(i >= nout for i in w.axes))
        candidates.append((window, local, compute, 24*handoffs, tuple(w.size(extent)*w.outer for w in writes)))
    return candidates

  best, choice = None, None
  for grid in grids:
    splits = dict(grid)
    parts = tuple(splits.get(i,1) for i in range(nout))
    if any(sizes[i]%g and i in no_pad for i,g in grid): continue
    output = tuple(ceildiv(n,g) for n,g in zip(sizes,parts))
    cores = prod(parts)
    # Multicast shares each read across all grid axes absent from its address.
    groups = tuple(prod(parts[i] for i in ld.axes if i < nout) for ld in reads)
    for window, local, compute, sync, stores in windows(output):
      read = sum(n*g for n,g in zip(local,groups))
      write = sum(stores)*cores
      # Approximate writer scaling with the same curve, keeping store pages out of the active reader count.
      dram = read/dram_b_per_cyc(min(cores,read//DRAM_PAGE), banks) + write/dram_b_per_cyc(min(cores,write//DRAM_PAGE), banks)
      time = 1550 + 4*cores + sync + max(compute, dram, sum(local)/64, sum(stores)/64)
      cost = (time, cores, prod(output)*cores, -prod(window))
      if best is None or cost < best: best, choice = cost, (grid, window)
  if choice is None: raise MemoryError("TT has no output block and K slab fitting worker L1")
  return choice

def divisors(n:int) -> list[int]: return [d for d in range(1,n+1) if n % d == 0]

def choose_matmul_grid(sizes:tuple[int, ...], nout:int, reads:tuple[Access,...], writes:tuple[Access,...], blockable:frozenset[int],
                       no_pad:frozenset[int], grids:Iterable[Grid], banks:int, phases:int) -> tuple[Grid, tuple[int, ...]]:
  """The grid, Dst block and K slab of a contraction lowered with K slabs outermost (matrix.py): every core keeps its whole output
  window in L1 as FP32 partials, and per slab receives the window's rows of each operand once."""
  ks = sizes[nout:]
  def slabs_of(n:int, i:int): return sorted({d for d in (n, 32, 16, 8, 4, 2, 1) if d <= n and (i not in no_pad or n%d == 0)}, reverse=True)
  best, choice = None, None
  for grid in grids:
    splits = dict(grid)
    parts = tuple(splits.get(i,1) for i in range(nout))
    if any(sizes[i]%g and i in no_pad for i,g in grid): continue
    output = tuple(ceildiv(n,g) for n,g in zip(sizes,parts))
    cores = prod(parts)
    groups = tuple(prod(parts[i] for i in ld.axes if i < nout) for ld in reads)
    for block in itertools.product(*([4,2,1] if i in blockable else [1] for i in range(nout))):
      if prod(block) > 16: continue
      ext = tuple(round_up(o,b) for o,b in zip(output,block))
      if any(e != o and i in no_pad for i,(e,o) in enumerate(zip(ext,output))): continue
      nB = prod(e//b for e,b in zip(ext,block))
      for slab in itertools.product(*(slabs_of(n,i) for i,n in enumerate(ks,nout))):
        nS = prod(ceildiv(n,d) for n,d in zip(ks,slab))
        ring = sum(4*round_up(w.size(block+(1,)*len(ks))*w.outer,64) for w in writes)
        # A window that doesn't fit runs in PM x PN passes along output axes 0 and 1 (matrix.py's M and N): an operand is re-read once
        # per pass along the other axis. Of the passes that fit, the ones re-reading the fewest bytes (matrix.py picks the same).
        nm, nn = (ext[0]//block[0] if nout > 0 else 1), (ext[1]//block[1] if nout > 1 else 1)
        def fit(PM, PN):
          window = tuple(e//(PM if i == 0 else PN if i == 1 else 1) for i,e in enumerate(ext))+slab
          slab_bytes = sum(round_up(ld.size(window)*ld.outer,64) for ld in reads)
          part = nB//(PM*PN)*prod(block)*1024 if nB//(PM*PN) > 1 and nS > 1 else 0
          return slab_bytes if min(2,nS)*slab_bytes + part + ring <= L1_BUDGET else None
        def reread(PM, PN): return sum(ld.size(ext+slab)*(PN if 0 in ld.axes else PM) for ld in reads)
        fits = [(reread(PM,PN), PM*PN, PM, PN) for PM in divisors(nm) for PN in divisors(nn) if fit(PM,PN) is not None]
        if not fits: continue
        _, P, PM, PN = min(fits)
        slab_bytes = fit(PM, PN)
        part = nB//P*prod(block)*1024 if nB//P > 1 and nS > 1 else 0
        # A K face of a block: MVMULs (two 8-row groups per face pair, per fidelity phase), the unpack of its two operand banks at
        # 128 B/cycle each, and about 60 cycles of RISC issue. A block-slab ends in a Dst handoff, a block's last slab in a preload.
        # Every pass refills the slab pipeline.
        kstep = max(2*prod(block)*phases, 60)
        compute = nB*nS*(prod(slab)*kstep + 150) + P*nS*1500 + (nB*700 if part else 0) + P*(slab_bytes/32 + 3000)
        kext = tuple(d*ceildiv(n,d) for n,d in zip(ks,slab))
        read = sum(ld.size(ext+kext)*ld.outer*g*(PN if 0 in ld.axes else PM) for ld,g in zip(reads,groups))
        dram = read/dram_b_per_cyc(min(cores, max(1,read//DRAM_PAGE)), banks)
        # Each slab is one read round trip on its feeding RISC (a leader reads 1/members of them, but every core waits on it).
        feed = P*nS*(1500 + slab_bytes/32)
        # Every byte of a core's windows arrives through its group's leaders (a DRAM read, then a multicast): measured ~7.5 B/cycle.
        recv = sum(ld.size(ext+kext)*ld.outer*(PN if 0 in ld.axes else PM) for ld in reads)/7.5
        time = 1550 + 4*cores + slab_bytes/32 + max(compute, dram, feed, recv)
        cost = (time, cores, -prod(block))
        if best is None or cost < best: best, choice = cost, (grid, block+slab)
  if choice is None: raise MemoryError("TT has no output block and K slab fitting worker L1")
  return choice

def tt_stage3_grid(sink:UOp, ren:TTRenderer) -> UOp:
  if isinstance(sink.arg, TTKernelInfo): return sink
  sched = Scheduler(sink, ren)
  topo = sched.ast.toposort()
  stores = [u for u in topo if u.op is Ops.STORE]
  red = sched.reduce_ranges
  common = set.intersection(*(set(u.src[0].ranges) for u in stores)) if stores else set()
  axes = [r for r in sched.rngs if r.src[0].op is Ops.CONST]
  out = [r for r in axes if r in common-red and r.axis_type in split_targets[AxisType.GLOBAL]]
  ks = [r for r in axes if r in red and r.axis_type is AxisType.WEAK]
  cols = ren.target.get("cols", 12 if ren.target.arch == "p100a" else 14)
  banks = ren.target.get("banks", 7 if ren.target.arch == "p100a" else 8)
  # A custom logical kernel can supply its own GLOBALs. Import its legacy y-then-x split order once.
  assigned = sorted((r for r in topo if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL), key=lambda r:r.axis_id, reverse=True)
  if len(assigned) > 2 or any(r.vmax+1 > limit for r,limit in zip(assigned, (cols*10-2,) if len(assigned) == 1 else (cols-1,10))):
    raise ValueError("TT kernel grid exceeds the card topology")
  if not out and not ks and not assigned: return sink
  ranges = out+ks
  def access(rs:set[UOp], scale:int) -> Access:
    fixed = rs-set(ranges)-set(assigned)
    resident = {r for r in fixed if r.axis_type is AxisType.UPCAST}
    return Access(scale*prod(int(r.src[0].vmax) for r in resident), tuple(i for i,r in enumerate(ranges) if r in rs),
                  prod(int(r.src[0].vmax) for r in fixed-resident))
  def global_index(u:UOp): return u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and u.src[0].addrspace is AddrSpace.GLOBAL
  reads = dict.fromkeys(s for u in topo for s in u.src[int(u.op in (Ops.STORE, Ops.CALL)):] if global_index(s))
  loads = tuple(access(set(s.ranges), s.dtype.itemsize) for s in reads)
  writes = tuple(access(set(u.src[0].ranges), u.src[0].dtype.itemsize) for u in stores)
  macs = {r for r in sched.reduceops if matrix_contraction(r)}
  # MVMUL runs 512 MACs per cycle at four fidelity phases. Other work is costed as one lane per eighth of a cycle.
  work = tuple(access(set(r.ranges)|set(r.src[1:]), 2 if r in macs else 8) for r in sched.reduceops) + tuple(access(set(u.ranges), 8) for u in stores)
  # A contraction's output block spans M and N, the axes only one operand reads (a batch axis is a pass, not part of a block).
  blockable = frozenset(i for i,r in enumerate(out) if r.axis_type is AxisType.WEAK and
                        any((r in x.ranges) != (r in y.ranges) for m in macs for x,y in [contraction_operands(m)]))
  unsafe = has_unsafe_val_op(sink)
  no_pad = frozenset(i for i,r in enumerate(ranges) if unsafe or any(u.op is Ops.CALL and r in u.ranges for u in topo))
  sizes = tuple(r.src[0].arg for r in ranges)
  grids = ((),) if assigned else grid_choices(sizes[:len(out)], cols)
  if macs:
    phases = 3 if all(u.dtype.itemsize == 2 for m in macs for u in m.toposort() if u.op is Ops.INDEX) else 4
    grid, block = choose_matmul_grid(sizes, len(out), loads, writes, blockable, no_pad, grids, banks, phases)
  else: grid, block = choose_grid(sizes, len(out), loads, writes, work, blockable, no_pad, grids, banks)
  ids = [r.axis_id for r in assigned]
  for i,g in grid:
    r = ranges[i]
    if r.src[0].arg%g: r = sched.apply_opt(Opt(OptOps.PADTO, sched.rngs.index(r), g))
    ranges[i], axis = sched.apply_opt(Opt(OptOps.SPLIT, sched.rngs.index(r), (g, AxisType.GLOBAL, True)))
    ids.append(axis.axis_id)
  info = TTKernelInfo(**vars(sched.ast.arg), grid_axes=tuple(ids), blocks=tuple((r.axis_id,d) for r,d in zip(ranges,block)))
  return sched.ast.replace(arg=info)

def grid_axes(sink:UOp) -> tuple[UOp, ...]:
  axes = {r.axis_id:r for r in sink.backward_slice if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL}
  return tuple(axes[i] for i in sink.arg.grid_axes) if axes else ()

def grid_size(sink:UOp) -> tuple[int, int, int]:
  gx,gy,*_ = [r.src[0].arg for r in grid_axes(sink)] + [1,1]
  return gx,gy,1

def stage_axes(idx:UOp) -> tuple[UOp, ...]:
  return tuple(sorted((r for r in idx.ranges if r.axis_type not in (AxisType.GLOBAL, AxisType.LOOP)), key=lambda r:r.axis_id))

def stage_load(ld:UOp) -> UOp:
  if ld.op is not Ops.INDEX or (p:=ld.src[0]).op is not Ops.PARAM or p.arg.addrspace is not AddrSpace.GLOBAL: return ld
  rs = stage_axes(ld)
  return ld.stage(*rs, arg=StageOpts(None, AddrSpace.LOCAL)).index(*rs)

def rewrite_reads(ctx, u:UOp) -> UOp:
  # Rewrite value edges: the same INDEX can be both a read and a STORE destination.
  start = int(u.op in (Ops.STORE, Ops.CALL))  # skip the destination or CALL body
  return u.replace(src=u.src[:start]+tuple(ctx(ld) if ld.op is Ops.INDEX else ld for ld in u.src[start:]))

pm_read_edges = PatternMatcher([(UPat(GroupOp.All-{Ops.LOAD}, custom_early_reject={Ops.INDEX}, name="u"), rewrite_reads)])
pm_keep_stage = PatternMatcher([(UPat(Ops.STAGE), keep_leaf)])

def tt_stage4_stage(sink:UOp, ren:TTRenderer) -> UOp:
  if not isinstance(sink.arg, TTKernelInfo): sink = tt_stage3_grid(sink, ren)
  sched = Scheduler(sink, ren)
  blocks = dict(sink.arg.blocks) if isinstance(sink.arg, TTKernelInfo) else {}
  for r in sched.rngs:
    if r.axis_type is not AxisType.WEAK: continue
    d = blocks.get(r.axis_id, 1)
    if r.src[0].op is not Ops.CONST:
      sched.ast = sched.ast.substitute({r:r.replace(arg=(AxisType.LOOP,*r.axis_id))})
      continue
    n = r.src[0].arg
    if n%d: r = sched.apply_opt(Opt(OptOps.PADTO, sched.rngs.index(r), d))
    if (trips:=ceildiv(n,d)) > 1: sched.apply_opt(Opt(OptOps.SPLIT, sched.rngs.index(r), (trips, AxisType.LOOP, True)))
  ast = graph_rewrite(sched.ast, sym + pm_flatten_range, name="tt block loops")
  ast = graph_rewrite(ast, pm_cast_const, bpm=pm_value_leaves)
  ast = graph_rewrite(ast, pm_read_edges, ctx=stage_load, bpm=pm_keep_stage, name="tt stage4")
  used = sum(ring_bytes(stage_bytes(u)) for u in ast.backward_slice if u.op is Ops.STAGE)
  used += sum(ring_bytes(st.src[0].dtype.itemsize * prod(int(r.src[0].vmax) for r in stage_axes(st.src[0])))
              for st in ast.backward_slice if st.op is Ops.STORE)
  if used > L1_BUDGET: raise MemoryError(f"TT staged inputs and outputs require {used} bytes of worker L1")
  return ast

def mcast_axes(stage:UOp, sink:UOp) -> tuple[UOp, ...]:
  return tuple(sorted((r for r in sink.backward_slice if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL and r not in stage.src[0].ranges),
                      key=lambda r: r.axis_id))

def stage_bytes(stage:UOp) -> int: return stage.dtype.itemsize * prod(int(r.src[0].vmax) for r in stage.src[1:])
