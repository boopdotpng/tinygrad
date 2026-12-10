import unittest
from math import prod
from unittest.mock import patch
from tinygrad import Device, Tensor
from tinygrad.codegen import preprocess_logical_sink
from tinygrad.helpers import Context, Target
from tinygrad.renderer.tt import TTRenderer
from tinygrad.renderer.tt.lower import schedule_tiles, stage_tiles
from tinygrad.renderer.tt.ops import ChannelInstruction, TTOps, insert_sync, lower_tile_ops, tile_ins, verify_channels
from tinygrad.renderer.tt.isel import select_roles
from tinygrad.renderer.tt.streams import derive
from tinygrad.uop.ops import AxisType, Ops

REN = TTRenderer(Target("TT", props="workers=138"))

def kernel(f, *shapes):
  with patch.object(Device.get_class("NULL"), "tile_shape", (16,16)), Context(DEV="NULL"):
    ins = [Tensor.empty(*s).realize() for s in shapes]
    return preprocess_logical_sink(next(c.body for c in f(*ins).schedule_linear().src if c.op is Ops.CALL and c.body.op is Ops.SINK))

def lower(ast, block=1): return insert_sync(lower_tile_ops(stage_tiles(schedule_tiles(ast, REN, block))))
def grid(sink): return [int(r.vmax)+1 for r in sink.toposort() if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL]

class TestTTTileOps(unittest.TestCase):
  def test_full_grid_maps(self):
    for f, op in ((lambda a,b: a+b, TTOps.FPU), (lambda a,b: a.exp(), TTOps.SFPU)):
      with self.subTest(op=op):
        synced = lower(kernel(f, (2208,16), (2208,16)))
        self.assertEqual(grid(synced), [138])
        math = [i for x in synced.toposort() if (i:=tile_ins(x)) and i.op in (TTOps.FPU, TTOps.SFPU)]
        self.assertEqual({i.role for i in math}, {"trisc1"})
        self.assertEqual([i.op for i in math], [op])
        events = [x.body.arg.code for x in synced.toposort() if x.op is Ops.CALL and isinstance(x.body.arg.code, ChannelInstruction)]
        # wait+signal on each side of every channel: IN->UNPACK (two for an ELW), UNPACK->SFPU (Dst), math->PACK, PACK->OUT
        self.assertEqual(len(events), 16)
        for seed in range(16): verify_channels(synced, 4, lambda kind: 2, seed)
        progs, _, cores = select_roles(synced)
        self.assertEqual(cores, 138)
        # BRISC / NCRISC run the stream engine: only the TRISCs get programs
        self.assertEqual(set(progs), {"trisc0", "trisc1", "trisc2"})

  def test_prime_tile_count_fills_grid(self):
    # 139 and 2209 tiles: the grid stays full, every core gets ceil or floor of T/138 tiles, padded steps are gated
    for tiles in (139, 2209):
      with self.subTest(tiles=tiles):
        synced = lower(kernel(lambda a,b: a+b, (tiles*16,16), (tiles*16,16)))
        self.assertEqual(grid(synced), [138])
        loops = [int(r.vmax)+1 for r in synced.toposort() if r.op is Ops.RANGE and r.axis_type is AxisType.LOOP]
        self.assertEqual(loops, [-(-tiles//138)])
        per_core = [0]*138
        (loop,) = [r for r in synced.toposort() if r.op is Ops.RANGE and r.axis_type is AxisType.LOOP]
        (core,) = [r for r in synced.toposort() if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL]
        reads = [x for x in synced.toposort() if (i:=tile_ins(x)) and i.op is TTOps.IN]
        gate = reads[0].src_without_body[2]
        for c in range(138):
          for i in range(loops[0]):
            per_core[c] += int(gate.substitute({core:core.const_like(c), loop:loop.const_like(i)}).simplify().arg)
        self.assertEqual(sum(per_core), tiles)
        self.assertLessEqual(max(per_core)-min(per_core), 1)
        for seed in range(8): verify_channels(synced, 3, lambda kind: 2, seed)

  def test_two_tile_axes_fill_grid(self):
    # 3 batches x 5 column tiles: the tile index covers both axes
    synced = lower(kernel(lambda a,b: a+b, (3,16,80), (3,16,80)))
    self.assertEqual(grid(synced), [15])

  def test_reduction_keeps_partial_tile_gate(self):
    # a padded lane a reduction reads must not reach it: the in-tile gate (or PADTO's identity select) stays
    for f in (lambda a: a.sum(1), lambda a: a.max(1)):
      sched = schedule_tiles(kernel(f, (45,300)), REN)
      red = [u for u in sched.toposort() if u.op is Ops.REDUCE]
      self.assertTrue(red)
      reads = [u for u in sched.toposort() if u.op is Ops.INDEX and u.src[0].op is Ops.PARAM and u.src[0].arg.slot == 1]
      lane_gated = any(r.axis_type is AxisType.UPCAST and r in red[0].src[1:] for idx in reads for r in idx.src[1].get_valid().ranges)
      identity = any(u.op is Ops.WHERE for u in red[0].src[0].toposort())
      self.assertTrue(lane_gated or identity)

  def test_placement_search(self):
    # (a-b)^2 reduced: the subtraction runs on the FPU (ELWSUB on two memory tiles), the square in the SFPU program, cheaper than
    # the old rule's all-SFPU operand; every legal plan lowers and verifies
    from tinygrad.renderer.tt.placement import candidates, search
    from tinygrad.uop.ops import graph_rewrite
    from tinygrad.renderer.tt.lower import pm_sub
    sched = graph_rewrite(schedule_tiles(kernel(lambda a,b: ((a-b)*(a-b)).sum(1), (256,256), (256,256)), REN), pm_sub)
    cands = candidates(sched)
    self.assertEqual([c.op for c in cands], [Ops.SUB])
    tried = search(sched, cands)
    self.assertEqual(len(tried), 2)
    self.assertEqual(tried[0].plan.fpu, frozenset(cands))
    for c in tried: verify_channels(insert_sync(lower_tile_ops(stage_tiles(sched, c.plan))), 3, lambda kind: 2)

  def test_transcendental_operands_stay_exact(self):
    # a product feeding exp stays in the fp32 SFPU program, never a TF32 ELWMUL
    from tinygrad.renderer.tt.placement import candidates
    self.assertEqual(candidates(schedule_tiles(kernel(lambda a,b: (a*b).exp(), (256,256), (256,256)), REN)), [])

  def test_stream_table(self):
    # a map's inputs and output are one stream each: a 1-D walk of whole tiles dealt over the grid in contiguous runs, the same
    # runs `deal_runs` gives the TRISCs; a reduction's ones row is filled by trisc0, not streamed
    from tinygrad.renderer.tt.streams import derive, requests
    for f, shapes in ((lambda a,b: a+b, ((2208,16), (2208,16))), (lambda a,b: a.sum(1), ((256,256), (256,256)))):
      synced = lower(kernel(f, *shapes))
      streams = derive(synced)
      self.assertTrue(streams)
      for s in streams:
        self.assertEqual(len(s.walk), 1)
        self.assertEqual(s.walk[0][1], s.chunk)
        self.assertEqual(s.cores, grid(synced)[0])
        # 4 tiles per slot merge into one request when a core's run has them (1 KiB fp32 tiles: one 4 KiB page)
        if s.total // s.cores >= 4: self.assertEqual(set(requests(s, 4)), {4*s.chunk})
    fills = [i for x in synced.toposort() if (i:=tile_ins(x)) and i.op is TTOps.FILL]
    self.assertEqual([i.role for i in fills], ["trisc0"])

  def test_blocks(self):
    # 552 tiles on 138 cores: one block of 4 tiles per core. A slot holds the block (one 4 KiB request), the TRISCs step their
    # channels once per block, and the cost model charges the fixed costs once per block
    from tinygrad.renderer.tt.cost import estimate
    from tinygrad.renderer.tt.isel import allocate
    from tinygrad.renderer.tt.lower import is_block
    from tinygrad.renderer.tt.streams import derive, requests
    ast = kernel(lambda a,b: a+b, (552*16,16), (552*16,16))
    synced, flat = lower(ast, 4), lower(ast)
    self.assertEqual([int(r.vmax)+1 for r in synced.toposort() if is_block(r)], [4])
    res = allocate(synced)
    self.assertTrue(all(r is not res.block for loops in res.loops.values() for r in loops))
    for s in derive(synced):
      self.assertEqual((s.per_slot, s.total, s.cores), (4, 138, 138))
      self.assertEqual(set(requests(s)), {4096})
    for seed in range(8): verify_channels(synced, 3, lambda kind: 2, seed)
    self.assertLess(estimate(synced).cycles, estimate(flat).cycles)
    # a block that doesn't divide the tiles, or would leave cores idle, shrinks
    self.assertEqual([r for r in lower(kernel(lambda a,b: a+b, (139*16,16), (139*16,16)), 4).toposort() if is_block(r)], [])

  def test_no_noc_code(self):
    # the NoC is the stream engine's: BRISC / NCRISC are its stub and table
    sink, _ = REN.lower_sink(kernel(lambda a,b: a+b, (2208,16), (2208,16)))
    self.assertTrue(all(u.body.arg.code.raw for u in sink.src if u.body.arg.code.name in ("brisc", "ncrisc")))

  def test_2d_grid_streams(self):
    # a 2-D core grid is CORE_ID's row-major digits: every core's run is a slice of one global walk, dealt over all of them
    for f in (lambda a,b: a+b[0:1], lambda a,b: a.T.contiguous()):
      synced = lower(kernel(f, (256,256), (256,256)))
      self.assertEqual(len(grid(synced)), 2)
      for s in derive(synced):
        if s.cores > 1: self.assertEqual(s.cores, prod(grid(synced)))

  def test_shared_input_one_stream(self):
    # x - x unpacks one tile into SrcA and SrcB: one IN, one stream, one channel; trisc0 waits once and frees once per slot
    from tinygrad.renderer.tt.ops import role_programs, code, ChannelInstruction
    synced = lower(kernel(lambda a,b: a-a, (16,16), (16,16)))
    self.assertEqual(len([s for s in derive(synced) if not s.write]), 1)
    events = [(e.op, e.free) for x in role_programs(synced)["trisc0"] if isinstance(e:=code(x), ChannelInstruction)]
    self.assertEqual(events, [(TTOps.WAIT, False), (TTOps.SIGNAL, True)])
    for seed in range(4): verify_channels(synced, 3, lambda kind: 2, seed)

  def test_no_64bit_datums(self):
    from tinygrad import dtypes
    with patch.object(Device.get_class("NULL"), "tile_shape", (16,16)), Context(DEV="NULL"):
      x = Tensor.empty(16, dtype=dtypes.int64).realize()
      ast = preprocess_logical_sink(next(c.body for c in (x+1).schedule_linear().src if c.op is Ops.CALL and c.body.op is Ops.SINK))
    with self.assertRaisesRegex(NotImplementedError, "64-bit"): REN.lower_sink(ast)

  def test_small_tile_pack_stays_in_slot(self):
    # a PACR reads 4 Dst rows unless its read mask says fewer: a 16-datum tile packs one row of 16, not 64 datums over the next CB
    from tinygrad.renderer.tt.isel import select_roles
    progs, _, _ = select_roles(lower(kernel(lambda a,b: a+b, (16,), (16,))))
    pacrs = [u.body.arg.code for u in progs["trisc2"].toposort() if u.op is Ops.CALL and getattr(u.body.arg.code, "op", None) is not None
             and u.body.arg.code.op.name == "PACR"]
    self.assertEqual([(p.field("rows"), p.field("last")) for p in pacrs], [(1, 1)])

  def test_no_leaked_loop_ranges(self):
    # selection simplifies addresses over loop variables, never the RANGEs (whose source is the word chain): no second copy of
    # a loop escapes its END. softmax(0)'s backward has two masked reductions of one input in a loop
    with patch.object(Device.get_class("NULL"), "tile_shape", (16,16)), Context(DEV="NULL"):
      x = Tensor.empty(45).realize()
      (g,) = x.softmax(0).sum().gradient(x)
      asts = [preprocess_logical_sink(c.body) for c in g.schedule_linear().src if c.op is Ops.CALL and c.body.op is Ops.SINK]
    for ast in asts:
      sink, _ = REN.lower_sink(ast)
      for role in sink.src: self.assertEqual(role.ranges, {}, role.body.arg.code.name)

  def test_viz_disassembly(self):
    # VIZ's "View Disassembly" of a lowered kernel: the TRISC code and the stream stubs with their table labelled
    import pathlib, sys
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from test_viz import save_viz
    from tinygrad.codegen import do_to_program
    from tinygrad.helpers import ansistrip
    from tinygrad.uop.ops import KernelInfo
    from tinygrad.viz.serve import get_render
    with save_viz() as viz: do_to_program(kernel(lambda a,b: (a*b).relu(), (256,256), (256,256)).replace(arg=KernelInfo("tt_viz_relu_mul")), REN)
    kern = next(c for c in viz.list_items() if ansistrip(c["name"]) == "tt_viz_relu_mul")
    src = get_render(viz.data, next(s for s in kern["steps"] if s["name"] == "View Disassembly")["query"])["src"]
    self.assertEqual(src.count("KAPI_STREAMS"), 2)
    self.assertIn("stream 2 S_FLAGS (write, arg 0)", src)
    self.assertIn("ELWMUL", src)

if __name__ == "__main__":
  unittest.main()
