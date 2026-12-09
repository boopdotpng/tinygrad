import unittest
from unittest.mock import patch
from tinygrad import Device, Tensor
from tinygrad.codegen import preprocess_logical_sink
from tinygrad.helpers import Context, Target
from tinygrad.renderer.tt import TTRenderer
from tinygrad.renderer.tt.lower import schedule_tiles, stage_tiles
from tinygrad.renderer.tt.ops import ChannelInstruction, TTOps, insert_sync, lower_tile_ops, role_programs, tile_ins, verify_channels
from tinygrad.renderer.tt.isel import select_roles
from tinygrad.uop.ops import AxisType, Ops

REN = TTRenderer(Target("TT", props="workers=138"))

def kernel(f, *shapes):
  with patch.object(Device.get_class("NULL"), "tile_shape", (16,16)), Context(DEV="NULL"):
    ins = [Tensor.empty(*s).realize() for s in shapes]
    return preprocess_logical_sink(next(c.body for c in f(*ins).schedule_linear().src if c.op is Ops.CALL and c.body.op is Ops.SINK))

def lower(ast): return insert_sync(lower_tile_ops(stage_tiles(schedule_tiles(ast, REN))))
def grid(sink): return [int(r.vmax)+1 for r in sink.toposort() if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL]

class TestTTTileOps(unittest.TestCase):
  def test_full_grid_maps(self):
    for f, op in ((lambda a,b: a+b, TTOps.FPU), (lambda a,b: a.exp(), TTOps.SFPU)):
      with self.subTest(op=op):
        synced = lower(kernel(f, (2208,16), (2208,16)))
        self.assertEqual(grid(synced), [138])
        math = [i for x in synced.toposort() if (i:=tile_ins(x)) and i.role == "trisc1"]
        self.assertEqual([i.op for i in math], [op])
        events = [x.body.arg.code for x in synced.toposort() if x.op is Ops.CALL and isinstance(x.body.arg.code, ChannelInstruction)]
        self.assertEqual(len(events), 16)  # 4 channels, wait+signal on each side
        for seed in range(16): verify_channels(synced, 4, 2, seed)
        progs, _, cores = select_roles(synced)
        self.assertEqual(cores, 138)
        self.assertEqual(set(progs), {"brisc", "ncrisc", "trisc0", "trisc1", "trisc2"})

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
        reads = [x for x in synced.toposort() if (i:=tile_ins(x)) and i.op is TTOps.READ]
        gate = reads[0].src_without_body[2]
        for c in range(138):
          for i in range(loops[0]):
            per_core[c] += int(gate.substitute({core:core.const_like(c), loop:loop.const_like(i)}).simplify().arg)
        self.assertEqual(sum(per_core), tiles)
        self.assertLessEqual(max(per_core)-min(per_core), 1)
        for seed in range(8): verify_channels(synced, 3, 2, seed)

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

if __name__ == "__main__":
  unittest.main()
