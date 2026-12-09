import unittest
from unittest.mock import patch
from tinygrad import Device, Tensor
from tinygrad.codegen import preprocess_logical_sink
from tinygrad.helpers import Context, Target
from tinygrad.renderer.tt import TTRenderer
from tinygrad.renderer.tt.lower import schedule_tiles, stage_tiles
from tinygrad.renderer.tt.ops import ChannelInstruction, TTOps, insert_sync, lower_tile_ops, tile_ins, verify_channels
from tinygrad.uop.ops import AxisType, Ops

class TestTTTileOps(unittest.TestCase):
  def test_full_grid_maps(self):
    ren = TTRenderer(Target("TT",props="workers=138"))
    with patch.object(Device.get_class("NULL"), "tile_shape", (16,16)), Context(DEV="NULL"):
      a,b = (Tensor.empty(2208,16).realize() for _ in range(2))
      for out, op in ((a+b,TTOps.FPU),(a.exp(),TTOps.SFPU)):
        with self.subTest(op=op):
          ast = next(c.body for c in out.schedule_linear().src if c.op is Ops.CALL and c.body.op is Ops.SINK)
          ir = lower_tile_ops(stage_tiles(schedule_tiles(preprocess_logical_sink(ast),ren)))
          self.assertEqual([int(r.vmax)+1 for r in ir.toposort() if r.op is Ops.RANGE and r.axis_type is AxisType.GLOBAL],[138])
          math = [i for x in ir.toposort() if (i:=tile_ins(x)) and i.role == "trisc1"]
          self.assertEqual([i.op for i in math],[op])
          if op is TTOps.FPU: self.assertEqual(math[0].mode,"ELWADD")
          synced = insert_sync(ir)
          events = [x.body.arg.code for x in synced.toposort() if x.op is Ops.CALL and isinstance(x.body.arg.code,ChannelInstruction)]
          self.assertEqual(len(events),16)
          for seed in range(16): verify_channels(synced,4,2,seed)
