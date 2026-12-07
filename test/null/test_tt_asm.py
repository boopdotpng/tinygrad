import unittest, struct
from tinygrad.uop.ops import UOp, Ops
from tinygrad.helpers import Target
from tinygrad.renderer.tt import TTRenderer, pack_program, RET, PROG_HDR
from tinygrad.runtime.autogen.tt import rv32, tensix

class TestTTIsa(unittest.TestCase):
  def test_rv32(self):
    for ins, word in ((rv32.addi(rd=5, rs1=0, imm=1), 0x00100293), (rv32.lw(rd=5, rs1=3, imm=-16), 0xff01a283), (rv32.jalr(rd=0, rs1=5), 0x00028067),
                      (rv32.jal(imm=0x200), 0x2000006f), (rv32.sw(rs1=6, rs2=28, imm=0), 0x01c32023), (rv32.lui(rd=15, imm=0x100), 0x001007b7),
                      (rv32.add(rd=28, rs1=28, rs2=10), 0x00ae0e33), (rv32.bne(rs1=6, rs2=7, imm=-16), 0xfe7318e3),
                      (rv32.mul(rd=1, rs1=2, rs2=3), 0x023100b3)):
      self.assertEqual(ins, word, f"{ins!r} is {ins:#010x}, expected {word:#010x}")

  def test_tensix(self): # the words the worker firmware resets a core with
    for ins, word in ((tensix.ZEROACC(mode=3), 0x10180000), (tensix.SFPENCC(imm=3, mode=10), 0x8a00300a), (tensix.NOP(), 0x02000000),
                      (tensix.SFPLOADI(imm=0xbf80), 0x7100bf80), (tensix.SFPCONFIG(target=tensix.LReg.NEG_ONE), 0x910000b0),
                      (tensix.SEMINIT(max=1, sems=0xff), 0xa31003fc), (tensix.SETRWC(mask=15), 0x3700000f),
                      (tensix.SETADCXY(counters=7, mask=15), 0x51e0000f),
                      (tensix.SETC16(word=3, value=0x1234), 0xb2031234)):
      self.assertEqual(ins, word, f"{ins!r} is {ins:#010x}, expected {word:#010x}")
      self.assertEqual(tensix.decode(word), ins)
      self.assertEqual(tensix.outline(tensix.inline(word)), word)
    self.assertEqual(tensix.inline(0x8a00300a), 0x2800c02a) # a TRISC runs a Tensix instruction from its own stream rotated left by two

  def test_fields(self):
    self.assertEqual((ins:=rv32.bne(rs1=6, rs2=7, imm=-16)).fields(), {"rs1": 6, "rs2": 7, "imm": -16, "opcode": 0x63, "funct3": 1})
    self.assertEqual(repr(ins), "bne(rs1=6, rs2=7, imm=-16)")
    self.assertEqual(repr(tensix.SFPLOADI(lreg=1, imm=3)), "SFPLOADI(lreg=L1, imm=3)")
    for bad in (lambda: rv32.addi(rd=1, rs1=0, imm=2048), lambda: rv32.bne(rs1=0, rs2=0, imm=3), lambda: rv32.add(rd=32), lambda: tensix.NOP(1)):
      with self.assertRaises((ValueError, TypeError)): bad()

class TestTTProgram(unittest.TestCase):
  def test_pack_program(self):
    blob = pack_program({"brisc": b"\x13\0\0\0", "trisc1": b"\x13\0\0\0" * 3}, ctrl_bytes=64)
    self.assertEqual(struct.unpack_from("<6I", blob), (PROG_HDR, 0, 0, PROG_HDR + 16, 0, 64))
    self.assertEqual(blob[PROG_HDR:PROG_HDR + 16], b"\x13\0\0\0" + RET) # the code returns to the firmware
    self.assertEqual(blob[PROG_HDR + 28:PROG_HDR + 40], RET)
    self.assertEqual(len(blob) % 64, 0)
    with self.assertRaises(AssertionError): pack_program({"gpu": b""})
    with self.assertRaises(RuntimeError): pack_program({"brisc": bytes(1 << 20)})

  def test_asm(self):
    insts = [rv32.addi(rd=5, rs1=0, imm=1), "trisc1", tensix.SFPLOADI(imm=0xbf80), rv32.addi(rd=6, rs1=0, imm=2), "brisc", rv32.jalr(rd=0, rs1=1)]
    blob = TTRenderer(Target("TT", arch="p150a")).asm(UOp(Ops.PROGRAM), UOp(Ops.LINEAR, src=tuple(UOp.native(x).call() for x in insts)))
    self.assertEqual(struct.unpack_from("<5I", blob), (PROG_HDR, 0, 0, PROG_HDR + 32, 0))
    self.assertEqual(struct.unpack_from("<2I", blob, PROG_HDR), (0x00100293, 0x00008067))
    self.assertEqual(struct.unpack_from("<2I", blob, PROG_HDR + 32), (tensix.inline(0x7100bf80), 0x00200313))

  def test_rv32_compile_loop_and_kapi(self):
    from tinygrad.dtype import dtypes
    from tinygrad.uop.ops import AxisType
    from tinygrad.renderer.tt.rv32 import RVOps, S0, compile_rv32, _cc
    from tinygrad.runtime.autogen.tt import hw
    # Loop i in range(4): KAPI_DMA(i*512, s0+0, 0x23000, 512, 1, 0, 0)
    r = UOp.range(4, 0, AxisType.LOOP)
    off = r * UOp.cconst(512, dtypes.int32)
    call = UOp.ins(RVOps.CALL_KAPI, (_cc(hw.KAPI_DMA), off, S0, _cc(0x23000), _cc(512), _cc(1), _cc(0), _cc(0)), dtypes.void)
    sink = UOp.sink(call.end(r))
    words = compile_rv32(sink)
    self.assertGreater(len(words), 10)
    # Prologue saves a0 -> s0 (addi x8, x10, 0) and body calls KAPI_DMA (jalr ra, 0x214(x0))
    self.assertEqual(words[0], int(rv32.addi(rd=8, rs1=10, imm=0)))
    self.assertIn(int(rv32.jalr(rd=1, rs1=0, imm=hw.KAPI_DMA)), words)

  def test_sfpu_wide_multiply_and_exp2(self):
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.tt.sfpu import SFPUOps, compile_sfpu_dag
    from tinygrad.renderer.tt.rv32 import _cc
    a,b = (UOp.ins(SFPUOps.LOAD,(_cc(i),),dtypes.int32) for i in (0,8))
    value = (a*b).cast(dtypes.float32).alu(Ops.EXP2)
    words = [w.body.arg.code for w in compile_sfpu_dag(UOp.ins(SFPUOps.STORE,(value,_cc(16)),dtypes.void).sink())]
    self.assertEqual({w.field("mode") for w in words if w.op is tensix.TensixOp.SFPMUL24},{0,1})
    self.assertTrue(any(w.op is tensix.TensixOp.SFPMAD for w in words))

  def test_dst_alloc_half_banked(self):
    from tinygrad.renderer.tt.dst import alloc_dst
    # Two 2-face inputs -> 2-face output (fits in 32-face half -> double_buf=True, reuses dead input slot)
    da = alloc_dst([("a", 2, (), False), ("b", 2, (), False), ("c", 2, ("a", "b"), False)])
    self.assertTrue(da.double_buf)
    self.assertLessEqual(da.peak_slots, 8)
    self.assertEqual(da.slots["c"], 0) # reuses dead input "a"
    # Exceeding 32 faces falls back cleanly to 64-face single-buffered mode
    da2 = alloc_dst([("x", 20, (), True), ("y", 20, (), True), ("z", 2, ("x", "y"), False)])
    self.assertFalse(da2.double_buf)
    self.assertEqual(da2.peak_slots, 80)

  def test_mixed_physical_slots(self):
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.tt.dst import alloc_dst
    formats = dict(a=dtypes.bfloat16, b=dtypes.float32, c=dtypes.float16, d=dtypes.int32)
    items = [("a",1,(),False), ("b",2,(),False), ("c",1,(),False), ("d",1,("a","b","c"),False)]
    layout = alloc_dst(items,formats=formats)
    self.assertFalse(layout.double_buf)
    self.assertEqual([layout.slots[v] for v in "abc"],[0,2,1])
    self.assertEqual([layout.row(v) for v in "abc"],[0,8,8])
    self.assertEqual(layout.peak_slots,6)
    with self.assertRaises(MemoryError): alloc_dst([("a",129,(),False)],formats=formats)

  def test_config_structured_branches_and_nested_loops(self):
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.tt.dst import config, lower_config
    from tinygrad.runtime.autogen.tt import cfg
    field = cfg.UNPACK[0].transpose
    zero, one = config(field(0)), config(field(1))
    a,b = UOp.range(3,0), UOp.range(5,1)
    guard = UOp(Ops.IF,src=(UOp.const(True,dtypes.bool),))
    end_if = UOp(Ops.ENDIF,src=(guard,))
    inner, outer = one.end(b), one.end(a)
    words = lower_config([zero,a,b,zero,guard,one,end_if,inner,outer,zero])
    rmws = [i for i,x in enumerate(words) if x.op is Ops.CALL]
    self.assertEqual([words[i].body.arg.code.field("data") for i in rmws],[0,1,0])
    self.assertEqual(rmws[-1]+1,words.index(inner))
    self.assertLess(words.index(end_if),rmws[-1])

  def test_sfpu_f2i_and_raw_dst(self):
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.tt.sfpu import SFPUOps,compile_sfpu_dag,_cc
    x = UOp.ins(SFPUOps.LOAD,(_cc(0),),dtypes.float32)
    words = [u.body.arg.code for u in compile_sfpu_dag(UOp.ins(SFPUOps.STORE,(x.cast(dtypes.int32),_cc(8)),dtypes.void).sink())]
    self.assertTrue({tensix.TensixOp.SFPEXEXP,tensix.TensixOp.SFPEXMAN,tensix.TensixOp.SFPSHFT} <= {w.op for w in words})
    self.assertFalse(any(w.op is tensix.TensixOp.SFP_STOCH_RND and w.field("mode")==5 for w in words))
    self.assertTrue(all(w.field("format")==tensix.SfpuFormat.INT32 for w in words if w.op in (tensix.TensixOp.SFPLOAD,tensix.TensixOp.SFPSTORE)))

  def test_sfpu_regalloc_loadmacro_and_threefry(self):
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.tt.sfpu import SFPUOps, compile_sfpu_dag, build_sfpu_program, emit_threefry2x32, fix_sfpu_hazards, _cc
    # x + 1.0 stored back in-place -> regalloc + SFPLOADMACRO folds LOAD+ADD+STORE to 1 instruction!
    x = UOp.ins(SFPUOps.LOAD, (_cc(0),), dtypes.float32)
    y = x + UOp.const(1.0, dtypes.float32)
    st = UOp.ins(SFPUOps.STORE, (y, _cc(0)), dtypes.void)
    raw = compile_sfpu_dag(UOp.sink(st))
    setup, body, epi = build_sfpu_program(raw, n_footprints=8)
    self.assertTrue(any(w.body.arg.code.op is tensix.TensixOp.SFPLOADMACRO for w in body))
    self.assertEqual(len(body), 2) # [SFPLOADMACRO, INCRWC(dst=2)]!
    self.assertGreater(len(setup), 0)
    self.assertGreater(epi, 0)
    # THREEFRY2x32: pure 1-cycle simple-unit SFPU ops -> ZERO SFPNOPs inserted by hazard fixer!
    tf: list[UOp] = []
    emit_threefry2x32(tf)
    fixed = fix_sfpu_hazards(tf, is_loop=True)
    self.assertEqual(len(fixed), len(tf))

  def test_sfpu_hazard_and_constant_hoist(self):
    from tinygrad.renderer.tt.isa import ins
    from tinygrad.renderer.tt.sfpu import fix_sfpu_hazards, hoist_sfpu_consts
    mul = ins(tensix.SFPMUL, a=1, b=2, dest=3)
    use = ins(tensix.SFPIADD, src=2, dest=3, mode=4)
    self.assertEqual(fix_sfpu_hazards([mul,use]), [mul,ins(tensix.SFPNOP),use])
    const = ins(tensix.SFPLOADI, lreg=6, imm=0x4000)
    self.assertEqual(hoist_sfpu_consts([const,mul]), ({6:(const,)}, [mul]))

  def test_lower_sink_contract(self):
    from unittest.mock import patch
    from tinygrad import Device, Tensor, Variable, dtypes
    from tinygrad.codegen import do_to_program
    from tinygrad.renderer.tt import Role
    from tinygrad.renderer.tt.rv32 import RVOps
    from tinygrad.uop.ops import AxisType

    captured: list[UOp] = []
    class StubTTRenderer(TTRenderer):
      def lower_logical_sink(self, sink:UOp) -> tuple[UOp, tuple[int, int, int]]:
        captured.append(sink)
        noop = UOp.ins(Role("brisc", 0), (UOp.ins(RVOps.FENCE, (), dtypes.void),), dtypes.void)
        return UOp.sink(noop, arg=sink.arg), (4, 2, 1)

    ren = StubTTRenderer(Target("TT", arch="p150a"))
    with patch.object(Device.get_class("NULL"), "tile_shape", (16, 16)):
      # 1. Odd-shape elementwise (77, 1000)
      a, b = Tensor.empty(77, 1000, device="NULL").realize(), Tensor.empty(77, 1000, device="NULL").realize()
      prg = do_to_program((a + b).schedule_linear().src[0].src[0], ren)
      sink = captured[-1]
      params = [u for u in sink.toposort() if u.op is Ops.PARAM]
      self.assertTrue(all(p.arg.tile is not None for p in params))
      self.assertEqual(sorted(int(u.vmax) + 1 for u in sink.toposort() if u.op is Ops.RANGE), [77, 1000])
      self.assertFalse(any(u.op in (Ops.SPECIAL, Ops.WMMA) for u in sink.toposort()))
      self.assertEqual((prg.arg.global_size, prg.arg.outs, prg.arg.ins), ((4, 2, 1), (0,), (1, 2)))
      self.assertEqual(struct.unpack_from("<I", prg.src[3].arg)[0], PROG_HDR)

      # 2. Odd-shape matmul (77, 300) @ (300, 200): intact Ops.REDUCE, exact logical bounds
      x, w = Tensor.empty(77, 300, device="NULL").realize(), Tensor.empty(300, 200, device="NULL").realize()
      prg = do_to_program((x @ w).schedule_linear().src[0].src[0], ren)
      sink = captured[-1]
      self.assertEqual(sum(1 for u in sink.toposort() if u.op is Ops.REDUCE), 1)
      self.assertEqual(sorted(int(u.vmax) + 1 for u in sink.toposort() if u.op is Ops.RANGE), [77, 200, 300])
      self.assertFalse(any(u.axis_type in (AxisType.UPCAST, AxisType.LOCAL, AxisType.WARP) for u in sink.toposort() if u.op is Ops.RANGE))
      self.assertEqual((prg.arg.outs, prg.arg.ins), ((0,), (1, 2)))

      # 3. Partial slice assign c[:10, :20] = p: loop bounds stay (10, 20) while dest tile keeps view_shape (77, 1000)
      c, p = Tensor.empty(77, 1000, device="NULL").realize(), Tensor.empty(10, 20, device="NULL").realize()
      prg = do_to_program(c[:10, :20].assign(p).schedule_linear().src[0].src[0], ren)
      sink = captured[-1]
      self.assertEqual(sorted(int(u.vmax) + 1 for u in sink.toposort() if u.op is Ops.RANGE), [10, 20])
      dst_p = next(u for u in sink.toposort() if u.op is Ops.PARAM and u.arg.slot == 0)
      self.assertEqual(dst_p.arg.tile.view_shape, (77, 1000))
      self.assertEqual((prg.arg.outs, prg.arg.ins), ((0,), (1,)))

      # 4. In-place RMW x[ids] = 5.0: output buffer slot 0 is also in ins
      buf = Tensor.empty(64, 32, device="NULL").realize()
      ids = Tensor.empty(8, dtype=dtypes.int32, device="NULL").realize()
      buf[ids] = 5.0
      prg = do_to_program(buf.schedule_linear().src[0].src[0], ren)
      self.assertEqual((prg.arg.outs, prg.arg.ins), ((0,), (0, 1)))

      # 5. Symbolic Variable KV-cache slice: variable gets numbered param slot
      cache = Tensor.empty(8, 1024, 64, device="NULL").realize()
      k = Tensor.empty(8, 1, 64, device="NULL").realize()
      pos = Variable("pos", 0, 1023).bind(5)
      prg = do_to_program(cache[:, pos:pos+1, :].assign(k).schedule_linear().src[0].src[0], ren)
      self.assertEqual([p.arg.slot for p in prg.arg.params], [0, 1, 2])
      self.assertEqual((prg.arg.outs, prg.arg.ins), ((0,), (1,)))

if __name__ == "__main__":
  unittest.main()
