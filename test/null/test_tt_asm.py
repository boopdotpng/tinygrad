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

  def test_loop_carried_accumulator(self):
    from tinygrad.dtype import AddrSpace, dtypes
    from tinygrad.renderer.tt import ROLES
    from tinygrad.renderer.tt.lower import stage_kernel
    from tinygrad.uop.ops import AxisType
    r = UOp.range(5,0,AxisType.LOOP,dtype=dtypes.int32)
    for dt in (dtypes.float32,dtypes.int32):
      with self.subTest(dt=dt):
        inp,out = UOp.param(0,dt,5),UOp.param(1,dt,1)
        acc = UOp.placeholder((1,),dt,0,AddrSpace.REG)
        init = acc.index(0).store(UOp.const(0,dt))
        update = acc.after(init,r).index(0)
        end = update.store(update.load()+inp.index(r).load()).end(r)
        sink = out.index(0).store(acc.after(end).index(0).load()).sink()
        roles,_ = stage_kernel(sink)
        self.assertEqual(set(roles),set(ROLES) if dt is dtypes.float32 else {"brisc"})
        if dt is dtypes.float32:
          stores = [u for u in roles["trisc1"].toposort() if u.op is Ops.CALL and getattr(u.body.arg.code,"op",None) is tensix.TensixOp.SFPSTORE]
          self.assertTrue(any(not u.ranges for u in stores))
          self.assertTrue(any(u.ranges and u.body.arg.code.field("addr")==stores[0].body.arg.code.field("addr") for u in stores))
        ren = TTRenderer(Target("TT"))
        ren.asm(UOp(Ops.PROGRAM),UOp(Ops.LINEAR,src=tuple(ren.linearize(sink))))

  def test_nested_accumulator_and_horizontal_axis(self):
    from tinygrad.dtype import AddrSpace, dtypes
    from tinygrad.renderer.tt.lower import stage_kernel
    from tinygrad.uop.ops import AxisType
    out,inp = (UOp.param(i,dtypes.float32,n) for i,n in enumerate((1,6)))
    a = UOp.range(2,0,AxisType.LOOP,dtype=dtypes.int32)
    b = UOp.range(3,1,AxisType.UPCAST,dtype=dtypes.int32)
    total,part = (UOp.placeholder((1,),dtypes.float32,i,AddrSpace.REG) for i in range(2))
    zero = UOp.const(0,dtypes.float32)
    outer_init = total.index(0).store(zero)
    inner_init = part.after(a).index(0).store(zero)
    update = part.after(inner_init,a,b).index(0)
    inner_end = update.store(update.load()+inp.index(a*3+b).load()).end(b)
    outer = total.after(outer_init,a).index(0)
    outer_end = outer.store(outer.load()+part.after(inner_end).index(0).load()).end(a)
    sink = out.index(0).store(total.after(outer_end).index(0).load()).sink()
    math = stage_kernel(sink)[0]["trisc1"]
    writes = [(len(u.ranges),u.body.arg.code.field("addr")) for u in math.toposort()
              if u.op is Ops.CALL and getattr(u.body.arg.code,"op",None) is tensix.TensixOp.SFPSTORE]
    outer_slot,inner_slot = writes[0][1],writes[1][1]
    self.assertNotEqual(outer_slot,inner_slot)
    self.assertEqual(writes[:4],[(0,outer_slot),(1,inner_slot),(2,inner_slot),(1,outer_slot)])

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

  def test_tile_ir_native_half_and_hoisted_config(self):
    import itertools
    from tinygrad.dtype import AddrSpace,dtypes
    from tinygrad.renderer.tt.dst import ByteRings
    from tinygrad.renderer.tt.lower import TTOps,plan_tiles,tile_graph,project,select_role
    from tinygrad.renderer.tt.rv32 import RVOps,RV32Renderer
    from tinygrad.runtime.autogen.tt import hw
    from tinygrad.uop.ops import AxisType
    for dt,fmt in [(dtypes.float16,tensix.SfpuFormat.FP16),(dtypes.bfloat16,tensix.SfpuFormat.BF16)]:
      tile,lane = UOp.range(48,0,AxisType.LOOP,dtype=dtypes.int32),UOp.range(256,1,AxisType.UPCAST,dtype=dtypes.int32)
      idx = tile*256+lane
      p,q = (UOp.param(i,dt,48*256) for i in range(2))
      st = p.index(idx).store(q.index(idx).load().alu(Ops.NEG))
      layout = plan_tiles(st,ByteRings(),itertools.count(9000))
      graph = tile_graph(layout)
      stages = {u.body.arg.code:u for u in graph.toposort() if u.op is Ops.CALL and isinstance(u.body.arg.code,TTOps)}
      self.assertEqual(set(stages),{TTOps.DMA_LOAD,TTOps.UNPACK_DST,TTOps.SFPU_EXEC,TTOps.PACK,TTOps.DMA_STORE})
      self.assertIs(stages[TTOps.DMA_LOAD].src_without_body[0].addrspace,AddrSpace.LOCAL)
      self.assertIs(stages[TTOps.UNPACK_DST].src_without_body[0].addrspace,AddrSpace.REG)
      _, body, _ = layout.sfpu_program(layout.sfpu_store)
      body_words = [w.body.arg.code for w in body]
      self.assertLessEqual(len(body_words), 8)
      self.assertTrue(any(w.op is tensix.TensixOp.SFPLOAD and w.field("format")==fmt for w in body_words))
      self.assertTrue(any(w.op is tensix.TensixOp.SFP_STOCH_RND and w.field("b")==9 for w in body_words))
      self.assertTrue(any(w.op is tensix.TensixOp.SFPSTORE and w.field("format")==fmt for w in body_words))
      rv = RV32Renderer(Target("TT"))
      def stream(role): return rv.lower_role(select_role(role,project(graph,layout,role,None),layout),False)
      br = stream("brisc")
      self.assertEqual(sum(w.body.arg.code is RVOps.CALL_KAPI and w.src_without_body[0].src[0].arg==hw.KAPI_DMA for w in br),1)
      unpack = [w.body.arg.code for w in stream("trisc0")]
      self.assertTrue(any(getattr(w,"op",None) is tensix.TensixOp.UNPACR for w in unpack))
      loop = unpack.index(RVOps.LABEL)
      rmws = [i for i,w in enumerate(unpack) if getattr(getattr(w,"op",None),"name","").startswith("RMWCIB")]
      self.assertLess(max(rmws),loop)

  def test_broadcast_dma_precedes_splat_and_bulk_dma_retirement(self):
    import itertools
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.tt.dst import ByteRings
    from tinygrad.renderer.tt.lower import TTOps,plan_tiles,project,tile_graph,select_role
    from tinygrad.renderer.tt.rv32 import RVOps,_imm_val
    from tinygrad.runtime.autogen.tt import hw
    from tinygrad.uop.ops import AxisType
    lane = UOp.range(256,1,AxisType.UPCAST,dtype=dtypes.int32)
    q = UOp.param(1,dtypes.float32,1)
    for batches in (2,13):
      outer = UOp.range(batches,0,AxisType.LOOP,dtype=dtypes.int32)
      p = UOp.param(0,dtypes.float32,batches*256)
      st = p.index(outer*256+lane).store(q.index(UOp.cconst(0,dtypes.int32)).load())
      layout = plan_tiles(st,ByteRings(),itertools.count(9000))
      graph = tile_graph(layout)
      br = project(graph,layout,"brisc",None)
      calls = [u for u in br.toposort() if u.op is Ops.CALL]
      self.assertIn(TTOps.DMA_BCAST,[u.body.arg.code for u in calls])
      waits = [u.src_without_body[0].src[1] for u in calls if u.body.arg.code is TTOps.DMA_READ_WAIT]
      constants = [_imm_val(w) for w in waits if not w.ranges]
      self.assertEqual(constants,[0,1] if batches==2 else [10,11,12])
      if batches==13:
        ring_index = next(w for w in waits if w.ranges)
        r, = ring_index.ranges
        self.assertEqual(_imm_val(ring_index.substitute({r:r.const_like(3)}).simplify()),0)
      selected = select_role("brisc",br,layout)
      dma, = [u for u in selected.toposort() if u.op is Ops.CALL and u.body.arg.code is RVOps.CALL_KAPI
              and _imm_val(u.src_without_body[0])==hw.KAPI_DMA]
      splat, = [u for u in selected.toposort() if u.op is Ops.CALL and u.body.arg.code is RVOps.SW]
      self.assertTrue(set(dma.ranges)<set(splat.ranges))

  def test_project_guard_to_each_role(self):
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.tt import ROLES,Role
    from tinygrad.renderer.tt.rv32 import RVOps
    from tinygrad.uop.ops import AxisType
    lane = UOp.range(256,0,AxisType.UPCAST,dtype=dtypes.int32)
    p,q = (UOp.param(i,dtypes.float32,256) for i in range(2))
    for enabled in (False,True):
      guard = UOp(Ops.IF,src=(UOp.const(enabled,dtypes.bool),))
      store = p.index(lane).store(q.index(lane).load()+1)
      graph = UOp(Ops.ENDIF,src=(guard,store.after(guard).end(lane))).sink()
      ren = TTRenderer(Target("TT"))
      stream = ren.linearize(graph)
      self.assertEqual(sum(isinstance(u.body.arg.code,Role) for u in stream),len(ROLES))
      self.assertEqual(sum(u.body.arg.code is RVOps.BEQ for u in stream),len(ROLES))
      ren.asm(UOp(Ops.PROGRAM),UOp(Ops.LINEAR,src=tuple(stream)))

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

  def test_staging_and_role_sync(self):
    from tinygrad.dtype import AddrSpace, dtypes
    from tinygrad.renderer.tt import ROLES, Role
    from tinygrad.renderer.tt.lower import stage_kernel, SEM_MATH_PACK, SEM_UNP_FREE
    from tinygrad.uop.ops import AxisType
    r = UOp.range(256, 0, AxisType.UPCAST, dtype=dtypes.int32)
    p, q = (UOp.param(i, dtypes.float32, 256) for i in range(2))
    sink = p.index(r).store(q.index(r).load() + 1).end(r).sink()
    roles, ctrl = stage_kernel(sink)
    self.assertEqual(set(roles), set(ROLES))
    self.assertEqual(ctrl, 64)
    self.assertTrue(any(u.op is Ops.BUFFER and u.addrspace is AddrSpace.LOCAL for u in roles["brisc"].toposort()))
    self.assertTrue(any(getattr(u.body.arg.code, "op", None) is tensix.TensixOp.SEMGET and
                        u.body.arg.code.field("sems") == (1 << SEM_MATH_PACK | 1 << SEM_UNP_FREE)
                        for u in roles["trisc2"].toposort() if u.op is Ops.CALL))
    ren = TTRenderer(Target("TT"))
    stream = ren.linearize(sink)
    self.assertEqual([u.body.arg.code.name for u in stream if isinstance(u.body.arg.code, Role)], list(ROLES))
    self.assertTrue(all(u.op is Ops.CALL and u.body.op is Ops.NATIVE for u in stream))

  def test_async_dma_ids(self):
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.tt.lower import stage_kernel
    from tinygrad.renderer.tt.rv32 import RVOps, _imm_val
    from tinygrad.runtime.autogen.tt import hw
    from tinygrad.uop.ops import AxisType
    x,y = (UOp.special(n,f"gidx{i}").cast(dtypes.int32) for i,n in enumerate((8,4)))
    outer = UOp.range(11,2,AxisType.LOOP,dtype=dtypes.int32)
    lane = UOp.range(256,3,AxisType.UPCAST,dtype=dtypes.int32)
    idx = outer*256+lane
    out,a,b,c = (UOp.param(i,dtypes.float32,32*11*256) for i in range(4))
    dst = (x*4+y)*(11*256)+idx
    st = out.index(dst).store(a.index(x*(11*256)+idx).load()+b.index(y*(11*256)+idx).load()+c.index(dst).load())
    roles,_ = stage_kernel(st.end(lane).end(outer).sink())
    def args(role,entry):
      return [u.src_without_body[1:] for u in roles[role].toposort() if u.op is Ops.CALL and u.body.arg.code is RVOps.CALL_KAPI
              and _imm_val(u.src_without_body[0]) == entry]
    for role in ("brisc","ncrisc"):
      tids = {dma[4] for dma in args(role,hw.KAPI_DMA)}
      tid, = tids
      r, = tid.ranges
      self.assertEqual([_imm_val(tid.substitute({r:r.const_like(i)}).simplify()) for i in range(9)], [4,5,6,7,4,5,6,7,4])
      waits = [arg[0].simplify() for arg in args(role,hw.KAPI_DMA_WAIT)]
      self.assertTrue(all(w.vmin >= 4 and w.vmax <= 7 for w in waits))
      if role == "ncrisc": self.assertEqual({_imm_val(w) for w in waits if not w.ranges},{4,5,6,7})

  def test_contiguous_dma_batch(self):
    import itertools
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.tt.dst import ByteRings
    from tinygrad.renderer.tt.lower import plan_tiles
    from tinygrad.uop.ops import AxisType
    tile, lane = UOp.range(8, 0, AxisType.LOOP, dtype=dtypes.int32), UOp.range(256, 1, AxisType.UPCAST, dtype=dtypes.int32)
    idx = tile * 256 + lane
    out, inp = (UOp.param(i, dtypes.float32, 2048) for i in range(2))
    st = out.index(idx).store(inp.index(idx).load() + 1)
    plan = plan_tiles(st, ByteRings(), itertools.count(10))
    self.assertEqual((plan.batch, plan.total_batches, plan.out_ring.slot_bytes), (4, 2, 4096))
    self.assertEqual(next(iter(plan.in_rings.values())).slot_bytes, 4096)
    # Shift-lowered power-of-two bases (gidx0 << 11) + (tile << 8) must still prove 64B alignment and batch=4!
    gidx = UOp(Ops.SPECIAL, src=(UOp.cconst(128, dtypes.int32),), arg="gidx0")
    shl_idx = (gidx << UOp.cconst(11, dtypes.int32)) + (tile << UOp.cconst(8, dtypes.int32)) + lane
    out2, inp2 = (UOp.param(i, dtypes.float32, 128 * 2048) for i in range(2))
    plan2 = plan_tiles(out2.index(shl_idx).store(inp2.index(shl_idx).load() + 1), ByteRings(), itertools.count(20))
    self.assertEqual((plan2.out_acc.strided_rows, plan2.batch), (1, 4))
    self.assertEqual(next(iter(plan2.in_accs.values())).strided_rows, 1)

  def test_integer_only_subword_dma(self):
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.tt.rv32 import RVOps
    from tinygrad.uop.ops import AxisType
    r = UOp.range(16, 0, AxisType.UPCAST, dtype=dtypes.int32)
    p, q = (UOp.param(i, dtypes.int16, 16) for i in range(2))
    sink = p.index(r).store(q.index(r).load() * 3).end(r).sink()
    ren = TTRenderer(Target("TT"))
    lin = UOp(Ops.LINEAR, src=tuple(ren.linearize(sink)))
    self.assertTrue({RVOps.LH, RVOps.SH, RVOps.MUL}.issubset({u.body.arg.code for u in lin.src}))
    self.assertEqual(struct.unpack_from("<6I", ren.asm(UOp(Ops.PROGRAM), lin)), (PROG_HDR, 0, 0, 0, 0, 0))

  def test_sfpu_hazard_and_constant_hoist(self):
    from tinygrad.renderer.tt.isa import ins
    from tinygrad.renderer.tt.sfpu import fix_sfpu_hazards, hoist_sfpu_consts
    mul = ins(tensix.SFPMUL, a=1, b=2, dest=3)
    use = ins(tensix.SFPIADD, src=2, dest=3, mode=4)
    self.assertEqual(fix_sfpu_hazards([mul,use]), [mul,ins(tensix.SFPNOP),use])
    const = ins(tensix.SFPLOADI, lreg=6, imm=0x4000)
    self.assertEqual(hoist_sfpu_consts([const,mul]), ({6:(const,)}, [mul]))

if __name__ == "__main__":
  unittest.main()
