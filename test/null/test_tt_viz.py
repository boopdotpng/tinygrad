import unittest, struct, io, contextlib, sys, pathlib
from types import SimpleNamespace
from tinygrad.uop.ops import UOp, Ops, AxisType, KernelInfo
from tinygrad.dtype import dtypes
from tinygrad.helpers import Target, Context, ansistrip
from tinygrad.device import ProfileProgramEvent
from tinygrad.renderer.tt import TTRenderer, TTCompiler, pack_program, PROG_HDR, RET
from tinygrad.renderer.tt import disasm
from tinygrad.runtime.autogen.tt import rv32, tensix, cfg, hw
from tinygrad.runtime.support import tt_counters as ttc

def compile_tt(sink:UOp) -> bytes:
  ren = TTRenderer(Target("TT"))
  return ren.asm(UOp(Ops.PROGRAM), UOp(Ops.LINEAR, src=tuple(ren.linearize(sink))))

def elementwise(fxn, dtype=dtypes.float32, n=256, nin=1):
  r = UOp.range(n, 0, AxisType.UPCAST, dtype=dtypes.int32)
  out, *ins = (UOp.param(i, dtype, n) for i in range(1 + nin))
  return out.index(r).store(fxn(*[x.index(r).load() for x in ins])).end(r).sink()

class TestTTDisasm(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.lib = compile_tt(elementwise(lambda x: (x + 1).exp2()))
    cls.text = disasm.disassemble(cls.lib)

  def test_compiler_hook(self):
    self.assertIsInstance(TTRenderer(Target("TT")).compiler, TTCompiler)
    with contextlib.redirect_stdout(out:=io.StringIO()): TTCompiler().disassemble(self.lib)
    self.assertEqual(out.getvalue().strip(), self.text)

  def test_debug5_prints(self):
    with Context(DEBUG=5), contextlib.redirect_stdout(out:=io.StringIO()): compile_tt(elementwise(lambda x: x + x))
    self.assertIn("# TT program:", out.getvalue())

  def test_header_and_roles(self):
    p = disasm.decode_program(self.lib)
    self.assertEqual(list(p.roles), list(disasm.ROLES))
    offs = struct.unpack_from("<6I", self.lib)
    self.assertEqual(p.ctrl_bytes, offs[5])
    self.assertEqual([o for o, _ in p.roles.values()], list(offs[:5]))
    self.assertIn(f"ctrl_bytes={p.ctrl_bytes}", self.text)
    for role in disasm.ROLES: self.assertIn(f"\n{role}:  # offset", self.text)
    # each role ends with the firmware return, without the padding after it
    for v in p.insns.values(): self.assertEqual(tuple(i.word for i in v[-3:]), disasm.RET_WORDS)
    self.assertEqual(self.text.count("# RET\n") + self.text.endswith("# RET"), 5)

  def test_abi_names(self):
    for reg in ("gp", "tp", "s0", "a0", "zero", "s1"): self.assertRegex(self.text, rf"\b{reg}\b")
    self.assertNotRegex(self.text, r"\bx\d+\b")
    self.assertIn("gp = CTRL_BASE+0x800", self.text)
    self.assertIn("= 0xffe40000 (INSTRN_BUF)", self.text)

  def test_kapi(self):
    for name in ("KAPI_NOC_INIT", "KAPI_DMA", "KAPI_DMA_WAIT"): self.assertRegex(self.text, rf"call {getattr(hw, name):#x} +# {name}\b")

  def test_ctrl_rings_and_mmio(self):
    self.assertRegex(self.text, r"lw \w+, -0x7fc\(gp\) +# ctrl\+0x4 \(ring0\.rd_ptr\)")
    self.assertRegex(self.text, r"sw \w+, -0x800\(gp\) +# ctrl\+0x0 \(ring0\.wr_ptr\)")
    self.assertIn("PC_BUF+4 (drain)", self.text)
    self.assertRegex(self.text, r"# MOP_CFG\[7\] = PACR addr_mod=1, last=1")
    self.assertRegex(self.text, r"sw \w+, 0\(tp\) +# push INSTRN_BUF: SETDMAREG half_reg=8 \| runtime fields from \w+")

  def test_tensix_inline(self):
    p = disasm.decode_program(self.lib)
    self.assertFalse(any(i.kind == "tensix" for r in ("brisc", "ncrisc") for i in p.insns[r]))
    for r in ("trisc0", "trisc1", "trisc2"): self.assertTrue(any(i.kind == "tensix" for i in p.insns[r]))
    self.assertRegex(self.text, r"SEMWAIT stall=SYNC\|UNPACK, sems=SEM_UNP_FREE, cond=STALL_ON_MAX +# stall SYNC\|UNPACK while SEM_UNP_FREE is full")
    self.assertIn("SEMPOST sems=SEM_MATH_PACK", self.text)
    self.assertRegex(self.text, r"STALLWAIT stall=\w+, wait=\w+ +# stall \w+ until \w+")
    self.assertRegex(self.text, r"SFPLOAD (lreg=(L\d), )?format=(\w+)(, addr=(0x\w+|\d))? +# (L\d) <- Dst\[0x\w+\] as \3")
    self.assertRegex(self.text, r"SFPSTORE .*# Dst\[0x\w+\] as INT32 <- L\d")
    self.assertNotIn(".tensix", self.text)

  def test_cfg_fields(self):
    self.assertRegex(self.text, r"RMWCIB0 mask=0xf, word=0x40 +# unpack\[0\]\.in_fmt=FLOAT32")
    self.assertRegex(self.text, r"RMWCIB3 .*# math\.dst_fmt=FLOAT32, math\.fp32_dst_acc=1, math\.sfpu_fp32_acc=1")
    self.assertRegex(self.text, r"WRCFG gpr=\d+, word=0x45 +# pack\.ctx\[0\]\.l1_dest_addr <- gpr\d+")
    self.assertRegex(self.text, r"SETC16 word=0x25, value=0x104 +# pack_addr_mod\[0\]\.ysrc_incr=4, pack_addr_mod\[0\]\.ydst_incr=4")

  def test_labels_and_branches(self):
    p = disasm.decode_program(self.lib)
    targets = {i.target for v in p.insns.values() for i in v if i.target is not None}
    self.assertTrue(targets)
    for t in targets:
      self.assertIn(f"L_{t:04x}:\n", self.text)
      self.assertTrue(any(i.pc == t for v in p.insns.values() for i in v), "a branch lands on an instruction")
    self.assertRegex(self.text, r"bnez \w+, L_[0-9a-f]{4}")
    self.assertRegex(self.text, r"\bj L_[0-9a-f]{4}")

  def test_tensix_cfg_lookup(self):
    up = cfg.UNPACK[0]
    self.assertEqual(disasm.decode_cfg_bits(cfg.C, up.in_fmt.word, cfg.DataFormat.FLOAT16_B << up.in_fmt.shift, up.in_fmt.mask),
                     ["unpack[0].in_fmt=FLOAT16_B"])
    self.assertEqual(disasm.decode_cfg_bits(cfg.T, cfg.THREAD.dst_offset.word, 256, 0xFFFF), ["thread.dst_offset=0x100"])
    rmw = tensix.RMWCIB0(mask=0xF, data=cfg.DataFormat.FLOAT16_B, word=up.out_fmt.word)
    self.assertEqual(disasm.tensix_comment(tensix.decode(rmw)), "unpack[0].out_fmt=FLOAT16_B")
    self.assertEqual(disasm.tensix_comment(tensix.decode(tensix.SETC16(word=cfg.THREAD.dst_offset.word, value=256))), "thread.dst_offset=0x100")
    self.assertEqual(disasm.tensix_comment(tensix.decode(tensix.WRCFG(gpr=3, word=up.base_addr[0].word))), "unpack[0].base_addr[0] <- gpr3")

  def test_semaphores_match_lowering(self):
    from tinygrad.renderer.tt import lower
    self.assertEqual(disasm.SEMAPHORES, {getattr(lower, n): n for n in ("SEM_UNP_FREE", "SEM_MATH_PACK", "SEM_UNP_DONE")})
    self.assertEqual(disasm.MOP_CFG_BASE, lower.MOP_CFG_BASE)
    from tinygrad.renderer.tt import rv32 as rv
    self.assertEqual(disasm.ABI, rv._NAMES)
    self.assertEqual(disasm.GP_BASE, rv.GP_BASE)
    self.assertEqual(struct.pack("<3I", *disasm.RET_WORDS), RET)

  def test_rv32_decode_all(self):
    for name, f in rv32.RV32.items():
      fields = {k: v for k, v in (("rd", 9), ("rs1", 10), ("rs2", 11)) if k in [x.name for x in f.func._fields]}
      w = int(f(**fields))
      self.assertEqual(disasm.rv_decode(w)[0], name, f"{name} {w:#010x}")
    self.assertIsNone(disasm.rv_decode(0))

  def test_pseudo_and_data(self):
    regs = disasm._Consts({})
    show = lambda w: disasm._rv_insn(0x40, int(w), "brisc", regs).text
    self.assertEqual(show(rv32.addi(rd=10, rs1=0, imm=5)), "li a0, 5")
    self.assertEqual(show(rv32.addi(rd=10, rs1=11, imm=0)), "mv a0, a1")
    self.assertEqual(show(rv32.addi()), "nop")
    self.assertEqual(show(rv32.jalr(rd=0, rs1=1)), "ret")
    self.assertEqual(show(rv32.jalr(rd=0, rs1=5)), "jr t0")
    self.assertEqual(show(rv32.beq(rs1=8, rs2=0, imm=-8)), "beqz s0, L_0038")
    self.assertEqual(show(rv32.lw(rd=5, rs1=3, imm=-16)), "lw t0, -0x10(gp)")
    self.assertEqual(disasm._rv_insn(0, 0, "brisc", regs).op, ".word")
    # a lui/addi pair resolves the constant, a zero page load is named
    regs = disasm._Consts({})
    disasm._rv_insn(0, int(rv32.lui(rd=9, imm=0xFFB80)), "trisc2", regs)
    self.assertEqual(disasm._rv_insn(4, int(rv32.sw(rs1=9, rs2=0, imm=8)), "trisc2", regs).comment, "MOP_CFG[2] = 0")
    self.assertEqual(disasm._rv_insn(8, int(rv32.lw(rd=6, rs1=0, imm=hw.CORE_ID)), "brisc", regs).comment, "CORE_ID")
    self.assertEqual(disasm._rv_insn(8, int(rv32.lw(rd=6, rs1=0, imm=hw.GRID_Y)), "brisc", regs).comment, "GRID_Y")

  def test_trisc_constant_push(self):
    # a constant Tensix word pushed through tp decodes
    code = b"".join(struct.pack("<I", int(w)) for w in (*__import__("tinygrad.renderer.tt.rv32", fromlist=["rv_li_words"]).rv_li_words(9,
           tensix.REPLAY(start=0, length=4, record=1)), rv32.lui(rd=4, imm=hw.INSTRN_BUF >> 12), rv32.sw(rs1=4, rs2=9, imm=0)))
    text = disasm.disassemble(pack_program({"trisc1": code}))
    self.assertIn("push INSTRN_BUF: REPLAY length=4, record=1  # record 4 insns at 0", text)

  def test_header_only_brisc(self):
    lib = pack_program({"brisc": struct.pack("<I", int(rv32.addi(rd=5, rs1=0, imm=1)))}, ctrl_bytes=128)
    p = disasm.decode_program(lib)
    self.assertEqual(list(p.roles), ["brisc"])
    self.assertEqual(p.roles["brisc"], (PROG_HDR, 16))
    self.assertEqual(p.ctrl_bytes, 128)
    with self.assertRaises(ValueError): disasm.parse_header(b"\0" * 8)

class TestTTVizAsm(unittest.TestCase):
  def test_viz_asm_structure(self):
    lib = compile_tt(elementwise(lambda x: (x + 1).exp2()))
    ret = disasm.viz_asm(lib)
    p = disasm.decode_program(lib)
    pcs = [i.pc for v in p.insns.values() for i in v]
    self.assertEqual(sorted(int(k) for k in ret["data"]["pc_tokens"]), pcs)
    # the blocks cover every instruction once, each role starts one, and the paths connect blocks
    blocks = ret["data"]["blocks"]
    self.assertEqual(sorted(pc for b in blocks.values() for pc in b), pcs)
    for o, _ in p.roles.values(): self.assertIn(o, blocks)
    for lead, paths in ret["data"]["paths"].items():
      self.assertIn(lead, blocks)
      for tgt, kind in paths.items(): self.assertIn(tgt, blocks); self.assertIn(kind, (0, 1, 2))
    # a loop has a taken back edge
    self.assertTrue(any(tgt <= lead and kind == 0 for lead, paths in ret["data"]["paths"].items() for tgt, kind in paths.items()))
    self.assertEqual(ret["lang"], "python")
    self.assertTrue(ret["src"].startswith("# TT program"))
    labels = {m["label"]: m["value"] for g in ret["metadata"] for m in g}
    self.assertEqual(labels["ctrl_bytes"], p.ctrl_bytes)
    for role, (_, n) in p.roles.items(): self.assertEqual(labels[f"{role} bytes"], n)
    tok = ret["data"]["pc_tokens"][next(i.pc for i in p.insns["brisc"] if i.op == "call")]
    self.assertEqual(tok[0], {"st": "call", "keys": ["call"], "kind": 0})
    self.assertTrue(tok[-1]["st"].startswith("# KAPI_"))

  def test_viz_render_asm_from_trace(self):
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from test_viz import save_viz
    from tinygrad.codegen import do_to_program
    from tinygrad.viz.serve import get_render
    with save_viz() as viz:
      prg = do_to_program(elementwise(lambda x: (x + 1).exp2(), n=64).replace(arg=KernelInfo("tt_viz_exp2")), TTRenderer(Target("TT")))
    kern = next(c for c in viz.list_items() if ansistrip(c["name"]) == "tt_viz_exp2")
    step = next(s for s in kern["steps"] if s["name"] == "View Disassembly")
    ret = get_render(viz.data, step["query"])
    self.assertEqual(ret["src"], disasm.viz_asm(prg.src[3].arg)["src"])
    self.assertIn("blocks", ret["data"])
    self.assertTrue(any(m["label"] == "ctrl_bytes" for g in ret["metadata"] for m in g))

def synthetic_pmc(n_cores=3, kern=7, us=10.0, name="E_4_16") -> ttc.ProfileTTPMCEvent:
  cores = tuple(ttc.launch_cores(n_cores, 10))
  cycles = tuple(1000 + 10 * i for i in range(n_cores))
  ev = {k: tuple((500 if k == "math" else 100 if k.startswith("wait_sem") else 0) for _ in cores) for k in ttc.EVENTS}
  noc = {k: (tuple(4 for _ in cores), tuple(0 for _ in cores)) for k in ttc.NIU_MST | ttc.NIU_SLV}
  dram = {k: (tuple(8 if k == "slv_rd_words" else 2 if k == "slv_rd_reqs" else 0 for _ in range(3)), (0, 0, 0)) for k in ttc.NIU_SLV}
  return ttc.ProfileTTPMCEvent("TT", kern, 0, name, us, 1350.0, cores, cycles, ev, noc, dram)

class TestTTCounters(unittest.TestCase):
  def test_launch_cores(self):
    # 1D launches fill columns of 10 rows, skipping NoC columns 8 and 9; the last column is partial
    self.assertEqual(ttc.launch_cores(3, 10), [(1, 2), (1, 3), (1, 4)])
    cores = ttc.launch_cores(128, 10)
    self.assertEqual(len(cores), 128)
    self.assertEqual(sorted({x for x, _ in cores}), [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15])
    self.assertEqual(sum(x == 15 for x, _ in cores), 8)
    self.assertEqual(ttc.launch_cores(8, 4), [(1, 2), (1, 3), (1, 4), (1, 5), (2, 2), (2, 3), (2, 4), (2, 5)])

  def test_niu_delta(self):
    a = {"slv_rd_words": [[0xFFFFFFF0, 5], [1, 1]], "rd_words": [[1, 2], [3, 4]]}
    b = {"slv_rd_words": [[0x30, 100], [2, 2]], "rd_words": [[2, 2], [3, 9]]}
    d = ttc.niu_delta(a, b, host_reads=20)
    self.assertEqual(d["slv_rd_words"], ((0x40 - 20, 75), (1, 1))) # wraps, and the host's NoC0 reads come off
    self.assertEqual(d["rd_words"], ((1, 0), (0, 5)))

  def test_summary(self):
    e = synthetic_pmc()
    s = dict(ttc.summary(e))
    self.assertEqual(s["Cores"], 3)
    self.assertEqual(s["Core window cycles"], "1010 (min 1000, max 1020)")
    self.assertEqual(s["DRAM read"], "24 flits (1.54 KB) in 6 reqs (4.0 flits/req)")
    self.assertTrue(s["DRAM bandwidth"].startswith(f"{24 * 64 / 10e-6 / 1e9:.1f} GB/s"))
    self.assertTrue(s["Math busy"].startswith("49.5%"))
    for k in ("Wait srca_valid", "Wait sem_t0", "Wait sem_t1", "Wait sem_t2", "Wait semfull_t0", "Wait unpack_idle_t0", "Wait pack_idle_t2",
              "Unpack busy", "Pack busy", "L1 port risc", "NoC worker read", "NoC worker write", "NoC L1 served"): self.assertIn(k, s)
    self.assertTrue(s["Wait sem_t1"].startswith("9.9%"))
    text = ttc.format_event(e)
    self.assertTrue(text.startswith("E_4_16: 10.00 us (13500 cycles @ 1350 MHz) on 3 cores"))
    for part in ("dram", "busy", "waits", "l1", "noc"): self.assertRegex(text, rf"\n  {part} ")

  def test_unpack_pmc_and_endpoints(self):
    from tinygrad.viz.serve import unpack_pmc, load_tt_counters, get_render, VizData
    from tinygrad.uop.ops import RewriteTrace
    e1, e2 = synthetic_pmc(us=10.0), synthetic_pmc(us=20.0)
    t = unpack_pmc(e1)
    self.assertEqual(t["cols"], ["Name", "Value"])
    names = [r[0] for r in t["rows"]]
    self.assertEqual(names[:2], ["Cores", "Core window cycles"])
    math_row = next(r for r in t["rows"] if r[0] == "math")
    self.assertEqual(math_row[1], 1500)
    self.assertEqual(math_row[2]["cols"], ["X", "Y", "window", "value", "% window"])
    self.assertEqual(math_row[2]["rows"][0], [1, 2, 1000, 500, "50.0%"])
    # the profile loader: All Counters, then a table per launch named after the program
    data = VizData(RewriteTrace([], [], {}))
    load_tt_counters(data, [ProfileProgramEvent("TT", "E_4_16", b"", 7, b"\x07" + bytes(31)), e1, e2])
    self.assertEqual([c["name"] for c in data.ctxs], ["All Counters", "PMC E_4_16", "PMC E_4_16 n2"])
    allp = get_render(data, data.ctxs[0]["steps"][0]["query"])
    self.assertEqual(allp["cols"][:4], ["Kernel", "Duration", "Cores", "Core window cycles"])
    self.assertNotIn("math", allp["cols"]) # the per event rows stay in the per launch table
    self.assertEqual([r[:2] for r in allp["rows"]], [("E_4_16", 10.0), ("E_4_16", 20.0)])
    self.assertEqual(get_render(data, data.ctxs[2]["steps"][0]["query"])["rows"], unpack_pmc(e2)["rows"])
    load_tt_counters(empty:=VizData(RewriteTrace([], [], {})), [ProfileProgramEvent("TT", "x", b"", 1)])
    self.assertEqual(empty.ctxs, [])

  def test_cli_pmc(self):
    import pickle, tempfile, os
    from tinygrad.viz import cli
    from tinygrad.device import ProfileDeviceEvent, ProfileGraphEvent, ProfileGraphEntry
    import decimal
    key = b"\x07" + bytes(31)
    prof = [ProfileDeviceEvent("TT"), ProfileProgramEvent("TT", "E_4_16", b"", 7, key),
            ProfileGraphEvent([ProfileGraphEntry("TT", "E_4_16", 0, 1, key)], [decimal.Decimal(100), decimal.Decimal(110)]), synthetic_pmc()]
    with tempfile.TemporaryDirectory() as d:
      with open(path:=os.path.join(d, "profile.pkl"), "wb") as f: pickle.dump(prof, f)
      args = cli.get_arg_parser().parse_args(["--paths", path, os.path.join(d, "missing.pkl"), "--list"])
      with contextlib.redirect_stdout(out:=io.StringIO()): cli.main(args)
      self.assertIn("E_4_16 PMC", ansistrip(out.getvalue()).splitlines())
      args = cli.get_arg_parser().parse_args(["--paths", path, os.path.join(d, "missing.pkl"), "-s", "E_4_16 PMC"])
      with contextlib.redirect_stdout(out:=io.StringIO()): cli.main(args)
      lines = out.getvalue().splitlines()
      self.assertIn("Cores 3", lines)
      self.assertIn("math 1500", lines)
      self.assertFalse(any(l.startswith("X=") for l in lines)) # per core rows need DEBUG=3

class FakeCard:
  # the L1 and registers a KMDIface reads, by (core, address)
  def __init__(self, mem:dict): self.mem, self.sel = mem, {}
  def read32(self, core, addr):
    from tinygrad.runtime.ops_tt import DBG_RD_DATA
    if addr == DBG_RD_DATA: return self.mem.get((core, "dbg", self.sel.get(core)), 0)
    return self.mem.get((core, addr), 0)
  def write32(self, core, addr, val):
    from tinygrad.runtime.ops_tt import DBG_BUS_CNTL
    if addr == DBG_BUS_CNTL: self.sel[core] = val & 0xFFFF

class TestTTDiagnostics(unittest.TestCase):
  def setUp(self):
    from tinygrad.runtime.ops_tt import KMDIface, CP_RING, WPTR, RPTR, READY, CTRL_BASE, STEP_EPOCH, RISC_PC_SIG, PCBUF_SIG
    cp, dma, w0, w1, w2 = (16, 10), (16, 11), (1, 2), (1, 3), (2, 2)
    mem = {(cp, WPTR): 5, (cp, RPTR): 3, (cp, READY): 1, (dma, READY): 1, (cp, CP_RING + 4 * 8 * 4): 0xc80, (cp, CP_RING + 4 * 8 * 4 + 4): 0x10000000,
           (cp, CP_RING + 4 * 8 * 4 + 8): 192}
    for w in (w0, w1, w2): mem[(w, STEP_EPOCH)] = 0x6
    mem[(w0, CTRL_BASE)], mem[(w0, CTRL_BASE + 4)] = 0x400, 0x200
    mem[(w0, "dbg", 2 * RISC_PC_SIG["trisc1"] + 1)] = 0x2000 + 0x254 - 64
    mem[(w0, "dbg", PCBUF_SIG["trisc2"])] = 0x0100
    for w in (w0, w1, w2): mem[(w, "dbg", 2 * RISC_PC_SIG["brisc"] + 1)] = 0x470
    card = FakeCard(mem)
    self.iface = SimpleNamespace(cp=cp, dma=dma, workers=[w0, w1, w2], card="p150a", cols=14, banks=8, read32=card.read32, write32=card.write32)
    self.iface.debug_bus = lambda core, sig: KMDIface.debug_bus(self.iface, core, sig)
    self.state = KMDIface.state(self.iface)

  def test_state(self):
    q = self.state["queues"]["CP"]
    self.assertEqual((q["wptr"], q["rptr"], q["entry"]), (5, 3, (0x10000000_00000c80, 192)))
    self.assertIsNone(self.state["queues"]["DMA"]["entry"])
    w = self.state["workers"][(1, 2)]
    self.assertEqual(w["pcs"]["trisc1"], 0x2214)
    self.assertEqual(w["pcbuf"]["trisc2"], (1, 0))
    self.assertEqual(w["ctrl"][:2], [0x400, 0x200])

  def test_format(self):
    from tinygrad.runtime.ops_tt import format_state, where_pc
    self.assertEqual(where_pc(0x470), "fw+0x470")
    self.assertEqual(where_pc(0x2214), "slot0 prog+0x0254") # the offset DEBUG=5 and VIZ print
    self.assertEqual(where_pc(0x12000), "slot1 prog+0x0040")
    text = format_state(self.state)
    self.assertIn("CP  core (16, 10): wptr 5 rptr 3 ready 1 work_done 0  2 command buffers pending, on cmdbuf 0x1000000000000c80 (192 bytes)", text)
    self.assertIn("DMA core (16, 11): wptr 0 rptr 0 ready 1  idle", text)
    self.assertIn("3 workers in 2 states:", text)
    self.assertRegex(text, r"1 x \[\(1, 2\)\] epoch 0x6 \(3 launches, slot 0\)")
    self.assertRegex(text, r"2 x \[\(1, 3\), \(2, 2\)\]")
    self.assertIn("trisc1 slot0 prog+0x0254", text)
    self.assertIn("pc buffer waiting trisc2: 1 SEMPOST 0 SEMGET", text)
    self.assertIn("ctrl ring0.wr=0x400 ring0.rd=0x200", text)

  def test_hang_report(self):
    from tinygrad.runtime.ops_tt import TTDevice, KMDIface, format_state
    self.iface.dump_state = lambda workers=None: format_state(KMDIface.state(self.iface, workers))
    dev = SimpleNamespace(device="TT", iface=self.iface, wait_timeout_ms=30000.0)
    with self.assertRaises(RuntimeError) as cm: TTDevice.on_device_hang(dev)
    msg = str(cm.exception)
    self.assertTrue(msg.startswith("TT hang detected: the queues did not finish in 30000 ms\nTT state: p150a"))
    self.assertIn("2 command buffers pending", msg)

if __name__ == "__main__":
  unittest.main()
