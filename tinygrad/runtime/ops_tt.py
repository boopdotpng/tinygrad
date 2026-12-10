from __future__ import annotations
import functools, os, mmap, struct, time, errno, pathlib, gc
from dataclasses import replace
from tinygrad.codegen.hcq2 import HWQueue, to_name, patch, pack_args, make_program, unwrap_view, get_time_ms
from tinygrad.uop.ops import UOp, Ops, UPat, PatternMatcher, KernelInfo, uopfunc
from tinygrad.device import BufferStorage, BufferSpec, Buffer, Allocator, Compiled, Device, host_of
from tinygrad.dtype import dtypes
from tinygrad.helpers import round_up, getenv, fetch, pluralize, unwrap, PROFILE, VIZ, DEBUG, colored
from tinygrad.renderer.tt import TTRenderer, MAX_ARGS
from tinygrad.renderer.tt.conv import tt_lower_call
from tinygrad.runtime.autogen.tt import rv32
from tinygrad.runtime.support.memory import MMIOInterface, TLSFAllocator
from tinygrad.runtime.support.system import FileIOInterface, filter_visible_devices
from tinygrad.codegen.hcq2 import get_call_kernel_args
from tinygrad.runtime.support.tt_counters import TTCounters, ProfileTTPMCEvent, launch_cores, niu_delta, format_event
from tinygrad.runtime.support.tt_counters import HOST_READS_WORKER, HOST_READS_DRAM

# the firmware is blackhole-py's tinybh/fw (the TT lowering calls its kernel API at KAPI_BASE, so kernels need exactly this build), one
# image per DRAM bank count (7: p100a, 8: p150) and, for the workers, Tensix column count. hw.h there has the L1 layout of every core.
# By default the images are built from the blackhole-py checkout next to this repo (its tinybh/fw sources, cached by tinybh's own
# build hash), so a firmware change there is what the next run uses. TT_FW overrides it with a blackhole-py checkout, a local
# directory of .bin files, or a release URL (checked against FW_SHA256).
FW = getenv("TT_FW", str(pathlib.Path(__file__).resolve().parents[3] / "blackhole-py"))
FW_SHA256 = {"dma_brisc_b7": "603cb1e641da2fdeec2531c0bd932202797ac28c0864d93dc854dfa73356fb0f",
             "dma_ncrisc_b7": "d54e43caae471f0be31db29444310e97e0622260c668395cc15607a5cf1b01c2",
             "cp_b7": "a88014955abd37079bf29220b615177bc48057484dba3ee5785558f425ecc497",
             "worker_c12_b7": "c7bcdf0d603270b17648d0c9d4ce4fb99201354c61de72e1f7bea00a4180c59f",
             "worker_c14_b7": "87bc915adfaa00d1a105182634b63c6d0bfeddd7db6cb1c54c8dd0da509758cb",
             "dma_brisc_b8": "f663b5f4b57ba9bf1b9c39997e687b87cb020c8b611ef459337844530b9bcc8b",
             "dma_ncrisc_b8": "086e3a20eac110b13ea9ea66b6f9a4bc9c657261ab8eb990a6e1cfe814844a10",
             "cp_b8": "5faf01a5328ee1d553fe0ec4d9fc45bf3424f79e2bc5da0e3356ab5d92e0394e",
             "worker_c12_b8": "cc37537e970e7f07ac34ab64ef9c237e8b1329aed23c5059ddd9539759fe09ca",
             "worker_c14_b8": "06da5acbe85109a5fddc8083750a5fe910d9fad117bf7c37b89e1509bf1f6bc5"}

@functools.cache
def _fw_builder():
  """blackhole-py's firmware build module (tinybh/fw), imported from the checkout at FW."""
  import importlib.util
  spec = importlib.util.spec_from_file_location("tinybh_fw", pathlib.Path(FW, "tinybh", "fw", "__init__.py"))
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod

def firmware(name:str) -> bytes:
  if pathlib.Path(FW, "tinybh", "fw").is_dir():
    fw, (kind, *rest) = _fw_builder(), name.split("_")
    banks = int(rest[-1][1:])
    if kind == "worker": return fw.worker_image(int(rest[0][1:]), banks)
    if kind == "cp": return fw.cp_image(banks)
    if kind == "dma": return fw.dma_images(banks)[("brisc", "ncrisc").index(rest[0])]
    raise ValueError(f"unknown TT firmware image {name}")
  if not FW.startswith(("http://", "https://")): return pathlib.Path(FW, f"{name}.bin").read_bytes()
  return fetch(f"{FW}/{name}.bin", subdir="fw", sha256=FW_SHA256[name]).read_bytes()

# tt-kmd, ioctl.h
PIN_PAGES, LOCK_CTL, UNPIN_PAGES, ALLOCATE_TLB, CONFIGURE_TLB, SET_POWER_STATE = 7, 8, 10, 11, 13, 15
TLB_SIZE = 2 << 20
BANKS = {"p100a": 7, "p150a": 8, "p150b": 8} # the dram banks of a card

# a core is (x, y) in translated NoC coordinates, a rect of them (x0, y0, x1, y1)
ARC, TELEMETRY_DATA, TELEMETRY_PTR, TAG_AICLK, TAG_TENSIX_COLS = (8, 0), 0x80030430, 0x80030434, 14, 34
SOFT_RESET, RESET_ALL, RESET_BRISC, RESET_HOLD = 0xffb121b0, 0x47800, 1 << 11, 0x180bf
# worker L1: its firmware from WORKER_FW_BASE behind a jump at 0 and the DRAM port table, the kernels' ring control from CTRL_BASE
WORK_READY, WORKER_FW_BASE, DRAM_PORTS, CTRL_BASE = 0x34, 0x200, 0x1c8, 0x8000
DRAM_PORT_COORDS = (913, 849, 785, 977, 1041, 1105, 1169, 1233, 1297, 1361, 1425, 1489, 914, 850, 786, 1106, 1042, 978, 1298, 1234, 1170, 1490,
                    1426, 1362)
# queue core L1 (CP and DMA core): the state block the host zeroes (doorbell WPTR, RPTR after it, READY), the firmware, the ring
STATE, STATE_SIZE, WPTR, READY, CP_RING, DMA_RING = 0x80, 0x100, 0x80, 0xa0, 0x5000, 0x9000
CP_BASE, DMA_BRISC_BASE, DMA_NCRISC_BASE = 0x200, 0x200, 0x4000
CP_KERNELS = 0x18000 # the CP launches a program from its L1, here
RING_DEPTH, RING_ENTRY = 64, 8 # in dwords: the address of a cmdbuf, its bytes

PKT_SIZE, PKT_EXEC, PKT_WAIT, PKT_SIGNAL, PKT_TIMESTAMP, PKT_COPY = 64, 1, 3, 4, 5, 7
EXEC_PROFILE = 1 << 1 # the workers zero and start their Tensix perf counters before the launch, and stop them after it
EXEC_FETCH = 1 << 2 # the CP reads the program from memory into its L1 at the packet's address first
MAX_COPY, GRID_ROWS = 1 << 30, 10

# dram is one address space of pages striped over the banks: bit 63, log2 of the page size from bit 56, the offset
DRAM, DRAM_PAGE, DRAM_BANK_SIZE = 1 << 63 | 12 << 56, 4096, 0xff000000
ARENA = 32 << 20 # of pinned host memory

# hardware counters (runtime/support/tt_counters.py): with PROFILE, each launch is bracketed by the Tensix perf counters and read back
# after it. The host reads them, so a profiled call runs in a batch of its own and the device synchronizes after it.
# no TT kernel runs for long: a launch that makes no progress for this long is a hang (TT_TIMEOUT_MS)
TT_TIMEOUT_MS = getenv("TT_TIMEOUT_MS", 2000)
TT_PMC = getenv("TT_PMC", int(abs(VIZ.value) >= 2 or PROFILE.value >= 2))
PMC_LAUNCHES:dict[bytes, tuple[int, int]] = {} # program key -> (workers, rows per column) of its launch, when it is encoded

# hang diagnostics: the RISC debug bus (RISCV_DEBUG_REG_DBG_BUS_CNTL_REG/DBG_RD_DATA) signals of tt-exalens' blackhole map
DBG_BUS_CNTL, DBG_RD_DATA = 0xFFB12054, 0xFFB1205C
RISC_PC_SIG = {"brisc": 5, "ncrisc": 12, "trisc0": 6, "trisc1": 7, "trisc2": 8} # daisy 7, rd_sel 1, signal 2k+1, 30 bits
PCBUF_SIG = {"trisc0": 19, "trisc1": 21, "trisc2": 23} # daisy 7, rd_sel 1: SEMPOSTs [15:8] and SEMGETs [7:0] waiting in the PC buffer
WORKER_FW_END, CODE_SLOT, CODE_SLOT_BYTES, PROG_HDR_BYTES, STEP_EPOCH, NCRISC_GO = 0x4000, 0x4000, 0x2000, 64, 0x38, 0x30
CP_WORK_DONE, RPTR = 0x40, 0x84

def worker_rects(cols:int) -> list[tuple[int, int, int, int]]: # columns 8 and 9 aren't Tensix (a write to a rect passes over them),
  return [(1, 2, cols + 1, 11), (cols + 2, 2, cols + 2, 9)]         # the top two cores of the last column are the CP and the DMA

@uopfunc
def tt_submit(cmdbuf:UOp, addr:UOp, ring:UOp, ptrs:UOp, put:UOp) -> UOp: # ptrs is [wptr, rptr], put the host's copy of wptr
  ring, ptrs = (b.replace(arg=replace(b.arg, volatile=True)) for b in (ring, ptrs)) # mmio: each store is a write to the device
  seq = put.index(0).load() + 1
  # wait for a free ring entry
  loop = UOp.range(UOp(Ops.NOOP).after(start:=get_time_ms(seq)), next(UOp.unique_num), dtype=dtypes.void)
  rptr = ptrs.after(seq, loop).index(1).load()
  free = rptr.backedge(loop, (seq.cast(dtypes.uint32) - rptr > RING_DEPTH) & (get_time_ms(rptr) - start < TT_TIMEOUT_MS))
  at = (seq % RING_DEPTH).cast(dtypes.int) * RING_ENTRY
  entry = [ring.after(cmdbuf, free).index(at + i).store(w) for i, w in enumerate((addr.cast(dtypes.uint32), (addr >> 32).cast(dtypes.uint32),
                                                                                  UOp.const(cmdbuf.max_numel(), dtypes.uint32)))]
  bell = ptrs.after(*entry).index(0).store(seq.cast(dtypes.uint32))
  return put.after(bell).index(0).store(seq).sink()

class TTQueue(HWQueue): # the CP and the DMA core take the same 64 byte packets, the CP executes and the DMA core copies
  def pkt(self, *words:UOp|int): self.blob += bytes(-self.q(*words) % PKT_SIZE)

  def wait(self, signal:UOp, value:UOp, eq:bool=False): self.pkt(PKT_WAIT, int(eq), signal.getaddr(self.devs), value.cast(dtypes.uint64))
  def signal(self, signal:UOp, value:UOp): self.pkt(PKT_SIGNAL, 0, signal.getaddr(self.devs), value.cast(dtypes.uint64))
  def timestamp(self, signal:UOp): # a slot is [signal][timestamp]: the DMA core stamps 8 bytes after the address, the CP at it (fw cp.c)
    addr = signal.getaddr(self.devs)
    self.pkt(PKT_TIMESTAMP, 0, addr + UOp.const(8, dtypes.uint64) if self.queue.startswith("COMPUTE") else addr)

  def copy(self, dst:UOp, src:UOp, sz:int):
    # HCQ gives whole-tensor copies their logical size. The last physical tile may contain both padding and live data.
    if sz == src.max_numel()*src.dtype.itemsize and src.storage_nbytes() == dst.storage_nbytes(): sz = src.storage_nbytes()
    for off in range(0, sz, MAX_COPY):
      self.pkt(PKT_COPY, 0, *(a + UOp.const(off, dtypes.uint64) if off else a for a in (dst.getaddr(self.devs), src.getaddr(self.devs))),
               min(sz - off, MAX_COPY))

  def exec(self, call:UOp, prg:UOp):
    if len(args:=get_call_kernel_args(call, prg, self.devs)) > MAX_ARGS: raise RuntimeError(f"a TT program takes {MAX_ARGS} args, got {len(args)}")
    kernargs = UOp(Ops.LINEAR, src=tuple(pack_args([(8 * i, a) for i, a in enumerate(args)], 8 * MAX_ARGS)), arg="kernargs")
    (gx, gy, gz), _ = prg.arg.launch_dims(call)
    assert gz == 1 and isinstance(gx, int) and isinstance(gy, int) and gy <= GRID_ROWS, f"unsupported TT launch dims {(gx, gy, gz)}"
    lib = patch(make_program(prg, len(image:=prg.src[3].arg), self.devs[0]), [], image)
    # the CP fetches the program into its L1, and the first gx*gy workers (gy rows/col, or GRID_ROWS for 1D) run it
    if TT_PMC and PROFILE: PMC_LAUNCHES[prg.key] = (gx * gy, GRID_ROWS if gy == 1 else gy)
    flags = EXEC_FETCH | (EXEC_PROFILE if TT_PMC and PROFILE else 0)
    self.pkt(PKT_EXEC, flags, CP_KERNELS, len(image), kernargs.getaddr(self.devs), (gx * gy) << 8 | (GRID_ROWS if gy == 1 else gy),
             8 * MAX_ARGS, lib.getaddr(self.devs))

  def submit(self, cmdbuf:UOp) -> UOp:
    base, off = unwrap_view(cmdbuf)
    bufs = [UOp.extern((n,), dt, host_of(self.devs[0]), to_name(self.devs[0], name, self.queue))
            for name, n, dt in (("ring", RING_DEPTH * RING_ENTRY, dtypes.uint32), ("ptrs", 2, dtypes.uint32), ("put", 1, dtypes.uint64))]
    return tt_submit(cmdbuf, base.getaddr(self.devs) + off, *bufs)

Compiled.pm_encode += PatternMatcher([
  (UPat.sink(arg=KernelInfo("tt_compute_submit")).call(UPat()).after(allow_any_len=True, name="s"), lambda s: TTQueue(s).encode()),
  (UPat.sink(arg=KernelInfo("tt_copy_submit")).call(UPat()).after(allow_any_len=True, name="s"), lambda s: TTQueue(s).encode()),
])

class TTAllocator(Allocator['TTDevice']):
  def __init__(self, dev:TTDevice):
    super().__init__(dev)
    # a dram buffer is whole stripes of a page per bank
    self.dram = TLSFAllocator(dev.iface.banks * DRAM_BANK_SIZE, block_size=dev.iface.banks * DRAM_PAGE)
    # tt-kmd maps 16 pinned ranges of host memory at most, so the small host buffers share one
    self.arena, self.heap = dev.iface.alloc_host(ARENA), TLSFAllocator(ARENA, block_size=64)

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    # the cpu can't see dram: what it accesses is pinned host memory, which the device reaches over pcie
    if not (options.host or options.cpu_access): return BufferStorage(DRAM | self.dram.alloc(round_up(size, self.dram.block_size)))
    if size > ARENA // 8: return self.dev.iface.alloc_host(size)
    return BufferStorage(self.arena.buf + (off:=self.heap.alloc(round_up(size, 64))), off, unwrap(self.arena.host).view(off, size))

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize()
    if storage.meta is None: self.dram.free(storage.buf ^ DRAM)
    elif isinstance(storage.meta, int): self.heap.free(storage.meta)
    else: self.dev.iface.free_host(*storage.meta)

  def _map(self, buf:Buffer) -> BufferStorage:
    if (host:=buf.get_storage().host) is None or host.addr % mmap.PAGESIZE: raise RuntimeError(f"{buf.device} memory is not page aligned host memory")
    region = (host.addr, round_up(buf.nbytes, mmap.PAGESIZE))
    try: return BufferStorage(self.dev.iface.pin(*region), region)
    except OSError as e:
      if e.errno != errno.ENOSPC: raise
      gc.collect()
      buf.allocator.free_cache() # the freed buffers it keeps for reuse stay pinned
      return BufferStorage(self.dev.iface.pin(*region), region)
  def _unmap(self, mapping:BufferStorage): self.dev.iface.unpin(*mapping.meta)
  def _offset(self, buf:int, size:int, offset:int) -> int: return buf + offset

class KMDIface:
  def __init__(self, dev, dev_id):
    cards = filter_visible_devices(sorted(int(x) for x in FileIOInterface("/dev/tenstorrent").listdir() if x.isdigit()), "TT")
    if dev_id >= (count:=len(cards)): raise RuntimeError(f"TT:{dev_id} does not exist ({pluralize('device', count)} available)")
    sysfs = f"/sys/class/tenstorrent/tenstorrent!{cards[dev_id]}"
    if not FileIOInterface.exists(iommu:=f"{sysfs}/device/iommu_group/type") or not FileIOInterface(iommu).read().startswith("DMA"):
      raise RuntimeError("TT pins host memory through the IOMMU, enable it")
    if (card:=FileIOInterface(f"{sysfs}/tt_card_type").read().strip()) not in BANKS: raise RuntimeError(f"unsupported TT card {card}")
    self.dev, self.count, self.card, self.banks = dev, count, card, BANKS[card]

    self.fd = FileIOInterface(f"/dev/tenstorrent/{cards[dev_id]}", os.O_RDWR | os.O_CLOEXEC | os.O_APPEND) # O_APPEND: we set the power state
    if not self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 0, 20, 0)[-1]: raise RuntimeError(f"TT:{dev_id} is in use by another process") # chip in use
    self.set_power(True)
    (self.tlb, self.win), self.target = self.window(), None
    self.cols = (self.telemetry(TAG_TENSIX_COLS) & 0x3fff).bit_count()
    self.boot()

  def ioctl(self, nr:int, fmt:str, *args:int) -> tuple[int, ...]:
    self.fd.ioctl(0xfa00 | nr, data:=bytearray(struct.pack("<" + fmt, *args)))
    return struct.unpack("<" + fmt, data)
  def set_power(self, on:bool): self.ioctl(SET_POWER_STATE, "IIBBH28x", 40, 0, 0, 15, 7 if on else 0)
  def pin(self, va:int, size:int) -> int: return self.ioctl(PIN_PAGES, "IIQQQQ", 16, 2, va, size, 0, 0)[-1] # as noc dma, the noc address
  def unpin(self, va:int, size:int): self.ioctl(UNPIN_PAGES, "QQQ", va, size, 0)

  def alloc_host(self, size:int) -> BufferStorage:
    va = FileIOInterface.anon_mmap(0, size:=round_up(size, mmap.PAGESIZE), mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, 0)
    return BufferStorage(self.pin(va, size), (va, size), MMIOInterface(va, size))
  def free_host(self, va:int, size:int):
    self.unpin(va, size)
    FileIOInterface.munmap(va, size)

  # a tlb window is 2MB of a core's address space, or written to every core of a rect

  def window(self, core:tuple[int, ...]|None=None) -> tuple[int, MMIOInterface]:
    _, _, tlb, _, offset, _, _ = self.ioctl(ALLOCATE_TLB, "QQIIQQQ", TLB_SIZE, 0, 0, 0, 0, 0, 0)
    if core is not None: self.configure(tlb, core, 0)
    return tlb, MMIOInterface(self.fd.mmap(0, TLB_SIZE, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, offset), TLB_SIZE)
  def configure(self, tlb:int, core:tuple[int, ...], addr:int):
    x0, y0, x1, y1 = core * (4 // len(core))
    self.ioctl(CONFIGURE_TLB, "IIQ4HBBB21x", tlb, 0, addr, x1, y1, x0, y0, 0, len(core) == 4, 1)

  def at(self, core:tuple[int, ...], addr:int, fmt='B') -> MMIOInterface: # the scratch window, from addr
    if self.target != (target:=(core, addr & -TLB_SIZE)): self.configure(self.tlb, *target)
    self.target = target
    return self.win.view(addr % TLB_SIZE, fmt=fmt)
  def read32(self, core:tuple[int, ...], addr:int) -> int: return self.at(core, addr, 'I')[0]
  def write32(self, core:tuple[int, ...], addr:int, val:int): self.at(core, addr, 'I')[0] = val

  def telemetry(self, tag:int) -> int:
    table, data = self.read32(ARC, TELEMETRY_PTR), self.read32(ARC, TELEMETRY_DATA)
    for entry in (self.read32(ARC, table + 8 + 4 * i) for i in range(self.read32(ARC, table + 4))):
      if entry & 0xffff == tag: return self.read32(ARC, data + 4 * (entry >> 16))
    raise RuntimeError(f"the ARC has no telemetry tag {tag}")

  def boot(self):
    right = self.cols + 2
    self.cp, self.dma, rects = (right, 10), (right, 11), worker_rects(self.cols)
    self.workers = [(x, y) for x in range(1, right + 1) if x not in (8, 9) for y in range(2, 12) if (x, y) not in (self.cp, self.dma)]
    b = self.banks
    self.reset()
    # the DMA core runs its BRISC and NCRISC images, the CP one, each behind a jump at 0
    queues = ((self.dma, ((DMA_BRISC_BASE, f"dma_brisc_b{b}"), (DMA_NCRISC_BASE, f"dma_ncrisc_b{b}"))), (self.cp, ((CP_BASE, f"cp_b{b}"),)))
    for core, images in queues:
      self.at(core, STATE)[:STATE_SIZE] = bytes(STATE_SIZE)
      for base, name in images:
        image = firmware(name)
        self.at(core, base)[:len(image)] = image
      self.write32(core, 0, rv32.jal(imm=images[0][0]))
      self.write32(core, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
      self.wait_for(core, READY)
    worker = bytearray(WORKER_FW_BASE)
    struct.pack_into("<I", worker, 0, rv32.jal(imm=WORKER_FW_BASE))
    struct.pack_into(f"<{len(DRAM_PORT_COORDS)}H", worker, DRAM_PORTS, *DRAM_PORT_COORDS)
    worker += firmware(f"worker_c{self.cols}_b{b}")
    for r in rects:
      self.at(r, 0)[:len(worker)] = worker
      self.at(r, CTRL_BASE)[:4096] = bytes(4096) # the kernels' ring control, which the firmware zeroes after each kernel
    for r in rects: self.write32(r, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
    for w in self.workers: self.wait_for(w, WORK_READY)

  def wait_for(self, core:tuple[int, int], addr:int, timeout:float=5.0):
    st = time.perf_counter()
    while self.read32(core, addr) != 1:
      if time.perf_counter() - st > timeout:
        raise RuntimeError(f"TT core {core} did not boot\n" + format_state(self.state(workers=[core] if core in self.workers else [])))

  # ** diagnostics: what the queues and the workers are doing, for a hang

  def debug_bus(self, core:tuple[int, int], sig:int, daisy:int=7, rd_sel:int=1) -> int:
    self.write32(core, DBG_BUS_CNTL, 1 << 29 | rd_sel << 25 | daisy << 16 | sig)
    return self.read32(core, DBG_RD_DATA)

  def state(self, workers:list[tuple[int, int]]|None=None, ctrl_words:int=16) -> dict:
    queues = {}
    for name, core, ring in (("CP", self.cp, CP_RING), ("DMA", self.dma, DMA_RING)):
      wptr, rptr, ready = self.read32(core, WPTR), self.read32(core, RPTR), self.read32(core, READY)
      # the command buffer it is on: the ring entry after the last one it retired
      at = ring + ((rptr + 1) % RING_DEPTH) * RING_ENTRY * 4
      entry = (self.read32(core, at) | self.read32(core, at + 4) << 32, self.read32(core, at + 8)) if wptr != rptr else None
      queues[name] = {"core": core, "wptr": wptr, "rptr": rptr, "ready": ready, "entry": entry,
                      **({"work_done": self.read32(core, CP_WORK_DONE)} if name == "CP" else {})}
    ws = {}
    for w in self.workers if workers is None else workers:
      pcs = {r: self.debug_bus(w, 2 * k + 1) & 0x3FFFFFFF for r, k in RISC_PC_SIG.items()}
      pcbuf = {r: ((v:=self.debug_bus(w, k)) >> 8 & 0xFF, v & 0xFF) for r, k in PCBUF_SIG.items()}
      ws[w] = {"epoch": self.read32(w, STEP_EPOCH), "ncrisc_go": self.read32(w, NCRISC_GO), "ready": self.read32(w, WORK_READY),
               "pcs": pcs, "pcbuf": pcbuf, "ctrl": [self.read32(w, CTRL_BASE + 4 * i) for i in range(ctrl_words)]}
    return {"device": f"{self.card} ({self.cols} Tensix columns, {self.banks} DRAM banks)", "queues": queues, "workers": ws}

  def dump_state(self, workers:list[tuple[int, int]]|None=None) -> str: return format_state(self.state(workers))

  def reset(self): self.write32((1, 2, self.cols + 2, 11), SOFT_RESET, RESET_ALL | RESET_HOLD) # every risc held, the Tensix sources too

  def device_fini(self):
    self.reset()
    self.set_power(False)

def where_pc(pc:int) -> str:
  # a worker pc: in the firmware, or in a code slot at the program offset the disassembler (DEBUG=5, VIZ) shows
  if pc < WORKER_FW_END: return f"fw+{pc:#x}"
  if CODE_SLOT <= pc < CODE_SLOT + 2 * CODE_SLOT_BYTES:
    slot, off = divmod(pc - CODE_SLOT, CODE_SLOT_BYTES)
    return f"slot{slot} prog+{off + PROG_HDR_BYTES:#06x}"
  return f"{pc:#x}"

def format_state(st:dict) -> str:
  lines = [f"TT state: {st['device']}"]
  for name, q in st["queues"].items():
    busy = f"{(q['wptr'] - q['rptr']) & 0xFFFFFFFF} command buffers pending" if q["wptr"] != q["rptr"] else "idle"
    lines.append(f"  {name:<3} core {q['core']}: wptr {q['wptr']} rptr {q['rptr']} ready {q['ready']}" +
                 (f" work_done {q['work_done']}" if "work_done" in q else "") + f"  {busy}" +
                 (f", on cmdbuf {q['entry'][0]:#x} ({q['entry'][1]} bytes)" if q["entry"] else ""))
  # workers in the same state print once
  groups:dict[tuple, list] = {}
  for core, w in st["workers"].items():
    pcs = tuple((r, "fw" if pc < WORKER_FW_END else where_pc(pc)) for r, pc in w["pcs"].items()) # firmware pcs vary while it polls
    key = (w["epoch"], w["ncrisc_go"], w["ready"], pcs,
           tuple(sorted(w["pcbuf"].items())), tuple(w["ctrl"]))
    groups.setdefault(key, []).append((core, w))
  if groups: lines.append(f"  {len(st['workers'])} workers in {len(groups)} states:")
  for (epoch, go, ready, _, _, ctrl), members in sorted(groups.items(), key=lambda kv: len(kv[1])):
    core, w = members[0]
    cores = ", ".join(str(c) for c, _ in members[:6]) + (f" +{len(members) - 6}" if len(members) > 6 else "")
    lines.append(f"    {len(members):3d} x [{cores}] epoch {epoch:#x} ({epoch >> 1} launches, slot {epoch & 1}) ncrisc_go {go:#x} ready {ready}")
    lines.append("        pc " + "  ".join(f"{r} {where_pc(pc)}" for r, pc in w["pcs"].items()))
    if any(p or g for p, g in w["pcbuf"].values()):
      lines.append("        pc buffer waiting " + "  ".join(f"{r}: {p} SEMPOST {g} SEMGET" for r, (p, g) in w["pcbuf"].items() if p or g))
    # the CB counters (renderer/tt/isel.allocate): 16 words each, the full count at +0 and the freed count at +32 bytes
    cb = lambda i, v: f"cb{i // 16}.{['full', 'freed'][i % 16 // 8]}={v:#x}" if i % 8 == 0 else f"+{4 * i:#x}={v:#x}"
    if any(ctrl): lines.append("        ctrl " + " ".join(cb(i, v) for i, v in enumerate(ctrl) if v))
  return "\n".join(lines)

class TTDevice(Compiled):
  renderers = [TTRenderer]
  ifaces = [KMDIface]
  tile_shape = (16, 16)
  lower_call = staticmethod(tt_lower_call) # tagged conv CALLs -> im2col/col2im + matmul (renderer/tt/conv.py)
  wait_timeout_ms = float(TT_TIMEOUT_MS)
  prof_sync_calls = bool(TT_PMC and PROFILE) # the counters are read on the host, after each call (codegen/hcq2.py sched_batches)

  def __init__(self, device:str=""):
    self.iface = self._select_iface(device)
    props = {"cols": self.iface.cols, "banks": self.iface.banks, "workers": len(self.iface.workers)}
    super().__init__(device, TTAllocator(self), None, arch=self.iface.card, props=props)
    self.timestamp_divider = float(self.iface.telemetry(TAG_AICLK)) # the wall clock ticks at aiclk, in MHz

    # a queue is a ring and its pointers in the L1 of the core that runs it, with the host's copy of the write pointer
    for queue, core, ring in (("COMPUTE:0", self.iface.cp, CP_RING), ("COPY:0", self.iface.dma, DMA_RING)):
      l1 = self.iface.window(core)[1]
      Compiled.link_bufs |= {to_name(device, name, queue): Buffer(self.host, n, options=BufferSpec(external_ptr=l1.addr + off), preallocate=True)
                             for name, off, n in (("ring", ring, RING_DEPTH * RING_ENTRY * 4), ("ptrs", WPTR, 8))}
      Compiled.link_bufs |= {to_name(device, "put", queue): Buffer(self.host, 8, initial_value=bytes(8))}

    self.pmc:TTCounters|None = None
    if TT_PMC and PROFILE:
      ports = [(c & 63, c >> 6) for c in DRAM_PORT_COORDS[:3 * self.iface.banks]]
      (pmc:=TTCounters(self.iface, ports)).setup(self.iface.workers)
      self.pmc, self.pmc_base, self.pmc_runs = pmc, pmc.niu_snapshot(self.iface.workers), 0
    elif TT_PMC and DEBUG >= 1: print(colored("TT_PMC needs PROFILE=1 (or VIZ=1): the counters are read per profiled launch", "yellow"))

  def collect_prof(self):
    # ARC may still be ramping from idle when the device is opened. Sample the operating clock after execution.
    if self.prof_ents: self.timestamp_divider = float(self.iface.telemetry(TAG_AICLK))
    if self.pmc is not None: self._collect_pmc()
    super().collect_prof()

  def _collect_pmc(self):
    pmc, workers = unwrap(self.pmc), self.iface.workers
    after = pmc.niu_snapshot(workers)
    # a profiled call runs in a batch of its own: its counters are the ones the workers stopped last
    if (ents:=[(buf, e) for (buf, _), e in self.prof_ents.items() if e.profile_key in PMC_LAUNCHES]):
      buf, e = ents[-1]
      cores = launch_cores(*PMC_LAUNCHES[unwrap(e.profile_key)])
      idx = [workers.index(c) for c in cores]
      noc = niu_delta(self.pmc_base[0], after[0], HOST_READS_WORKER)
      cycles, ev = pmc.read_tensix(cores)
      ts = buf.host.view(fmt='Q')
      # the CP stamps the compute queue before and after the launch; when they are empty, the longest core window is the launch time
      us = max(0, ts[e.en_id] - ts[e.st_id]) / self.timestamp_divider
      self.pmc_runs += 1
      ev = ProfileTTPMCEvent(self.device, int.from_bytes(unwrap(e.profile_key)[:8], "little"), self.pmc_runs - 1,
                             str(getattr(e.name, "display_name", e.name)), us or max(cycles, default=0) / self.timestamp_divider,
                             self.timestamp_divider, tuple(cores), tuple(cycles), {k: tuple(v) for k, v in ev.items()},
                             {k: tuple(tuple(n[i] for i in idx) for n in v) for k, v in noc.items()},
                             niu_delta(self.pmc_base[1], after[1], HOST_READS_DRAM), us_from_window=not us)
      Compiled.profile_events.append(ev)
      if DEBUG >= 2: print(format_event(ev))
      after = pmc.niu_snapshot(workers) # the reads of the Tensix banks are NoC traffic too
    self.pmc_base = after

  def _at_profile_finalize(self):
    # the clock calibration reads the timestamps of its own launches after they run: no synchronize between them
    self.prof_sync_calls = False
    try: super()._at_profile_finalize()
    finally: self.prof_sync_calls = type(self).prof_sync_calls

  def dump_state(self, workers:list[tuple[int, int]]|None=None) -> str:
    print(st:=self.iface.dump_state(workers))
    return st

  def recover(self):
    # reboot every core so the next launch starts clean: boot zeroes the queues' state (WPTR/RPTR), so the host's write
    # pointers restart at 0 and the timeline counts the lost batches as done
    self.iface.boot()
    for queue in ("COMPUTE:0", "COPY:0"): Compiled.link_bufs[to_name(self.device, "put", queue)].host.view(fmt='Q')[0] = 0
    for tl in (x.timeline.host.view(fmt='Q') for x in (self, Device[self.host])): tl[0] = tl[1] # the host waits on this device too

  def on_device_hang(self):
    try: st = self.iface.dump_state()
    except Exception as e: st = f"(reading the state failed: {e})"
    msg = f"{self.device} hang detected: the queues did not finish in {self.wait_timeout_ms:.0f} ms\n{st}"
    try: self.recover()
    except Exception as e: msg += f"\nrecovery failed: {e!r}"
    raise RuntimeError(msg)
