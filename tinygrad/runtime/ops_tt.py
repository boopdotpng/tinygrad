from __future__ import annotations
import os, mmap, struct, time, errno, pathlib
from dataclasses import replace
from tinygrad.codegen.hcq2 import HWQueue, to_name, patch, pack_args, make_program, unwrap_view, get_time_ms
from tinygrad.uop.ops import UOp, Ops, UPat, PatternMatcher, KernelInfo, uopfunc
from tinygrad.device import BufferStorage, BufferSpec, Buffer, Allocator, Compiled, host_of
from tinygrad.dtype import dtypes
from tinygrad.helpers import round_up, getenv, fetch, pluralize, unwrap, FUSE_MATMUL_INPUTS
from tinygrad.renderer.tt import TTRenderer, MAX_ARGS, isa
from tinygrad.renderer.tt.layout import default_layout
from tinygrad.renderer.tt.schedule import tt_linear_pass
from tinygrad.runtime.support.memory import MMIOInterface, TLSFAllocator
from tinygrad.runtime.support.system import FileIOInterface, filter_visible_devices
from tinygrad.codegen.hcq2 import get_call_kernel_args

# the firmware is blackhole-py's tinybh/fw (the TT lowering calls its kernel API at KAPI_BASE, so kernels need exactly this build), one
# image per DRAM bank count (7: p100a, 8: p150) and, for the workers, Tensix column count. hw.h there has the L1 layout of every core.
# TT_FW is a URL or a local directory of the .bin files.
FW = getenv("TT_FW", "https://github.com/boopdotpng/blackhole-py/releases/download/hcq3-v1")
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

def firmware(name:str) -> bytes:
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
WORK_READY, WORKER_FW_BASE, DRAM_PORTS, CTRL_BASE = 0x34, 0x200, 0x1c8, 0x22000
DRAM_PORT_COORDS = (913, 849, 785, 977, 1041, 1105, 1169, 1233, 1297, 1361, 1425, 1489, 914, 850, 786, 1106, 1042, 978, 1298, 1234, 1170, 1490,
                    1426, 1362)
# queue core L1 (CP and DMA core): the state block the host zeroes (doorbell WPTR, RPTR after it, READY), the firmware, the ring
STATE, STATE_SIZE, WPTR, READY, CP_RING, DMA_RING = 0x80, 0x100, 0x80, 0xa0, 0x5000, 0x9000
CP_BASE, DMA_BRISC_BASE, DMA_NCRISC_BASE = 0x200, 0x200, 0x4000
CP_KERNELS = 0x18000 # the CP launches a program from its L1, here
RING_DEPTH, RING_ENTRY = 64, 8 # in dwords: the address of a cmdbuf, its bytes

PKT_SIZE, PKT_EXEC, PKT_WAIT, PKT_SIGNAL, PKT_TIMESTAMP, PKT_COPY = 64, 1, 3, 4, 5, 7
EXEC_FETCH = 1 << 2 # the CP reads the program from memory into its L1 at the packet's address first
MAX_COPY, GRID_ROWS = 1 << 30, 10

# dram is one address space of pages striped over the banks: bit 63, log2 of the page size from bit 56, the offset
DRAM, DRAM_PAGE, DRAM_BANK_SIZE = 1 << 63 | 12 << 56, 4096, 0xff000000
ARENA = 32 << 20 # of pinned host memory

def worker_rects(cols:int) -> list[tuple[int, int, int, int]]: # columns 8 and 9 aren't Tensix (a write to a rect passes over them),
  return [(1, 2, cols + 1, 11), (cols + 2, 2, cols + 2, 9)]         # the top two cores of the last column are the CP and the DMA

@uopfunc
def tt_submit(cmdbuf:UOp, addr:UOp, ring:UOp, ptrs:UOp, put:UOp) -> UOp: # ptrs is [wptr, rptr], put the host's copy of wptr
  ring, ptrs = (b.replace(arg=replace(b.arg, volatile=True)) for b in (ring, ptrs)) # mmio: each store is a write to the device
  seq = put.index(0).load() + 1
  # wait for a free ring entry
  loop = UOp.range(UOp(Ops.NOOP).after(start:=get_time_ms(seq)), next(UOp.unique_num), dtype=dtypes.void)
  rptr = ptrs.after(seq, loop).index(1).load()
  free = rptr.backedge(loop, (seq.cast(dtypes.uint32) - rptr > RING_DEPTH) & (get_time_ms(rptr) - start < int(Compiled.wait_timeout_ms)))
  at = (seq % RING_DEPTH).cast(dtypes.int) * RING_ENTRY
  entry = [ring.after(cmdbuf, free).index(at + i).store(w) for i, w in enumerate((addr.cast(dtypes.uint32), (addr >> 32).cast(dtypes.uint32),
                                                                                  UOp.const(cmdbuf.max_numel(), dtypes.uint32)))]
  bell = ptrs.after(*entry).index(0).store(seq.cast(dtypes.uint32))
  return put.after(bell).index(0).store(seq).sink()

class TTQueue(HWQueue): # the CP and the DMA core take the same 64 byte packets, the CP executes and the DMA core copies
  def pkt(self, *words:UOp|int): self.blob += bytes(-self.q(*words) % PKT_SIZE)

  def wait(self, signal:UOp, value:UOp, eq:bool=False): self.pkt(PKT_WAIT, int(eq), signal.getaddr(self.devs), value.cast(dtypes.uint64))
  def signal(self, signal:UOp, value:UOp): self.pkt(PKT_SIGNAL, 0, signal.getaddr(self.devs), value.cast(dtypes.uint64))
  def timestamp(self, signal:UOp): self.pkt(PKT_TIMESTAMP, 0, signal.getaddr(self.devs))

  def copy(self, dst:UOp, src:UOp, sz:int):
    for off in range(0, sz, MAX_COPY):
      self.pkt(PKT_COPY, 0, *(a + UOp.const(off, dtypes.uint64) if off else a for a in (dst.getaddr(self.devs), src.getaddr(self.devs))),
               min(sz - off, MAX_COPY))

  def exec(self, call:UOp, prg:UOp):
    if len(args:=get_call_kernel_args(call, prg, self.devs)) > MAX_ARGS: raise RuntimeError(f"a TT program takes {MAX_ARGS} args, got {len(args)}")
    kernargs = UOp(Ops.LINEAR, src=tuple(pack_args([(8 * i, a) for i, a in enumerate(args)], 8 * MAX_ARGS)), arg="kernargs")
    (n, gy, gz), _ = prg.arg.launch_dims(call)
    assert gy == gz == 1 and isinstance(n, int), f"unsupported TT launch dims {(n, gy, gz)}: a launch is the first n workers"
    lib = patch(make_program(prg, len(image:=prg.src[3].arg), self.devs[0]), [], image)
    # the CP fetches the program into its L1, and the first n workers, column-major over the whole grid, run it
    self.pkt(PKT_EXEC, EXEC_FETCH, CP_KERNELS, len(image), kernargs.getaddr(self.devs), n << 8 | GRID_ROWS, 8 * MAX_ARGS, lib.getaddr(self.devs))

  def submit(self, cmdbuf:UOp) -> UOp:
    base, off = unwrap_view(cmdbuf)
    bufs = [UOp.extern((n,), dt, host_of(self.devs[0]), to_name(self.devs[0], name, self.queue))
            for name, n, dt in (("ring", RING_DEPTH * RING_ENTRY, dtypes.uint32), ("ptrs", 2, dtypes.uint32), ("put", 1, dtypes.uint64))]
    return tt_submit(cmdbuf, base.getaddr(self.devs) + off, *bufs)

if tt_linear_pass not in Compiled.linear_passes: Compiled.linear_passes.append(tt_linear_pass)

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
      self.write32(core, 0, isa.jal(imm=images[0][0]))
      self.write32(core, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
      self.wait_for(core, READY)
    worker = bytearray(WORKER_FW_BASE)
    struct.pack_into("<I", worker, 0, isa.jal(imm=WORKER_FW_BASE))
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
      if time.perf_counter() - st > timeout: raise RuntimeError(f"TT core {core} did not boot")

  def reset(self): self.write32((1, 2, self.cols + 2, 11), SOFT_RESET, RESET_ALL | RESET_HOLD) # every risc held, the Tensix sources too

  def device_fini(self):
    self.reset()
    self.set_power(False)

class TTDevice(Compiled):
  renderers = [TTRenderer]
  ifaces = [KMDIface]
  # every buffer is tiled (renderer/tt/layout.py): a realized one in the layout of its shape, a schedule's in place.assign's
  default_layout = staticmethod(default_layout)

  def __init__(self, device:str=""):
    # the matrix unit unpacks its operands from L1: math on a matmul input can't be folded into the load, so it gets its own kernel
    FUSE_MATMUL_INPUTS.value = 0
    self.iface = self._select_iface(device)
    super().__init__(device, TTAllocator(self), None, arch=self.iface.card, props={"cols": self.iface.cols, "banks": self.iface.banks})
    self.timestamp_divider = float(self.iface.telemetry(TAG_AICLK)) # the wall clock ticks at aiclk, in MHz

    # a queue is a ring and its pointers in the L1 of the core that runs it, with the host's copy of the write pointer
    for queue, core, ring in (("COMPUTE:0", self.iface.cp, CP_RING), ("COPY:0", self.iface.dma, DMA_RING)):
      l1 = self.iface.window(core)[1]
      Compiled.link_bufs |= {to_name(device, name, queue): Buffer(self.host, n, options=BufferSpec(external_ptr=l1.addr + off), preallocate=True)
                             for name, off, n in (("ring", ring, RING_DEPTH * RING_ENTRY * 4), ("ptrs", WPTR, 8))}
      Compiled.link_bufs |= {to_name(device, "put", queue): Buffer(self.host, 8, initial_value=bytes(8))}
