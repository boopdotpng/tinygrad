# the worker L1 layout and kernel API of the TT firmware (blackhole-py tinybh/fw/hw.h, which ops_tt builds and boots). keep in sync with it
L1_SIZE = 0x180000
DEVICE_ID = 0x04 # logical device rank (0..NUM_DEVICES-1)
NUM_DEVICES = 0x08 # total connected devices (1 for single-card)
CORE_X = 0x10 # logical worker column
CORE_Y = 0x14 # logical worker row
CORE_ID = 0x18 # CORE_X * GRID_Y + CORE_Y (dense 0..NUM_WORKERS-1)
CORE_NOC = 0x1C # own translated NoC0 coord (y << 6 | x)
GRID_X = 0x20 # logical worker columns
GRID_Y = 0x24 # logical worker rows
CODE_SLOT_BASE = 0x4000 # two code slots: launch epoch runs from slot epoch & 1
CODE_SLOT_BYTES = 0x2000 # a kernel: its TRISC programs + a stream table
CTRL_BASE = 0x8000 # CODE_SLOT_BASE + 2 * CODE_SLOT_BYTES
CTRL_MAX = 0x1000 # kernel control region (mcast stage, CBs, sflags) cap; zeroed after every kernel
KAPI_BASE = 0x210
KAPI_NOC_INIT = 0x210 # (niu)
KAPI_DMA = 0x214 # (off, &ext_u64, l1, size, tid, write, niu); tid == 0: synchronous
KAPI_DMA_WAIT = 0x218 # (tid, writes, niu)
KAPI_ATOMIC = 0x21C # (addr, coord, delta, niu)
KAPI_MCAST = 0x220 # (rect, src, dst, size, val, flag, include_self, niu)
KAPI_PUT = 0x224 # (src, dst, size, coord, niu)
KAPI_ETH_SEND = 0x228 # (op, coord_or_rect, dst, size, src, flag, val, niu)
KAPI_L1_COPY = 0x22C # (dst, src, nbytes, count, stride)
KAPI_L1_ZERO = 0x230 # (dst, nbytes, count, stride)
KAPI_STREAM_FILL = 0x234 # (&ext_u64, off, l1, size_rows, state, rect, leader, members_slots_stride)
KAPI_STREAMS = 0x238 # (table, slot, role): run the stream table's reads (role 0, BRISC) or writes (1, NCRISC)
# stream engine (fw/streams.c): a table is STREAMS_HDR_WORDS words {flags, n_streams, 0, 0} then n_streams x STREAM_WORDS words
ENGINE_ERR = 0x1C4 # sticky (host clears): role + 1 << 24 | stream << 16 | code
STREAMS_HDR_WORDS = 4
STREAMS_PER_ENGINE = 6 # stream descriptors one engine runs
STREAMS_NO_FIFO = 1 # header flag: issue with the poll-per-request path
STREAM_WORDS = 24
S_FLAGS = 0 # bit 0: write (CB -> DRAM, NCRISC); bits 8..11: kernel argument holding the buffer address
S_SINK = 2 # S_FLAGS bit, write streams: free each full slot without sending it
S_OTHER = 4 # S_FLAGS bit: run on the other engine
S_CB = 1 # L1 address of slot 0
S_SLOT_BYTES = 2 # L1 stride between slots
S_DEPTH = 3 # slots (1..12)
S_COUNTER = 4 # L1 address of the CB's full count (freed count at + 32)
S_CHUNK = 5 # bytes per chunk (one contiguous run in the buffer and in L1)
S_PER_SLOT = 6 # chunks per slot
S_TOTAL = 7 # slots in the whole walk
S_CORES = 8 # cores the slots are dealt over in contiguous runs (<= 1: every core walks all)
S_OFF = 9 # buffer byte offset of chunk 0
S_COUNT = 10 # 4 x chunk counts, innermost first (0 or the last: unbounded)
S_STRIDE = 14 # 4 x byte strides (two's complement)
S_XSTRIDE = 18 # byte offset per CORE_X (logical worker column)
S_YSTRIDE = 19 # byte offset per CORE_Y (logical worker row)
S_MCAST = 20 # multicast read: members | axis << 8
S_MSTATE = 21 # multicast: 256 B of the control region
INSTRN_BUF = 0xFFE40000 # a store pushes one Tensix instruction
PC_BUF = 0xFFE80000 # TRISC: blocking pop of the BRISC -> TRISC FIFO
# the worker firmware never touches t3..t6 (x28..x31), so kernel values there survive a call into it (KAPI_*)
WORKER_FIXED_REGS = ("-ffixed-x28", "-ffixed-x29", "-ffixed-x30", "-ffixed-x31")
