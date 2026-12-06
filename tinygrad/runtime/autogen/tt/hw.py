# the worker L1 layout and kernel API of the TT firmware (blackhole-py tinybh/fw/hw.h at the hcq3-v1 release ops_tt boots). keep in sync with it
L1_SIZE = 0x180000
DEVICE_ID = 0x04 # logical device rank (0..NUM_DEVICES-1)
NUM_DEVICES = 0x08 # total connected devices (1 for single-card)
CORE_X = 0x10 # logical worker column
CORE_Y = 0x14 # logical worker row
CORE_ID = 0x18 # CORE_X * GRID_Y + CORE_Y (dense 0..NUM_WORKERS-1)
CORE_NOC = 0x1C # own translated NoC0 coord (y << 6 | x)
GRID_X = 0x20 # logical worker columns
GRID_Y = 0x24 # logical worker rows
CTRL_BASE = 0x22000 # CODE_SLOT_BASE + 2 * CODE_SLOT_BYTES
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
INSTRN_BUF = 0xFFE40000 # a store pushes one Tensix instruction
PC_BUF = 0xFFE80000 # TRISC: blocking pop of the BRISC -> TRISC FIFO
# the worker firmware never touches t3..t6 (x28..x31), so kernel values there survive a call into it (KAPI_*)
WORKER_FIXED_REGS = ("-ffixed-x28", "-ffixed-x29", "-ffixed-x30", "-ffixed-x31")
