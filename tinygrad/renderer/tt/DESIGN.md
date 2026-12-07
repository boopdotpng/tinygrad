# Tenstorrent (Blackhole) Backend Lowering Specification

This document specifies the complete lowering pipeline for tinygrad's `TT` backend, from a rangeified logical kernel `SINK` to the five per-core RISC-V + Tensix instruction streams (`brisc`, `ncrisc`, `trisc0`, `trisc1`, `trisc2`).

The design prioritizes:
1. **Minimal lines of code and zero special-case compilers** — one axis vocabulary, one staging primitive, and one transfer taxonomy cover elementwise, broadcasts, GEMM, conv, fused row-reductions, Split-K, gathers, and partial-slice stores.
2. **Upstreamability into tinygrad** — tiny, target-agnostic core hooks; all Blackhole specifics live inside `tinygrad/renderer/tt/` and `tinygrad/runtime/ops_tt.py`; full reuse of tinygrad's `UOp`, `Scheduler`/`OptOps`, `Ops.STAGE`, `Ops.SPECIAL`, `pm_decomp`/`pm_dtype_decomps`/`pm_lower_weak`, `LinearScanRegallocContext`, and `ISARenderer`.
3. **Executable intermediate stages** — Stages 0–5 are plain tinygrad UOp graphs with identical semantics, verifiable end-to-end against CPU in `sim.py` using NaN-poisoned physical tiled buffers.

---

## 1. Upstreamability & Core Tinygrad Footprint

Everything outside `tinygrad/renderer/tt/` and `tinygrad/runtime/ops_tt.py` must stay small, generic (applicable to any tiled / fixed-grid accelerator), and zero-cost for GPU/CPU:

| Core file | Responsibility | Cleanup / Upstreamability notes |
|---|---|---|
| `tinygrad/uop/ops.py`, `tinygrad/codegen/memory.py`, `tinygrad/codegen/indexing.py` | `ParamArg.tile: TileLayout \| None`, physical buffer sizing (`storage_nbytes`), cross-device tile layout equivalence. | Already clean and target-agnostic. |
| `tinygrad/codegen/tile.py` | Generic 2D storage layout (`(*B, rt, ct, r, tc)`), cross-device tilize/untilize staging, post-rangeify physical tile lowering. | Split monolithic `apply_tile_layout` into clean sub-passes; remove dead `rewrite_sink`; fix `min` step selection and `CAST(MUL)` reduce NaN masking. |
| `tinygrad/renderer/__init__.py` | `Renderer.lower_sink(ast) -> tuple[UOp, ProgramInfo] \| None` hook. | Single 1-line hook; defaults to `None` (standard `full_rewrite_to_sink`). |
| `tinygrad/codegen/opt/postrange.py` | `split_targets` allows `GLOBAL` from `(WEAK, LOOP)` and `LOOP` from `(WEAK,)`. | 2-line generic extension for fixed-grid / streaming accelerators. |
| `tinygrad/codegen/rangeify.py` | `row_reduce_fusable` in `remove_stage` (fuses row stats into broadcast consumers on tiled / large-L1 devices). | **Required cleanup:** remove the module-level mutable global `_reduce_ranges` and pass it via `ctx` in `graph_rewrite`. Share `is_contraction` helper with TT lowering. |
| `tinygrad/codegen/prepare.py` | `split_reduceop` guard on tiled devices. | Only skip `split_reduceop` when in-kernel Split-K is active or the reduce is row-reduce-fusable (see §4.3). |
| `tinygrad/codegen/__init__.py` | `preprocess_logical_sink` + reusing standard `pm_decomp`, `pm_dtype_decomps`, `pm_lower_weak`. | TT should call tinygrad's standard decomposition/weak-lowering helpers rather than re-implementing or skipping them. |

### Target module layout inside `tinygrad/renderer/tt/`

```
tinygrad/renderer/tt/
  DESIGN.md     # this specification
  __init__.py   # TTRenderer, TTCompiler, pack_program, program_info_from_logical_sink
  lower.py      # Rewrites 1–5: canonicalize, tile+upcast+decomp, chip grid, L1 blocking/STAGE, engine placement
  roles.py      # Rewrites 6–9: materialize LOCAL/REG buffers & reduces, L1/Dst alloc, 5-role projection + sync, per-role PM isel
  dst.py        # DstLayout, alloc_dst (with double-buf + spill reservation), StateTracker / lower_config
  sfpu.py       # SFPURenderer, LReg linear-scan regalloc, hazard fixer, LOADMACRO + MOP/REPLAY
  rv32.py       # RV32Renderer, GPR linear-scan regalloc, inline Tensix + branch relaxation
  isa.py        # Symbolic TensixInsn helpers
  disasm.py     # Disassembler for packed 5-role programs
  sim.py        # Vectorized numpy reference evaluator for Rewrites 0–6 (NaN-poisoned buffers)
```

---

## 2. Blackhole Hardware Model & Firmware Ground Truth

Every heuristic constant and codegen rule in this spec is anchored to measured Blackhole hardware probes (`boop-docs/notes/{FPU,UNPACK,PACK,SFPU,LAYOUT,RISCSYNC,KERNELS,noc_findings}.md`) and the worker firmware (`tinygrad/runtime/autogen/tt/hw.py`, `blackhole-py/tinybh/fw/kernel_noc.c`).

### 2.1 Chip topology & dispatch
- **Grid geometry** comes from `ren.target.props["cols"]` and `ren.target.props["banks"]` (never hardcoded):
  - **p150:** `cols = 14`, `banks = 8` → **138 workers** (13 full columns of 10 + 8 workers in col 14, since CP and DMA occupy the top 2 cores of col 14). Max 2D rect: `13 × 10`.
  - **p100a:** `cols = 12`, `banks = 7` → **118 workers** (11 full columns of 10 + 8 in col 12). Max 2D rect: `11 × 10`.
  - Non-Tensix columns 8 and 9 are transparently skipped by translated NoC coordinates (`worker_rects` in `ops_tt.py`).
- **Two launch modes** (already supported by `TTQueue.exec` and `rv32._isel_special`):
  - **1D flat (`gy == 1`, `grid_2d = False`)**: `1 .. cols*10 - 2` workers, `gidx0` reads `hw.CORE_ID`. Uses all 138 / 118 workers with zero 2D index arithmetic.
  - **2D rect (`gy > 1`, `grid_2d = True`)**: `gx <= cols - 1`, `gy <= 10`, `gidx0` reads `hw.CORE_X`, `gidx1` reads `hw.CORE_Y`. Enables hardware NoC multicast along rows (`gx`) and columns (`gy`).
- **Launch overhead:** ~3,500 cycles back-to-back (~5,000 cycles standalone).
- **Kernel args:** `MAX_ARGS = 16` × `u64` at `S0` (`0x0`).

### 2.2 Memory & register budgets per worker core
- **L1:** `1.5 MiB` (`0x180000`). Firmware + 2 code slots (`2 × 64 KiB`) + control region (`CTRL_BASE = 0x22000`, `CTRL_MAX = 0x1000`, zeroed by firmware after every launch) leave **`~1,392 KiB` (`0x15D000`)** of usable ring/slab/scratch L1.
- **Dst register file:** `128` physical 8-row slots (`1024` 16-bit rows = `512` 32-bit rows):
  - Full Dst: `32` fp32/int32 `16×16` tiles, or `64` bf16/fp16 `16×16` tiles.
  - **Double-buffered half (`DST_HALF_SLOTS = 64`):** `16` fp32 `16×16` tiles or `32` bf16/fp16 `16×16` tiles (minus reserved SFPU spill slots when SFPU spills).
- **SFPU LRegs:** `L0..L7` (8 writable 32-lane × 32-bit registers) + constant regs (`L_ZERO`, `L_ONE`, `L_NEG1`, `L_C0..2`, `L_LANE_X2`).
- **FPU SrcA / SrcB:** double-buffered banks (`dvalid` hardware handshake between TRISC0 and TRISC1).

### 2.3 Measured performance & correctness constraints (must be respected by lowering)
| Subsystem | Measured rule | Architectural consequence |
|---|---|---|
| **DRAM bandwidth** | 1 BRISC streaming 16 KiB pages = **63.2 B/cyc (~85 GB/s)**; 14+ readers = **427–506 GB/s** on 8 banks (scales by `banks/8`). | Don't interpolate DRAM BW from `(0, 0)` for 1 core; batch DMAs to >= 2–16 KiB where possible. |
| **NoC alignment** | DRAM→L1 reads require **64B congruence** (`src % 64 == dst % 64`); L1→DRAM writes require **16B congruence** (`src % 16 == dst % 16`). | Full `16×16` (512B/1024B) tiles at 64B-aligned slots are automatically congruent. Sub-64B tiles (`1×16` bf16/int8 at odd indices) and arbitrary gather/scatter MUST route through a 64B-aligned L1 bounce buffer at `bounce + (off & 63)` (reads) or `bounce + (off & 15)` (writes). |
| **RISC↔RISC sync** | L1 counter `sw+fence`/poll = **~29 cyc**; Tensix semaphore = **~24 cyc**; `PC_BUF+4` drain stalls full pipe. | **Batch `B` tiles per ring handoff** (`WEAK(B)`) to amortize sync & drains; use double-buffered Dst (`MATH_PACK max=2`, cutting pack period from `d+145` to `d+42`). |
| **Unpacker** | `UNPACK0`+`UNPACK1` overlap completely (16 cyc/pair bf16 1024B, 4 cyc/face). **Transpose on unpack is free.** Context-reset bug affects ctx 1–3; partial `r×16` unpack does **not** zero rows `>= r`. | Always use **`ctx=0`** (eliminates the 4-input cap too). Pair `UNPACK0`/`UNPACK1` for binary FPU & `MVMUL`. Zero/mask padded rows explicitly on reductions/gathers. |
| **FPU** | Independent issue = **1.0 cyc/op**; same 8×16 Dst block accumulate latency = **6 cyc** (hidden completely with `>= 6` rotating blocks = `>= 3` 16×16 tiles!). **HiFi2/3/4 phases must be outer** (1.0 cyc/phase vs 3.5–4.75 inner). MVMUL K-padding is exact iff at least one operand's pad lanes are 0 (both NaN → wrong). | Block contractions to `rm × rn >= 3` tiles in Dst half (e.g. `2×2`, `2×4`, `4×2`), fidelity phases outer. Stage 2 must mask K-pad lanes (including through `CAST`). |
| **FPU ↔ SFPU** | FPU→SFPU is interlocked (`STALLWAIT(SFPU, MATH)` +5.5 cyc); **SFPU→FPU on same rows is NOT interlocked** and requires explicit wait. | Insert `STALLWAIT(MATH, SFPU)` in Rewrite 8 (`split_roles` sync) on any `AFTER` edge from an SFPU Dst write to an FPU consumer. |
| **Packer** | Advancing L1 dest via **ch1 W ADC** = **34.3 cyc/tile** vs per-tile `WRCFG`+`STALLWAIT` = **96.6 cyc/tile**. | Keep ring slots contiguous and advance packer L1 address via ADC (WRCFG only at setup/wrap). |
| **Firmware KAPI** | `KAPI_DMA` (async `tid`), `KAPI_DMA_WAIT(tid, writes=1\|2, niu)` (`1` = left L1, `2` = acked), `KAPI_STREAM_FILL` (strided multi-row DRAM read + multicast + credit backpressure), `KAPI_MCAST`, `KAPI_PUT`, `KAPI_ATOMIC`, `KAPI_L1_COPY`, `KAPI_L1_ZERO`. | Reuse firmware KAPI directly — and since we own `blackhole-py/tinybh/fw/`, extend KAPI where a 10-line C helper saves 100 lines of RV32 codegen (e.g., transparent C64/C16 bounce alignment in `k_dma` for sub-64B/unaligned transfers, logical-rect multicast leader rotation, or Split-K cross-core gather/barrier). |

### 2.4 Local firmware development loop (`TT_FW`)
- Upstream default in `tinygrad/runtime/ops_tt.py` stays pinned to the signed GitHub release `.bin` URL (`hcq3-v1`, bumped when new KAPI entries ship).
- For local iteration, extend `ops_tt.py:firmware(name)` so that when `TT_FW` points to a local source directory containing `hw.h` (e.g. `TT_FW=/home/boop/tenstorrent/blackhole-py/tinybh/fw`), it invokes `tinybh/fw`'s content-addressed `clang` builder directly (`worker_image`, `cp_image`, `dma_images`). Firmware edits are rebuilt and live on the next run with zero manual export step.

---

## 3. Core Conceptual Abstraction: One Axis Vocabulary, One Staging Primitive

The key to keeping the TT backend tiny and hack-free is giving every tinygrad `RANGE`/`SPECIAL` axis type and every `AddrSpace` a **single, unambiguous hardware meaning** once Stage 4 finishes:

| UOp / AxisType | Meaning in TT lowering | Hardware mapping |
|---|---|---|
| `Ops.SPECIAL("gidx0"[, "gidx1"])` | **Space** (parallel across Tensix cores) | `CORE_ID` (1D) or `CORE_X, CORE_Y` (2D). Any `SPECIAL` absent from a `STAGE`'s address is a **multicast axis**. |
| `AxisType.LOOP` | **Time** (sequential per-core loop) | RV32 loop on every role; **ring handoff boundary** between BRISC/TRISCs/NCRISC. |
| `AxisType.WEAK` | **Resident working set per ring handoff** | Fits simultaneously in one L1 ring slot / one Dst half (`rm × rn` output block, `sg` K-slab tiles, `B` batched elementwise tiles, or a resident row for softmax/RMSNorm). |
| `AxisType.UPCAST` | **Intra-tile hardware lanes** | `(r, 16)` storage/compute tile lanes (`r ∈ {1, 2, 4, 8, 16}`), or a subset (`(16,)`, `(r,)`, `()`) for broadcasts. |

| `AddrSpace` | Memory level | Engine on incoming edge |
|---|---|---|
| `AddrSpace.GLOBAL` | Off-core DRAM / host memory | `LOCAL → GLOBAL`: **NCRISC** (NoC1 write) |
| `AddrSpace.LOCAL` | Per-core L1 ring / slab buffer | `GLOBAL → LOCAL`: **BRISC** (NoC0 read / `KAPI_STREAM_FILL` mcast)<br>`REG → LOCAL`: **TRISC2** (Packer) |
| `AddrSpace.REG` | Tensix `Dst` (or `SrcA`/`SrcB` on direct FPU read from `LOCAL`) | `LOCAL → REG`: **TRISC0** (Unpacker)<br>`REG` / `LOCAL→REG` compute: **TRISC1** (FPU + SFPU) |

### Why this eliminates special-case compilers
Because `STAGE(LOCAL)` always captures `[r in ld.ranges if r.axis_type in (WEAK, UPCAST)]`:
- **Batched elementwise** (`LOOP(N/B) × WEAK(B) × UPCAST(r, 16)`): each ring slot holds `B` tiles → 1 contiguous DMA of `B` tiles, 1 ring handshake per `B` tiles, `B` tiles pipelined through Dst.
- **2D-blocked SUMMA matmul** (`LOOP(M/rm) × LOOP(N/rn) × LOOP(K/sg)` outer; `WEAK(rm) × WEAK(rn)` output block + `WEAK(sg)` K-slab inner):
  - `A`'s `STAGE(LOCAL)` captures `(rm, sg, r, 16)` — automatically reused across all `rn` columns and multicast across `gidx_n`!
  - `B`'s `STAGE(LOCAL)` captures `(sg, rn, 16, 16)` — automatically reused across all `rm` rows and multicast across `gidx_m`!
  - `C`'s pack `STAGE(LOCAL)` captures `(rm, rn, r, 16)` — accumulated in Dst across the entire `LOOP(K/sg)`, packed once!
- **Fused row-reductions (RMSNorm / Softmax)** (`LOOP(rows)` outer; `WEAK(row_tiles)` inner when row fits in L1): `X` is staged once per row into L1 and consumed by `max`, `sum`, and the epilogue. When a row exceeds L1, `row_tiles` splits into `LOOP(chunks) × WEAK(sg)` using the exact same slab rule as K.

---

## 4. Pure-UOp Rewrite Ladder (How Far Before Real RV32/Tensix Instructions?)

**Key insight:** You do **not** need to drop out of UOps into a custom Python `KernelPlan` or imperative loop rebuilder after Stage 5. Pure tinygrad UOp rewrites carry the kernel **all the way through buffer materialization (`pm_add_local_buffers`), reduction loop lowering (`lower_reduce`), L1 ring & Dst allocation, and 5-role graph projection + sync insertion**. Real RV32/Tensix/KAPI instructions only appear at the very end as **per-role instruction selection (`PatternMatcher`)**, right before `RV32Renderer.linearize`.

```
rangeified SINK
  │
  ▼ Rewrite 0: preprocess_logical_sink          (tinygrad/codegen/__init__.py)
  ▼ Rewrite 1: tt_stage1  [logical algebra]     (lower.py)
  ▼ Rewrite 2: tt_stage2  [tile + UPCAST + decomp] (tile.py + lower.py)
  ▼ Rewrite 3: tt_stage3_grid  [chip sharding -> SPECIAL] (lower.py)
  ▼ Rewrite 4: tt_stage4_stage [block + slab + STAGE(LOCAL)] (lower.py)
  ▼ Rewrite 5: tt_stage5_engines [FPU/SFPU placement + STAGE(REG/LOCAL)] (lower.py)
  ▼ Rewrite 6: materialize_buffers [pm_add_local_buffers + tile lower_reduce] (roles.py)
  │    ▲
  │    └── Rewrites 0–6 are 100% plain executable UOps verified in sim.py!
  │        After Rewrite 6, EVERY engine op is a STORE inside its END loop nest,
  │        connected by explicit BUFFER(LOCAL) / BUFFER(REG) + AFTER edges.
  │
  ▼ Rewrite 7: alloc_memory [L1 ring slots + Dst rows/double-buf + pm_lower_weak] (roles.py)
  ▼ Rewrite 8: split_roles  [project single UOp graph onto 5 roles + RAW/WAR sync] (roles.py)
  │    ▲
  │    └── Still 5 pure UOp SINKs (with real RANGE/END/IF/AFTER/STORE/LOAD)!
  │        No custom KernelPlan dataclass, no manual loop reconstruction!
  │
  ▼ Rewrite 9: per-role PM isel [FIRST real RV32 / KAPI / Tensix instructions] (roles.py)
  ▼ Linearize & Assemble: RV32Renderer + lower_config + SFPURenderer -> pack_program
```

---

### Rewrite 0 — Logical Hygiene (`preprocess_logical_sink`)
Already implemented in `tinygrad/codegen/__init__.py`.
- **Input:** Raw rangeified `SINK` from `create_linear` / `to_program`.
- **Output:** Movement ops resolved, `pm_load_collapse` applied, symbolic simplified, `PARAM`s numbered, `ParamArg.tile` preserved, `Ops.REDUCE` intact, indices in `weakint`.

---

### Rewrite 1 — Logical Canonicalization (`tt_stage1`)
- **Input:** Logical `SINK` from Stage 0.
- **Rewrites:**
  1. `sym + pm_reduce_unparented + pm_cast_float_alu`.
  2. **Generalized nested-reduce merge** (`pm_tt_logical`): merge nested `REDUCE(op, REDUCE(op, x, r_in), r_out)` and gated `REDUCE(op, WHERE(g, REDUCE(op, x, r_in), id), r_out)` (when `r_in ∩ g.ranges = ∅` and dtypes match) for all associative ops `op ∈ (Ops.ADD, Ops.MAX, Ops.MUL)` using `identity_element(op, dtype)`.
  3. **Shared `is_contraction(red)` utility** (also used by `rangeify.py:row_reduce_fusable` and Stage 3/4/5): true iff `red.arg[0] is Ops.ADD`, inner body (unwrapping `CAST`/`WHERE`) is `MUL(a, b)` where `a` and `b` come from distinct loads (`a is not b` or different index expressions), both depend on at least one range in `red.src[1:]`, and at least one non-reduce range is not shared between `a` and `b` (so `x.square().sum(-1)` in RMSNorm is **not** a contraction).
- **Invariant:** Logical shapes, logical bounds, `ParamArg.tile` intact.

---

### Rewrite 2 — Physical Tile Layout, Lane Upcasting & Decompositions (`tile.py` + `tt_stage2`)
- **Input:** Canonical logical `SINK`.
- **Sub-passes (in order):**
  1. **`align_view_ranges(sink)`** (replaces both `split_view_ranges` and `_merge_view_ranges`):
     - **Split** flat ranges that unravel via `% c` in any tiled `PARAM`'s `view_coords`, **including reduce ranges** (fixing `x.sum()` on 2D+ tensors so both row and col dims get tiled!). Do not rely on `simplify.do_substitute`'s `arg is not None` check — use direct `sink.substitute(...)` + `pm_flatten_range`.
     - **Merge** pure linear range chains (`r0 * d1 + r1`) that match a single `view_shape` dim and simplify without div/mod everywhere (cleaning up dead `rewrite_sink` in `tile.py`).
  2. **`pad_tiled_ranges` + `lower_tile_indices` (`apply_tile_layout`)**:
     - Unravel every tiled `INDEX` into `view_coords` while ranges have exact logical bounds.
     - Collect candidate tile steps using **`min(step, ...)`** (not `setdefault`, eliminating dict-order non-determinism).
     - Skip padding when `has_unsafe_val_op(sink)` (integer div/mod in value expressions outside `INDEX` addressing). Expose `has_unsafe_val_op` as a reusable helper for Stage 3.
     - Verify store-padding safety (never drop gates on partial-slice assigns).
     - When masking padded reduce ranges (`tile.py:446`), **unwrap `Ops.CAST`** around `Ops.MUL` so mixed-precision contractions (`bf16 → fp32`) still mask both `MUL` operands with `0` (satisfying the hardware MVMUL K-pad NaN rule).
     - Rewrite all tiled `PARAM`s to `phys_numel`, `tile=None`, and lower every tiled `INDEX` to physical tile offsets.
  3. **Tile-lane `UPCAST`**: For every surviving row/col `RANGE` in `tile_steps` whose bound is a multiple of `step > 1`, `sched.shift_to(rng, step, AxisType.UPCAST)`, followed by `sym + pm_flatten_range` (folding size-1 outer tile ranges to `0`).
  4. **Value-side tinygrad decompositions**:
     - Run tinygrad's `get_simplifying_rewrite_patterns(supported_ops)`, `get_late_rewrite_patterns(supported_ops, ...)`, and `pm_dtype_decomps` **on value subgraphs** (leaving `INDEX` addressing untouched in `weakint` for Stage 3–4 symbolic math).
     - Sync `TTRenderer.code_for_op` with `sfpu.py` (include `Ops.TRUNC`, `Ops.MULACC`; handle `Ops.THREEFRY` cleanly via a small `split_threefry` rule lowering `uint64 THREEFRY` to `(SFPUOps.THREEFRY_LO, SFPUOps.THREEFRY_HI)`).
- **Invariant:** Every `PARAM` is flat physical storage (`tile=None`); every tiled access has clean affine `UPCAST` lane offsets (`row_lane * tc + col_lane` or transposed); every value op is in `TTRenderer.code_for_op` and every value dtype is in `TTRenderer.supported_dtypes()`.

---

### Rewrite 3 — Chip Sharding / Core Grid Assignment (`tt_stage3_grid`)
- **Input:** Physical tiled `SINK` from Stage 2.
- **Hardware parameters from `ren.target.props`:**
  - `cols = int(ren.target.props.get("cols", 14))`
  - `banks = int(ren.target.props.get("banks", 8))`
  - `max_1d = cols * 10 - 2` (138 on p150, 118 on p100a)
  - `max_2d = (cols - 1, 10)` (`(13, 10)` on p150, `(11, 10)` on p100a)
- **Safety (`no_pad`):**
  - Any axis appearing in `Ops.CALL` or `Ops.BACKEDGE` cannot be padded.
  - If `has_unsafe_val_op(sink)` (integer div/mod in value graph), **all** axes are in `no_pad` (exact divisors only, preventing Stage 3 `PADTO` from introducing divide-by-zero on gated lanes).
- **Candidate grid families evaluated by `choose_grid`:**
  1. **1D flat grid (`g ∈ 1..max_1d`, `grid_2d = False`)**:
     - Single common output axis `i` split into `g` workers, OR
     - **Flattened multi-axis 1D job**: when multiple small common output axes exist (e.g. `(B=4, H=8, S=2)` = 64 tiles) and no single axis saturates the chip, combine adjacent parallel output axes into a virtual job axis of size `prod(sizes)` and split across `g ∈ 1..max_1d` workers (with `job < total_jobs` valid gate on the final wave if non-divisible).
  2. **2D rectangular multicast grid (`gx ∈ 2..max_2d[0]`, `gy ∈ 2..max_2d[1]`, `grid_2d = True`)**:
     - Two **distinct** common output axes `(ax_x, gx)` and `(ax_y, gy)` (never splitting the *same* axis across both `x` and `y` — that's strictly dominated by 1D flat `max_1d`!).
     - Only wins when at least one input load is independent of `ax_x` or `ax_y` (enabling row/column multicast) and/or 2D blocking improves L1/Dst reuse.
  3. **Split-K (reduce-axis sharding)** — when parallel output tiles are too few to saturate cores (e.g. `x.sum()`, `x.sum(0)` on `(4096, 16)`, narrow-N decode matvec `(1, 4096) @ (4096, 128)`):
     - *Phase 1 (immediate, zero complexity):* In `prepare.py:split_reduceop`, only bypass graph-level reduce splitting when the reduce is `row_reduce_fusable` **or** output tiles already saturate cores (`out_tiles >= max_1d // 2`), so standalone large reductions immediately parallelize across the chip.
     - *Phase 2 (in-kernel Split-K):* Stage 3 splits the large reduce axis across a `GLOBAL` axis (`g_k`), computes local partial sums per core, and Stage 6 emits a cross-core L1 tree/gather reduction (`KAPI_PUT` + `KAPI_ATOMIC` barrier) into core 0 (or row/col leader) before final epilogue + store. Once Phase 2 lands, `prepare.py` can skip `split_reduceop` unconditionally for TT.
- **Fixed cost model (`grid_cycles`):**
  1. **DRAM read bandwidth `dram_b_per_cyc(readers, banks)`**:
     - Anchor `readers = 1` at measured `63.2 B/cyc` (~85 GB/s, scaled down for transfers `< 2 KiB`), interpolate smoothly to measured multi-reader points `(14, 426.7) .. (138, 506.0)` scaled by `banks / 8`.
     - Count `readers` from **load** cores only (not `store_bytes`).
  2. **L1/Dst reuse factor for contractions & multi-dim loops**:
     - Estimate the core's Dst output block `(rm, rn)` (e.g. `2×4` for fp32, `4×4` for bf16, `1×1` for non-contractions).
     - For each load `l`, if its per-core footprint does not fit in `L1_DATA_BUDGET`, multiply its DRAM & inbound NoC traffic by `reuse_trips = prod(ceildiv(extents[j], block[j]) for j not in l.deps)` (i.e. how many times it must be re-streamed across the independent output loops).
  3. **Accurate compute work**:
     - Sum work per `STORE` / per `REDUCE` independently (never `prod(other.values())` across disjoint reduces like softmax's `max` + `sum`).
     - Use `MAC_PER_CYC = 1024` only when `is_contraction(red)` is true; `ELW_PER_CYC = 128` for FPU elementwise/reduce; lower effective rate for SFPU-heavy ops.
  4. **Outbound NoC + fixed launch/multicast overhead**:
     - Include `outbound = store_bytes_per_core / NOC_B_PER_CYC` and a small launch/sync overhead (~1500 cyc + ~4 cyc/core, matching `noc_findings.md:159`) so tiny kernels stay on 1 core instead of paying multi-core overhead for 20-cycle gains.
- **Explicit `SPECIAL` emission (retiring `axis_id` reverse-sort):**
  - After applying `PADTO` + `SPLIT(GLOBAL)` via `Scheduler` (preserving `applied_opts` replayability!), substitute the created `GLOBAL` ranges with explicit `Ops.SPECIAL("gidx0", gx)` (and `Ops.SPECIAL("gidx1", gy)` if 2D).
  - Update `sim.py` (2 lines) to treat `Ops.SPECIAL` identically to `Ops.RANGE` so Stages 3–5 stay 100% simulatable.
- **Invariant:** Every core-parallel axis is an unambiguous `Ops.SPECIAL("gidx0"[, "gidx1"])`; `grid_size(sink)` reads `SPECIAL` bounds directly; `grid_2d = any(u.arg == "gidx1")`.

---

### Rewrite 4 — Core Blocking, L1 Slabbing & Staging (`tt_stage4_stage`)
- **Input:** Sharded `SINK` from Stage 3 (`SPECIAL` + `WEAK` + `UPCAST`).
- **Goal:** Partition each core's remaining `WEAK` ranges into `LOOP` (outer stream) × `WEAK` (resident per ring handoff) such that all staged L1 rings + Dst accumulators fit strictly within hardware limits, then insert `STAGE(..., AddrSpace.LOCAL)`.
- **Four unified blocking rules (using `L1_DATA_BUDGET` & `DST_HALF_SLOTS`):**
  1. **Contractions (2D Dst output blocking + K-slabbing)**:
     - Pick inner output tile block `(rm, rn)` maximizing `rm * rn` subject to:
       - `rm * rn * tile_slots(acc_dt) <= DST_HALF_SLOTS - spill_slots` (for double-buffered Dst!)
       - `rm * rn >= 3` tiles (6+ 8×16 blocks) whenever available to completely hide the 6-cycle FPU accumulate chain (`FPU.md:18`).
     - Split `M_tiles → LOOP(ceildiv(M, rm)) × WEAK(rm)` and `N_tiles → LOOP(ceildiv(N, rn)) × WEAK(rn)` (padding/masking tail blocks cleanly if not divisible).
     - Pick K slab size `sg` (e.g. `<= 8` tiles) bounded strictly by:
       `RING_DEPTH * (bytes(A_slab: rm×sg) + bytes(B_slab: sg×rn)) + RING_DEPTH * bytes(C_block: rm×rn) <= L1_DATA_BUDGET`.
     - **Handle prime / non-divisible K safely:** if `K_tiles > sg` and `K_tiles % sg != 0`, apply `PADTO(sg)` on the K tile range before splitting `LOOP(K_pad // sg) × WEAK(sg)` (gating padded K tiles with `0` via `Scheduler.PADTO`, which is exact for `ADD`!). L1 usage is now **guaranteed bounded for every K**, prime or composite.
     - Multi-axis reductions (e.g. `conv2d` `C_in × KH × KW`): either keep small inner axes (`KH, KW`) inside `WEAK` and slab the largest axis (`C_in`) subject to the **product** fitting `L1_DATA_BUDGET`, or split outer axes to `LOOP` when their product exceeds the budget.
  2. **Fused row-reductions (RMSNorm / Softmax / LayerNorm)**:
     - Identify inputs read by both a `REDUCE` and its outer broadcast consumer along the same row-tile axis.
     - If one row of the input fits in L1 (`row_bytes * RING_DEPTH <= L1_DATA_BUDGET`, true up to `H ~ 64K` in bf16!), keep the row's tile axis as `WEAK`, outer row axes as `LOOP`, and **unify** the `STAGE(LOCAL)` so BRISC reads the row **once** from DRAM into L1 and TRISC0/1 read it for `max`, `sum`, and the epilogue.
     - Otherwise, stream chunks via `LOOP × WEAK(sg)` just like K-slabbing.
  3. **Elementwise / non-contraction kernels (sync-amortizing batching)**:
     - Choose an inner batch `B` tiles (e.g. `B ∈ {1, 2, 4, 8}`, capped by `DST_HALF_SLOTS` and `L1_DATA_BUDGET`, with exact divisor or masked tail) on the innermost contiguous output tile axis: `LOOP(N/B) × WEAK(B)`.
     - All other non-reduce `WEAK` ranges become `LOOP`.
     - This amortizes the ~29-cycle RISC handshake and DMA setup by `B×` while reusing the exact same staging code as contractions!
  4. **Inserting `STAGE(LOCAL)` cleanly**:
     - Do **not** blindly stage indirect address loads (`ids.index(...)` inside `emb.index(ids.index(...))`) as math-data `LOCAL` stages. Instead, distinguish:
       - **Data reads** (`PARAM.index(...)` on value edges): wrapped in `ld.stage(*rs, arg=StageOpts(None, AddrSpace.LOCAL)).index(*rs)` where `rs = sorted(r in ld.ranges if r.axis_type in (WEAK, UPCAST))`.
       - **Address reads** (`PARAM.index(...)` inside another `INDEX`'s offset/valid): marked/kept for **BRISC** to fetch directly into an L1 scratch buffer (never unpacked to TRISC0/1).
- **Derived multicast:** `mcast_axes(stage, sink)` is purely `[s for s in specials(sink) if s not in stage.src[0].ranges]`. No extra IR nodes needed.
- **Invariant:** Every global data read is `STAGE(..., LOCAL)` strictly within `L1_DATA_BUDGET`; every non-lane range is either `SPECIAL`, `LOOP`, or `WEAK`; still 100% executable in `sim.py`.

---

### Rewrite 5 — Hardware Engine Placement (`tt_stage5_engines`)
- **Input:** L1-staged `SINK` from Rewrite 4.
- **Goal:** Place every compute op onto its physical Tensix register file (`SrcA`/`SrcB` for FPU vs `Dst` for SFPU) using plain `Ops.STAGE(..., AddrSpace.REG)` and `Ops.STAGE(..., AddrSpace.LOCAL)` — **zero custom Ops, still 100% verifiable in `sim.py`**.

#### 5.1 Engine placement rules (simple, composable, zero hacks)
Walk each `STORE`'s value DAG bottom-up, tagging `StageOpts` / buffer names with `"srca"`, `"srcb"`, or `"dst"` (reusing `ParamArg.name`, just like `dst.py:24` already uses `name="dst"`):
1. **FPU Contraction (`MVMUL`)**:
   - Pattern: `REDUCE(ADD, MUL(a, b), *k_rngs)` (allowing `CAST` on `a`, `b`, or `MUL`, and `WHERE` K-pad gates) where `a` and `b` are `LOCAL`-staged tiles sharing a K `UPCAST` lane.
   - Placement: stage `a` into `REG("srca")` and `b` into `REG("srcb")` (TRISC0 unpacks them in parallel via `UNPACK0`+`UNPACK1`, with free hardware `transpose=1` if the K lane is on the wrong axis!). The `REDUCE` accumulates into `REG("dst")` across `LOOP(K/sg)` + `WEAK(sg)`.
2. **FPU Reduction (`GAPOOL` / `GMPOOL`)**:
   - Pattern: `REDUCE(ADD|MAX, x, *red_rngs)` on float tiles.
   - Placement: `x` → `REG("srca")`, `SrcB` ← `1.0` (`GAPOOL`) or `0` (`GMPOOL`), accumulated into `REG("dst")`. Non-float or `MUL` reductions fall back to SFPU-in-Dst.
3. **FPU Binary Elementwise & Hardware Broadcasts (`ELWADD` / `ELWMUL` / `ELWSUB`)**:
   - Pattern: float `ADD` / `SUB` / `MUL` consuming two `LOCAL` stages (including **row `1×16`**, **col `r×1`**, or **scalar `1×1`** broadcasts where one operand has fewer `UPCAST` lanes than the other!).
   - Placement: stage operands into `REG("srca")` / `REG("srcb")` (unpacked with hardware broadcast mode `BCAST_ROW`/`BCAST_COL`/`BCAST_SCALAR`!), FPU writes result directly into `REG("dst")` at 128 datums/cycle. Chained post-FPU unary/transcendental ops run **in-place in `REG("dst")`** via SFPU with zero L1 round-trip.
4. **SFPU-in-Dst (`REG("dst")`)**:
   - Everything else (unary, transcendentals, `MAX`, `WHERE`, comparisons, `CAST`/`BITCAST`, all `int32`/bitwise ops, `THREEFRY`, post-FPU epilogues): any remaining `LOCAL` operand is wrapped in `STAGE(..., AddrSpace.REG)` (`"dst"`, TRISC0 `unpack_to_dst`).
   - **Range/Special-as-value operands** (`arange`, causal mask `row < col`, RoPE): materialize via SFPU `L_LANE_X2` + runtime scalar `LOADP` (or small L1 index tile) so `compile_sfpu_dag` never sees raw `Ops.RANGE`/`Ops.SPECIAL`.
5. **Packer output (`REG("dst") → LOCAL`)**:
   - Every `STORE(global_idx, val)` wraps `val` in `STAGE(..., AddrSpace.LOCAL)` over `(WEAK, UPCAST)` (TRISC2 packs Dst → L1 ring → NCRISC writes L1 → DRAM).

---

### Rewrite 6 — Materialize Buffers & Reduction Loops (`pm_add_local_buffers` + tile `lower_reduce`)
**Still 100% standard tinygrad UOps (and still verifiable in `sim.py` by adding ~10 lines for `Ops.BUFFER`)!**

Run tinygrad's own buffer/reduce materialization passes (preserving `UPCAST` tile lanes on `REG` accumulators instead of scalarizing them):
- Every `STAGE(x, *weak_upcast, LOCAL)` becomes:
  `buf_l1 = BUFFER((*weak, *upcast), LOCAL)` → `buf_l1.index(*weak, *upcast).store(x).end(*weak, *upcast)` → `buf_l1.after(store).index(*weak, *upcast)`.
- Every `STAGE(x, *weak_upcast, REG, "srca"|"srcb"|"dst")` becomes the exact same `BUFFER(REG)` + `STORE` + `AFTER`.
- Every `REDUCE(op, body, *k_loops, *k_weak, *k_lanes)` becomes:
  - `acc_init = acc.store(id).end(*rm, *rn, *upcast)` (`ZEROACC`!)
  - `acc_upd  = acc.after(acc_init).store(acc.alu(op, tile_op)).end(*k_loops, *k_weak)` (K loop!)
  - `acc.after(acc_upd)` (consumed by SFPU epilogue or packer `STORE`!).

**Look at what the entire kernel graph is after Rewrite 6:** every single operation in the kernel is now just a **`STORE` inside its enclosing `END` loop nest**, connected to its producers and consumers by explicit `BUFFER(LOCAL)` / `BUFFER(REG)` + `AFTER` edges! Every `STORE` belongs to **exactly one** of the 5 RISC cores by its `(dst.addrspace, src_addrspaces)` alone:

| `STORE` edge | Owning role |
|---|---|
| `GLOBAL → LOCAL` | **`brisc`** (NoC0 DMA / `KAPI_STREAM_FILL` mcast / gather) |
| `LOCAL → REG("srca"\|"srcb"\|"dst")` | **`trisc0`** (UNPACK0 / UNPACK1 / unpack-to-Dst) |
| `REG → REG` (or `ZEROACC`, FPU `srca/srcb → dst`, SFPU `dst → dst`) | **`trisc1`** (FPU + SFPU) |
| `REG("dst") → LOCAL` | **`trisc2`** (Packer) |
| `LOCAL → GLOBAL` | **`ncrisc`** (NoC1 DMA / scatter) |

---

### Rewrite 7 — Memory & Register Allocation + `pm_lower_weak` (Pure UOp Pass)
Just like `tinygrad/codegen/memory.py` plans global arenas on UOps, this pass plans per-core L1 and Dst directly on the `BUFFER` UOps:
1. **L1 Ring Allocation (`L1Plan`)**:
   - Every `BUFFER(LOCAL)` crossing between roles becomes a contiguous circular ring `(addr, slot_bytes, depth, wr_ctrl, rd_ctrl)` sized dynamically (`depth ∈ {2, 4}`) to stay strictly within `L1_DATA_BUDGET` (`0x15D000`) and `CTRL_MAX` (`0x1000`).
   - Contiguous ring slots enable packer **ch1 W ADC** advance (34.3 cyc/tile vs 96.6 cyc `WRCFG`).
   - For rings whose producer `STORE` has non-empty `mcast_axes`, allocate the `KAPI_STREAM_FILL` control state block in `CTRL_BASE`.
   - For any sub-64B / `GATHER` / `SCATTER` transfer (if not handled transparently inside `k_dma` firmware), allocate one 64B-aligned L1 bounce buffer.
   - Express the ring slot address directly in UOps from the enclosing `LOOP`s: `iter_idx = flat(enclosing_loops)`, `slot = iter_idx & (depth - 1)`, `slot_addr = addr + slot * slot_bytes`.
2. **Dst Allocation (`alloc_dst` in `dst.py`)**:
   - Live-interval color every `BUFFER(REG, "dst")` in physical 8-row slots **while reserving SFPU spill slots from `DST_HALF_SLOTS`** so `double_buf` (`MATH_PACK max=2`) is sound and enabled whenever live values fit in 64 slots.
3. **Weak-dtype lowering (`pm_lower_weak`)**:
   - Run tinygrad's `pm_lower_weak` so every index/loop/ring expression has concrete `int32`/`uint32` dtypes (eliminating weak-dtype workarounds in `rv32.py`).

---

### Rewrite 8 — 5-Role Graph Projection & Sync Insertion (Pure UOp Pass — TT's `pm_implicit_barriers`)
Because Rewrite 6 put every engine step inside its real `END` loop nest, **splitting into 5 role programs is a pure graph projection — zero `KernelPlan` dataclass, zero manual loop reconstruction!**

For each role `R ∈ ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")`:
1. **Project**: keep every `STORE` owned by `R` together with its exact enclosing `END` loops and `IF` gates. Nested loops work automatically: in matmul, `brisc` and `trisc0` keep `LOOP(M, N, K)`, `trisc1` keeps `ZEROACC` in `LOOP(M, N)` and `MVMUL` in `LOOP(M, N, K)`, while `trisc2` and `ncrisc` automatically drop `LOOP(K)` and only see `LOOP(M, N)`! Multi-store kernels and 2-pass fused softmax loops project automatically too.
2. **Insert cross-role RAW/WAR sync** (exact analogue of tinygrad's `pm_implicit_barriers` `add_raw_barrier` / `add_war_barrier`):
   - **Across `BUFFER(LOCAL)` ring edges**:
     - Producer role (`brisc` or `trisc2`): insert `WAIT_SPACE(ring.rd, iter_idx)` before the `STORE` and `PUBLISH(ring.wr, iter_idx + 1)` after it.
     - Consumer role (`trisc0` or `ncrisc`): insert `WAIT_COUNT(ring.wr, iter_idx + 1)` before the first use in the enclosing `LOOP`, and `PUBLISH(ring.rd, iter_idx + 1)` after the **last** use in that `LOOP` (so fused softmax reads `X_l1` 3 times before releasing the slot once!).
     - *Deadlock-free gating invariant:* any `PADTO` `IF` gate wraps ONLY the global transfer `STORE`, never the ring `wait`/`publish`, so producer and consumer counts always stay in lockstep.
   - **Across `BUFFER(REG)` Tensix edges**:
     - `trisc0 ↔ trisc1`: `SrcA`/`SrcB` uses hardware `dvalid` (`STALLWAIT(SRCA_VLD|SRCB_VLD)` / `SETRWC` bank release); `Dst` uses `SEM_UNP_FREE` / `SEM_UNP_DONE`.
     - `trisc1 ↔ trisc2`: `SEM_MATH_PACK` (initialized `max=2` when `double_buf=True`, `max=1` otherwise) with `dst_half` toggle (`0` / `DST_HALF_ROWS`).
     - Intra-`trisc1` engine transition: `STALLWAIT(SFPU, MATH)` on FPU→SFPU; explicit `STALLWAIT(MATH, SFPU)` on SFPU→FPU (`FPU.md:33`).
3. **Output of Rewrite 8:** 5 clean, independent per-role UOp `SINK`s (`ROLE_SINK[r]`), still using standard `Ops.RANGE`, `Ops.END`, `Ops.IF`, `Ops.ENDIF`, `Ops.AFTER`, `Ops.SPECIAL`, `Ops.STORE`, `Ops.LOAD`.

---

### Rewrite 9 — Per-Role Instruction Selection (`PatternMatcher`) → **FIRST Real RV32 / KAPI / Tensix Instructions**

Only here — as a small, local `PatternMatcher` per role — do abstract `STORE` / sync UOps become concrete RV32 + KAPI + Tensix instructions. Everything else (loops `RANGE`/`END`, branches `IF`/`ENDIF`, spin-waits `BACKEDGE`, `SPECIAL`, address ALU, config dedup via `StateTracker`, GPR regalloc, branch relaxation) is **already handled by `RV32Renderer` + `SFPURenderer`**!

#### Unified 5-Kind Transfer Classification (used by `brisc` and `ncrisc` isel PMs)
Mechanically determined from a global `INDEX`'s `offset`, `valid`, `UPCAST` lanes, and `mcast_axes`:

| Kind | Condition | `brisc` / `ncrisc` isel emission |
|---|---|---|
| **`TILE`** | Affine `base + row_lane*tc + col_lane` (or transposed), `valid` lane-independent, `mcast_axes == ()`. | Single contiguous `KAPI_DMA` (whole `B`-tile or `rm×sg` slab!). Sub-64B unaligned tiles use C64/C16 bounce (or transparent firmware `k_dma`). |
| **`MCAST`** | `TILE` with non-empty `mcast_axes`. | Single `KAPI_STREAM_FILL` call! Rect = cores matching fixed `SPECIAL`s; rotating leader (`leader_x = y % gx` or `leader_y = x % gy`) spreads DRAM reads across all columns. |
| **`BROADCAST`** | Subset of tile lanes (`1×16` row, `r×1` col, `1×1` scalar). | Small DMA (C64 bounce if `< 64B`); FPU consumes via hardware `BCAST_ROW`/`BCAST_COL`/`BCAST_SCALAR` directly. |
| **`GATHER`** | Non-contiguous / indirect / lane-gated read (`emb[ids]`, strided slice, conv window). | `KAPI_L1_ZERO` slot first (masked lanes read exact `0`); coalesce stride-1 `col_lane` into **16-datum row DMAs** (`r` DMAs instead of `256`), 1 `KAPI_DMA_WAIT` per tile. |
| **`SCATTER`** | Non-contiguous or lane-gated `STORE` (`x[:10,:20]=y`, `x[:,3:19]=5`, `x[::2,1::3]=5`, KV-cache `c[:,pos:pos+1,:]=kv`). | Coalesce contiguous valid runs along `col_lane` with C16 bounce when unaligned. **Unifies partial-slice RMW, unaligned slice, strided assign, and KV-cache with zero read-modify-write races.** |

#### Per-Role Isel Summary (5 tiny `PatternMatcher`s)
- **`brisc` isel**: `STORE(l1_ring, global_idx)` → `TILE` / `MCAST` (`KAPI_STREAM_FILL`) / `BROADCAST` / `GATHER`; `WAIT_SPACE`/`PUBLISH` → `BACKEDGE` spin + `SW_ABS` + `FENCE`.
- **`ncrisc` isel**: `STORE(global_idx, l1_ring)` → async `KAPI_DMA(..., tid=TID_WR, write=1, niu=1)` (or `SCATTER` runs), `KAPI_DMA_WAIT(TID_WR, writes=1, niu=1)` before slot reuse (pipelined!), and ONE `KAPI_DMA_WAIT(TID_WR, writes=2, niu=1)` at kernel epilogue.
- **`trisc0` isel**: `STORE(dst_or_srcab, l1_ring)` → **`ctx=0` only** (eliminates 4-input cap & ctx-reset bug); pairs `UNPACK0`+`UNPACK1` with `dvalid` + free `transpose=1` / hardware broadcast for `srca`/`srcb`, or `unpack_to_dst` for `"dst"`.
- **`trisc1` isel**: `STORE(dst, 0)` → `ZEROACC`; `STORE(dst, FPU_op(srca, srcb))` → `MVMUL`/`ELWADD`/`ELWMUL`/`ELWSUB`/`GAPOOL`/`GMPOOL` via MOP+REPLAY (outer HiFi phases, rotating `rm × rn` Dst blocks); `STORE(dst, SFPU_DAG)` → `compile_sfpu_dag` + `build_sfpu_program` scaled to actual `r * tc` footprints (never hardcoded `256`).
- **`trisc2` isel**: `STORE(l1_ring, dst)` → `config(...)` + **ch1 W ADC** advance across contiguous ring slots (only `WRCFG` on wrap) + `MOP(PACR)`.

#### `> MAX_ARGS` (`16`) kernels
- Set TT's `MAX_KERNEL_BUFFERS` in `rangeify.py:pm_limit_bufs` to `<= 14` (leaving room for scalar `Variable` args) so `ops_tt.py` never hits the `16`-arg runtime cap.

---

## 5. End-to-End Walkthroughs (Same 6 Stages, Zero Special Cases)

| Workload | Rewrite 2 (Tile) | Rewrite 3 (Grid) | Rewrite 4 (Block/Slab) | Rewrite 5–6 (Engines & Buffers) | Rewrite 8–9 (Sync & Isel) |
|---|---|---|---|---|---|
| **Elementwise + bias** `(77,100) + (100,)` | Pad to `(80,112)`, `UPCAST(16,16)`. Bias is `1×16` (`UPCAST(16,)`). | **1D flat** (`gidx0`, up to 138 workers). | `LOOP` × `WEAK(B=4)` tiles per ring slot. | `ADD` → FPU `ELWADD`; `relu` → SFPU in Dst; `+ bias` → FPU `ELWADD` (`BCAST_ROW`). | `TILE` (`B=4` contiguous DMA), `BROADCAST` (`1×16`), double-buf Dst, ADC pack, pipelined NCRISC. |
| **Prefill GEMM** `(1024,1024) @ (1024,1024).T` | `UPCAST(16,16)` on M, N, K; `B` has transposed lanes `(col, row)`. | **2D rect** `(13, 10)` (`gidx0=M`, `gidx1=N`). | `rm×rn = 2×4` Dst block (`WEAK`), `sg=8` K-slab (`WEAK`), outer `LOOP(M,N,K)`. | `MVMUL` (`B` unpack `transpose=1`), outer HiFi2 phases, `REG` acc in Dst. | `A` & `B` are `MCAST` (`KAPI_STREAM_FILL`, rotating leaders); `C` packed once after K-loop. |
| **Decode Matvec** `(1,4096) @ (4096,4096)` | `A` is `1×16` (`r=1`), `B` is `16×16`, `C` is `1×16`. | **1D flat** (`gidx0=N`, 128/138 workers). | `rm=1, rn=4` Dst block, `sg=8` K-slab. | `MVMUL` (`r=1` row tile × `16×16` weight). | `A` has `mcast_axes=(gidx0,)` → full-grid `MCAST`; `B` is `TILE` streaming per core. |
| **Fused RMSNorm / Softmax** `(128,4096)` | `UPCAST(16,16)` on rows & cols. | **1D flat** (`gidx0=rows`). | Row fits in L1 → `LOOP(row)` × `WEAK(row_tiles)`; `X` staged **once** per row. | `GAPOOL`/`GMPOOL` row stats → SFPU `rsqrt`/`exp2` → FPU `ELWMUL` normalize in Dst. | 1 DRAM read of `X` per row (not 2–3×), 1 DRAM write of output. |
| **Gather `emb[ids]` / KV-cache `c[:,pos:pos+1,:]=kv`** | Physical `r×16` layouts. | **1D flat** across batch/tokens. | `ids` kept as address-side read; `emb`/`kv` staged per batch. | Pass-through copy (`LOCAL→LOCAL` or minimal Dst move). | `emb[ids]` → `GATHER` (16-datum row DMAs + `KAPI_L1_ZERO`); KV update → `SCATTER` (contiguous valid row DMA, C16 bounce if needed). |
| **Global sum `(1024,1024).sum()`** | `align_view_ranges` splits reduce into `(row, col)` → `UPCAST(16,16)`. | Phase 1: `split_reduceop` → 1D grid; Phase 2: in-kernel Split-K (`gidx0=K`). | K-slab `WEAK(sg)`. | FPU `GAPOOL` accumulate → final cross-core reduce (`KAPI_PUT` + `KAPI_ATOMIC`). | Full chip bandwidth instead of 1-core bottleneck. |

---

## 6. Implementation Milestones & Verification Ladder

Each milestone is independently testable and preserves green CI across `test/null/test_tile.py`, `test/null/test_tt_ops.py`, `test/null/test_tt_asm.py`, and hardware `test/device/tt/test_tt.py`.

1. **M1 — Clean Stages 1–2 + Core Decomp Wiring (`tile.py`, `lower.py`, `rangeify.py`, `__init__.py`)**
   - Remove `_reduce_ranges` module global in `rangeify.py`; share `is_contraction`.
   - Fix `tile.py` (`min` step, `CAST(MUL)` NaN mask, delete dead `rewrite_sink`, unify view-range split/merge including reduce ranges, expose `has_unsafe_val_op`).
   - Wire value-side `pm_decomp` + `pm_dtype_decomps` + `split_threefry` into Stage 2, and `pm_lower_weak` before Stage 6.
   - *Gate:* All `TestUopSim` tests (including `x.sum()` tiled, `bf16` matmul, `int32` div/mod, `threefry`) pass in `sim.py` with NaN-poisoned storage.

2. **M2 — Hardware-Accurate Stage 3 Grid & Explicit `SPECIAL`s (`lower.py`, `prepare.py`, `sim.py`)**
   - Read `cols`/`banks` from `ren.target.props`; search 1D flat (`<= cols*10-2`) vs 2D rect (`(cols-1)×10`) + multi-axis 1D flattening.
   - Fix `grid_cycles` (1-reader DRAM anchor, `banks/8`, L1/Dst reuse factor, per-reduce work sum, `is_contraction`, outbound NoC, launch overhead) and `no_pad` (`has_unsafe_val_op`).
   - Emit explicit `Ops.SPECIAL("gidx0"[, "gidx1"])` and add 2-line `SPECIAL` support to `sim.py`.
   - Gate `prepare.py:split_reduceop` selectively until M6 in-kernel Split-K lands.
   - *Gate:* Unit tests for p100a (`cols=12`) vs p150 (`cols=14`), 1D 138-core decode/elementwise, 2D 13×10 matmul, `int32` div/mod no-pad, and `TestUopSim` green.

3. **M3 — Budgeted Stage 4 Blocking, Slabbing & Deduplication (`lower.py`)**
   - L1-budgeted K-slabbing with padded/masked tail for prime K (no L1 overflow for any shape).
   - 2D Dst output blocking `(rm, rn)` for contractions + `WEAK(B)` batching for elementwise.
   - Shared row-resident L1 staging for fused row-reductions (RMSNorm / Softmax).
   - Separate address-side indirect gather reads from data-side `STAGE(LOCAL)`.
   - *Gate:* `sim.py` passes on prime K (`K=503`), batched elementwise, matmul, RMSNorm, Softmax, `emb[ids]`; assert `stage_bytes` strictly within `L1_DATA_BUDGET`.

4. **M4 — Pure-UOp Buffer Materialization, Role Projection & FPU Elementwise/Broadcast + Gather/Scatter (`roles.py`, `dst.py`, `sim.py`)**
   - Implement Rewrites 5–9: FPU `ELWADD`/`ELWMUL`/`ELWSUB` + hardware row/col/scalar broadcasts + SFPU-in-Dst epilogues → `pm_add_local_buffers` + tile `lower_reduce` (verifiable in `sim.py`!) → L1 ring & Dst alloc + `pm_lower_weak` → 5-role UOp graph projection + RAW/WAR sync → 5 small per-role isel PMs.
   - Support arbitrary tile sizes `r ∈ {1,2,4,8,16}` (no hardcoded `256`), `ctx=0` only (no 4-input cap), double-buffered Dst with reserved SFPU spill slots, packer ch1 W ADC advance, pipelined NCRISC writes (`writes=1` / `writes=2`), and unified `GATHER` / `SCATTER` (with C64/C16 bounce alignment — either in `k_dma` firmware or L1 scratch).
   - *Gate:* Rewrite 6 verified in `sim.py`; full elementwise, FPU binary+broadcast, `r < 16` row-tile, gather (`emb[ids]`), partial-slice/strided assign, KV-cache update, and `int32`/`bf16`/`fp16`/`fp32` tests pass on Blackhole hardware (`test/device/tt/test_tt.py`).

5. **M5 — FPU Contractions (`MVMUL`), Multicast (`KAPI_STREAM_FILL`) & Reductions (`GAPOOL`/`GMPOOL`)**
   - Add `MVMUL` (outer HiFi phases, rotating `rm × rn` Dst blocks, free unpacker transpose) + `MCAST` via `KAPI_STREAM_FILL` with rotating leaders.
   - Add FPU row/col/full reductions (`GAPOOL`/`GMPOOL`) + fused RMSNorm/Softmax/LayerNorm single-kernel lowering.
   - *Gate:* Odd-shape GEMM, transposed GEMM, decode matvec, conv2d fwd+bwd, RMSNorm, Softmax, and mini-Llama3 prefill+decode pass bit/atol checks on hardware and match expected DRAM/FPU bandwidth utilization under `TT_PMC=1`.

6. **M6 — In-Kernel Split-K & Multi-Store Polish**
   - Add Split-K cross-core reduction (`KAPI_PUT` + `KAPI_ATOMIC` barrier) in Stage 3/6 and re-enable unconditional `split_reduceop` skip in `prepare.py`.
   - Multi-store support + `MAX_KERNEL_BUFFERS` alignment for `MAX_ARGS = 16`.
   - *Gate:* `x.sum()`, `x.sum(0)`, narrow-N decode matvec, and MNIST train step run full-chip on hardware.
