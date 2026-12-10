# TT (Blackhole) lowering

Goal: a lean lowering that stays in UOps end to end and uses tinygrad's own machinery. The graph handed to
`TTRenderer.lower_sink` is already shaped for the hardware; the lowering never repairs graph structure.

## Reference material: read before designing a kernel shape, don't guess hardware behaviour
- **Fast hand-written kernels and their sync protocols:** `/home/boop/tenstorrent/blackhole-py-archive`, TTRV sources
  under `examples/`: complete kernels in `prefill/` (`projection`, `summa_projection`, `vector`, ...) and the
  llama/qwen/inkling dirs; `common/` (`copy_tile`, `matmul_phases`, `reduce_lanes`, `vector_math`, ...) are macro
  libraries they include, readable but not buildable alone. Lower a complete kernel to see exactly what each RISC runs:
  `cd blackhole-py-archive && python -m ttrv expand examples/prefill/projection.ttrv` (the
  per-role program, incl. CB/semaphore handshakes) or `python -m ttrv build <file.ttrv>` (artifacts in `<file>.build/`,
  RISC-V `.S` per role). They answer "how do the five RISCs hand off", "what goes on the FPU vs the SFPU", "how deep are
  the CBs", "how are NoC reads paced/coalesced". `ttrv/hw.py` and `ttrv/movement.py` hold the sync rules (CB stream
  counters, Tensix semaphores, the PC_BUF load/consume bug); `research.md` holds the measured rooflines and planner math.
- **Measured hardware costs:** `/home/boop/tenstorrent/boop-docs` (`README.md` is a timing reference, `notes/`): `FPU.md`,
  `SFPU.md`, `UNPACK.md`, `PACK.md` (incl. L1 accumulate), `RISCSYNC.md` (RISC↔RISC handshakes), `noc_findings.md`
  (NoC/DRAM/dispatch), `core_scaling.md` (138 workers, multicast), `LAYOUT.md`, `KERNELS.md` (measured llama kernels:
  the numbers our kernels should approach). Cost-model constants come from here, with the note they came from.
- **ISA semantics:** `/home/boop/tenstorrent/tt-isa-documentation` (Blackhole tree; shared pages point at Wormhole).
- **Firmware / KAPI:** `/home/boop/tenstorrent/blackhole-py/tinybh/fw` (see "Firmware and core identity").

## What arrives at `lower_sink` (done, in core)
- **Logical kernels.** Shapes, RANGEs and indices are logical; `REDUCE` is intact. Each tiled `PARAM` carries a
  `TileLayout` (`codegen/tile.py`): logical shape, view `(*outer, R, C)`, tile `(r, 16)` with `r ∈ {1,2,4,8,16}`.
- **Storage rules** (`default_tile_layout`, `stage_tile_layout`):
  - tile the last two non-singleton dims; a last dim narrower than 16 merges into the one before it
    (conv weights are `(Cout, Cin·kh·kw)`, NCHW with small W is `(N, C, H·W)`);
  - a per-row reduction result (softmax max/sum, norm statistics) is a row vector `(*outer, 1, S)` of `(1,16)` tiles,
    heads/batch outside the tile: what a row reduce leaves in Dst (GAPOOL of the transposed tile fills one Dst row) and what
    a column broadcast reads (TRNSPSRCB turns it into SrcB column 0). Matmul / dW / matvec outputs stay matrices.
- **Tagged calls.** `CallInfo.tag` + `Compiled.lower_call` swap a tagged CALL's body before inlining. Convs (fwd, dx, dw)
  are tagged; `conv.py` lowers them to per-image im2col / col2im + one matmul. Pooling is untagged for now.

## Kernel contract
Every kernel is one of: **map** · **row/col reduction** · **matmul** (transposed operand via the unpacker, elementwise
prologue on operands, epilogue, possibly several accumulators) · **tile transpose** · **data movement** (any per-tile
index map: im2col/col2im, pooling, embedding rows, flatten).
Operand reads: whole tile · transposed tile · row broadcast · column broadcast · scalar · row vector as column
(transpose a `(1,16)` tile, column-broadcast). Anything else is a named compile error, never a silent scalar fallback.

## Pipeline (all UOp rewrites)
1. **Schedule = `Opt`s on tinygrad's `Scheduler`.** `PADTO 16` on tiled axes (partial tiles become valid gates; padded
   reduce iterations add the identity), `SPLIT 16 → UPCAST` for tile lanes (a matmul's M/N/K lane triple is `OptOps.TC`, see below),
   `SPLIT → GLOBAL` for the core grid, `SPLIT → LOOP` for K slabs / blocks. The opt list lives in
   `KernelInfo.applied_opts`: visible in VIZ, cached, replayable (`opts_to_apply`), searchable (BEAM).
2. **Decide with a cost model, separately.** `cost(M,N,K,dtype,grid,block,slab) → max(DRAM, NoC, FPU cycles)` plus
   L1 bytes, a pure function calibrated against measured numbers (boop-docs / blackhole-py-archive `research.md`) and
   unit-tested. A TT `hand_coded_optimizations` enumerates opt lists and picks the cheapest; BEAM corrects it on hardware.
3. **Derive mechanics, don't choose them.** Multicast: an operand whose tile address doesn't depend on a `GLOBAL` axis
   is shared along it. L1 = sum of `STAGE` sizes, Dst = accumulator blocks; overflow raises `KernelOptError` at opt time.
4. **Placement: legal → choose → materialize** (section below). A PM tags each compute node with the engines that
   may run it; one pure function over the SINK picks the cheapest assignment; a PM inserts a move (`STAGE`) on every
   edge whose producer and consumer spaces differ. `STAGE(AddrSpace.LOCAL)` = L1 circular buffer,
   `STAGE(AddrSpace.REG)` = SrcA / SrcB / Dst. Still a plain UOp graph, still `eval_uop_sink`-able.
5. **TT ops.** A PM replaces each staged node by one TT op (vocabulary below). Loops stay `RANGE`/`END`.
6. **Roles.** A PM assigns every TT op to the one RISC that issues it (fixed by op, table below). Still one graph.
7. **Sync.** A PM over cross-role edges inserts `WAIT`/`SIGNAL` (below). No lifetime tables, no hand ordering.
8. **Verify.** `sim.py` runs the synced TT-op graph, one coroutine per role under random interleavings: values match the logical kernel, every channel's counts balance,
   no deadlock, L1 / Dst / semaphores fit (`KernelOptError` otherwise). Isel never runs on an unverified schedule.
9. **Isel.** Per-role PatternMatchers, TT op → RV32 / Tensix (`rv32.py`, `sfpu.py`, `dst.py`, `isa.py`, `tiles.py`),
   roughly 1:1. Tile addresses via `TileLayout.view_coords_to_phys` (tile base + lane offset). Isel decides nothing.

## Firmware and core identity
- The firmware is blackhole-py's `tinybh/fw` (`ops_tt.py` downloads the release build, or `TT_FW=<dir>`); kernels call
  its kernel API at `KAPI_BASE`. Read `blackhole-py/tinybh/fw/*.c` / `hw.h` for what each KAPI call and L1 slot does.
- At boot, BRISC writes each core's identity to low L1, read-only for kernels and readable by all five RISCs:
  `CORE_X` 0x10, `CORE_Y` 0x14, `CORE_ID` 0x18 (= x·GRID_Y + y, dense 0..NUM_WORKERS-1), `CORE_NOC` 0x1C,
  `GRID_X`/`GRID_Y`/`NUM_WORKERS` 0x20–0x28 (`runtime/autogen/tt/hw.py`).
- In the graph the core is an `Ops.SPECIAL` (`core.id`, or `core.x`/`core.y` for a 2-D grid), substituted for the
  `GLOBAL` ranges when the grid is fixed. Isel turns each one into a single `LW` of its L1 slot (`rv32._isel_special`);
  nothing else in the lowering knows which core it is on. Every core runs the same role programs.

## Placement (step 4): spaces, legality, cost
Placement is instruction selection over typed locations, not a rule about which root op may use the FPU. It is three
passes, and the lowering after it must generate correct code for **every** legal assignment, not just the chosen one.

**Spaces.** Every value lives in a space = (location, layout, precision):
- location: DRAM · L1 (CB slot) · SrcA · SrcB · Dst. (LRegs are internal to one SFPU program.)
- layout: whole tile · row broadcast · column broadcast · scalar · transposed.
- precision: exact (fp32 / the dtype) or TF32 (anything that passed through SrcA/SrcB as float32).

**Engine ops** (each one a fixed signature over spaces; this table is the legality PM):

| engine | op | reads → writes | dtypes |
|---|---|---|---|
| FPU | `ELWADD`/`ELWSUB` | SrcA, SrcB → Dst | float |
| FPU | `ELWMUL` | Dst += SrcA·SrcB (seed Dst with `c` → `a*b + c` in one op) | float |
| FPU | `MVMUL` | Dst += SrcB @ SrcA; by a ones SrcB it is the **sum** reduction (each 16-row face → column sums) | float |
| FPU | `GMPOOL` | Dst = max(Dst row, column-max of a 16×16 SrcA face): the **max** reduction; **min** = −max(−x) | float, int8 → int32 |
| FPU | `MOVA2D`/`MOVB2D`, `MOVD2A`/`MOVD2B`, `TRNSPSRCB` | moves and transposes inside the math thread (below) | as the move |
| SFPU | any ALU DAG | Dst → Dst, fp32 / int32 | all |

- **Don't use `GAPOOL`.** It is `MVMUL` with 4×16 Dst/SrcB and no SrcB row broadcast, at half `MVMUL`'s rate
  (tt-isa-documentation `GAPOOL.md`). Sums are `MVMUL` by ones.
- **`GMPOOL` ignores SrcB except as a power-of-two scale.** Keep SrcB at 1.0 so nothing is scaled. `ZEROACC` first
  for a fresh max, since GMPOOL reads undefined Dst rows as −inf.
- **Both FPU reductions reduce along SrcA's rows.** Reducing the other axis transposes SrcA at unpack, which is free
  on unpacker 0.
- The SFPU is the only engine for transcendentals, `DIV`/reciprocal, compares / `WHERE`, casts, and integer / bitwise
  ops other than the int8 max above.

**Moves** (edges between spaces; each has an issuing role, a cost and a precision effect):

| move | how | role | precision |
|---|---|---|---|
| DRAM → L1, L1 → DRAM | `READ` / `WRITE` | ncrisc / brisc | exact |
| L1 → SrcA (optionally transposed) | unpacker 0 | trisc0 | TF32 for float32 |
| L1 → SrcB (optionally row/col/scalar broadcast) | unpacker 1 | trisc0 | TF32 for float32 |
| L1 → Dst | unpack to Dst | trisc0 | exact |
| Dst → SrcA / SrcB | `MOVD2A` / `MOVD2B` | trisc1 (same thread: no channel) | TF32 |
| SrcB → Dst (broadcast) | `MOVB2D` | trisc1 | as SrcB |
| SrcB row vector → column | `TRNSPSRCB` | trisc1 | as SrcB |
| Dst face → transposed Dst face | `MOVD2B` (rows 16–31) → `TRNSPSRCB` → `MOVB2D` (tt-llk `llk_math_transpose_dest.h`) | trisc1 | TF32 |
| Dst → L1 (optionally `+=`) | pack | trisc2 | exact / the L1 dtype |

Hardware facts these tables encode:
- **Only unpacker 0 transposes, and it only writes SrcA** (`REG2_Haloize_mode`; unpacker 1 → SrcB silently ignores
  it, unpack-to-Dst with transpose is unsupported; tt-isa-documentation `UNPACR_Regular.md`).
- **Only SrcB broadcasts.** So `a - b` with `b` broadcast is `-(b - a)`.
- **`MVMUL` is `Dst += SrcB @ SrcA`.** So a matmul's B (the N side) goes to SrcA, and `A @ B.T` is free.
- **SrcA/SrcB are consumed once.** The FPU op that reads a bank clears its dvalid, so a value with two FPU readers
  needs two moves into Src, and the banks are FIFOs taken in unpack order.

**Constraints** (make an assignment illegal; they are not costs):
- **fp32-only values never enter SrcA/SrcB.** Every node inside a decomposed transcendental (exp, log, sin, atan,
  acosh, pow..., including the add/mul/where chains of its polynomial) is marked fp32-only where it is decomposed. So
  a transcendental is one SFPU program in full fp32, by rule rather than by accident. A transcendental test failing on
  precision is a placement bug, never a "known limit".
- **Capacity:** Dst rows per half, L1 bytes, two banks each of SrcA/SrcB. Over capacity → illegal, or a cheaper
  spill (pack `+=` to L1, see "L1 is a free accumulator").
- No legal assignment → named `KernelOptError`, never a silent fallback.

**Pipeline of step 4:**
1. **Legal** (PM): tag each node with the engines it may use, from (op, dtype, fp32-only mark).
2. **Choose** (one pure function `place(sink) → {node: engine}`, no search, no hardware): exact DP over the
   per-tile DAG. The DAG is tens of nodes with one to three choices each, so exact is cheap. The objective is the
   pipeline **bottleneck**: the roles run concurrently, so cost = max over resources of cycles per tile:
   - DRAM/NoC (ncrisc, brisc);
   - unpacker (trisc0);
   - math, FPU + SFPU (trisc1);
   - packer (trisc2).

   Ties go to fewer moves and fewer channels (less code, less sync).
3. **Materialize** (PM): insert the move `STAGE`s on every edge whose producer and consumer spaces differ. TT ops,
   roles and sync (steps 5–7) follow as before: a move through L1 is a channel, and a move inside trisc1 needs only
   the `Dst.md` hazard waits, which isel derives from the move's kind.

What falls out:
- **Inside one math stream, switching engines costs no sync.** trisc1 issues both FPU and SFPU instructions. The
  expensive boundaries are the ones through L1.
- **An L1 round trip may be free.** It loads trisc0/trisc2, which may be idle while trisc1 is the bottleneck.
- **Most elementwise kernels are DRAM-bound.** There every assignment costs the same, and the tie-break picks the
  simplest.
- **An SFPU value feeding a reduction or contraction moves `MOVD2A`/`MOVD2B`**, not pack → L1 → unpack.
- **Reductions run on the FPU as far as they can.** `MVMUL` by ones (sum) and `GMPOOL` (max, and min as −max(−x))
  reduce a tile to one row. The remaining lanes of that row are reduced either by the FPU, with a transposing move
  and a second pass, or by the SFPU, whichever the cost model says. The SFPU handles integer sums and bool
  reductions. A reduction done entirely on the SFPU is too slow; the cost model must show it.
- **Matmul prologues and epilogues are the same problem.** `MVMUL` is one more engine op with a fixed signature,
  so the matmul session plugs into this pass rather than adding special cases.

**Cost numbers.** These live in one table in code with the note each came from (boop-docs `FPU.md`, `SFPU.md`,
`UNPACK.md`, `PACK.md`, `noc_findings.md`) and are unit-tested. Examples:
- FPU ELW / pool / `MVMUL`: about 1 cycle per 8×16 block per fidelity phase.
- `MOVD2A`/`MOVB2D`: about 1 cycle per op, plus about 3 cycles before a dependent op.
- Pack: about 18 (bf16) or 35 (fp32) cycles per 1024 datums.
- Unpack to SrcA: about 73–91 cycles per tile through the full lowering.

The same function costs a schedule (step 2's cost model calls it per candidate opt list). With `TT_PMC`, print the
predicted bottleneck next to the measured per-role cycles, so the model is checked on every profiled run.

**Testing compositionality.** `TT_PLACE=cost` (default), `sfpu` (everything legal on the SFPU), `fpu` (everything
legal on the FPU), or `random:<seed>` (any legal assignment). test_ops passes under every mode. That is what makes
"the lowering handles every legal assignment" true rather than hoped for. The cost model only picks among them.

**float32 on the FPU is TF32, and that's accepted.** SrcA/SrcB hold 19-bit values (TF32), so FPU math on float32
  rounds its operands; Dst accumulates in fp32. Don't route float32 to the SFPU to get exact fp32, and don't split
  operands into hi/lo halves. Tests compare TT float32 results at TF32 tolerance, like `ALLOW_TF32` on CUDA.

## TT ops (step 5): the whole vocabulary
`class TTOps(FastEnum)` in `renderer/tt/ops.py`, built with `UOp.ins` like `RVOps`/`SFPUOps`. Every op moves or
computes one staged block (its `STAGE` axes); its address / tile index is an ordinary UOp expression of the ranges.

| op | src → dst | issued by | isel lowers to |
|---|---|---|---|
| `READ` | DRAM / remote L1 tile(s) → L1 CB slot | ncrisc | `KAPI_DMA` (row-granular for gathers) |
| `MCAST` | L1 CB slot → same slot on a core rect (sender side; rect = `GLOBAL` axes the address doesn't use) | ncrisc | `KAPI_MCAST` / `KAPI_STREAM_FILL` |
| `WRITE` | L1 CB slot → DRAM tile(s) | brisc | `KAPI_DMA` write |
| `UNPACK` | L1 CB slot → SrcA \| SrcB \| Dst; arg: port, transpose (SrcA only), broadcast {none,row,col,scalar} | trisc0 | UNPACK cfg + `UNPACR` |
| `FPU` | SrcA, SrcB → Dst rows; arg: `ELWADD`/`ELWSUB`/`ELWMUL`/`MVMUL`/`GMPOOL`/`MOVA2D`/`MOVB2D`/`MOVD2A`/`MOVD2B`/`TRNSPSRCB`, accumulate flag | trisc1 | MOP / replay of the instruction (+ `ZEROACC` when not accumulating) |
| `SFPU` | Dst rows → Dst rows; src[0] is the ALU DAG over `dst_load`s | trisc1 | `compile_sfpu_dag` |
| `PACK` | Dst rows → L1 CB slot; arg: dtype, accumulate (`+=` into L1) | trisc2 | PACK cfg (`Pack_L1_Acc` when accumulating) + `PACR` |
| `WAIT` | block until channel count ≥ n | any | channel-specific (below) |
| `SIGNAL` | add n to channel count | any | channel-specific (below) |

That is all of it: 7 data ops + 2 sync ops. If a kernel seems to need a new op, the kernel contract or the
storage rules are wrong, not the vocabulary. Data-movement kernels (im2col, pooling, embedding, flatten) are only
`READ`/`WRITE` with index-mapped addresses; tile transpose is `UNPACK(transpose)` → `FPU(MOVA2D)` → `PACK`.

**L1 is a free accumulator.** `PACK(accumulate)` adds Dst into the L1 tile instead of overwriting it, at the same
cost as a plain pack (boop-docs `notes/PACK.md`, `l1acc` cases). So an accumulator never has to live in Dst for the
whole reduction: pack partial sums into an L1 buffer each K slab and keep only the current block in Dst. If a later op
needs the total in Dst, `UNPACK` it back. Use this whenever the accumulators exceed Dst (big matmul output blocks,
large or multi-output reductions), and let the cost model trade Dst-resident vs L1-resident accumulation. Only the
packer's accumulate is safe: the NoC's L1 accumulate (`NOC_CMD_L1_ACC_AT_EN`) has a hardware bug, never use it.

## Roles (step 6)
Fixed by op, never by graph shape: `READ`/`MCAST` → ncrisc (NoC 0), `WRITE` → brisc (NoC 1), `UNPACK` → trisc0,
`FPU`/`SFPU` → trisc1, `PACK` → trisc2. A role's program is the TT ops it owns plus the `RANGE`s they sit in, in the
graph's topological order. Every role walks the same loop nest, so per-channel counts balance by construction.

## Sync (step 7)
A **channel** is a cross-role (or cross-core) edge: producer op → buffer → consumer op. One PM rule per edge kind
wraps the producer in `WAIT(free, n)` … `SIGNAL(full, n)` and the consumer in `WAIT(full, n)` … `SIGNAL(free, n)`,
where `n` = tiles in the edge's `STAGE` block and the ops land inside whichever loops already enclose each side.
Buffer depth follows the performance rules below: ≥ 2 slots on every edge inside a `LOOP`, never 1.

| edge | channel | isel |
|---|---|---|
| ncrisc `READ` → trisc0 `UNPACK`, trisc2 `PACK` → brisc `WRITE` | L1 CB | overlay stream counters `CB_PUSHED` / `CB_POPPED` (archive `ttrv/hw.py`) |
| trisc0 `UNPACK` → trisc1 `FPU` (SrcA/SrcB) | none: hardware dvalid | no ops emitted |
| trisc0 `UNPACK(Dst)` → trisc1 `SFPU` | Tensix semaphore `UNPACK_TO_DEST` | `SEMPOST`/`SEMWAIT` |
| trisc1 → trisc2 (Dst) | Tensix semaphore `MATH_PACK` (Dst halves) | `SEMPOST`/`SEMWAIT` / `SEMGET` |
| `MCAST` sender → receivers on other cores | L1 semaphore pair (ready / ack) | `KAPI_ATOMIC` + polled `LW` |

## Performance rules (what sank the previous backend; check these from step 1, not at the end)
The old backend was correct but slow for three reasons. Each is a hard rule, checked in step 8 and by tests.
1. **Coalesce NoC traffic: requests of ≥ 512 B, ideally 2–4 KiB.** Measured (boop-docs `notes/noc_findings.md`):
   - A DRAM bank serves one request per **~18 cycles at least**, and moves **~47 B/cycle**. So below ~850 B a
     request is bound by the request count, not the bytes: 256 B and 512 B cost the same 18–20 cycles.
   - One core reading alone saturates at 4 KiB+ requests with 8 outstanding (2 KiB 27, 4 KiB 54, 8 KiB 60 B/cycle).
   - The whole chip tops out at **~350 B/cycle on NoC0**, the DRAM banks' limit. With ~120 cores that is only
     ~3 B/cycle each. Per-core request depth matters less than request size and request count.
   - DRAM is 4 KiB pages striped over the banks (`ops_tt.py` `DRAM_PAGE`). A contiguous run is contiguous within
     a bank only inside one page, so a request never usefully exceeds 4 KiB. **Split runs at page boundaries.**
     Several page-sized requests in flight to different banks is the ideal.

   How runs are made:
   - **A CB slot holds a block of B tiles**, so one `READ` fills a slot.
   - B is an opt (`SPLIT` of the tile loop into the stage), chosen by the cost model so a slot is 2–4 KiB: B = 2–4
     fp32 tiles or 4–8 bf16 tiles.
   - Step 5 derives the requests from the affine address: consecutive tiles with stride = tile bytes merge into one
     request, split at 4 KiB page boundaries. Isel never sees one request per tile.
   - A slot that isn't one run (a gather, or tiles of a row from different storage rows) is filled by several
     requests **issued back to back, with one completion wait before the `SIGNAL(full)`**, never wait-per-request.
   - **Dealing tiles to cores must keep runs contiguous.** Round-robin dealing by single tiles (`t = core + P·i`)
     gives every core a stride of P tiles and defeats coalescing. Deal blocks of B tiles round-robin
     (block-cyclic: `t = (core + P·i)·B + j`). That keeps the load even to within one block and every block one run.
   - Stagger the start addresses of concurrent streams: streams whose starts differ by multiples of 2 MiB conflict
     inside a bank (33 vs 18 cycles per request).
   - **Reads go on NoC0, writes on NoC1.** NoC1 reads climb the DRAM columns and contend: 88 cores get 163 B/cycle
     on NoC1 against 350 on NoC0. NoC1 writes spread out (338).
   - Step 8 reports requests per kernel and bytes per request. A gather (im2col, embedding) is the only kernel
     allowed requests under 512 B, and it still merges each row's run.
2. **Overlap data movement with compute using shallow CBs of big slots.** Depth is **3 on DRAM-fed edges** (4 at
   most) and 2 elsewhere inside a `LOOP`.
   - Bandwidth comes from slot size (rule 1) and from the requests in flight inside a slot, not from depth.
   - Depth beyond 3–4 only spends L1, which belongs to accumulators (L1 `+=` partial sums, matmul output blocks).
   - Little's law sizes it: bytes in flight per core = (depth − 1) × slot ≥ that core's share of bandwidth × read
     latency.
   - The reader issues blocks i+1 and i+2 before the consumer finishes block i; the writer drains behind the packer.
   - The cost model trades slot bytes × depth × CBs against the accumulators' L1 at opt time.
   - Step 8's sim checks the reader can run ahead by the full depth. A schedule where every role waits on the
     previous one in lockstep is a failure, not a pass.
3. **Use the whole chip.** 138 worker cores (14×10 minus CQ/DMA, column 13 has 8 rows; read from
   the device: `ren.target.props` `workers`; never hardcoded). The default policy fills the grid: `GLOBAL` splits until
   `cores × work-per-core` covers the kernel, and a kernel left on < ~all cores needs a cost-model reason (too
   little work to pay dispatch, ~1.5k cycles). **Reductions never collapse to one core**: a reduce whose output is
   smaller than the grid splits its reduce axis across cores (tinygrad's `split_reduceop` in `codegen/prepare.py`
   already does two-stage reductions; tune `REDUCEOP_SPLIT_THRESHOLD` for TT, or `SPLIT` the reduce axis to `GLOBAL`
   with the partials combined by a second kernel). Matmul with small M/N splits K the same way (split-K).
   Step 8 prints the core count per kernel; tests assert it for the big shapes.
   **Any tile count shards evenly, to within one tile per core.** Never pick "the largest divisor ≤ workers" (a prime
   tile count lands on one core). The work unit is the tile: the parallel (non-lane, non-reduce) tile axes are one
   tile index `t ∈ [0, T)`, `PADTO` rounds `T` up to a multiple of the cores used (P = min(T, workers)), and
   `SPLIT → GLOBAL` deals it out block-cyclically in blocks of B tiles (`t = (core + P·i)·B + j`, rule 1; B = 1 only
   when nothing coalesces), or as contiguous ranges of ⌈T/P⌉ when neighbouring tiles share operand reads (the cost
   model picks). The padded iterations are a whole-step
   valid gate: every role skips that iteration (no `READ`, no math, no `WAIT`/`SIGNAL`), so channel counts still
   balance, and per-core trip counts differ by at most one. This is ordinary `PADTO` + valid gating at the tile
   level, never a masked partial-tile transfer and never a core-count special case.

## Matmul: port the old emitter's mechanics, not its structure
**There is only one matmul: the cross-core efficient one** (grid split, multicast slabs, K slabs, L1 accumulation, the
cost model). Never write a simple per-core / non-multicast matmul as a stepping stone; it's wasted work. Matmul is a
separate work item for a dedicated session. Until then contraction kernels (matmul, conv, einsum) raise a named
`NotImplementedError` and their test_ops cases stay failing. Only 23 of 362 test_ops tests contain one.

The previous backend's `renderer/tt/matrix.py` (`git show 1402df50f:tinygrad/renderer/tt/matrix.py`, deleted in
60c64cf88) was a very high-performance matmul; its tuning history is `git log 1402df50f --grep="TT matmul"` (grid search
cost model calibrated on ~10 B/cycle slab feed, K slabs, M×N passes when the window exceeds L1, multicast slabs, last
blocks computing only kept faces, transposed B through the SrcA unpacker, epilogue operands beside the accumulator,
fidelity phases). Reuse those mechanics and measured numbers: the block / slab / pass choices become Opts (`OptOps.TC`
for the lane triple, `SPLIT → GLOBAL / LOOP` for grid and slabs) picked by the cost model; the instruction sequences
(MOP/replay of `MVMUL`, unpack configs, fidelity phases) become isel patterns for `FPU(MVMUL)` / `UNPACK`. Don't paste
`emit_matrix` back as a special-case compiler: it walks a schedule and emits, which this design forbids.

## Copy from tinygrad, don't invent
- **Sync PM = `pm_implicit_barriers`** (`codegen/__init__.py`): `add_raw_barrier` matches an `AFTER` on a LOCAL
  buffer whose deps store to it (read-after-write → our `WAIT(full)`/`SIGNAL(full)`), `add_war_barrier` matches the
  `END` of a loop that both stores and loads it (write-after-read → `WAIT(free)`/`SIGNAL(free)`). Same two rules, with
  a channel instead of one workgroup `BARRIER`, matched on cross-role edges instead of `AddrSpace.LOCAL`.
- **CB allocation = `add_local_buffer`** (`codegen/__init__.py`): `STAGE(LOCAL)` → a sized L1 buffer, the way GPUs get
  `DEFINE_LOCAL`. L1 offsets are then a sum over buffers, like any local memory.
- **`MVMUL` = a tensor core.** `Renderer.tensor_cores` + `OptOps.TC` (`renderer/tc.py`, `Scheduler._apply_tc_opt`)
  already pick the M/N/K ranges of a `REDUCE(ADD, MUL)`, PADTO them and upcast fragments into `Ops.WMMA`. A TT
  `TensorCore` (16×16×16, `threads=1`, every fragment bit an element) would make "lane triple → MVMUL" an
  existing opt (BEAM-searchable) and isel a single `WMMA → FPU(MVMUL)` rule. Try this before hand-splitting
  matmul lanes; if `threads=1` or 256-element fragments break `_apply_tc_opt`, fix that generically in core.
- **Isel = `ISARenderer`'s matchers** (`renderer/x86.py`: `pre_isel_matcher`, `isel_matcher`, regalloc matchers).
  `TTRenderer` already subclasses it; each role's TT ops → `RVOps` / Tensix words go through those hooks.
- `renderer/amd/` is only an encoder / decoder DSL (like `isa.py`, `disasm.py`); nothing to borrow for the TT-op layer.

## Build order: end to end, multi-core from day one
Goal: `DEV=TT python -m pytest test/test_ops.py` passes on hardware. Build all 9 pipeline steps at once on the
simplest kernel, then widen coverage; never finish one step for every op before starting the next.
- **Sharding is nearly free, so it is not a later milestone.** The grid is just `GLOBAL` ranges from `SPLIT → GLOBAL`
  opts; each core runs the same role programs with its core id substituted for those ranges, and multicast falls out
  of step 3 (an address that doesn't use a `GLOBAL` axis). Single core is merely the grid of size 1. Every kernel
  goes through the multi-core path from the first commit.
- Rough order of coverage (each one in sim at step 8, then on hardware): elementwise FPU and SFPU maps on the full
  grid → row/col reductions incl. split reductions (softmax, RMSNorm, partial tiles) → matmul via `OptOps.TC`,
  transposed B, prologue/epilogue, K slabs with ≥ 2-deep CBs → data movement (gather, pad, flatten, im2col/col2im,
  convs) and tile transpose → the rest of `test_ops`. Then cost model + BEAM on hardware for speed.
- Track the `test_ops` pass count as the progress metric; every failure is either fixed in the pipeline or a named
  `NotImplementedError`/`KernelOptError` for an op outside the kernel contract, never a special case.

## Rules
- No graph repair in the lowering: if a graph shape is awkward, fix storage or tag the op upstream of `lower_sink`.
- Decisions are opts, mechanics are derived, emission only reads axis types and staged buffers.
- Tile padding holds garbage (sim NaN-poisons it). An in-tile PADTO gate may be dropped only where padded lanes never
  reach a kept value (store destinations, elementwise into padded output lanes). Where a padded lane reaches a REDUCE
  (sum, max, matmul K), keep it as an identity select or a zero-padded unpack the packer guarantees.
- Every step between `lower_sink` and isel is a `graph_rewrite` with a PatternMatcher. No Python walk that both
  schedules and emits (the old `lower_roles` / `project()` shape): if a pass needs a hand-ordered list, it's wrong.
- No device checks in core tinygrad (`codegen/`, `uop/`) beyond the hooks above (`TileLayout`, `CallInfo.tag`).
- Known leftovers: decode GQA (heads share tile rows, different K tiles → one-row matmuls per head); pooling / col2im
  backward are correct but slow generic gathers (tag pools + explicit col2im when CNN training speed matters).

## Hardware facts the pipeline depends on (learned on the cards; each cost a hang or a wrong result)
- **SrcA/SrcB are FIFOs.** The FPU takes Src banks in the order trisc0 unpacked them, not by identity, and an FPU op clears
  their dvalid. So an `UNPACK(srca|srcb)` belongs to exactly one FPU op (`TileStage.consumer` keeps hash-consing from merging
  two), and trisc0's unpacks per port must be in trisc1's FPU order: role programs order such an unpack as its FPU op, and
  `verify_channels` checks both. (The `x**3` hang: two FPU ops shared one hash-consed SrcB unpack.)
- **Register values live one iteration.** Dst alternates halves every iteration of its buffer's loops, and Src banks are
  consumed: anything a trisc1 op reads from a register (unpacks, the ones row, a MOVB2D broadcast, an ELW/SFPU value) is
  produced in that op's loops (`pm_operand_loops`), even when it is loop-invariant. Only an accumulator outlives its loops.
- **Channel iteration = the buffer's loops.** A buffer (CB slot, Dst half) is indexed by its producer's loops that every
  consumer also runs in. A side running in more loops (an accumulating producer, a consumer re-reading a hoisted tile) waits
  on its first iteration of them and signals on its last.
- **Role programs are a priority topological order** (fewest enclosing loops first, an op's WAITs/SIGNALs issued right
  around it): loop-invariant producers (a constant fill) then come before the loops that read them; plain DFS order deadlocks.
- **ELWMUL / GAPOOL / MVMUL accumulate into Dst** (every fidelity phase adds): clear the faces (`ZEROACC`, 16-row mode per
  face, so Dst values sit on 16-row faces) or seed the row first. Only ELWADD/ELWSUB without `AddDst` overwrite.
- **FPU arithmetic** (tt-isa `MatrixUnitArithmetic.md`): a zero operand gives an exact zero product that doesn't affect
  alignment, so `0 × NaN = 0`; SrcA's mantissa bit 0 never reaches a multiplier (HiFi4 still uses 9 of TF32's 10 bits), and a
  lane sums 8 products aligned to their max with 10 fractional bits. GAPOOL sums are therefore TF32-accurate relative to the
  largest term, not to the result: a cancelling sum (`x.sum()` of ±2 values) can miss the output-relative tolerance.
- **Broadcasts**: only SrcB broadcasts (ELW `BroadcastSrcBRow`/`Col0`, MOVB2D row-to-8 / col0); a row vector read per output
  row goes to SrcB row 16 (`UNP1 ADDR_BASE_REG_1_Base`) and `TRNSPSRCB` turns it into column 0. Ints don't go through SrcB.
- **Reductions**: a row reduce reads its tile transposed (unpacker 0) so GAPOOL/GMPOOL's column result is a row; padded lanes
  are the identity, filled by `UNPACR_NOP` (zero or −inf) before a partial unpack; GMPOOL's Dst seed is MOVA2D of SrcA row 0
  (a zeroed Dst row competes as +0); the SFPU finishes the 16 lanes of the Dst row (even + odd column loads, SFPSHFT2).
- Small reads (< 64 B: scalars, bf16 rows) fetch their aligned 64-byte granule; the unpack adds the offset.

## Testing
- `TEST_TIMEOUT=20 DEV=TT python -m pytest -q test/runtime/test_ops.py -p no:cacheprovider --tb=no` runs the whole suite in
  ~40 s. A kernel that makes no progress for `TT_TIMEOUT_MS` (2000) is a hang: `TTDevice.recover` reboots every core and
  catches up the TT and host timelines (as AMD does), so the next test starts clean. A test stuck past `TEST_TIMEOUT`
  dumps its stack and exits: that's a bug in hang detection, fix it rather than raising the timeout.
- Two sessions at once: one uses `DEV=TT` (card 0), the other `DEV=KMD:1+TT` (card 1). `smi.py -r` resets both cards, so
  only reset when the other session is idle.
- A card that won't boot after a killed process: `python /home/boop/tenstorrent/blackhole-py/smi.py -r` (3 s).
