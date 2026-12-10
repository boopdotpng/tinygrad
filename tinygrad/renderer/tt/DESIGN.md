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
   `STAGE(AddrSpace.REG)` = SrcA / SrcB / Dst. Still a plain UOp graph.
5. **TT ops.** A PM replaces each staged node by one TT op (vocabulary below). Loops stay `RANGE`/`END`.
6. **Roles.** A PM assigns every TT op to the one RISC that issues it (fixed by op, table below). Still one graph.
7. **Sync.** A PM over cross-role edges inserts `WAIT`/`SIGNAL` (below). No lifetime tables, no hand ordering.
8. **Verify.** Compile-time checks are invariants only: L1 / Dst / semaphores fit, and SrcA/SrcB unpacks have one FPU reader each, in
   the FPU's order (`ops.verify_src_fifos`); `KernelOptError` otherwise. Values, sync and deadlock are checked by running the
   kernel on a card (a hang is detected and recovered, `TT_TIMEOUT_MS`). No model of the machine: the roles are fixed programs on
   single-producer, single-consumer channels, so a kernel that deadlocks does so on every run, and one run of each loop shape
   finds it. Timing hazards (a missing stall) show as intermittent wrong values: rerun before trusting a removed stall.
9. **Isel.** Per-role PatternMatchers, TT op → RV32 / Tensix (`rv32.py`, `sfpu.py`, `dst.py`, `isa.py`, `tiles.py`),
   roughly 1:1. Tile addresses via `TileLayout.view_coords_to_phys` (tile base + lane offset). Isel decides nothing.

## Firmware and core identity
- The firmware is blackhole-py's `tinybh/fw`, built from the checkout next to this repo (`ops_tt.firmware`; `TT_FW`
  overrides it with another checkout, a directory of `.bin` files or a release URL); kernels call its kernel API at
  `KAPI_BASE`. Every launch starts from the same device state: the firmware resets it (config, thread config, RWC/ADC,
  Dst, SrcA/SrcB contents and dvalid, semaphores, CB counters). Codegen never compensates for state a previous kernel
  left; a leak is a firmware bug (`worker.c reset_shared`). Read `blackhole-py/tinybh/fw/*.c` / `hw.h` for what each KAPI call and L1 slot does.
- At boot, BRISC writes each core's identity to low L1, read-only for kernels and readable by all five RISCs:
  `CORE_X` 0x10, `CORE_Y` 0x14, `CORE_ID` 0x18 (= x·GRID_Y + y, dense 0..NUM_WORKERS-1), `CORE_NOC` 0x1C,
  `GRID_X`/`GRID_Y`/`NUM_WORKERS` 0x20–0x28 (`runtime/autogen/tt/hw.py`).
- In the graph the core is an `Ops.SPECIAL` (`core.id`, or `core.x`/`core.y` for a 2-D grid), substituted for the
  `GLOBAL` ranges when the grid is fixed. Isel turns each one into a single `LW` of its L1 slot (`rv32._isel_special`);
  nothing else in the lowering knows which core it is on. Every core runs the same role programs. `gidx0`/`gidx1` are
  accepted as aliases (CUDA-style launch dims).
- **Position-dependent values in SFPU programs (open).** `tril` lowers to `where(16·core6 + lane3 < 16·core4 + lane2 + 1,
  x, 0)`: in-tile lanes (a different value per datum, the same pattern in every tile) mixed with the tile's origin (one
  value per tile, from the core index or a loop counter, known only to the RISC). Predication (`SFPSETCC`/`SFPENCC`)
  already applies the result; what's missing is the operands. Rewrite the comparison so each side has one kind
  (`lane3 − lane2 < 16·(core4 − core6) + 1`): the per-datum side is a constant pattern tile (a reuse CB unpacked to
  Dst exactly, or `LReg.LANE_X2` for the column), the per-tile side is one scalar the RISC hands the SFPU per tile
  (SFPLOADI with a run-time immediate, 2 words, as tt-llk passes runtime parameters). A tile the scalar fully decides
  (wholly below / above the diagonal) can skip the pattern.

## Data movement: the stream engine (brisc reads, ncrisc writes)
BRISC and NCRISC do one thing: keep CBs full (reads) and drain them (writes), as fast as the NoC allows. That loop is
the same for every kernel, so it lives in the firmware, not in codegen. A launch carries a **stream table** instead of
BRISC/NCRISC code; codegen emits the table and the three TRISC programs. The cost model's assumption "the NoC keeps
the CBs full" is the engine's contract.

**Tile size and blocks.** The engine is size-agnostic: a tile is whatever the storage tile is (today 16×16 = 1 KiB fp32 /
512 B bf16, one face; the native 32×32 is 4 KiB / 2 KiB), and requests merge consecutive tiles of a slot up to a 4 KiB page.
A **block** is B tiles per CB slot (`lower.deal_runs`, `lower.block_range`): the stream engine moves a slot as one request
(B = 4 fp32 tiles = 4 KiB), and the TRISCs wait / signal once per block and run their ops B times in between, so each
handoff's fixed cost (CB poll and signal, the Dst semaphore, the pack drain) is paid once per B tiles. B is chosen by the
cost model among 4, 2, 1 (`TTRenderer.lower_logical_sink`); a block that doesn't divide the tiles, would idle cores, or
doesn't fit Dst (B × the tile's rows ≤ a half) is skipped. Measured (boop-docs `notes/PIPE.md`): relu 134 → 88 cycles per
tile at B = 4, exp 524 → 517 (SFPU-bound already); B = 8 adds 2–13% and overflows a Dst half for exp. Only a kernel whose
one parallel axis is all its loops blocks today: a reduce loop inside the block would need the slot to step along it.

**What the engine moves: only whole, contiguous tiles.** No gathers, no partial-tile or sub-granule transfers. Every
irregular access becomes a footprint on the read side or a mask on the write side (below), resolved on the core.

**A stream** (one per CB):
| field | meaning |
|---|---|
| buffer | kernel arg slot of the DRAM buffer |
| CB | L1 base, slot bytes, depth (3), the full/free counters the TRISCs already use |
| walk | tile address = base + Σ i_k·stride_k, up to 4 loops of (count, stride) |
| run | this core's part: start c·q + min(c, r), length q + (c < r) (`lower.deal_runs`), c from `CORE_ID` |
| kind | stream (a slot per step) or reuse (filled once, or once per outer iteration). L1 accumulators (`PACK` `+=`) are TRISC-only buffers, never streams; their final value leaves through an ordinary write stream |
| mcast | optional: group rect, members, this core's position, credit counter (below) |

**The loop** (brisc for reads on NoC0, ncrisc for writes on NoC1): round-robin over its streams; any stream with a free
slot and work left issues, completes older requests, and signals full. Never blocks on one stream while another
could move, so no ordering between CBs can deadlock. Inside: requests through the NIU request FIFO (boop-docs
`noc.json` `niu-fifo-*`: 3–9 cycles per request instead of 41–89), consecutive tiles merged into requests of up to
4 KiB split at page boundaries, 2–4 requests in flight per core, DRAM port rotation. Constant tiles (a reduction's
ones vector) are not streams: the TRISCs fill them.

**What codegen does (`streams.py`).** BRISC and NCRISC get no generated code. A kernel input is an `IN` (a CB the engine
fills) and an output an `OUT` (a buffer the engine drains a CB to); each is its own role `brisc/<n>` / `ncrisc/<n>` that
emits nothing, so the TRISCs only see an ordinary CB, already populated. `streams.derive` evaluates each one's byte offset
at every (core, loop iteration) and fits the global sequence to the engine's walk (≤ 4 (count, stride) loops, a block of
tiles per slot, dealt over `CORE_ID` exactly as `lower.deal_runs` deals the TRISCs' loops), *stream* (a slot per step) or
*reuse* (its consumers re-read a slot over loops it doesn't run in). The BRISC/NCRISC programs are the 5-word stub +
table (`streams.stub`; the disassembler labels every table field). Anything the engine can't walk is a named
`KernelOptError` saying which firmware feature it needs ("Firmware asks" below), never generated data-movement code.

### Firmware asks: what the engine can't walk yet
Every kernel that doesn't fit the walk fails to lower today, with the reason. In the test kernels that is:
1. ~~2-D core grids~~: not a firmware ask. The grid axes combine row-major into `CORE_ID` (`isel.core_coords`) and the engine
   deals global slot numbers over `CORE_ID` before taking their mixed-radix digits, so with equal runs per core the grid axes
   are just the walk's outer digits (`streams.core_sequences` evaluates every stream over the kernel's whole grid).
2. **Gathers** (a tile whose datums come from several runs of its source: slices off the tile grid, flatten across tiles):
   the footprint stream below; until it exists they raise in `lower.pack_store`.
3. **Index gathers** (embedding rows, `gather`): the indirect stream below.

### Gathers: stream the footprint, rearrange on the core
tinygrad has no gather op: slice, pad, flip, reshape across tiles, permute, cat, pooling and interpolate are index
expressions inside the consumer kernel. An output tile whose datums come from several source tiles (at an offset, in
another order) is a **footprint**: the set of whole source tiles it touches. The engine streams the footprint (each
source tile read about once: neighbouring output tiles share footprints through a reuse window); the rearrangement is
a move in the placement graph, chosen by the cost model:
| pattern | on-core move |
|---|---|
| transpose | unpack with transpose into SrcA (TF32 for fp32) |
| row shift / slice / flip / selection | unpacker addressing: partial unpacks of rows from two tiles into consecutive Src/Dst rows (boop-docs `unpack-band`: windows from a staged band, 33 cycles per tile, bit-exact) |
| column shift / slice | unpack a window at a datum offset: **probe first** (only column offsets 0 and 16 measured) |
| broadcast / expand | SrcB broadcast + `MOVB2D` |
| column flip, arbitrary permutation | no hardware path: L1 word copy on a TRISC, rare |
| index tensor gather (embedding, `gather`) | indirect stream: the engine reads an index CB, then the rows it names (later) |
Exact fp32 movement goes L1 → Dst (exact unpack) → pack; anything through SrcA/SrcB is TF32.

### Scatters: whole destination tiles, one writer each
The only scatter is setitem / assign into a view: tinygrad's kernel covers just the region (`s[45:50] = 5` today runs
5 cores that each write 4 bytes into the same 64 B granule). TT widens it to the destination tiles the region touches:
each is read, computed as `where(in_region, value, old)` and written whole by exactly one core. A tile-aligned region
needs no mask. So no partial or byte-enable DRAM writes, and no two cores ever write one granule.

### Multicast: a stream shared along a grid axis
An operand whose tile address doesn't depend on a `GLOBAL` axis is shared by the cores along it (matmul A along N, B
along M). Its stream gets the `mcast` field, and the engine runs the protocol of the old `matrix.py` (`git show
1402df50f:tinygrad/renderer/tt/matrix.py`, data movers) and archive `examples/*/projection.ttrv`:
1. The group is a core rect along the axis; slab s is led by member `s % members`, so every member reads DRAM for its
   share (all DRAM banks busy, one read per byte per group).
2. The leader waits until slot `s % depth` is free on every member (a credit count = members − 1, plus its own
   consumer), reads the slab into its slot, multicasts it to the same L1 address on the rect (`KAPI_MCAST`), then
   multicasts the slot's arrival flag on the same route and virtual channel, so the flag lands after the data.
3. A receiver's "full" is that flag; when its trisc0 frees the slot, its engine sends one credit (`KAPI_ATOMIC`) to the
   slot's next leader.
4. A streams on NoC0 from BRISC, B on NoC1 from NCRISC; the rect excludes no one (the leader includes itself).
The TRISCs see an ordinary CB either way. The engine needs only the `mcast` field and the credit counter.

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
| DRAM → L1, L1 → DRAM | `IN` / `OUT` | brisc / ncrisc (the stream engine, no code) | exact |
| L1 → SrcA (optionally transposed) | unpacker 0 | trisc0 | TF32 for float32 |
| L1 → SrcB (optionally row/col/scalar broadcast) | unpacker 1 | trisc0 | TF32 for float32 |
| L1 → Dst | unpack to Dst | trisc0 | exact |
| Dst → SrcA / SrcB | `MOVD2A` / `MOVD2B` | trisc1 | TF32 |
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
2. **Choose** (`placement.choose(sink) → Plan`, no hardware): every assignment of the candidate nodes is lowered and
   priced by `cost.estimate`, cheapest wins (`TT_PLACE=cost|rules|sfpu|fpu|random:<seed>`; `extra/tt/cost_sweep.py` prints
   every kernel's plans). Candidates today: ADD/SUB/MUL of two float tiles from memory that don't feed a transcendental
   (`placement.candidates`); it was meant as an exact DP over the
   per-tile DAG. The DAG is tens of nodes with one to three choices each, so exact is cheap. The objective is the
   pipeline **bottleneck**: the roles run concurrently, so cost = max over resources of cycles per tile:
   - DRAM/NoC (brisc, ncrisc): outside the cost model, the stream engine keeps the CBs full at the hardware's rate;
   - unpacker (trisc0);
   - FPU + SFPU (trisc1, in order: their cycles add);
   - packer (trisc2).

   Ties go to fewer moves and fewer channels (less code, less sync).
3. **Materialize** (PM): insert the move `STAGE`s on every edge whose producer and consumer spaces differ. TT ops,
   roles and sync (steps 5–7) follow as before: a move through L1 is a channel, and a move inside one thread needs only
   the `Dst.md` hazard waits, which isel derives from the move's kind.

What falls out:
- **The FPU and the SFPU share trisc1; they don't overlap.** One unit group per thread: trisc0 unpacks, trisc1 runs the
  FPU then the SFPU, trisc2 packs. Measured (boop-docs `notes/PIPE.md`, card 1): which units share a thread is all that
  matters; FPU/SFPU on two threads gains ≤ 8% on ELW kernels (an ELWMUL HiFi4 tile is ~34 cycles against 77–515 for an
  SFPU program and ~120 to unpack its two operands), and putting the SFPU beside the packer costs 21–43% at B = 1. So the
  segregated layout is kept until a matmul with an SFPU epilogue shows the overlap is worth a second math thread.
- **An L1 round trip may be free.** It loads trisc0/trisc2, which may be idle while the FPU or SFPU is the bottleneck.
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
| `IN` | DRAM whole tile(s) → L1 CB slot (a multicast later: the stream's `mcast` field) | brisc/n (the engine, NoC 0) | a stream-table entry, no code |
| `OUT` | L1 CB slot → DRAM whole tile(s) | ncrisc/n (the engine, NoC 1) | a stream-table entry, no code |
| `FILL` | a constant → L1 CB slot (a reduction's ones row) | trisc0 | `SW`s |
| `UNPACK` | L1 CB slot → SrcA \| SrcB \| Dst; arg: port, transpose (SrcA only), broadcast {none,row,col,scalar} | trisc0 | UNPACK cfg + `UNPACR` |
| `FPU` | SrcA, SrcB → Dst rows; arg: `ELWADD`/`ELWSUB`/`ELWMUL`/`MVMUL`/`GMPOOL`/`MOVA2D`/`MOVB2D`/`MOVD2A`/`MOVD2B`/`TRNSPSRCB`, accumulate flag | trisc1 | MOP / replay of the instruction (+ `ZEROACC` when not accumulating) |
| `SFPU` | Dst rows → Dst rows; src[0] is the ALU DAG over `dst_load`s | trisc1 | `compile_sfpu_dag` |
| `PACK` | Dst rows → L1 CB slot; arg: dtype, accumulate (`+=` into L1) | trisc2 | PACK cfg (`Pack_L1_Acc` when accumulating) + `PACR` |
| `WAIT` | block until channel count ≥ n | any | channel-specific (below) |
| `SIGNAL` | add n to channel count | any | channel-specific (below) |

That is all of it: 7 data ops + 2 sync ops. If a kernel seems to need a new op, the kernel contract or the
storage rules are wrong, not the vocabulary. Data-movement kernels (im2col, pooling, flatten) are footprint
`IN`s, an on-core rearrangement and `OUT`s (see the stream engine); tile transpose is `UNPACK(transpose)` → `FPU(MOVA2D)` → `PACK`.
A copy is an `IN` stored by an `OUT`: the engine fills and drains one CB, and no TRISC runs.

**L1 is a free accumulator.** `PACK(accumulate)` adds Dst into the L1 tile instead of overwriting it, at the same
cost as a plain pack (boop-docs `notes/PACK.md`, `l1acc` cases). So an accumulator never has to live in Dst for the
whole reduction: pack partial sums into an L1 buffer each K slab and keep only the current block in Dst. If a later op
needs the total in Dst, `UNPACK` it back. Use this whenever the accumulators exceed Dst (big matmul output blocks,
large or multi-output reductions), and let the cost model trade Dst-resident vs L1-resident accumulation. Only the
packer's accumulate is safe: the NoC's L1 accumulate (`NOC_CMD_L1_ACC_AT_EN`) has a hardware bug, never use it.

## Roles (step 6)
Fixed by op, never by graph shape (`ops.issuers`): `IN` → its own `brisc/<n>`, `OUT` → its own `ncrisc/<n>` (the engine walks
each stream independently; no code), `FILL` and `UNPACK` → trisc0, `FPU` and `SFPU` → trisc1, `PACK` → trisc2. A role's program
is the TT ops it owns plus the `RANGE`s they sit in, in the graph's topological order. Every role walks the same loop nest, so
per-channel counts balance by construction. A config field a loop writes with only one value is written once before the loop
(`dst.hoist_config`, on the linear program: no second selection pass), and `dst.lower_config` emits only what an op changes, so a
kernel whose ops share a config pays none of it per tile.

## Sync (step 7)
A **channel** is a cross-role (or cross-core) edge: producer op → buffer → consumer op. One PM rule per edge kind
wraps the producer in `WAIT(free, n)` … `SIGNAL(full, n)` and the consumer in `WAIT(full, n)` … `SIGNAL(free, n)`,
where `n` = tiles in the edge's `STAGE` block and the ops land inside whichever loops already enclose each side.
Depth: 3 slots on every L1 CB (`isel.CB_DEPTH`), 2 on Dst channels (the two halves, `DST_DEPTH`).

| edge | channel | isel |
|---|---|---|
| engine `IN` → trisc0 `UNPACK`, trisc2 `PACK` → engine `OUT`, `IN` → `OUT` (a copy) | L1 CB | full/free counters in the control region; the TRISC side is `isel.select_event`, the engine's is `fw/streams.c` |
| trisc0 `UNPACK` → trisc1 `FPU` (SrcA/SrcB) | none: hardware dvalid | no ops emitted |
| trisc0 `UNPACK(Dst)` → trisc1 `SFPU` | Tensix semaphore `UNPACK_TO_DEST` (Dst halves) | `SEMPOST`/`SEMWAIT` / `SEMGET` |
| trisc1 `FPU` → trisc1 `SFPU` | none: same thread (`STALLWAIT(SFPU, MATH)` before the program) | no ops emitted |
| trisc1 `FPU` / `SFPU` → trisc2 `PACK` (Dst) | Tensix semaphore `MATH_PACK` (Dst halves) | `SEMPOST`/`SEMWAIT` / `SEMGET` |

A block's ops run in the block range, which no buffer is indexed by: their channels wait on its first tile and signal on its
last (the same rule as an accumulator's), the slot holds the B tiles back to back and tile b's Dst values start b · stride
rows into the half (`Step.slot`, `Step.dst_base`).

Where an event goes (`isel.place_events`), **events outside loops**: an event of an op in more loops than its buffer is indexed by
runs on their first (WAIT) or last (SIGNAL) iteration. When those loops are innermost the event runs outside them instead, WAITs
before the loops open and SIGNALs after they end, with no gate. Relative to its gated place a moved WAIT then runs before the
iteration's earlier items, a moved SIGNAL after its later ones. Why each move can't deadlock (the channels run forward: stream
engine → trisc0 → trisc1 → trisc2 → stream engine, the engine waiting for nothing but free slots):
- **free WAIT** (a producer waiting for a slot): the slot was filled by its own signals `depth` iterations earlier, all before the
  loop; its consumer frees it without needing anything the producer does later.
- **SIGNAL, full or free**: it only comes later, at the end of the role's iteration; the other end of a forward channel never
  waits for the rest of this role's iteration.
- **full WAIT** (a consumer waiting for data) skips the iteration's earlier items: always fine on a CB the stream engine fills. On a
  TRISC's channel it stays in place, gated, when it would skip a SIGNAL or an FPU op reading SrcA/SrcB: trisc0 fills the Src
  banks too and signals its Dst only after its whole block, so the FPU must drain the two banks while trisc0 works through it.
- **PACK → UNPACK CBs** (trisc2 back to trisc0) close a cycle through the TRISCs: their events keep their place and their gate.
The cost model's unrolled walk (`cost._expand`) uses the same placement. As everywhere, a move is confirmed by running on a card:
a placement that deadlocks hangs on every run.

Role programs are tinygrad graphs. `isel.role_graph` puts a role's items in order on one token, inside fresh RANGEs for their
loops and gates, each item an `Issue` placeholder; `pm_isel` (a PatternMatcher, step 9) rewrites every `Issue` into its op's words
on that token; `control_flow` then orders each RANGE after the token it was opened at, as `add_control_flow` does. RANGEs stay pure
until then, so selection simplifies and substitutes addresses over them safely. A gate is a 0/1-trip RANGE tagged `rv32.GATE`, so
the linearizer scopes values inside it like any loop's; RV32 renders it as one branch around its body and the config tracker
(`dst.lower_config`, on the linearized program) treats it as an IF. Side effects stay token-ordered `UOp.ins` instructions (Tensix
words, `TT_PUSH_REG`, `SW_ABS`/`LW_ABS` on CB counters), not STORE/LOAD on params: the instruction buffer and the counters are MMIO,
which tinygrad's memory rewrites (store-to-load forwarding, merging) must never touch.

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
   - **A CB slot holds a block of B tiles** ("Tile size and blocks"), so one stream step fills a slot with one request.
   - B is dealt with the tiles (`lower.deal_runs`, the block range) and chosen by the cost model among 4, 2, 1: B = 4 is
     4 KiB of fp32 (2 KiB of bf16; B = 8 for bf16 is the next lever).
   - The engine derives the requests from the walk: consecutive tiles with stride = tile bytes merge into one request,
     split at 4 KiB page boundaries. Nothing on the core sees one request per tile.
   - A slot that isn't one run (a gather, or tiles of a row from different storage rows) is filled by several
     requests **issued back to back, with one completion wait before the `SIGNAL(full)`**, never wait-per-request.
   - **Dealing tiles to cores must keep runs contiguous.** Round-robin dealing by single tiles (`t = core + P·i`)
     gives every core a stride of P tiles and defeats coalescing. Each core gets one contiguous run
     (`lower.deal_runs`: `t = c·q + min(c, r) + i`), so its whole share is one walk the engine can merge.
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
   - The reader must run ahead by the full depth: a schedule where every role waits on the previous one in lockstep is
     a failure, not a pass (measure it with `TT_PMC`).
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
   tile index `t ∈ [0, T)` with T = q·P + r over P = min(T, workers) cores, and `lower.deal_runs` gives core c the
   contiguous run `t = c·q + min(c, r) + i`, `i < q + (c < r)`: that is the loop's bound, a function of the core (`lower.trips`
   reads it; the RANGE's vmax is q, ⌈T/P⌉ steps on the cores with one more). No step is past a core's run, so no op is gated
   and every role's channels step once per iteration on each core, as the stream engine deals its slots. Runs differ by at
   most one tile. Never a masked partial-tile transfer and never a core-count special case.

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
- Rough order of coverage (each one on hardware): elementwise FPU and SFPU maps on the full
  grid → row/col reductions incl. split reductions (softmax, RMSNorm, partial tiles) → matmul via `OptOps.TC`,
  transposed B, prologue/epilogue, K slabs with ≥ 2-deep CBs → data movement (gather, pad, flatten, im2col/col2im,
  convs) and tile transpose → the rest of `test_ops`. Then cost model + BEAM on hardware for speed.
- Track the `test_ops` pass count as the progress metric; every failure is either fixed in the pipeline or a named
  `NotImplementedError`/`KernelOptError` for an op outside the kernel contract, never a special case.

## Rules
- No graph repair in the lowering: if a graph shape is awkward, fix storage or tag the op upstream of `lower_sink`.
- Decisions are opts, mechanics are derived, emission only reads axis types and staged buffers.
- Tile padding holds garbage. An in-tile PADTO gate may be dropped only where padded lanes never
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
  `verify_src_fifos` checks both. (The `x**3` hang: two FPU ops shared one hash-consed SrcB unpack.)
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
