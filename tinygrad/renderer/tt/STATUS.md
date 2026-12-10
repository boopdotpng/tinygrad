# TT backend status (test/runtime/test_ops.py on card 0)

**142 passed, 231 failed, 3 skipped**, ~40 s, no hangs (was 114 / 259 with two hanging tests at the start of this session).

## Pipeline steps
1. Schedule (`lower.schedule_tiles`): PADTO/SPLIT→UPCAST lanes, merged tile index, round-robin SPLIT→GLOBAL over 138 cores.
   Missing: reduce split across cores (a full `x.sum()` runs on 1 core), cost model, BEAM.
2. Cost model: not started.
3. Derived mechanics: L1/Dst allocation in `isel.allocate`. Missing: multicast, NoC coalescing (one READ per tile).
4. Placement (`lower.place`, top-down from the store): FPU ELW only for a binary op on two memory tiles feeding a store/reduce
   (SrcB row/col/scalar broadcast); everything else one fused fp32 SFPU program (leaves: Dst unpacks, MOVB2D broadcasts,
   reductions). Reductions: GAPOOL/GMPOOL by an L1 ones row, transposed SrcA for row reduces, masked unpacks for padding,
   SFPU lane finish for two-lane reduces; per-row results stored as row vectors and broadcast back through SrcB (softmax).
   Data movement: contiguous tile copy, gather READ (runs staged through scratch, exact), expand via SrcB/MOVB2D and
   transpose via SrcA/MOVA2D (both TF32-rounded). Contractions raise `NotImplementedError("TT matmul: dedicated session")`.
5. TT ops (`ops.select_stage`): READ (tile, gather, constant fill), WRITE, UNPACK, FPU (ELW*, GAPOOL, GMPOOL, MOVB2D,
   MOVA2D), SFPU, PACK.
6. Roles: fixed by op. Role programs = priority topological order (`ops.role_programs`).
7. Sync (`ops.insert_sync`, PMs): CB / UNPACK_TO_DEST / MATH_PACK channels; buffer-loop iteration, first/last gating.
8. Verify: channel-count sim (no loop modelling yet), SrcA/SrcB FIFO order and single-consumer checks.
9. Isel: still a Python walk (`isel.emit_role` + `select_*`), not ISARenderer matchers.

## Failure buckets (count: message)
- 35 matmul/conv (by design, dedicated session).
- 29 reduction over a lane its operand doesn't have: segmented reductions inside a merged lane ((3,4,5,6) stores (5,6) as
  one 30-wide lane), cumsum/pooling windows, scatter. Needs storage or gather-based staging of the reduced axis.
- 25 non-affine in-tile coordinate + 23 transfer needs contiguous lanes: pooling/interpolate/flip/diagonal gathers with
  in-tile gates (padding) or > 64 runs per tile (masked gathers and per-datum gathers not done).
- 20 + 3 bool/u8 packs from fp32 Dst (comparisons, where), 9 int broadcasts, 11 int ADD / 4 int MAX / bool reductions
  (SrcA/SrcB are float-only: integer reductions and broadcasts need SFPU paths).
- 12 pack needs tile transpose (outer-product results like (1,65)/(45,1) stored transposed, interpolate).
- 7 integer MOD (`unallocated SFPU operand`), 6 MUL reductions (prod).
- **Wrong values (fix first, silent):** small slices `test_slice_in_bounds_1dim/_multidim`, `test_slice_with_none`,
  `test_slice_int_indexing`, `test_double_slice` (tiny tiles, likely the gather path or (1,16) small reads at an offset);
  `test_sub` (NaN - NaN gives 0: the FPU treats NaN as a large number), `test_cast`, `test_div_int` (int paths),
  `test_log_softmax` shape (45,), `test_mulacc_with_zero_strides` (2x: a reduce over an expanded value), `test_depthwise_conv2d`,
  backward passes of `max/min` (NaN), `std` (-inf), `sum_relu`, `rmsnorm`, `minimum`, `lerp`; scalar losses (bce, nll,
  cross-entropy inf); cancelling sums (GAPOOL rounds relative to the largest term; the tolerance scales with the output).

## Known hangs
None in test_ops. A hang fails in 2 s and the cores reboot; `smi.py -r` if a card won't boot.

## Deviations from DESIGN.md still open
- isel is a Python walk, not `ISARenderer` matchers; CB depth fixed at 2; one NoC request per tile (no coalescing).
- Sim (`verify_channels`) doesn't model loops, so loop-structure sync bugs are only caught on hardware.
- Reductions over a small output run on few cores (no split-K / split_reduceop tuning).

## Next steps
1. Bool/narrow outputs from fp32 Dst (pack comparisons): byte pairs in a 16-bit Dst section, or a packer format that works.
2. Masked gathers (padding: fill the gated datums), per-datum gathers past 64 runs (pooling, flip, diagonal).
3. Integer reductions and broadcasts on the SFPU path; prod reductions; reductions split across cores.
4. Exact fp32 data movement for expand/transpose (gather or unpack-to-Dst instead of Src registers).
5. Loop-aware channel sim; isel as matchers; CB depth from the cost model; NoC coalescing across tiles.
