# TT backend status (test/runtime/test_ops.py on card 0)

**147 passed, 226 failed, 3 skipped**, ~53 s, no hangs (stream-table firmware, `KAPI_STREAMS`, pack/unpack L1 addresses by
the ADC W counter). Gathers off the tile grid still fail to lower (DESIGN.md "Gathers").

## Pipeline steps
1. Schedule (`lower.schedule_tiles`): PADTO/SPLIT→UPCAST lanes, merged tile index, contiguous runs over 138 cores
   (`deal_runs`), B-tile blocks (B by the cost model). Missing: reduce split across cores (a full `x.sum()` runs on 1 core),
   blocks with a reduce loop inside, BEAM.
2. Cost model (`cost.estimate`): a timed run of the three TRISC programs, constants from boop-docs PIPE.md; no NoC term (the
   stream engine). Picks the placement plan and B.
3. Derived mechanics: L1/Dst allocation in `isel.allocate`; the stream table (`streams.derive`). Missing: multicast.
4. Placement (`placement.choose` + `lower.place`): FPU ELW vs SFPU per candidate node by cost; everything else one fused
   fp32 SFPU program (leaves: Dst unpacks, MOVB2D broadcasts, reductions). Reductions: GAPOOL/GMPOOL by an L1 ones row,
   transposed SrcA for row reduces, masked unpacks for padding, SFPU lane finish for two-lane reduces; per-row results stored
   as row vectors and broadcast back through SrcB (softmax). Data movement: contiguous tile copy (engine only), expand via
   SrcB/MOVB2D and transpose via SrcA/MOVA2D (both TF32-rounded); gathers raise (firmware). Contractions raise
   `NotImplementedError("TT matmul: dedicated session")`.
5. TT ops (`ops.select_stage`): IN, OUT (stream engine), FILL, UNPACK, FPU (ELW*, GAPOOL, GMPOOL, MOVB2D, MOVA2D), SFPU, PACK.
6. Roles: fixed by op: trisc0 unpack + fill, trisc1 FPU + SFPU, trisc2 pack; BRISC/NCRISC a stream stub + table.
7. Sync (`ops.insert_sync`, PMs): CB / UNPACK_TO_DEST / MATH_PACK channels; buffer-loop iteration, first/last gating (blocks too).
8. Verify: channel-count sim (no loop modelling yet), SrcA/SrcB FIFO order and single-consumer checks.
9. Isel: still a Python walk (`isel.emit_role` + `select_*`), not ISARenderer matchers; config hoisted per role.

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
- **Wrong values (fix first, silent):** `test_sub` (NaN - NaN gives 0: the FPU treats NaN as a large number), backward passes
  of `max/min` (NaN), `test_cast`, `test_div_int` (int paths), `test_depthwise_conv2d`; cancelling sums (GAPOOL rounds relative
  to the largest term; the tolerance scales with the output).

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
