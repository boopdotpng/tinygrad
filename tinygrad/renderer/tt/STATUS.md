# TT backend status (test/runtime/test_ops.py on card 0)

**128 passed, 245 failed, 3 skipped**, ~30 s, no hangs (was 114 / 259 with two hanging tests at the start of this session).

## Pipeline steps
1. Schedule (`lower.schedule_tiles`): PADTO/SPLIT→UPCAST lanes, merged tile index, round-robin SPLIT→GLOBAL over 138 cores.
   Missing: reduce split across cores (a full `x.sum()` runs on 1 core), cost model, BEAM.
2. Cost model: not started.
3. Derived mechanics: L1/Dst allocation in `isel.allocate`. Missing: multicast, NoC coalescing (one READ per tile).
4. Placement (`lower.place`, top-down from the store): FPU ELW only for a binary op on two memory tiles feeding a store/reduce
   (SrcB row/col/scalar broadcast); everything else one fused fp32 SFPU program (leaves: Dst unpacks, MOVB2D broadcasts,
   reductions). Reductions: GAPOOL/GMPOOL by an L1 ones row, transposed SrcA for row reduces, masked unpacks for padding,
   SFPU lane finish for two-lane reduces. Contractions raise `NotImplementedError("TT matmul: dedicated session")`.
5. TT ops (`ops.select_stage`): READ (incl. constant fill), WRITE, UNPACK, FPU (ELW*, GAPOOL, GMPOOL, MOVB2D), SFPU, PACK.
6. Roles: fixed by op. Role programs = priority topological order (`ops.role_programs`).
7. Sync (`ops.insert_sync`, PMs): CB / UNPACK_TO_DEST / MATH_PACK channels; buffer-loop iteration, first/last gating.
8. Verify: channel-count sim (no loop modelling yet), SrcA/SrcB FIFO order and single-consumer checks.
9. Isel: still a Python walk (`isel.emit_role` + `select_*`), not ISARenderer matchers.

## Failure buckets (count: message)
- 37 transfer needs contiguous tile lanes, 28 non-affine in-tile coordinate: data movement (expand/flatten/slice/pad/
  pool/gather) — next big item (READ/WRITE with index-mapped addresses).
- 28 reduction over a lane its operand doesn't have (cumsum, pooling, reduce of broadcast/expanded values).
- 25 matmul (by design, dedicated session).
- 21 + 7 SFPU operand needs a tile transpose / broadcast (transposed operands, reduce results read with fewer lanes).
- 20 + 3 bool/u8 packs from fp32 Dst (comparison results, where), 12 int broadcasts/int reductions (SrcB is float-only).
- 7 integer MOD/`unallocated SFPU operand` (sfpu.py int lowering gaps), 6 MUL reductions (prod), wrong values: clip,
  double_slice, masked_fill, meshgrid, relu6/hardswish/cast/div_int (shape (N,) int paths), cancelling `x.sum()` (GAPOOL).

## Known hangs
None in test_ops. A hang fails in 2 s and the cores reboot; `smi.py -r` if a card won't boot.

## Deviations from DESIGN.md still open
- isel is a Python walk, not `ISARenderer` matchers; CB depth fixed at 2; one NoC request per tile (no coalescing).
- Sim (`verify_channels`) doesn't model loops, so loop-structure sync bugs are only caught on hardware.
- Reductions over a small output run on few cores (no split-K / split_reduceop tuning).

## Next steps
1. Data movement: READ/WRITE of index-mapped tiles (expand, flatten, slicing, pad, transpose via UNPACK transpose).
2. Bool/narrow outputs from fp32 Dst (pack comparisons), int SrcB-free broadcasts (unpack-to-Dst per row).
3. Reduce lanes the operand lacks (n × value), prod reductions (SFPU), reductions split across cores.
4. Loop-aware channel sim; isel as matchers; CB depth from the cost model.
