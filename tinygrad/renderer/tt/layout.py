"""Tensor layouts: how a [..., R, C] tensor is cut into tiles and laid out in memory.

Every TT buffer is tiled. tinygrad sees a flat buffer of n elements; its ParamArg.layout (r, 16, P, e) says it's stored as a
row-major [ceil(n / P), P] matrix in T(r) tiles of e-byte elements. A buffer realized from a Tensor gets default_layout
of its shape (the one time that shape is known); the buffers a schedule allocates get place.assign's.

A Layout is a tile shape (rows x cols). Every hardware unit moves rows of 16 values, so cols is 16, except the
legacy 32x32 tile (four 16x16 faces, face-major). Tiles are stored band by band: all tiles of rows 0..r-1 from left
to right, then the next band. Inside a tile the values are row-major (32x32: face by face, each face row-major).

  T(8)       8 x 16   activations: one 8x16 block feeds one MVMUL / ELW / SFPU face
  T(16)     16 x 16   matrix-multiply right operand (SrcA face)
  T(1)       1 x 16   row-major (padded to 16 columns): tables gathered by row, per-token results read by RISC-V
  TILE32    32 x 32   legacy tile of four 16x16 faces

Padding is part of the layout: columns pad to 16 with zeros, rows pad to the tile height (pad rows are don't-care,
filled with zeros on upload)."""
from __future__ import annotations
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Layout:
  rows: int
  cols: int = 16

  def __post_init__(self):
    if (self.rows, self.cols) != (32, 32) and (self.cols != 16 or self.rows not in (1, 2, 4, 8, 16, 32)):
      raise ValueError(f"unsupported layout T({self.rows},{self.cols}): T(r,16) for r in 1,2,4,8,16,32, or T(32,32)")

  def __repr__(self) -> str: return f"T({self.rows},{self.cols})"
  @property
  def elems(self) -> int: return self.rows * self.cols
  def stored(self, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Padded [..., R, C] as laid out in memory (a 1-D shape is one row)."""
    *b, r, c = (1, *shape) if len(shape) == 1 else tuple(shape)
    return (*b, -(-r // self.rows) * self.rows, -(-c // self.cols) * self.cols)
  def tiles(self, shape: tuple[int, ...]) -> tuple[int, int]:
    """(row tiles, column tiles); leading dims fold into the rows (bands are stored one after another)."""
    *b, r, c = self.stored(shape)
    return math.prod(b) * r // self.rows, c // self.cols



def T(rows: int, cols: int = 16) -> Layout: return Layout(rows, cols)


TILE32 = Layout(32, 32)
DEFAULT = Layout(8)

# ---- the layout of tinygrad buffers ----

def storage_dtype(d):
  """The tinygrad dtype a TT buffer of dtype d is stored as, None if TT has no format for it. A bool is a bf16 1.0 / 0.0:
  the form a compare makes in Dst (SFPU_LT) and a select tests (SFPU_WHERE: != 0)."""
  from tinygrad.dtype import dtypes as tdt
  if d == tdt.bool: return tdt.bfloat16
  if d in (tdt.int8, tdt.int16): return tdt.int32
  if d in (tdt.uint8, tdt.uint16): return tdt.uint32
  return d if d in (tdt.float32, tdt.bfloat16, tdt.half, tdt.int32, tdt.uint32, tdt.int64, tdt.uint64) else None

def as_tuple(lay: Layout, pitch: int, d) -> tuple[int, int, int, int]:
  """The ParamArg.layout of a buffer of dtype d in T(r) tiles with row pitch P."""
  sd = storage_dtype(d)
  assert sd is not None, f"no TT storage for {d}"
  # A 16-word hardware row holds eight 64-bit logical elements. Each element occupies adjacent low and high words.
  return (lay.rows, lay.cols // 2 if sd.itemsize == 8 else lay.cols, pitch, sd.itemsize)

def default_layout(shape: tuple[int, ...], d) -> tuple[int, int, int, int] | None:
  """A realized buffer's layout from its shape: [rows, pitch] in T(8) (or T(16) when rows is a multiple of 16 and pitch >= 16).
  A single row (a vector, a decode activation) is dense instead: rows of 16 values, so a T(8) tile is 128 consecutive elements,
  no 8-row padding. For 3D+ tensors with a tiny trailing dim (< 16, e.g. Conv2d weights [Cout, Cin, Kh, Kw]), coalesce trailing
  dims (keeping dim 0 as rows) until pitch >= 16 so rows aren't mostly padding and contractions don't cross row padding."""
  if storage_dtype(d) is None: return None
  if not shape: return as_tuple(DEFAULT, 1, d)
  rows = math.prod(shape[:-1])
  if rows <= 1:
    return as_tuple(DEFAULT, 16, d)
  pitch = shape[-1]
  if len(shape) > 2 and pitch < 16:
    for dim in reversed(shape[1:-1]):
      if pitch >= 16: break
      pitch *= dim
    rows = math.prod(shape) // max(pitch, 1)
  lay = Layout(16) if rows >= 16 and rows % 16 == 0 and pitch >= 16 else DEFAULT
  return as_tuple(lay, max(pitch, 1), d)

def of_tuple(t: tuple[int, int, int, int]) -> tuple[Layout, int]:
  """(the tile layout, the row pitch) of a ParamArg.layout."""
  return Layout(t[0], t[1] * 2 if t[3] == 8 else t[1]), t[2]

