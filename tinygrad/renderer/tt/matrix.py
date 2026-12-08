"""Instruction selection for out = epilogue(reduce(SrcB * SrcA, k)) on a core grid, K slabs outermost.

A core owns an output window: its M and N block loops. Every K slab passes through the window once, so every input byte is read once
per core. BRISC brings the slab's A rows (SrcB), NCRISC its B columns (SrcA). When the cores along a grid axis share an operand,
one of them in rotation reads the slab from DRAM into its slot and multicasts it to the others, and each core returns a credit to
the next writer of a slot once it has unpacked what the slot held. TRISC0 unpacks one face pair per K face, TRISC1 multiplies into
one Dst half per output block while TRISC2 packs the other: the FP32 partial is added to L1 by the packer, and in the last slab
TRISC0 first unpacks the partial back into Dst, so the block leaves through the packer in the output format."""
from __future__ import annotations
import itertools
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import DEBUG, ceildiv, prod, round_up
from tinygrad.renderer.tt import roles as tt
from tinygrad.renderer.tt.dst import config
from tinygrad.renderer.tt.isa import ins, immediate
from tinygrad.renderer.tt.sfpu import SFPUOps, build_sfpu_program, compile_sfpu_dag
from tinygrad.renderer.tt.lower import grid_axes
from tinygrad.renderer.tt.rv32 import S0, _cc
from tinygrad.runtime.autogen.tt import cfg, hw, tensix
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.symbolic import symbolic

SLOTS = 3        # slab buffers per operand, at most
TID = 4          # NoC transaction ids: TID A's reads, TID+1 B's, TID+2 the output's writes (0..3 belong to the firmware)
SEM = 1          # math -> pack: Dst halves holding a finished block
MAX_BURST = 0x4000
GRID_ROWS, WORKER_X_GAP = 10, 7
MOP_CFG = 0xFFB80000   # this thread's MOP expander template, 9 words   # logical worker columns 7 and up sit two NoC columns further right

def fidelity_phases(a, b):
  """Phases 0..2 multiply everything but low(SrcA)*low(SrcB). For 16-bit floats that product is below the result's last bit."""
  return 3 if a.itemsize == b.itemsize == 2 else 4

def _unpack_config(unit, n, dt, z_dim=1, transpose=0):
  up, fmt = cfg.UNPACK[unit], tt.FMT[dt]
  src_fmt = cfg.DataFormat.TF32 if dt is dtypes.float else fmt
  fields = [up.in_fmt(fmt),up.out_fmt(src_fmt),up.x_dim(n),up.y_dim(1),up.z_dim(z_dim),up.override_fmt(1),up.transpose(transpose),
            up.lf8_e4m3(0),up.row_stride(16*dt.itemsize),up.face_stride(n*dt.itemsize),up.context_in_fmt[0](fmt),
            up.context_out_fmt[0](src_fmt),up.disable_zero_compress[0](1),up.unpack_to_dst[0](0)]
  if unit == 0: fields += [up.add_dst_addr_cntr(1),up.tile_x_dim[0](n),up.dst_addr[0](64),cfg.MATH.srca_fmt(src_fmt)]
  else: fields.append(cfg.MATH.srcb_fmt(src_fmt))
  words = [config(*fields, pre_stall=(tensix.Stall.SYNC,(tensix.Wait.UNPACK0,tensix.Wait.UNPACK1)[unit]))]
  return words + [config(cfg.THREAD.srca_override_addr(1))] if unit == 0 else words

def _dst_unpack_config():
  """Unpacker 0 writes FP32 faces from L1 straight into Dst (its row is set at runtime), one face per UNPACR."""
  up, fp = cfg.UNPACK[0], cfg.DataFormat.FLOAT32
  return [config(up.in_fmt(fp),up.out_fmt(fp),up.x_dim(256),up.y_dim(1),up.z_dim(4),up.override_fmt(1),up.transpose(0),up.lf8_e4m3(0),
                up.row_stride(64),up.face_stride(1024),up.context_in_fmt[0](fp),up.context_out_fmt[0](fp),up.disable_zero_compress[0](1),
                up.unpack_to_dst[0](1),up.add_dst_addr_cntr(1),up.tile_x_dim[0](256),
                pre_stall=(tensix.Stall.SYNC,tensix.Wait.UNPACK0)), config(cfg.THREAD.srca_override_addr(0))]

# (x+y)*c -> x*c+y*c, so a window axis substituted into a strided index stays one affine term
pm_distribute = PatternMatcher([((UPat.var("x")+UPat.var("y"))*UPat.cvar("c"), lambda x,y,c: x*c+y*c)])

def _imm_word(factory, value:UOp, **fields) -> UOp: return immediate(ins(factory, **fields)) | value

class Group:
  """The cores along one grid axis that share an operand: their count, this core's position, and NoC0 coordinates."""
  def __init__(self, grid:tuple[UOp, ...], missing:UOp):
    own = tt._lw_abs(hw.CORE_NOC)
    self.row_base, self.col_base = own & _cc(~63), own & _cc(63)
    if len(grid) == 2 and missing is grid[0]:   # one grid row: x varies
      self.along_x, self.members, self.me = True, _cc(int(missing.vmax)+1), missing.replace(op=Ops.SPECIAL, arg="gidx0")
    else:                                       # one grid column: y varies (a 1D grid runs down its columns of GRID_ROWS)
      self.along_x = False
      if len(grid) == 2: self.members, self.me = _cc(int(missing.vmax)+1), missing.replace(op=Ops.SPECIAL, arg="gidx1")
      else:
        total = int(missing.vmax)+1
        self.members = (_cc(total)-tt._lw_abs(hw.CORE_X)*GRID_ROWS).minimum(_cc(GRID_ROWS)) if total > GRID_ROWS else _cc(total)
        self.me = tt._lw_abs(hw.CORE_Y)
  def coord(self, i:UOp) -> UOp:
    if self.along_x: return self.row_base | (i + 1 + (i >= WORKER_X_GAP).cast(dtypes.int32)*2)
    return self.col_base | ((i + 2) << _cc(6))
  def rect(self, niu:int) -> UOp:
    start, end = self.coord(_cc(0)), self.coord(self.members - 1)
    return (start << _cc(12)) | end if niu == 0 else (end << _cc(12)) | start

def emit_matrix(sink, schedule):
  stores = {role:[op.node for op in ops if op.op == "store"] for role,ops in schedule.programs.items()}
  inputs = {st.src[0].buf_uop:st.src[1] for st in stores["brisc"]}
  unpacks = {st.src[0].buf_uop:st.src[1].buf_uop for st in stores["trisc0"]}
  regs = {r.arg.name:l for r,l in unpacks.items() if r.arg.name in ("SrcA","SrcB")}
  if set(regs) != {"SrcA","SrcB"}: raise NotImplementedError("matrix inputs require direct SrcA and SrcB unpack")
  # Other inputs are operands of the epilogue: per output block, unpacked into Dst laid out like the accumulator.
  epi_in = [r for r in unpacks if r.arg.name not in ("SrcA","SrcB")]
  a,b = regs["SrcB"], regs["SrcA"]
  (write,), (pack,) = stores["ncrisc"], stores["trisc2"]
  out = pack.src[0].buf_uop
  init, update, *epi = stores["trisc1"]

  red, = [r for r in update.src[1].toposort(gate=lambda u:u.op is not Ops.INDEX) if r.op is Ops.REDUCE]
  if red.arg != (Ops.ADD,0) or len(red.src) != 2: raise NotImplementedError("matrix contraction needs one K lane")
  term = red.src[0].src[0] if red.src[0].op is Ops.CAST else red.src[0]
  if term.op is not Ops.MUL or any(v.op is not Ops.INDEX for v in term.src) or {v.buf_uop.arg.name for v in term.src} != {"SrcA","SrcB"}:
    raise NotImplementedError("MVMUL requires a product of SrcA and SrcB")
  kl, out_idx = red.src[1], write.src[0]
  def lane(rs):
    if len(rs) > 1: raise NotImplementedError("matrix face has several lanes along one dimension")
    return next(iter(rs), None)
  # The face: M rows of A, 16 N columns of B (or a broadcast column only lane 0 of which is stored), 16 K lanes in both.
  ml = lane(set(tt._lanes(inputs[a]))-{kl})
  nl = lane(set(tt._lanes(out_idx))-{ml})
  if kl not in inputs[b].ranges or nl in inputs[a].ranges or ml in inputs[b].ranges: raise NotImplementedError("matrix face lanes")
  def extent(r): return int(r.vmax)+1 if r is not None else 1
  def extents(rs): return prod(map(extent,rs))
  # Every other axis by role: M (the output and A), N (the output and B), K (only the inputs), and batch (the output and both).
  ina, inb, ino = set(inputs[a].ranges), set(inputs[b].ranges), set(out_idx.ranges)
  def roles(t):
    rs = sorted((r for r in ina|inb|ino if r.op is Ops.RANGE and r.axis_type is t), key=lambda r:r.axis_id)
    if any(r in ino and r not in ina|inb for r in rs): raise NotImplementedError("matrix output axis no input reads")
    return (tuple(r for r in rs if r in ino and r in ina and r not in inb), tuple(r for r in rs if r in ino and r in inb and r not in ina),
            tuple(r for r in rs if r not in ino), tuple(r for r in rs if r in ino and r in ina and r in inb))
  mr,nr,kr,br = roles(AxisType.WEAK)
  mloop,nloop,kloop,bloop = roles(AxisType.LOOP)
  if br: raise NotImplementedError("matrix batch axis resident in a window")
  rm,rn,rk,rows,cols = extents(mr),extents(nr),extents(kr),extent(ml),extent(nl)
  nM,nN,nS,nBt = extents(mloop),extents(nloop),extents(kloop),extents(bloop)
  if extent(kl)!=16 or cols!=16 or rows not in (1,2,4,8,16): raise NotImplementedError(f"matrix face {rows}x{extent(kl)}x{cols}")
  sa, sb, so = a.dtype.itemsize, b.dtype.itemsize, out.dtype.itemsize
  face_a, face_b, face_o = rows*16*sa, 256*sb, rows*16*so
  block_faces = rm*rn

  # ---- the epilogue (SFPU program on the finished block) ----
  acc = update.src[0].buf_uop
  dst_tile = UOp.placeholder((256,),dtypes.float,0,AddrSpace.REG,name="dst")
  values = {acc:UOp.ins(SFPUOps.LOAD,(dst_tile,),dtypes.float)}
  # Epilogue operand i occupies the Dst rows after the accumulator's, one block each; SFPU spills go after them.
  epi_row = {r:16*block_faces*(i+1) for i,r in enumerate(epi_in)}
  for r in epi_in: values[r] = UOp.ins(SFPUOps.LOAD,(UOp.placeholder((256,),dtypes.float,epi_row[r],AddrSpace.REG,name="dst"),),dtypes.float)
  spill_row = max(256, 16*block_faces*(len(epi_in)+1))
  if epi_in and spill_row > 512-64: raise NotImplementedError("TT matmul epilogue operands exceed Dst")
  for st in epi:
    expr = st.src[1]
    values[st.src[0].buf_uop] = expr.substitute({v:values[v.buf_uop] for v in tt.value_indices(expr)})
  val = values[pack.src[1].buf_uop]
  if val.op is Ops.CAST and val.dtype is out.dtype: val = val.src[0]   # the packer narrows
  pre,body_sfpu,nops = ([],[],0) if val is values[acc] else build_sfpu_program(
    compile_sfpu_dag(UOp.ins(SFPUOps.STORE,(val,dst_tile),dtypes.void).sink(),spill_base_row=spill_row),block_faces*8)

  # ---- L1: slab slots, the partials, the output ring; control words ----
  # A window whose partials and slabs don't fit runs in PM x PN passes, all K slabs per pass: A is read once per N pass, B once per
  # M pass. The passes with the least re-reading that fit are taken.
  l1 = tt.L1Plan()
  # A pass's epilogue operands are read into L1 whole, laid out like the output's blocks.
  epi_block = {unpacks[r]:block_faces*rows*16*unpacks[r].dtype.itemsize for r in epi_in}
  # PACR emits at least four rows. Successive short tiles overwrite the preceding tile's padding.
  out_slot = round_up(block_faces*face_o + max(0,4-rows)*16*so, 64)
  def divisors(n): return [d for d in range(1,n+1) if n % d == 0]
  def plan(PM, PN):
    nMp, nNp = nM//PM, nN//PN
    nB = nMp*nNp
    slot_a, slot_b = round_up(nMp*rm*rk*face_a, 64), round_up(rk*nNp*rn*face_b, 64)
    part_bytes = 0 if nB == 1 or nS == 1 else nB*block_faces*1024
    free = hw.L1_SIZE - tt.SCRATCH_BYTES - l1.data - part_bytes - tt.RING_DEPTH*out_slot - sum(round_up(nB*epi_block[e],64) for e in epi_block)
    return nMp, nNp, nB, slot_a, slot_b, part_bytes, min(SLOTS, nS, free // (slot_a + slot_b))
  # Only a single loop along M (N) splits into passes.
  fits = [(PN*nM*rm*sa + PM*nN*rn*sb, PM*PN, PM, PN) for PM in (divisors(nM) if len(mloop) == 1 else [1])
          for PN in (divisors(nN) if len(nloop) == 1 else [1]) if plan(PM,PN)[-1] >= max(1, min(2, nS))]
  if not fits: raise MemoryError("TT matmul has no pass fitting worker L1")
  _, _, PM, PN = min(fits)
  nMp, nNp, nB, slot_a, slot_b, part_bytes, nslot = plan(PM, PN)
  # Batch axes run the window once per position, as further passes outside PM x PN.
  P, Mw, Nw = nBt*PM*PN, nMp*rm, nNp*rn
  # With one block per window the accumulator stays in Dst across slabs; otherwise each slab adds an FP32 partial to L1.
  resident = nB == 1
  nT = P*nS   # slabs over all passes
  # The epilogue spills into Dst rows 256 and up, the second half.
  halves = 1 if body_sfpu or resident else 2
  def alloc(n):
    addr, l1.data = l1.data, l1.data + n
    return addr
  bufs = {a:alloc(nslot*slot_a), b:alloc(nslot*slot_b)}
  slot_bytes = {a:slot_a, b:slot_b}
  part, oring = alloc(part_bytes), alloc(tt.RING_DEPTH*out_slot)
  epi_buf = {e:alloc(round_up(nB*n,64)) for e,n in epi_block.items()}
  def words(n): return [l1.control(16) for _ in range(n)]
  flag, cred, need = {x:words(nslot) for x in (a,b)}, {x:words(nslot) for x in (a,b)}, {x:words(nslot) for x in (a,b)}
  consumed, packed, loaded, out_wr, out_rd, staged = words(6)
  epi_ready, epi_used, mathed, epi_loaded = words(4)

  # ---- windows: the axes of a slab of each operand (rows outer) and of an output block, in L1 order ----
  grid = grid_axes(sink)
  specials = {r:r.replace(op=Ops.SPECIAL,arg=f"gidx{i}") for i,r in enumerate(grid)}
  # Distribute constant multiples, so every window axis appears as one affine term of the index and of its bounds.
  idxs = {x:i.replace(src=(i.src[0], graph_rewrite(i.src[1], symbolic+pm_distribute, name="tt matmul index"))) for x,i in
          {**inputs,out:write.src[0]}.items()}
  # A pass covers nMp x nNp of the window's blocks: an operand's window axis is the block within the pass, passm / passn the pass.
  passm, mwin, passn, nwin = None, mloop, None, nloop
  def digits(rs, v):  # v as positions of the axes rs, the last fastest
    out, div = {}, 1
    for r in reversed(rs):
      out[r] = (v//div % extent(r)).cast(r.dtype) if div*extent(r) < prod(map(extent,rs)) else (v//div).cast(r.dtype)
      div *= extent(r)
    return out
  def clauses_of(i:UOp) -> list[UOp]: return [c for c in i.src[1].get_valid().split_uop(Ops.AND) if not c.vmin]
  # An input lane the output never stores may hold anything: only the input's other bounds are enforced (decided before passes rename).
  care_src = {x:[c for c in clauses_of(idxs[x]) if c not in clauses_of(idxs[out])] for x in (a,b,*epi_block)}
  pass_sub: dict[UOp, dict[UOp, UOp]] = {x:{} for x in (a,b,*epi_block)}
  def split(x, loop, npass, nper, ids):
    # A pass one block wide has no window axis along that dimension.
    (loop,) = loop
    pr, win = UOp.range(npass, ids[0], AxisType.LOOP), (UOp.range(nper, ids[1], AxisType.LOOP) if nper > 1 else None)
    pass_sub[x] = {loop:pr*nper+win if win is not None else pr}
    expr = graph_rewrite(idxs[x].src[1].substitute(pass_sub[x]), symbolic+pm_distribute, name="tt matmul pass")
    idxs[x] = idxs[x].replace(src=(idxs[x].src[0], expr))
    return pr, (win,) if win is not None else ()
  if PM > 1: passm, mwin = split(a, mloop, PM, nMp, (9990, 9991))
  if PN > 1: passn, nwin = split(b, nloop, PN, nNp, (9992, 9993))
  windows = {a:((*mwin,*mr,*kr),(ml,kl)), b:((*kr,*nwin,*nr),(kl,nl)), out:((*mr,*nr),(ml,nl)), **{e:((*mr,*nr),(ml,nl)) for e in epi_block}}
  def slab_subs(t):  # the K slab, the batch position and the pass of global slab t
    pi = t//nS
    return (specials|digits(kloop,t % nS)|digits(bloop,pi//(PM*PN))|({passm:pi%(PM*PN)//PN} if passm is not None else {})|
            ({passn:pi%PN} if passn is not None else {}))
  def block_subs(o):  # the positions of output block o, counted over passes
    pp, bw = o//nB, o%nB
    return specials|digits(bloop,pp//(PM*PN))|digits(mloop,(pp%(PM*PN)//PN)*nMp+bw//nNp)|digits(nloop,(pp%PN)*nNp+bw%nNp)
  def win_axes(x): return tuple(r for group in windows[x] for r in group if r is not None)
  def clauses(x): return [c for c in idxs[x].src[1].get_valid().split_uop(Ops.AND) if not c.vmin]
  def rows_of(x):
    """A window whose faces are evenly strided in DRAM: (outer axes, contiguous elements, the clauses to enforce).
    The last outer axis is the row. An input lane the output never stores may hold anything, so only other clauses need zeros."""
    off, axes = idxs[x].src[1].get_idx(), win_axes(x)
    lanes = tuple(r for r in windows[x][1] if r is not None)
    coef = tt.affine_strides(off,axes)
    if coef is None or off.vmin < 0: return None
    run, n = 1, len(axes)
    while n > (len(axes)-len(lanes)-1 if x is out else 0) and coef[axes[n-1]] == run: run, n = run*extent(axes[n-1]), n-1
    stride = coef[axes[n-1]]*x.dtype.itemsize if n else 0
    if any(r in axes[:n] for r in lanes) or stride%64 or stride>=1<<22 or (n and (extent(axes[n-1])>255 or not stride)): return None
    # The NoC keeps a transfer's offset within 64 bytes (16 for writes): every window must start aligned in DRAM.
    base = off.substitute({r:r.const_like(0) for r in axes}).simplify()
    outer = tuple(r for r in base.ranges if r.op is Ops.RANGE)
    bc, b0 = tt.affine_strides(base, outer), base.substitute({r:r.const_like(0) for r in outer}).simplify()
    if bc is None or b0.op is not Ops.CONST or any(c*x.dtype.itemsize % (16 if x is out else 64) for c in (*bc.values(), b0.arg)): return None
    care = clauses(x) if x is out else [graph_rewrite(c.substitute(pass_sub[x]), symbolic+pm_distribute) for c in care_src[x]]
    for c in care:
      # A clause the faces must honor is a bound that rises along the window: it holds on a prefix of each axis.
      held = tt.affine_strides(c.src[0],axes) if c.op is Ops.CMPLT and c.src[1].vmin == c.src[1].vmax else None
      if held is None or min(held.values()) < 0: return None
      # A write is clipped to whole rows and to whole tiles at the head of each row.
      if x is out and any(held[r] for i,r in enumerate(axes) if i not in (n-1,n)): return None
    return axes[:n], run, care
  rows_at = {x:rows_of(x) for x in idxs}
  # A B stored with N rows of contiguous K (A @ B.T) lands in L1 as such faces, and the unpacker transposes each into SrcA.
  transposed = False
  if rows_at[b] is None and nl is not None and nl in idxs[b].ranges:
    windows[b] = (windows[b][0], (nl, kl))
    rows_at[b] = rows_of(b)
    if rows_at[b] is not None: transposed = True
    else: windows[b] = (windows[b][0], (kl, nl))
  if DEBUG >= 4:
    print(f"TT matmul: window {nM}x{nN} blocks of {rm}x{rn} faces of {rows} rows, {nS} K slabs of {rk}, {nBt}x{PM}x{PN} passes, {nslot} slots,",
          "face by face:", [{a:"A",b:"B",out:"out"}.get(x, "epilogue") for x in rows_at if rows_at[x] is None],
          "B transposed" if transposed else "")
  def tail(loop, r, block, nloops, npass):
    """The faces of the window's last block along an axis that the output keeps (`loop*block + r < W` with W short of the window)."""
    if len(loop) != 1 or len(r) != 1 or npass > 1: return block
    (loop,), (r,) = loop, r
    for c in clauses(out):
      if c.op is not Ops.CMPLT or c.src[1].vmin != c.src[1].vmax: continue
      if tt.affine_strides(c.src[0],(loop,r)) != {loop:block, r:1} or c.src[0].substitute({loop:loop.const_like(0),r:r.const_like(0)}).simplify().vmax != 0:
        continue
      if 0 < (t:=int(c.src[1].vmin)-(nloops-1)*block) < block: return t
    return block
  tm, tn = tail(mloop,mr,rm,nM,PM), tail(nloop,nr,rn,nN,PN)
  groups = {}
  for x in (a,b):
    missing = [g for g in grid if g not in idxs[x].ranges]
    # An operand shared along both grid axes is read by every core itself.
    groups[x] = missing[0] if len(missing) == 1 else None
  phases = fidelity_phases(a.dtype,b.dtype)

  def transfer(p, x, subs, loc, niu, write, tid):
    """Issue the moves of the window of x (its free axes, the others fixed by subs) between L1 `loc` and DRAM on NoC transaction id
    `tid`. Returns finish(), which waits for them (and zeroes the lanes the contraction must not see)."""
    idx, sz = idxs[x], x.dtype.itemsize
    axes = win_axes(x)
    ext = S0+_cc(8*idx.src[0].arg.slot)
    def dma(byte_off, l1, size):
      p(tt._kapi(hw.KAPI_DMA,(byte_off,ext,l1,size,_cc(tid),_cc(int(write)),_cc(niu)),p.dep))
    if rows_at[x] is None:
      # Face by face through the generic mover, synchronously.
      lanes = tuple(r for r in windows[x][1] if r is not None)
      outer = tuple(r for r in windows[x][0] if r is not None)
      face = prod(map(extent,lanes))*sz
      def tile(t):
        smap, div = dict(subs), 1
        for r in reversed(outer):
          smap[r] = (t//div % extent(r)).cast(r.dtype)
          div *= extent(r)
        tt.move_tile(p,idx,lanes,smap,loc+t*face,(),None,write)
      p.loop(prod(map(extent,outer)),tile)
      return lambda: None
    outer,run,care = rows_at[x]
    off, coef = idx.src[1].get_idx(), tt.affine_strides(idx.src[1].get_idx(),axes)
    base = off.substitute({r:r.const_like(0) for r in axes}).simplify().substitute(subs)
    nrows, stride, end = extent(outer[-1]) if outer else 1, coef[outer[-1]]*sz if outer else 0, idx.src[0].storage_numel()*sz
    def held(r):  # how many leading positions of axis r the output owns
      origin = subs|{q:q.const_like(0) for q in axes}
      return sum(prod(care).substitute(origin|{r:r.const_like(t)}).cast(dtypes.int32) for t in range(extent(r)))
    def move_rows(start, l1, n, size):  # rows are `stride` apart in DRAM and run*sz apart in L1
      p.loop(n,lambda r:dma(start+r*stride,l1+r*(run*sz),size))
    def rows(t):
      start = (base+sum((t//prod(map(extent,outer[i+1:-1]))%extent(r)).cast(r.dtype)*coef[r] for i,r in enumerate(outer[:-1])))*sz
      l1 = loc+t*(nrows*run*sz)
      if write:
        if not care: return move_rows(start,l1,nrows,_cc(run*sz))
        # Only the rows the output owns, and only their tiles, are written.
        head = axes[len(outer)]
        size = held(head)*(run//extent(head)*sz)
        return p.gate(size>0,lambda:move_rows(start,l1,held(outer[-1]) if outer else 1,size))
      if off.vmax < idx.src[0].storage_numel(): return move_rows(start,l1,nrows,_cc(run*sz))
      # Rows that begin inside the allocation are read. The last of them may end at its boundary.
      inside = ((_cc(end)-start+(stride-1))//stride).maximum(_cc(0)).minimum(_cc(nrows)) if stride else (start<end).cast(dtypes.int32)
      last = start+(inside-1)*stride
      p.gate(inside>1,lambda:move_rows(start,l1,inside-1,_cc(run*sz)))
      p.gate(inside>0,lambda:dma(last,l1+(inside-1)*(run*sz),(_cc(end)-last).minimum(_cc(run*sz))))
    p.loop(prod(map(extent,outer[:-1])),rows)
    def finish():
      p(tt._kapi(hw.KAPI_DMA_WAIT,(_cc(tid),_cc(int(write)),_cc(niu)),p.dep))
      if write or not care: return
      # Zero the lanes the contraction must not see (K padding).
      lanes = tuple(r for r in windows[x][1] if r is not None)
      faces = tuple(r for r in windows[x][0] if r is not None)
      h,w = (extent(r) for r in windows[x][1])
      def mask_face(t):
        smap, div = dict(subs), 1
        for r in reversed(faces):
          smap[r] = (t//div % extent(r)).cast(r.dtype)
          div *= extent(r)
        def ok(coords): return prod(care).substitute(smap|coords)
        corners = prod(ok(tt.lane_coords(lanes,_cc(i))) for i in {0,w-1,(h-1)*w,h*w-1})
        def zero(i): p(UOp.ins(tt._SW[sz],(loc+(t*(h*w)+i)*sz,_cc(0),_cc(0),*tt._dep(p.dep)),dtypes.void))
        def mask(i): p.gate(ok(tt.lane_coords(lanes,i)).logical_not(),lambda:zero(i))
        p.gate(corners.logical_not(),lambda:p.loop(h*w,mask))
      p.loop(prod(map(extent,faces)),mask_face)
    return finish

  # ---- the data movers: BRISC reads every slab over NoC0 (DRAM reads stay off NoC1) and multicasts A along its group; NCRISC
  # multicasts B over NoC1, then writes the output. A core leads the slabs s with s % members == its position in the group.
  grps = {x:Group(grid,groups[x]) if groups[x] is not None else None for x in (a,b)}
  def slot_of(x, s): return _cc(bufs[x]) + (s % nslot)*slot_bytes[x]
  def select(p, q, fn):  # fn(qq) for the slot qq == q
    for qq in range(nslot): p.gate(q.eq(qq) if nslot > 1 else _cc(1),lambda qq=qq:fn(qq))
  def leads(x, s): return _cc(1) if grps[x] is None else (s % grps[x].members).eq(grps[x].me)
  def multicast(p, x, s, niu):
    """Slab s of x from this core's slot to the other cores of its group, then its arrival flag on the same route."""
    rect, loc, size = grps[x].rect(niu), slot_of(x,s), slot_bytes[x]
    chunks = ceildiv(size,MAX_BURST)
    for c in range(chunks):
      n, final = min(MAX_BURST,size-c*MAX_BURST), c == chunks-1
      p(tt._kapi(hw.KAPI_MCAST,(rect,loc+c*MAX_BURST,loc+c*MAX_BURST,_cc(n),s+1 if final else _cc(0),
                                _cc(flag[x][0])+(s % nslot)*16 if final else _cc(0),_cc(0),_cc(niu)),p.dep))
  def fetch_epilogue(p, pp):
    """Every block's epilogue operands of pass pp into L1, once TRISC0 has unpacked the previous pass's."""
    p.wait_count(epi_used,pp)
    for e,n in epi_block.items(): p.loop(nB,lambda bw,e=e,n=n:transfer(p,e,block_subs(pp*nB+bw),_cc(epi_buf[e])+bw*n,0,False,TID+3)())
    p.publish(epi_ready,pp+1)
  def brisc(p):
    def slab(s):
      if epi_block: p.gate((s % nS).eq(nS-1),lambda:fetch_epilogue(p,s//nS))
      q, later = s % nslot, s >= nslot
      # The slot is free here once this core unpacked the slab it held before.
      p.gate(later,lambda:p.wait_count(consumed,s-nslot+1))
      finish = {}
      for i,x in enumerate((a,b)):
        g = grps[x]
        if g is not None:
          # The next writer of a slot waits for a credit from every other core of its group.
          leader = g.coord(s % g.members)
          p.gate(leads(x,s).logical_not() & later,
                 lambda x=x,leader=leader:select(p,q,lambda qq:p(tt._kapi(hw.KAPI_ATOMIC,(_cc(cred[x][qq]),leader,_cc(1),_cc(0)),p.dep))))
          def wait_credits(qq, x=x, g=g):
            total = tt._lw_abs(need[x][qq],p.dep) + g.members - 1
            p(tt._sw_abs(total,need[x][qq],p.dep))
            p.wait_count(cred[x][qq],total)
          p.gate(leads(x,s) & later,lambda wait_credits=wait_credits:select(p,q,wait_credits))
        def issue(x=x, i=i):
          finish[x] = transfer(p,x,slab_subs(s),slot_of(x,s),0,False,TID+i)
        p.gate(leads(x,s),issue)
      def land(x):
        finish[x]()
        if grps[x] is None: return select(p,q,lambda qq:p.publish(flag[x][qq],s+1))
        if x is a:
          multicast(p,x,s,0)
          select(p,q,lambda qq:p.publish(flag[x][qq],s+1))
        else: p.publish(staged,s+1)   # NCRISC multicasts it
      for x in (a,b): p.gate(leads(x,s),lambda x=x:land(x))
    p.loop(nT,slab)
  def ncrisc(p):
    def write(o):  # output block o, counted over passes
      p.wait_count(out_wr,o+1)
      transfer(p,out,block_subs(o),_cc(oring)+(o & (tt.RING_DEPTH-1))*out_slot,1,True,TID+2)()
      p.publish(out_rd,o+1)
    def drain():
      # The output blocks packed so far leave between multicasts, so a pass's writes overlap the next pass's slabs.
      done = tt._lw_abs(out_rd,p.dep)
      p.loop((tt._lw_abs(out_wr,p.dep)-done).maximum(_cc(0)).minimum(_cc(tt.RING_DEPTH)),lambda i:write(done+i))
    def write_until(target):  # blocking: every output block below target
      done = tt._lw_abs(out_rd,p.dep)
      p.loop((target-done).maximum(_cc(0)).minimum(_cc(P*nB)),lambda i:write(done+i))
    def slab(t):
      def send():
        # BRISC stages slab t once slab t-nslot is unpacked here. If that was a pass's last slab, it waits on the packer, which waits
        # for room in the output ring: so first write every block of the passes that ended by then.
        if P > 1: write_until(((t+1-nslot).maximum(_cc(0))//nS)*nB)
        p.wait_count(staged,t+1)
        multicast(p,b,t,1)
        select(p,t % nslot,lambda qq:p.publish(flag[b][qq],t+1))
      p.gate(leads(b,t),send)
      drain()
    if grps[b] is not None: p.loop(nT,slab)
    write_until(_cc(P*nB))
    # Every write is acknowledged before the kernel returns: the next launch's NoC init clears the transaction counters.
    p(tt._kapi(hw.KAPI_DMA_WAIT,(_cc(TID+2),_cc(2),_cc(1)),p.dep))

  # ---- unpack: per K face, four A faces into SrcB (64 rows) and four B faces into SrcA (64 columns) ----
  def banks(n): return [range(i,min(i+4,n)) for i in range(0,n,4)]
  def face_groups(nm, nn): return (banks(nm) if rows==16 else [range(m,m+1) for m in range(nm)]), banks(nn)
  (mgroups, ngroups), hrows = face_groups(rm, rn), ceildiv(rows,8)
  def seq(p, *words): p(tt._seq(list(words),p.dep))
  def unpack_config(p):
    # Unpacker 1 reads face W*z_dim+Z: W walks M across the K faces of the slab.
    seq(p,*_unpack_config(0,256*len(ngroups[0]),b.dtype,transpose=int(transposed)),*_unpack_config(1,rows*16,a.dtype,rk),ins(tensix.SETADCXX,counters=2,x_end=rows*16-1))
  def unpack_block(p, q, mb, nb, mgroups=mgroups, ngroups=ngroups):
    base_a = _cc(bufs[a])+q*slot_a+mb*(rm*rk*face_a)
    base_b = _cc(bufs[b])+q*slot_b+nb*(rn*face_b)
    def k_step(k):
      # Both unpackers start at this K face. Their address counters then walk its faces without the RISC.
      p(tt._dma_reg(base_b+k*(Nw*face_b),4,p.dep))
      p(tt._dma_reg(base_a+k*face_a,5,p.dep))
      seq(p,ins(tensix.STALLWAIT,stall=tensix.Stall.CFG,wait=tensix.Wait.THCON|tensix.Wait.UNPACK0|tensix.Wait.UNPACK1),
          ins(tensix.WRCFG,gpr=4,word=cfg.UNPACK[0].base_addr[0].word),ins(tensix.WRCFG,gpr=5,word=cfg.UNPACK[1].base_addr[0].word),
          ins(tensix.NOP),ins(tensix.NOP),ins(tensix.SETADCZW,counters=3,mask=15),
          ins(tensix.STALLWAIT,stall=tensix.Stall.UNPACK,wait=tensix.Wait.TRISC_CFG))
      for ns in ngroups:
        seq(p,ins(tensix.SETADCXX,counters=1,x_end=256*len(ns)-1),ins(tensix.UNPACR,unpacker=0,steps=1,per_ctx=1,set_dvalid=1,last=1))
        for ms in mgroups:
          seq(p,*[w for m in ms for w in (ins(tensix.UNPACR,unpacker=1,steps=0x10*(m!=ms[-1]),per_ctx=1,set_dvalid=int(m==ms[-1]),last=1),
                                          ins(tensix.INCADCZW,counters=2,ch0_w=1))],ins(tensix.SETADCZW,counters=2,mask=4))
        seq(p,ins(tensix.SETADCZW,counters=2,mask=15))
    p.loop(rk,k_step)
  def shaped(p, bw, fn):
    """fn(mgroups, ngroups, full) for block bw: the last block along M or N computes only the faces the output keeps."""
    lm, ln = (bw//nNp).eq(nMp-1), (bw%nNp).eq(nNp-1)
    for im in ((False,True) if tm < rm else (False,)):
      for jn in ((False,True) if tn < rn else (False,)):
        true = lm.const_like(True)
        cond = (lm if im else lm.logical_not() if tm < rm else true) & (ln if jn else ln.logical_not() if tn < rn else true)
        mg, ng = face_groups(tm if im else rm, tn if jn else rn)
        p.gate(cond,lambda mg=mg,ng=ng,full=not (im or jn):fn(mg,ng,full))
  def walk(p, block, begin=None, end=None):
    """Every pass, slab and block of the window in order: block(t, bw, half, first, last), t the slab counted over all passes. A pass's
    slab 0 is first and slab nS-1 last; a block's Dst half alternates with its global index t*nB+bw."""
    def slab(t, first, last):
      if begin is not None: begin(t, first, last)
      p.loop(nB,lambda bw:block(t,bw,(t*nB+bw) & 1 if halves > 1 else _cc(0),first,last))
      if end is not None: end(t, first, last)
    def one_pass(pp):
      t0 = pp*nS
      if nS == 1: return slab(t0,True,True)
      slab(t0,True,False)
      if nS > 2: p.loop(nS-2,lambda s:slab(t0+s+1,False,False))
      slab(t0+nS-1,False,True)
    p.loop(P,lambda pp:one_pass(pp))

  def set_gpr(gpr, val, dep):
    """GPR `gpr` = val (a 32-bit value) through two SETDMAREGs."""
    lo = ((val & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2*gpr))
    hi = (((val >> _cc(16)) & _cc(0xFFFF)) << _cc(8)) | immediate(ins(tensix.SETDMAREG, half_reg=2*gpr+1))
    return tt._push(hi, tt._push(lo, dep))
  dst_word = cfg.UNPACK[0].dst_addr[0].word   # dst_addr[0] is its low half; context 1's half stays zero
  assert cfg.UNPACK[0].dst_addr[0].shift == 0 and cfg.UNPACK[0].dst_addr[1].word == dst_word

  def preload(p, bw, blk, half):
    """The block's FP32 partial back into its Dst half, once every earlier block is packed (two writers into Dst at once lose bits)."""
    p.wait_count(packed,blk)
    src = _cc(part)+bw*(block_faces*1024)
    seq(p,*_dst_unpack_config())
    def tile(t):
      p(tt._dma_reg(src+t*4096,4,p.dep))
      p(set_gpr(6,_cc(64)+(half*256+t*64)*16,p.dep))
      seq(p,ins(tensix.STALLWAIT,stall=tensix.Stall.CFG,wait=tensix.Wait.THCON|tensix.Wait.UNPACK0),
          ins(tensix.WRCFG,gpr=4,word=cfg.UNPACK[0].base_addr[0].word),ins(tensix.WRCFG,gpr=6,word=dst_word),ins(tensix.NOP),ins(tensix.NOP),
          ins(tensix.SETADCXX,counters=1,x_end=255),ins(tensix.SETADCZW,counters=1,mask=15),
          ins(tensix.STALLWAIT,stall=tensix.Stall.UNPACK,wait=tensix.Wait.TRISC_CFG),
          *[ins(tensix.UNPACR,unpacker=0,steps=0x11,per_ctx=1,last=1) for _ in range(4)])
    # The first unpack to Dst after unpacks to SrcA has been seen to miss its rows, so tile 0 goes twice.
    tile(_cc(0))
    p.loop(block_faces//4,tile)
    p(set_gpr(6,_cc(64),p.dep))
    seq(p,ins(tensix.STALLWAIT,stall=tensix.Stall.CFG|tensix.Stall.SYNC,wait=tensix.Wait.THCON|tensix.Wait.UNPACK0),
        ins(tensix.WRCFG,gpr=6,word=dst_word),ins(tensix.NOP),ins(tensix.NOP))
    p(tt._consume(tt._lw_abs(hw.PC_BUF+4,p.dep)))
    unpack_config(p)
    p.publish(loaded,blk+1)

  def unpack_epilogue(p, pp, bw, blk):
    """The block's epilogue operands into Dst beside its accumulator, once its math is done (two writers into Dst at once lose bits)."""
    p.wait_count(epi_ready,pp+1)
    p.wait_count(mathed,blk+1)
    seq(p,config(cfg.THREAD.srca_override_addr(0)))
    for r in epi_in:
      e = unpacks[r]
      sz = e.dtype.itemsize
      def face(f, e=e, r=r, sz=sz):
        p(tt._word(config(*tt._unpack_sets(rows*16,0,e.dtype,epi_row[r]+16*f),pre_stall=(tensix.Stall.SYNC,tensix.Wait.UNPACK0)),p.dep))
        p(tt._dma_reg(_cc(epi_buf[e])+bw*epi_block[e]+f*(rows*16*sz),4,p.dep))
        seq(p,ins(tensix.STALLWAIT,stall=tensix.Stall.CFG,wait=tensix.Wait.THCON|tensix.Wait.UNPACK0),
            ins(tensix.WRCFG,gpr=4,word=cfg.UNPACK[0].base_addr[0].word),ins(tensix.NOP),ins(tensix.NOP),
            ins(tensix.SETADCXX,counters=tensix.Adc.UNPACK0,x_end=rows*16-1),ins(tensix.SETADCZW,counters=tensix.Adc.UNPACK0,mask=15),
            ins(tensix.STALLWAIT,stall=tensix.Stall.UNPACK,wait=tensix.Wait.TRISC_CFG),
            ins(tensix.UNPACR,unpacker=0,steps=0x11,per_ctx=1,last=1),ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.UNPACK0))
      # The first unpack to Dst after unpacks to SrcA has been seen to miss its rows, so face 0 goes twice.
      for f in (0, *range(block_faces)): face(f)
    p(tt._consume(tt._lw_abs(hw.PC_BUF+4,p.dep)))
    unpack_config(p)
    p.publish(epi_loaded,blk+1)
    p.gate(_cc(bw).eq(nB-1) if isinstance(bw,int) else bw.eq(nB-1),lambda:p.publish(epi_used,pp+1))
  def trisc0(p):
    unpack_config(p)
    def begin(s, first, last):
      q = s % nslot
      for x in (a,b):
        for qq in range(nslot): p.gate(q.eq(qq) if nslot > 1 else _cc(1),lambda qq=qq,x=x:p.wait_count(flag[x][qq],s+1))
    def block(s, bw, half, first, last):
      if last and part_bytes: preload(p,bw,s*nB+bw,half)
      shaped(p,bw,lambda mg,ng,full:unpack_block(p,s % nslot,bw//nNp,bw%nNp,mg,ng))
      if last and epi_block: unpack_epilogue(p,s//nS,bw,s*nB+bw)
    def end(s, first, last):
      seq(p,ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.UNPACK0|tensix.Wait.UNPACK1))
      p(tt._consume(tt._lw_abs(hw.PC_BUF+4,p.dep)))
      p.publish(consumed,s+1)
    walk(p,block,begin,end)

  # ---- math: one Dst half per block, the packer frees it ----
  # A whole block's K faces as one MOP: per K face, `phases` REPLAYs of one phase's MVMULs, then a SETRWC that resets the counters
  # and gives both Src banks back to the unpacker.
  mop = len(ngroups) == 1 and len(mgroups) == 1
  def phase_mvmuls(last_ph:bool):
    ms, ns = mgroups[0], ngroups[0]
    return [ins(tensix.MVMUL,dst=16*(m*rn+n)+8*h,addr_mod=2 if (m,h)!=(ms[-1],hrows-1) else 3 if n!=ns[-1] else 5 if last_ph else 4)
            for n in ns for m in ms for h in range(hrows)]
  def enc(u:UOp) -> int: return u.body.arg.code.encode()
  def trisc1(p):
    mod = cfg.ADDR_MOD
    seq(p,config(cfg.MATH.fp32_dst_acc(1),cfg.MATH.sfpu_fp32_acc(1),cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32)),config(cfg.THREAD.dst_offset(0)),
        config(mod[2].srcb_incr(8),mod[3].srca_incr(16),mod[3].srcb_clear(1),mod[4].srca_clear(1),mod[4].srcb_clear(1),mod[4].fidelity_incr(1),
               mod[5].srca_clear(1),mod[5].srcb_clear(1),mod[5].fidelity_clear(1)),
        ins(tensix.SEMINIT,max=halves,init=0,sems=1<<SEM))
    if mop:
      body = phase_mvmuls(False)
      seq(p,ins(tensix.REPLAY,start=0,length=len(body),record=1),*body)
      nop, run = enc(ins(tensix.NOP)), enc(ins(tensix.REPLAY,start=0,length=len(body)))
      cfg_words = [rk, phases, nop, enc(ins(tensix.SETRWC,release=3,mask=15)), nop, run, nop, run, run]
      p(tt._consume(tt._lw_abs(hw.PC_BUF+8,p.dep)))   # the MOP expander is idle
      for i,w in enumerate(cfg_words): p(tt._sw_abs(_cc(w),MOP_CFG+4*i,p.dep))
      p(tt._fence(p.dep))
    def mvmuls(k, mgroups=mgroups, ngroups=ngroups):
      for ns in ngroups:
        for ms in mgroups:
          # Fidelity phases are outermost, so successive MVMULs accumulate into different Dst blocks.
          seq(p,*[ins(tensix.MVMUL,dst=16*(m*rn+n)+8*h,addr_mod=2 if (m,h)!=(ms[-1],hrows-1) else 3 if n!=ns[-1] else 4+(ph==phases-1))
                  for ph in range(phases) for n in ns for m in ms for h in range(hrows)],ins(tensix.CLEARDVALID,release=2))
        seq(p,ins(tensix.CLEARDVALID,release=1))
    def block(s, bw, half, first, last):
      if not resident or first:
        seq(p,ins(tensix.SEMWAIT,stall=tensix.Stall.MATH|tensix.Stall.SYNC,sems=1<<SEM,cond=tensix.SemWait.STALL_ON_MAX))
        if halves > 1: p(tt._push(_imm_word(tensix.SETC16,half*256,word=cfg.THREAD.dst_offset.word),p.dep))
      if last and part_bytes: p.wait_count(loaded,s*nB+bw+1)
      elif first or not resident: p(tt._push(_imm_word(tensix.ZEROACC,half,mode=2,fp32=1),p.dep))
      seq(p,ins(tensix.SETRWC,mask=15))
      def multiply(mg, ng, full):
        if mop and full: seq(p,ins(tensix.MOP,template=1))
        else: p.loop(rk,lambda k:mvmuls(k,mg,ng))
      shaped(p,bw,multiply)
      if not resident or last:
        seq(p,ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.MATH))
        if last and epi_block:
          p.publish(mathed,s*nB+bw+1)
          p.wait_count(epi_loaded,s*nB+bw+1)
        if last and body_sfpu:
          seq(p,ins(tensix.SETRWC,mask=15),*pre)
          p.loop(block_faces*8,lambda _:seq(p,*body_sfpu[:-1],ins(tensix.STALLWAIT,stall=tensix.Stall.MATH,wait=tensix.Wait.SFPU),body_sfpu[-1]))
          seq(p,*[ins(tensix.SFPNOP)]*nops,ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.SFPU))
        seq(p,ins(tensix.SEMPOST,sems=1<<SEM))
    walk(p,block)

  # ---- pack: partials (FP32, added to L1 after the first slab), then the output ----
  def trisc2(p):
    def begin(s, first, last):
      if first or last: seq(p,*tt._pack_config(out.dtype if last else dtypes.float))
    def pack_faces(half, dst, face_bytes, nrows):
      # Whole faces are contiguous in Dst and in L1: one PACR sequence per four of them (a 64-row tile).
      if nrows < 16: return p.loop(block_faces,lambda f:tt._pack(p,half*256+f*16,dst+f*face_bytes,nrows))
      p.loop(ceildiv(block_faces,4),lambda t:tt._pack(p,half*256+t*64,dst+t*(4*face_bytes),64))
    def block(s, bw, half, first, last):
      if resident and not last: return
      blk = s*nB+bw
      seq(p,ins(tensix.SEMWAIT,stall=tensix.Stall.PACK|tensix.Stall.SYNC,sems=1<<SEM,cond=tensix.SemWait.STALL_ON_ZERO))
      o = (s//nS)*nB+bw   # the block's place in the output ring, counted over passes
      if last:
        p.wait_space(out_rd,o)
        pack_faces(half,_cc(oring)+(o & (tt.RING_DEPTH-1))*out_slot,face_o,rows)
      else:
        seq(p,config(cfg.PACK.ctx[0].l1_acc(int(not first)),pre_stall=(tensix.Stall.CFG,tensix.Wait.PACK0)))
        pack_faces(half,_cc(part)+bw*(block_faces*1024),1024,16)
      seq(p,ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.PACK0))
      p(tt._consume(tt._lw_abs(hw.PC_BUF+4,p.dep)))
      seq(p,ins(tensix.SEMGET,sems=1<<SEM))
      if last: p.publish(out_wr,o+1)
      p.publish(packed,blk+1)
    walk(p,block,begin)

  # ---- assemble the five programs ----
  from tinygrad.renderer.tt import KernelBudget, MAX_RISCV_WORK
  uid, progs = itertools.count(9000), {}
  for role in tt.ROLES:
    p = tt.Program(uid)
    if role == "brisc": p(tt._kapi(hw.KAPI_NOC_INIT,(_cc(0),),p.dep)); brisc(p)
    elif role == "ncrisc": p(tt._kapi(hw.KAPI_NOC_INIT,(_cc(1),),p.dep)); ncrisc(p)
    elif role == "trisc0": trisc0(p)
    elif role == "trisc1": trisc1(p)
    else: trisc2(p)
    progs[role] = tt.lower_scalar(p.dep.sink())
  work = {role:tt.riscv_work(prog) for role,prog in progs.items()}
  if max(work.values()) > MAX_RISCV_WORK: raise KernelBudget(f"TT kernel would run {work} RISC-V instructions per core, over {MAX_RISCV_WORK}")
  return progs, l1.ctrl_bytes
