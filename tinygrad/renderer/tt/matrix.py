"""Instruction selection for the register update Dst += reduce(SrcB * SrcA, k_lane)."""
from __future__ import annotations
from tinygrad.dtype import dtypes
from tinygrad.helpers import ceildiv, prod
from tinygrad.renderer.tt import roles as tt
from tinygrad.renderer.tt.dst import config
from tinygrad.renderer.tt.isa import ins
from tinygrad.renderer.tt.sfpu import SFPUOps, build_sfpu_program, compile_sfpu_dag
from tinygrad.renderer.tt.lower import grid_axes
from tinygrad.renderer.tt.rv32 import _cc
from tinygrad.runtime.autogen.tt import cfg, hw, tensix
from tinygrad.uop.ops import AxisType, Ops, UOp

def fidelity_phases(a, b):
  """Phases 0..2 multiply everything but low(SrcA)*low(SrcB). For 16-bit floats that product is below the result's last bit."""
  return 3 if a.itemsize == b.itemsize == 2 else 4

def _unpack_config(unit, n, dt, z_dim=1):
  up, fmt = cfg.UNPACK[unit], tt.FMT[dt]
  src_fmt = cfg.DataFormat.TF32 if dt is dtypes.float else fmt
  fields = [up.in_fmt(fmt),up.out_fmt(src_fmt),up.x_dim(n),up.y_dim(1),up.z_dim(z_dim),up.override_fmt(1),up.transpose(0),
            up.lf8_e4m3(0),up.row_stride(16*dt.itemsize),up.face_stride(n*dt.itemsize),up.context_in_fmt[0](fmt),
            up.context_out_fmt[0](src_fmt),up.disable_zero_compress[0](1),up.unpack_to_dst[0](0)]
  if unit == 0: fields += [up.add_dst_addr_cntr(1),up.tile_x_dim[0](n),up.dst_addr[0](64),cfg.MATH.srca_fmt(src_fmt)]
  else: fields.append(cfg.MATH.srcb_fmt(src_fmt))
  return config(*fields, pre_stall=(tensix.Stall.SYNC,(tensix.Wait.UNPACK0,tensix.Wait.UNPACK1)[unit]))

def emit_matrix(sink,schedule):
  stores = {role:[op.node for op in ops if op.op == "store"] for role,ops in schedule.programs.items()}
  inputs = {st.src[0].buf_uop:st.src[1] for st in stores["brisc"]}
  regs = {st.src[0].buf_uop.arg.name:st.src[1].buf_uop for st in stores["trisc0"]}
  if set(regs) != {"SrcA","SrcB"}: raise NotImplementedError("matrix inputs require direct SrcA and SrcB unpack")
  a,b = regs["SrcB"], regs["SrcA"]
  (write,), (pack,) = stores["ncrisc"], stores["trisc2"]
  out = pack.src[0].buf_uop
  init, update, *epi = stores["trisc1"]

  red, = [r for r in update.src[1].toposort(gate=lambda u:u.op is not Ops.INDEX) if r.op is Ops.REDUCE]
  if red.arg != (Ops.ADD,0) or len(red.src) != 2: raise NotImplementedError("matrix contraction needs one K lane")
  term = red.src[0].src[0] if red.src[0].op is Ops.CAST else red.src[0]
  if term.op is not Ops.MUL or any(v.op is not Ops.INDEX for v in term.src) or {v.buf_uop.arg.name for v in term.src} != {"SrcA","SrcB"}:
    raise NotImplementedError("MVMUL requires a product of SrcA and SrcB")
  kl = red.src[1]
  al,bl = [set(tt._lanes(inputs[x]))-{kl} for x in (a,b)]
  def axis(rs):
    if len(rs)>1: raise NotImplementedError("matrix window has multiple ranges along a face dimension")
    return next(iter(rs),None)
  ml,nl = axis(al),axis(bl)
  def weak(idx): return {r for r in idx.ranges if r.axis_type is AxisType.WEAK}
  aw,bw = weak(inputs[a]),weak(inputs[b])
  mr,nr,kr = map(axis,(aw-bw,bw-aw,aw&bw))
  def extent(r): return int(r.vmax)+1 if r is not None else 1
  rm,rn,rk,rows,cols = map(extent,(mr,nr,kr,ml,nl))
  if extent(kl)!=16 or cols!=16 or rows not in (1,2,4,8,16): raise NotImplementedError(f"matrix face {rows}x{extent(kl)}x{cols}")
  l1 = tt.L1Plan()
  idxs = {**inputs,out:write.src[0]}
  # PACR emits at least four rows. Successive short tiles overwrite the preceding tile's padding.
  rings = {x:l1.ring((x.max_numel() + (max(0,4-rows)*16 if x is out else 0))*x.dtype.itemsize) for x in idxs}
  acc = update.src[0].buf_uop
  # A Src bank holds four faces: every product of two banks runs between one pair of handoffs.
  def banks(n): return [range(i,min(i+4,n)) for i in range(0,n,4)]
  mgroups, ngroups, halves = banks(rm) if rows==16 else [range(m,m+1) for m in range(rm)], banks(rn), ceildiv(rows,8)
  dst_tile = UOp.placeholder((256,),dtypes.float,0,tt.AddrSpace.REG,name="dst")
  values = {acc:UOp.ins(SFPUOps.LOAD,(dst_tile,),dtypes.float)}
  for st in epi:
    expr = st.src[1]
    values[st.src[0].buf_uop] = expr.substitute({v:values[v.buf_uop] for v in tt.value_indices(expr)})
  # A final narrowing is performed by the packer itself.
  val = values[pack.src[1].buf_uop]
  if val.op is Ops.CAST and val.dtype is out.dtype: val = val.src[0]
  footprints = rm*rn*8
  pre,body,nops = ([],[],0) if val is values[acc] else build_sfpu_program(
    compile_sfpu_dag(UOp.ins(SFPUOps.STORE,(val,dst_tile),dtypes.void).sink(),spill_base_row=256),footprints)
  math_done, dst_free = l1.control(4), l1.control(4)
  grid = grid_axes(sink)
  windows = {x:((mr,kr),(ml,kl)) if x is a else ((kr,nr),(kl,nl)) if x is b else ((mr,nr),(ml,nl)) for x in idxs}
  def clauses(x): return [c for c in idxs[x].src[1].get_valid().split_uop(Ops.AND) if not c.vmin]
  def rows_of(x):
    """A window whose faces are evenly strided in DRAM: (outer axes, contiguous elements, the clauses to enforce).
    The last outer axis is the row. An input lane the output never stores may hold anything, so only other clauses need zeros."""
    off, axes = idxs[x].src[1].get_idx(), tuple(r for group in windows[x] for r in group if r is not None)
    lanes = tuple(r for r in windows[x][1] if r is not None)
    coef = tt.affine_strides(off,axes)
    if coef is None or off.vmin < 0: return None
    run, n = 1, len(axes)
    while n > (len(axes)-len(lanes)-1 if x is out else 0) and coef[axes[n-1]] == run: run, n = run*extent(axes[n-1]), n-1
    stride = coef[axes[n-1]]*x.dtype.itemsize if n else 0
    if any(r in axes[:n] for r in lanes) or stride%64 or stride>=1<<22 or (n and (extent(axes[n-1])>255 or not stride)): return None
    care = clauses(x) if x is out else [c for c in clauses(x) if c not in clauses(out)]
    for c in care:
      # A clause the faces must honor is a bound that rises along the window: it holds on a prefix of each axis.
      held = tt.affine_strides(c.src[0],axes) if c.op is Ops.CMPLT and c.src[1].vmin == c.src[1].vmax else None
      if held is None or min(held.values()) < 0: return None
      # A write is clipped to whole rows and to whole tiles at the head of each row.
      if x is out and any(held[r] for i,r in enumerate(axes) if i not in (n-1,n)): return None
    return axes[:n], run, care
  rows_at = {x:rows_of(x) for x in idxs}
  streams = {x:l1.control(64) for x,idx in inputs.items() if any(r not in idx.ranges for r in grid)}
  periods = {op.node:op.period for ops in schedule.programs.values() for op in ops if op.op=="publish"}
  acc_span = next(op.period for op in schedule.programs["trisc1"] if op.op=="store" and op.node is init)
  def setup(role,p):
    def seq(*words): p(tt._seq(list(words),p.dep))
    if role in ("brisc","ncrisc"): p(tt._kapi(hw.KAPI_NOC_INIT,(_cc(int(role=="ncrisc")),),p.dep))
    if role=="trisc0":
      # Unpacker 1 reads face W*z_dim+Z: W walks M across the K tiles of the window.
      seq(_unpack_config(0,256*len(ngroups[0]),b.dtype),_unpack_config(1,rows*16,a.dtype,rk),
          config(cfg.THREAD.srca_override_addr(1)),ins(tensix.SETADCXX,counters=2,x_end=rows*16-1))
    if role=="trisc1":
      mod=cfg.ADDR_MOD
      seq(config(cfg.MATH.fp32_dst_acc(1),cfg.MATH.sfpu_fp32_acc(1),cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32)),config(cfg.THREAD.dst_offset(0)),
          config(mod[2].srcb_incr(8),mod[3].srca_incr(16),mod[3].srcb_clear(1),
                 mod[4].srca_clear(1),mod[4].srcb_clear(1),mod[4].fidelity_incr(1),
                 mod[5].srca_clear(1),mod[5].srcb_clear(1),mod[5].fidelity_clear(1)))
    if role=="trisc2": seq(*tt._pack_config(out.dtype))
  def step(role,p,flat,subs):
    loop, gate = p.loop, p.gate
    def seq(*words): p(tt._seq(list(words),p.dep))
    def addr(x):
      ring = rings[x]
      return _cc(ring.addr)+(flat//periods[x] & (tt.RING_DEPTH-1))*ring.slot_bytes
    def transfer(x):
      idx = idxs[x]
      weak_axes,lanes = windows[x]
      na,nb = map(extent,weak_axes)
      h,w = map(extent,lanes)
      sz = x.dtype.itemsize
      if rows_at[x] is not None:
        outer,run,care = rows_at[x]
        axes = tuple(r for group in windows[x] for r in group if r is not None)
        off, coef = idx.src[1].get_idx(), tt.affine_strides(idx.src[1].get_idx(),axes)
        base = off.substitute({r:r.const_like(0) for r in axes}).simplify().substitute(subs)
        nrows, stride, end = extent(outer[-1]) if outer else 1, coef[outer[-1]]*sz if outer else 0, idx.src[0].storage_numel()*sz
        def held(r):  # how many leading positions of axis r the output owns
          origin = subs|{q:q.const_like(0) for q in axes}
          return sum(prod(care).substitute(origin|{r:r.const_like(t)}).cast(dtypes.int32) for t in range(extent(r)))
        def rows(t):
          start = (base+sum((t//prod(map(extent,outer[i+1:-1]))%extent(r)).cast(r.dtype)*coef[r] for i,r in enumerate(outer[:-1])))*sz
          loc = addr(x)+t*(nrows*run*sz)
          def move(start,loc,rows,size): tt.move_rows(p,idx,start,loc,rows,size,stride,grid,streams.get(x),x is out)
          if x is out:
            if not care: return move(start,loc,nrows,run*sz)
            # Only the rows the output owns, and only their tiles, are written.
            head = axes[len(outer)]
            size = held(head)*(run//extent(head)*sz)
            return gate(size>0,lambda:move(start,loc,held(outer[-1]) if outer else 1,size))
          if off.vmax < idx.src[0].storage_numel(): return move(start,loc,nrows,run*sz)
          # Rows that begin inside the allocation are read. The last of them may end at its boundary.
          inside = ((_cc(end)-start+(stride-1))//stride).maximum(_cc(0)).minimum(_cc(nrows)) if stride else (start<end).cast(dtypes.int32)
          last = start+(inside-1)*stride
          gate(inside>1,lambda:move(start,loc,inside-1,run*sz))
          gate(inside>0,lambda:move(last,loc+(inside-1)*(run*sz),1,(_cc(end)-last).minimum(_cc(run*sz))))
        loop(prod(map(extent,outer[:-1])),rows)
        if x is out or not care: return
        lanes_ = tuple(r for r in lanes if r is not None)
        def mask_tile(t):
          smap = dict(subs)
          for r,v in zip(weak_axes,(t//nb,t%nb)):
            if r is not None: smap[r]=v.cast(r.dtype)
          def ok(coords): return prod(care).substitute(smap|coords)
          corners = prod(ok(tt.lane_coords(lanes_,_cc(i))) for i in {0,w-1,(h-1)*w,h*w-1})
          def zero(i): p(UOp.ins(tt._SW[sz],(addr(x)+(t*(h*w)+i)*sz,_cc(0),_cc(0),*tt._dep(p.dep)),dtypes.void))
          def mask(i): gate(ok(tt.lane_coords(lanes_,i)).logical_not(),lambda:zero(i))
          gate(corners.logical_not(),lambda:loop(h*w,mask))
        return loop(na*nb,mask_tile)
      def tile(t):
        smap = dict(subs)
        for r,v in zip(weak_axes,(t//nb,t%nb)):
          if r is not None: smap[r]=v.cast(r.dtype)
        loc = addr(x)+t*(h*w*sz)
        tt.move_tile(p,idx,tuple(r for r in lanes if r is not None),smap,loc,grid,streams.get(x),x is out)
      loop(na*nb,tile)
    if role in ("brisc","ncrisc"):
      def emit(op,version):
        x = op.node
        if op.op=="store": transfer(out if role=="ncrisc" else x.src[0].buf_uop)
        elif op.op=="reserve": p.wait_space(rings[x].rd,version)
        elif op.op=="wait": p.wait_count(rings[x].wr,version+1)
        else: p.publish(rings[x].rd if op.op=="release" else rings[x].wr,version+1)
      p.issue(schedule.programs[role],flat,emit)
    if role in ("trisc0","trisc1"):
      if role=="trisc0":
        for x in (a,b): p.wait_count(rings[x].wr,flat//periods[x]+1)
      else:
        def zero():
          p.wait_count(dst_free,flat//acc_span)
          seq(ins(tensix.ZEROACC,mode=2,fp32=1))
        gate((flat%acc_span).eq(0),zero)
      def k_step(k):
        if role=="trisc0":
          # Both unpackers start at this K tile. Their address counters then walk its faces without the RISC.
          p(tt._dma_reg(addr(b)+k*(rn*256*b.dtype.itemsize),4,p.dep))
          p(tt._dma_reg(addr(a)+k*(rows*16*a.dtype.itemsize),5,p.dep))
          seq(ins(tensix.STALLWAIT,stall=tensix.Stall.CFG,wait=tensix.Wait.THCON|tensix.Wait.UNPACK0|tensix.Wait.UNPACK1),
              ins(tensix.WRCFG,gpr=4,word=cfg.UNPACK[0].base_addr[0].word),ins(tensix.WRCFG,gpr=5,word=cfg.UNPACK[1].base_addr[0].word),
              ins(tensix.NOP),ins(tensix.NOP),ins(tensix.SETADCZW,counters=3,mask=15),
              ins(tensix.STALLWAIT,stall=tensix.Stall.UNPACK,wait=tensix.Wait.TRISC_CFG))
        for ns in ngroups:
          if role=="trisc0":
            seq(ins(tensix.SETADCXX,counters=1,x_end=256*len(ns)-1),ins(tensix.UNPACR,unpacker=0,steps=1,per_ctx=1,set_dvalid=1,last=1))
          for ms in mgroups:
            if role=="trisc0":
              seq(*[w for m in ms for w in (ins(tensix.UNPACR,unpacker=1,steps=0x10*(m!=ms[-1]),per_ctx=1,set_dvalid=int(m==ms[-1]),last=1),
                                             ins(tensix.INCADCZW,counters=2,ch0_w=1))],ins(tensix.SETADCZW,counters=2,mask=4))
            else:
              # Fidelity phases are outermost, so successive MVMULs accumulate into different Dst blocks.
              phases = fidelity_phases(a.dtype,b.dtype)
              seq(*[ins(tensix.MVMUL,dst=16*(m*rn+n)+8*h,addr_mod=2 if (m,h)!=(ms[-1],halves-1) else 3 if n!=ns[-1] else 4+(ph==phases-1))
                    for ph in range(phases) for n in ns for m in ms for h in range(halves)],ins(tensix.CLEARDVALID,release=2))
          seq(ins(tensix.SETADCZW,counters=2,mask=15) if role=="trisc0" else ins(tensix.CLEARDVALID,release=1))
      loop(rk,k_step)
      if role=="trisc0":
        seq(ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.UNPACK0|tensix.Wait.UNPACK1))
        p(tt._consume(tt._lw_abs(hw.PC_BUF+4,p.dep)))
        for x in (a,b): gate((flat%periods[x]).eq(periods[x]-1),lambda:p.publish(rings[x].rd,flat//periods[x]+1))
      else:
        def done():
          seq(ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.MATH))
          p(tt._consume(tt._lw_abs(hw.PC_BUF+4,p.dep)))
          if body:
            seq(ins(tensix.SETRWC,mask=15),*pre)
            loop(footprints,lambda _:seq(*body[:-1],ins(tensix.STALLWAIT,stall=tensix.Stall.MATH,wait=tensix.Wait.SFPU),body[-1]))
            seq(*[ins(tensix.SFPNOP)]*nops,ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.SFPU))
            p(tt._consume(tt._lw_abs(hw.PC_BUF+4,p.dep)))
          p.publish(math_done,flat//acc_span+1)
        gate((flat%acc_span).eq(acc_span-1),done)
    if role=="trisc2":
      def pack_block():
        ver = flat//acc_span
        p.wait_count(math_done,ver+1)
        p.wait_space(rings[out].rd,ver)
        for tile in range(rm*rn):
          dst = addr(out)+tile*(rows*16*out.dtype.itemsize)
          tt._pack(p,tile*16,dst,rows)
        p(tt._consume(tt._lw_abs(hw.PC_BUF+4,p.dep)))
        p.publish(rings[out].wr,ver+1)
        p.publish(dst_free,ver+1)
      gate((flat%acc_span).eq(acc_span-1),pack_block)
  return tt.emit_roles(sink,schedule,l1,setup,step)
