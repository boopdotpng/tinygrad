"""Lower Blackhole tensor-core fragments on tiled storage."""
from __future__ import annotations
import itertools
from dataclasses import dataclass, replace
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import ALLOW_TF32
from tinygrad.uop.ops import AxisType, Ops, UOp
from tinygrad.codegen.simplify import pm_flatten_range
from tinygrad.renderer.tt import ROLES
from tinygrad.renderer.tt import lower as tt
from tinygrad.renderer.tt.dst import ByteRings, config
from tinygrad.renderer.tt.isa import immediate, ins
from tinygrad.renderer.tt.rv32 import _cc, S0
from tinygrad.runtime.autogen.tt import cfg, hw, tensix

@dataclass(frozen=True)
class MatrixProduct:
  steps:int
  stride_a:int
  stride_b:int
  transpose:bool
  compensate:bool

def lower_fragments(sink:UOp, automatic:bool=False) -> UOp|None:
  # Fold the single-thread fragment contract into one face lane. The TC axes are listed most significant bit first.
  nodes = list(sink.toposort())
  uid = itertools.count(max((r.axis_id[0] for r in nodes if r.op is Ops.RANGE),default=0)+1)
  ranges = {r.arg:r for r in nodes if r.op is Ops.RANGE}
  subs = {}
  single_store = sum(u.op is Ops.STORE for u in nodes)==1 and sum(u.op is Ops.WMMA for u in nodes)==1
  for w in (u for u in nodes if u.op is Ops.WMMA):
    lane = UOp.range(128,next(uid),AxisType.UPCAST)
    def bits(fragment,value):
      axes = [r for r,n in fragment if n > 1]
      return {ranges[r]:value//(1<<i)%2 for i,r in enumerate(reversed(axes)) if r in ranges}
    af,bf,cf = w.arg[3]
    subs.update(bits(cf,lane))
    red = next((n for n in nodes if n.op is Ops.REDUCE and n.src[0] is w and n.arg == (Ops.ADD,0)),None)
    kloop = red.src[1:] if red is not None else ()
    def fragment(src,axes):
      if src.op is not Ops.INDEX or src.src[0].op is not Ops.PARAM or len(kloop)>1: return None
      index = src.src[1]
      if index.op_in_backward_slice_with_self(Ops.WHERE): return None
      lane_bits = [ranges[r] for r,n in reversed(axes) if n>1 and r in ranges]
      axes_all = [*lane_bits,*kloop]
      # Accept only additive affine fragment strides. Nonlinear, masked and transposed-left views take the general reduction path.
      coeff = [0]*len(axes_all)
      for term in index.split_uop(Ops.ADD):
        active = [r for r in axes_all if r in term.ranges]
        if not active: continue
        if len(active) != 1: return None
        r, = active
        if term is r: scale = 1
        elif term.op is Ops.MUL and r in term.src and (v:=tt._const_int(term.src[1-term.src.index(r)])) is not None: scale = v
        else: return None
        coeff[axes_all.index(r)] += scale
      base = index.substitute({r:r.const_like(0) for r in axes_all}).simplify()
      return src.src[0].index(base),coeff[:len(lane_bits)],coeff[-1] if kloop else 0
    a,b = fragment(w.src[0],af),fragment(w.src[1],bf)
    accumulator = w.src[2]
    zero = accumulator.op is Ops.STACK and all(v.vmin==v.vmax==0 for v in accumulator.src)
    direct = zero and single_store and all(u.op is not Ops.REDUCE or u is red for u in nodes)
    if direct and a and b and a[1] == [1,2,4,8,16,32,64] and b[1] in ([1,2,4,8,16,32,64,128],[16,32,64,128,1,2,4,8]) and \
       all(tt._is_divisible(v[0].src[1],64//w.arg[1].itemsize) and v[2]*w.arg[1].itemsize%64 == 0 for v in (a,b)):
      product = MatrixProduct(int(kloop[0].vmax)+1 if kloop else 1,a[2],b[2],b[1][0]==16,
                              w.arg[1] is dtypes.float16 or (w.arg[1] is dtypes.float32 and not ALLOW_TF32))
      subs[red if red is not None else w] = UOp.native(product,UOp.const(0,dtypes.float32)).call(a[0],b[0]).cast(w.dtype)
    else:
      if automatic: return None
      k = UOp.range(16,next(uid),AxisType.WEAK)
      a_scalar = w.src[0].substitute(bits(af,lane//16*16+k))
      b_scalar = w.src[1].substitute(bits(bf,k*16+lane%16))
      dot = (a_scalar.cast(w.dtype)*b_scalar.cast(w.dtype)).reduce(k,arg=Ops.ADD)
      subs[w] = dot if zero else dot+accumulator.index(lane)
  return sink.substitute(subs,extra_pm=pm_flatten_range) if subs else sink

def unpack_src(unit:int, addr:UOp, n:int, dtype, transpose:bool, dep:UOp) -> UOp:
  up,wait = cfg.UNPACK[unit], (tensix.Wait.UNPACK0,tensix.Wait.UNPACK1)[unit]
  fmt = tt._storage_fmt(dtype)
  src_fmt = cfg.DataFormat.TF32 if dtype is dtypes.float32 else fmt
  fields = [up.in_fmt(fmt),up.out_fmt(src_fmt),up.x_dim(n),up.y_dim(1),up.z_dim(1),up.override_fmt(1),
            up.transpose(int(transpose)),up.lf8_e4m3(0),up.row_stride(16*dtype.itemsize),up.face_stride(n*dtype.itemsize),
            up.context_in_fmt[0](fmt),up.context_out_fmt[0](src_fmt),up.disable_zero_compress[0](1),up.unpack_to_dst[0](0)]
  if not unit: fields += [up.add_dst_addr_cntr(1),up.tile_x_dim[0](n),up.dst_addr[0](64),cfg.MATH.srca_fmt(src_fmt)]
  else: fields.append(cfg.MATH.srcb_fmt(src_fmt))
  dep = tt._tt_word(config(*fields,pre_stall=(tensix.Stall.SYNC,wait)),dep)
  if not unit: dep = tt._tt_word(config(cfg.THREAD.srca_override_addr(1)),dep)
  dep = tt._runtime_dma_addr(addr,4+unit,dep)
  return tt._tt_seq([ins(tensix.STALLWAIT,stall=tensix.Stall.CFG,wait=tensix.Wait.THCON|wait),
                     ins(tensix.WRCFG,gpr=4+unit,word=up.base_addr[0].word),ins(tensix.NOP),ins(tensix.NOP),
                     ins(tensix.SETADCXX,counters=1<<unit,x_end=n-1),ins(tensix.SETADCZW,counters=1<<unit,mask=15),
                     ins(tensix.STALLWAIT,stall=tensix.Stall.UNPACK,wait=tensix.Wait.TRISC_CFG),
                     ins(tensix.UNPACR,unpacker=unit,per_ctx=1,set_dvalid=1,last=1)],dep)

def residual_tile(addr:UOp, count:int, dtype, low_bits:int, dep:UOp, uid) -> UOp:
  # The four fidelity phases retain 10 fraction bits in SrcB and 9 in SrcA. Form the truncated remainder
  # directly from its IEEE sign, exponent and significand; it is small enough to multiply as a separate term.
  j = UOp.range(_cc(count).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32)
  ptr = addr+j*dtype.itemsize
  raw = tt._l1_load(ptr,dtypes.uint16 if dtype is dtypes.float16 else dtypes.uint32,j).cast(dtypes.int32)
  if dtype is dtypes.float16:
    exp = (raw>>10)&31
    rem = (raw & 1).ne(0).where((exp>10).where((exp-10)<<10,_cc(1)<<(exp-1).maximum(0)),0)
    val = (raw & 0x8000) | rem
  else:
    exp = (raw>>23)&255
    bits = raw & ((1<<low_bits)-1)
    top,rest = _cc(0),bits
    for shift in (8,4,2,1):
      step = (rest >= (1<<shift)).where(_cc(shift),_cc(0))
      rest,top = rest>>step,top+step
    e = exp+top-23
    val = (raw & -(1<<31)) | ((bits.ne(0) & (e>0) & (exp<255)).where((e<<23)|((bits<<(23-top))&0x7fffff),0))
  low = tt._l1_store(ptr+count*dtype.itemsize,val,dtype.itemsize,j)
  return tt._l1_store(ptr,raw & ~((1<<(1 if dtype is dtypes.float16 else low_bits))-1),dtype.itemsize,low).end(j)

def matrix_kernel(st:UOp, w:UOp):
  clean = {r:r.replace(src=(r.src[0].without_after,)) for r in st.toposort() if r.op is Ops.RANGE}
  st,w = st.substitute(clean),w.substitute(clean)
  product = w.body.arg.code
  a,b = w.src_without_body
  # The result remains in a math-owned Dst face. The ordinary SFPU/pack lowering handles all consumers in this store.
  acc = UOp.placeholder((1,),w.dtype,0,AddrSpace.REG).index(0).load()
  rings,uid = ByteRings(),itertools.count(9000)
  gate = st.src[2] if len(st.src)==3 and all(r.axis_type is not AxisType.UPCAST for r in st.src[2].ranges) else None
  if gate is not None: st = st.replace(src=st.src[:2])
  l = tt.plan_tiles(st.substitute({w:acc}),rings,uid)
  l.store_gate = gate
  assert l.tile_elems == 128
  l.batch,l.dst_alloc = 1,replace(l.dst_alloc,double_buf=False)
  graph = tt.tile_graph(l,enclosed=True)
  factors = []
  for left,right,limit in ((a,b,4),(b,a,4)):
    candidates = [(n,r) for r in l.loops if r in left.ranges and r not in right.ranges
                  for n in range(2,limit+1) if (int(r.vmax)+1)%n==0]
    factors.append(max(candidates,key=lambda item:item[0],default=(1,None)))
  (m,mr),(n,nr) = factors
  faces = m*n
  # Keep the product in the upper half while the existing epilogue uses lower Dst rows.
  matrix_row = 256
  residual = (product.compensate and a.dtype is dtypes.float32,product.compensate)
  inputs = [rings.alloc(count*size*i.dtype.itemsize*(1+extra)) for i,count,size,extra in zip((a,b),(m,n),(128,256),residual)]
  # Blackhole aligns the 16 terms of a dot before summing them. For strict FP32, isolate each K lane
  # so that this alignment cannot discard low bits of products with smaller exponents.
  ranks = 16 if residual[0] else 1
  sparse = rings.alloc(2*ranks*m*128*4) if ranks>1 else None
  grid = {s.arg:int(s.vmax)+1 for s in st.toposort() if s.op is Ops.SPECIAL}
  streams = []
  for i,count,r in ((a,m,mr),(b,n,nr)):
    axes = {s.arg for s in i.src[1].toposort() if s.op is Ops.SPECIAL}
    axis = next((ax for ax in ("gidx0","gidx1") if ax not in axes),None)
    row_stride = 0
    if r is not None:
      try: row_stride = tt._analyze_index(i.src[1],[r])[4]*i.dtype.itemsize
      except NotImplementedError: pass
    rows = count if 0 < row_stride < (65536*64) and row_stride%64 == 0 else 1
    state_bytes = (count//rows)*16*(2+tt.RING_DEPTH)
    streams.append((axis,grid[axis],rings.alloc_ctrl(state_bytes),rows,row_stride//64) if len(grid)==2 and axis is not None else None)
  ready,free,math_done,done = [rings.alloc_ctrl(4) for _ in range(4)]
  roles = {}
  for role in ROLES:
    dep = tt.start_enclosed_role(role)
    if role == "brisc" and sparse is not None:
      dep = tt._kapi(hw.KAPI_L1_ZERO,(sparse.address,_cc(sparse.ring_bytes),_cc(1),_cc(0)),dep)
    if role == "trisc1":
      dep = tt._tt_seq([config(cfg.MATH.fp32_dst_acc(1),cfg.MATH.sfpu_fp32_acc(1),cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32)),
                        config(cfg.THREAD.dst_offset(0))],dep)
    indices,flat,outer = {},_cc(0),[]
    for r in l.loops:
      factor = m if r is mr else n if r is nr else 1
      size = (int(r.vmax)+1)//factor
      if size == 1: indices[r] = _cc(0)
      else:
        dep = UOp.range(_cc(size).after(dep),next(uid),AxisType.LOOP,dtype=r.dtype)
        outer.append(dep)
        indices[r] = dep*factor
        flat = flat*size+dep
    dep = tt._wait_ring(done,flat*faces,dep,uid)
    if role in ("brisc","trisc0","trisc1"):
      if role == "trisc1":
        dep = tt._tt_seq([ins(tensix.SETRWC,mask=15),ins(tensix.ZEROACC,mode=3,fp32=1)],dep)
        # Modes 2/3/4 advance B's column, wrap to A's next row, and reset both source counters for the next phase.
        mods = cfg.ADDR_MOD
        dep = tt._tt_word(config(mods[2].srca_incr(16),mods[3].srca_clear(1),mods[3].srcb_incr(8),
                                 mods[4].srca_clear(1),mods[4].srcb_clear(1),mods[4].fidelity_incr(1)),dep)
        block = [ins(tensix.MVMUL,addr_mod=4 if face+1==faces else 3 if face%n==n-1 else 2,dst=matrix_row+face*8) for face in range(faces)]
        dep = tt._record_replay(block,dep)
        replay,nop = ins(tensix.REPLAY,length=faces),ins(tensix.NOP)
        dep = tt._write_mop_cfg((1,4,nop,nop,nop,replay,nop,replay,replay),dep)
      k = UOp.range(_cc(product.steps).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32)
      seq = flat*product.steps+k
      local = [r.address+(seq & (tt.RING_DEPTH-1))*r.slot_bytes for r in inputs]
      sparse_addr = sparse.address+(seq & (tt.RING_DEPTH-1))*sparse.slot_bytes if sparse is not None else local[0]
      dep = k
      if role == "brisc":
        dep = tt._wait_ring_space(free,seq,tt.RING_DEPTH,dep,uid)
        for i,addr,size,count,r,stride,stream in zip((a,b),local,(128,256),(m,n),(mr,nr),(product.stride_a,product.stride_b),streams):
          mem,off = i.src
          size *= mem.dtype.itemsize
          rows = stream[3] if stream is not None else 1
          for j in range(0,count,rows):
            offsets = indices if r is None else {**indices,r:indices[r]+j}
            byte_off = (off.substitute(offsets)+k*stride)*mem.dtype.itemsize
            ext,dst = S0+8*mem.arg.slot,addr+j*size
            if stream is None:
              dep = tt._kapi(hw.KAPI_DMA,(byte_off,ext,dst,_cc(size),tt._async_tid(seq),_cc(0),_cc(0)),dep)
            else:
              axis,members,state,_,pitch = stream
              dep = tt._stream_fill(ext,byte_off,dst,size,rows,pitch if rows>1 else 0,axis=="gidx0",members,state+j*16*(2+tt.RING_DEPTH),dep)
        dep = tt._kapi(hw.KAPI_DMA_WAIT,(tt._async_tid(seq),_cc(0),_cc(0)),dep)
        for addr,count,extra,low in zip(local,(128*m,256*n),residual,(13,14)):
          if extra: dep = residual_tile(addr,count,a.dtype,low,dep,uid)
        if sparse is not None:
          count = 128*m
          j = UOp.range(_cc(2*count).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32)
          word = tt._l1_load(local[0]+j*4,dtypes.uint32,j)
          dst = sparse_addr+((j & 15)*2*count+j)*4
          dep = tt._l1_store(dst,word,4,j).end(j)
        dep = tt._fence(tt._sw_abs(seq+1,ready,dep))
      else:
        if role == "trisc0": dep = tt._wait_ring(ready,seq+1,dep,uid)
        rank = UOp.range(_cc(ranks).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32) if ranks>1 else _cc(0)
        if ranks>1: dep = rank
        for al,bl in itertools.product(range(1+residual[0]),range(1+residual[1])):
          srca = UOp.ins(tt.TTOps.UNPACK_SRCA,(local[1]+bl*256*n*b.dtype.itemsize,b.src[0],_cc(256*n),_cc(int(product.transpose))),dtypes.void)
          srcb = UOp.ins(tt.TTOps.UNPACK_SRCB,(sparse_addr+(rank*(1+residual[0])+al)*128*m*a.dtype.itemsize,a.src[0],_cc(128*m),_cc(0)),dtypes.void)
          step = UOp.ins(tt.TTOps.FPU_MVMUL,(srca,srcb),dtypes.void).sink()
          projected = tt.project(step,l,role,dep)
          assert projected is not None
          dep = tt.select_role(role,projected,l)
        if ranks>1: dep = dep.end(rank)
        if role == "trisc0":
          dep = tt._tt_word(ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.UNPACK0|tensix.Wait.UNPACK1),dep)
          dep = tt._fence(tt._sw_abs(seq+1,free,dep))
      dep = dep.end(k)
      if role == "trisc1":
        dep = tt._tt_word(ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC|tensix.Stall.SFPU,wait=tensix.Wait.MATH),dep)
        dep = tt._fence(tt._sw_abs(flat+1,math_done,dep))
      if role == "trisc0": dep = tt._wait_ring(math_done,flat+1,dep,uid)
    face = UOp.range(_cc(faces).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32) if faces>1 else _cc(0)
    index = flat*faces+face
    dep = tt._wait_ring(done,index,face if faces>1 else dep,uid)
    if mr is not None: indices[mr] += face.alu(Ops.TRUNCDIV,_cc(n))
    if nr is not None: indices[nr] += face.alu(Ops.TRUNCMOD,_cc(n))
    if role == "trisc1":
      dep = tt._tt_word(ins(tensix.SETRWC,mask=15),dep)
      for reg in range(4):
        load = immediate(ins(tensix.SFPLOAD,lreg=reg,format=tensix.SfpuFormat.FP32,addr=matrix_row+2*reg))
        dep = tt._push_tt_reg(load+(face<<3),dep)
      for reg in range(4):
        dep = tt._tt_word(ins(tensix.SFPSTORE,lreg=reg,format=tensix.SfpuFormat.FP32,addr=l.dst_alloc.row(acc)+2*reg),dep)
      dep = tt._tt_word(ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.SFPU),dep)
    projected = tt.project(graph,l,role,dep,indices,batch_index=index)
    if projected is not None: dep = tt.select_role(role,projected,l)
    if role == "ncrisc": dep = tt._fence(tt._sw_abs(index+1,done,dep))
    if faces>1: dep = dep.end(face)
    for r in reversed(outer): dep = dep.end(r)
    roles[role] = dep.sink()
  return roles,rings.ctrl_bytes
