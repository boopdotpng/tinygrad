"""Lower Blackhole tensor-core fragments on tiled storage."""
from __future__ import annotations
import itertools
from dataclasses import dataclass, replace
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.codegen.decomp.dtype import f2f
from tinygrad.uop.ops import AxisType, Ops, UOp, graph_rewrite
from tinygrad.codegen.simplify import pm_flatten_range
from tinygrad.codegen.decomp.op import get_simplifying_rewrite_patterns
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
  dtype:DType
  gather:tuple = ()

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
      # Contiguous fragments can go straight into an unpack ring. Other address functions are evaluated by BRISC.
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
    indexed = [x.src[0] if x.op is Ops.CAST and x.src[0].dtype is dtypes.float32 and x.dtype in (dtypes.float16,dtypes.bfloat16) else x
               for x in w.src[:2]]
    accumulator = w.src[2]
    zero = accumulator.op is Ops.STACK and all(v.vmin==v.vmax==0 for v in accumulator.src)
    direct = zero and single_store and all(u.op is not Ops.REDUCE or u is red for u in nodes)
    if direct and a and b and a[1] == [1,2,4,8,16,32,64] and b[1] in ([1,2,4,8,16,32,64,128],[16,32,64,128,1,2,4,8]) and \
       all(tt._is_divisible(v[0].src[1],64//w.arg[1].itemsize) and v[2]*w.arg[1].itemsize%64 == 0 for v in (a,b)):
      product = MatrixProduct(int(kloop[0].vmax)+1 if kloop else 1,a[2],b[2],b[1][0]==16,w.arg[1])
      subs[red if red is not None else w] = UOp.native(product,UOp.const(0,dtypes.float32)).call(a[0],b[0]).cast(w.dtype)
    elif direct and len(kloop)<=1 and all(x.op is Ops.INDEX and x.src[0].op is Ops.PARAM and not x.src[1].op_in_backward_slice_with_self(Ops.INDEX)
                                           for x in indexed):
      # Keep the operand address functions for BRISC. Invalid lanes are explicitly zeroed in L1 before unpack.
      steps = int(kloop[0].vmax)+1 if kloop else 1
      pos = UOp.variable("lane",0,255,dtypes.int32)
      kk = UOp.variable("kt",0,max(1,steps-1),dtypes.int32)
      outer = []
      specs = []
      for src,axes,frag in zip(indexed,(af,bf),(a,b)):
        idx = src.src[1]
        repl = bits(axes,pos)
        if kloop: repl[kloop[0]] = kk
        for r in idx.ranges:
          if r not in repl:
            if r not in outer: outer.append(r)
            repl[r] = UOp.variable(f"axis{outer.index(r)}",0,max(1,int(r.vmax)),dtypes.int32)
        pm = get_simplifying_rewrite_patterns((Ops.SHR,Ops.AND))
        coords = tuple(graph_rewrite(v.substitute(repl).simplify(),pm) for v in (idx.get_idx(),idx.get_valid()))
        row = bool(frag and frag[1][:4]==[1,2,4,8] and tt._is_divisible(frag[0].src[1],4//src.dtype.itemsize)
                   and all((stride*src.dtype.itemsize)%4==0 for stride in [*frag[1][4:],frag[2]]))
        specs.append((*coords,row))
      variables = tuple(UOp.variable(f"axis{j}",0,max(1,int(r.vmax)),dtypes.int32) for j,r in enumerate(outer))
      product = MatrixProduct(steps,0,0,False,w.arg[1],(pos,kk,variables,specs[0],specs[1]))
      operands = [x.src[0].index(_cc(0)) for x in indexed]
      subs[red if red is not None else w] = UOp.native(product,UOp.const(0,dtypes.float32)).call(*operands,*outer).cast(w.dtype)
    else:
      if automatic: return None
      raise NotImplementedError("explicit TT WMMA needs a single matrix reduction with indexed operands")
  return sink.substitute(subs,extra_pm=pm_flatten_range) if subs else sink

def configure_unpack(unit:int, n:int, dtype, transpose:bool, dep:UOp) -> UOp:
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
  return dep

def unpack_words(unit:int, n:int) -> list[UOp]:
  up,wait = cfg.UNPACK[unit], (tensix.Wait.UNPACK0,tensix.Wait.UNPACK1)[unit]
  return [ins(tensix.STALLWAIT,stall=tensix.Stall.CFG,wait=tensix.Wait.THCON|wait),
                     ins(tensix.WRCFG,gpr=4+unit,word=up.base_addr[0].word),ins(tensix.NOP),ins(tensix.NOP),
                     ins(tensix.SETADCXX,counters=1<<unit,x_end=n-1),ins(tensix.SETADCZW,counters=1<<unit,mask=15),
                     ins(tensix.STALLWAIT,stall=tensix.Stall.UNPACK,wait=tensix.Wait.TRISC_CFG),
                     ins(tensix.UNPACR,unpacker=unit,per_ctx=1,set_dvalid=1,last=1)]

def matrix_kernel(st:UOp, w:UOp):
  clean = {r:r.replace(src=(r.src[0].without_after,)) for r in st.toposort() if r.op is Ops.RANGE}
  st,w = st.substitute(clean),w.substitute(clean)
  product = w.body.arg.code
  dt = product.dtype
  a,b,*coords = w.src_without_body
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
  for left,right,limit in ((a,b,2),(b,a,4)):
    candidates = [(n,r) for r in l.loops if r in left.ranges and r not in right.ranges
                  for n in range(2,limit+1) if (int(r.vmax)+1)%n==0]
    def priority(item):
      n,r = item
      stride = (left.src[1].substitute({r:_cc(1)})-left.src[1].substitute({r:_cc(0)})).simplify()
      return n,stride.vmin==stride.vmax==(128 if left is a else 256)
    factors.append(max(candidates,key=priority,default=(1,None)))
  (m,mr),(n,nr) = factors
  ar = next((r for r in l.loops if r is not mr and r in a.ranges and r not in b.ranges and (int(r.vmax)+1)%2==0),None)
  groups_m = next(v for v in (4,2,1) if ar is not None and (int(ar.vmax)+1)%v==0 or v==1)
  block_faces = m*n
  faces = groups_m*block_faces
  # Keep the product in the upper half while the existing epilogue uses lower Dst rows.
  direct_store = st.src[1] is w or (st.src[1].op is Ops.CAST and st.src[1].src[0] is w and st.src[1].dtype in dtypes.floats)
  matrix_row = 0 if direct_store else 256
  step_bytes = (128*m*groups_m+256*n)*dt.itemsize
  kb = next(v for v in (32,16,8,4,2,1) if product.steps%v==0 and rings.data+tt.RING_DEPTH*v*step_bytes+256<=hw.L1_SIZE)
  slots = product.steps//kb
  outer_ranges = {r for r in l.loops if int(r.vmax)+1>(groups_m if r is ar else m if r is mr else n if r is nr else 1)}
  resident = not product.gather and bool(outer_ranges) and outer_ranges.isdisjoint(b.ranges) and slots>1
  a_bytes,b_bytes = kb*m*groups_m*128*dt.itemsize,kb*n*256*dt.itemsize
  resident = resident and rings.data+tt.RING_DEPTH*a_bytes+max(2,slots)*b_bytes+128<=hw.L1_SIZE
  inputs = [rings.alloc(a_bytes),rings.alloc(b_bytes,depth=max(2,slots) if resident else tt.RING_DEPTH)]
  grid = {s.arg:int(s.vmax)+1 for s in st.toposort() if s.op is Ops.SPECIAL}
  transfers = []
  for unit,(i,count,r,face_size,k_stride) in enumerate(((a,m,mr,128,product.stride_a),(b,n,nr,256,product.stride_b))):
    axes = {s.arg for s in i.src[1].toposort() if s.op is Ops.SPECIAL}
    axis = next((ax for ax in grid if ax not in axes),None)
    pitch = (i.src[1].substitute({r:_cc(1)})-i.src[1].substitute({r:_cc(0)})).simplify() if r is not None else _cc(0)
    contiguous = count if pitch.vmin==pitch.vmax==face_size else 1
    size = contiguous*face_size*i.dtype.itemsize
    # Consecutive output faces form each row. A full 16-row A tile also joins the next K tile.
    rows = kb if contiguous==count and 0<k_stride*i.dtype.itemsize<65536*64 else 1
    merged = rows if k_stride*i.dtype.itemsize==size else 1
    use_stream = not product.gather and unit==1 and rows==kb and contiguous==count and len(grid)==2 and axis is not None
    state = rings.alloc_ctrl(16*(2+tt.RING_DEPTH)) if use_stream else None
    transfers.append((i,r,count,contiguous,k_stride,size,rows,merged,axis,state))
  shared_a = None
  core = next((u for u in a.src[1].toposort() if u.op is Ops.SPECIAL),None)
  if len(grid)==1 and core is not None and ar is not None and transfers[0][7]==kb and not product.gather:
    # Adjacent logical jobs share A until either the tile row or physical worker column changes.
    uses = [u for u in a.src[1].toposort() if core in u.src]
    if uses and all(u.op is Ops.SHR and u.src[0] is core and tt._const_int(u.src[1]) is not None for u in uses):
      span = 1<<min(int(u.src[1].vmax) for u in uses)
      pitch = (a.src[1].substitute({ar:_cc(1)})-a.src[1].substitute({ar:_cc(0)})).simplify()
      if span>=4 and pitch.vmin==pitch.vmax and 0<int(pitch.vmax)*dt.itemsize<65536*64 and int(pitch.vmax)*dt.itemsize%64==0:
        ident = tt._lw_abs(hw.CORE_ID)
        col = ident-ident.alu(Ops.TRUNCMOD,_cc(10))
        lo = (ident & -span).maximum(col)
        hi = (col+10).minimum((ident & -span)+span).minimum(grid[core.arg])
        leader = tt._lw_abs(hw.CORE_NOC)-((ident-lo)<<6)
        shared_a = (leader,(leader<<12)|(leader+((hi-lo-1)<<6)),hi-lo,int(pitch.vmax)*dt.itemsize//64,rings.alloc_ctrl(16*(2+tt.RING_DEPTH)))
  unpack = [unpack_words(0,256*n),unpack_words(1,128*m)]
  l.resident_inputs = bool(l.loads) and tt.RING_DEPTH%n==0 and (nr is None or int(nr.vmax)+1==n) and all(
    ld.op is Ops.LOAD and ld.src[0].src[0] is not st.src[0].src[0] and not set(ld.ranges).intersection(set(l.loops)-{nr}) for ld in l.loads)
  ready,free,math_done,done = [rings.alloc_ctrl(4) for _ in range(4)]
  roles = {}
  for role in ROLES:
    dep = tt.start_enclosed_role(role)
    if role == "trisc1":
      dep = tt._tt_seq([config(cfg.MATH.fp32_dst_acc(1),cfg.MATH.sfpu_fp32_acc(1),cfg.MATH.dst_fmt(cfg.DataFormat.FLOAT32)),
                        config(cfg.THREAD.dst_offset(0))],dep)
    if role == "trisc2": dep = tt._pack_setup(l,dep,from_fp32=direct_store)
    if role == "trisc0":
      for unit,words in enumerate(unpack): dep = tt._record_replay(words,dep,unit*16)
    if role=="brisc" and l.resident_inputs:
      slot = UOp.range(_cc(tt.RING_DEPTH).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32)
      smap = {r:slot.alu(Ops.TRUNCMOD,_cc(n)) if r is nr else _cc(0) for r in l.loops}
      projected = tt.project(graph,l,role,slot,smap,batch_index=slot)
      assert projected is not None
      dep = tt.select_role(role,projected,l).end(slot)
    indices,flat,outer = {},_cc(0),[]
    for r in l.loops:
      factor = groups_m if r is ar else m if r is mr else n if r is nr else 1
      size = (int(r.vmax)+1)//factor
      if size == 1: indices[r] = _cc(0)
      else:
        dep = UOp.range(_cc(size).after(dep),next(uid),AxisType.LOOP,dtype=r.dtype)
        outer.append(dep)
        indices[r] = dep*factor
        flat = flat*size+dep
    half = flat & 1
    if direct_store and role == "trisc1":
      dep = tt._wait_ring(l.out_ring.wr_ptr,(flat-1)*faces,dep,uid)
      dep = tt._push_tt_reg(immediate(ins(tensix.SETC16,word=cfg.THREAD.dst_offset.word))+(half<<8),dep)
    if role in ("brisc","trisc0","trisc1"):
      if role == "trisc0":
        dep = configure_unpack(0,256*n,dt,product.transpose,dep)
        dep = configure_unpack(1,128*m,dt,False,dep)
      if role == "trisc1":
        dep = tt._tt_word(ins(tensix.SETRWC,mask=15),dep)
        if direct_store: dep = tt._push_tt_reg(immediate(ins(tensix.ZEROACC,mode=2,fp32=1))+half,dep)
        else: dep = tt._tt_word(ins(tensix.ZEROACC,mode=2,fp32=1,where=1),dep)
        # Modes 2/3/4 advance B's column, wrap to A's next row, and reset both source counters for the next phase.
        mods = cfg.ADDR_MOD
        dep = tt._tt_word(config(mods[2].srca_incr(16),mods[3].srca_clear(1),mods[3].srcb_incr(8),
                                 mods[4].srca_clear(1),mods[4].srcb_clear(1),mods[4].fidelity_incr(1)),dep)
        block = [ins(tensix.MVMUL,addr_mod=4 if face+1==block_faces else 3 if face%n==n-1 else 2,
                     dst=matrix_row+face*8) for face in range(block_faces)]
        dep = tt._record_replay(block,dep)
        replay,nop = ins(tensix.REPLAY,length=block_faces),ins(tensix.NOP)
        dep = tt._write_mop_cfg((1,2 if dt is dtypes.bfloat16 else 4,nop,nop,nop,replay,nop,replay,replay),dep)
      k = UOp.range(_cc(slots).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32)
      seq = flat*slots+k
      kk = (k+(tt._lw_abs(hw.CORE_ID)>>2)) & (slots-1) if shared_a is None and len(grid)==1 and slots>1 and slots&(slots-1)==0 else k
      local = [r.address+(kk if resident and j==1 else seq & (tt.RING_DEPTH-1))*r.slot_bytes for j,r in enumerate(inputs)]
      dep = k
      if role == "brisc":
        dep = tt._wait_ring_space(free,seq,tt.RING_DEPTH,dep,uid)
        for unit,(addr,(i,r,count,chunk,stride,size,rows,merged,axis,state)) in enumerate(zip(local,transfers)):
          mem,off = i.src
          ext = S0+8*mem.arg.slot
          if unit==0 and shared_a is not None:
            leader,rect,members,pitch,state = shared_a
            dep = tt._kapi(hw.KAPI_STREAM_FILL,(ext,(off.substitute(indices)+kk*kb*stride)*mem.dtype.itemsize,addr,_cc(groups_m<<24|kb*size),
                          _cc(state),rect,leader,(members<<24)|_cc(tt.RING_DEPTH<<16|pitch)),dep)
            continue
          if product.gather:
            pos,kt,variables,*specs = product.gather
            idx,valid,row = specs[unit]
            size = 256 if unit else 128
            width = 16 if row else 1
            it = UOp.range(_cc(kb*size//width).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32)
            bindings = {v:c.substitute(indices) for v,c in zip(variables,coords)}
            bindings.update({kt:kk*kb+it.alu(Ops.TRUNCDIV,_cc(size//width)),pos:(it*width) & (size-1)})
            off,mask = (v.substitute(bindings) for v in (idx,valid))
            if row:
              byte = off*mem.dtype.itemsize
              tmp = _cc(rings.data+128)+(byte & 63)
              length = _cc(width*mem.dtype.itemsize)
              dma = tt._kapi(hw.KAPI_DMA,(byte,ext,tmp,length,_cc(0),_cc(0),_cc(0)),it)
              dep = tt._kapi(hw.KAPI_L1_COPY,(addr+it*length,tmp,length,_cc(1),_cc(0)),dma).end(it)
              continue
            dma,tmp = tt._scalar_dma(mem,mask.where(off,_cc(0)),it,rings.data)
            word = tt._l1_load(tmp,mem.dtype,dma)
            raw = word.bitcast(dtypes.uint16 if mem.dtype.itemsize==2 else dtypes.uint32)
            if mem.dtype is not dt: raw = graph_rewrite(f2f(raw,mem.dtype,dt),get_simplifying_rewrite_patterns((Ops.SHR,Ops.AND)))
            dep = tt._l1_store(addr+it*dt.itemsize,mask.where(raw,raw.const_like(0)),dt.itemsize,dma).end(it)
            continue
          first = UOp.range(flat.eq(0).cast(dtypes.int32).after(dep),next(uid),AxisType.LOOP) if resident and unit==1 else None
          if first is not None: dep = first
          for g,j in itertools.product(range(groups_m if unit==0 else 1),range(0,count,chunk)):
            offsets = indices if r is None else {**indices,r:indices[r]+j}
            if ar is not None and unit==0: offsets = {**offsets,ar:indices[ar]+g}
            base = off.substitute(offsets)+kk*kb*stride
            groups = kb//(rows if state is not None else merged)
            q = UOp.range(_cc(groups).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32) if groups>1 else _cc(0)
            if groups>1: dep = q
            step = q*(kb//groups)
            offset = (base+step*stride)*mem.dtype.itemsize
            dst = addr+((g*kb+step)*count+j)*(size//chunk)
            if state is None:
              dep = tt._kapi(hw.KAPI_DMA,(offset,ext,dst,_cc(size*merged),tt._async_tid(seq),_cc(0),_cc(0)),dep)
            else:
              dep = tt._stream_fill(ext,offset,dst,size*merged,rows//merged,stride*mem.dtype.itemsize//64 if rows>merged else 0,
                                    axis=="gidx0",grid[axis],state,dep)
            if groups>1: dep = dep.end(q)
          if first is not None: dep = dep.end(first)
        private = [transfer[-1] is None for transfer in transfers]
        lag = min(slots,tt.RING_DEPTH)-1 if all(private) and shared_a is None else 0
        def publish(slot,dep):
          if any(private): dep = tt._kapi(hw.KAPI_DMA_WAIT,(tt._async_tid(slot),_cc(0),_cc(0)),dep)
          return tt._fence(tt._sw_abs(slot+1,ready,dep))
        if lag:
          pred = UOp.range((k>=lag).cast(dtypes.int32).after(dep),next(uid),AxisType.LOOP)
          dep = publish(seq-lag,pred).end(pred)
        else: dep = publish(seq,dep)
      else:
        if role == "trisc0": dep = tt._wait_ring(ready,seq+1,dep,uid)
        q = UOp.range(_cc(kb).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32)
        dep = q
        for g in range(groups_m):
          if role=="trisc0":
            if g==0:
              dep = tt._runtime_dma_addr(local[1]+q*256*n*dt.itemsize,4,dep)
              dep = tt._tt_word(ins(tensix.REPLAY,length=len(unpack[0])),dep)
            dep = tt._runtime_dma_addr(local[0]+(g*kb+q)*128*m*dt.itemsize,5,dep)
            dep = tt._tt_word(ins(tensix.REPLAY,start=16,length=len(unpack[1])),dep)
          else:
            if groups_m>1:
              offset = (half<<8 if direct_store else _cc(0))+g*block_faces*8
              dep = tt._push_tt_reg(immediate(ins(tensix.SETC16,word=cfg.THREAD.dst_offset.word))+offset,dep)
            dep = tt._tt_seq([ins(tensix.SETRWC,mask=15),ins(tensix.MOP,template=1),ins(tensix.CLEARDVALID,release=3 if g==groups_m-1 else 2)],dep)
        dep = dep.end(q)
        if role == "trisc0":
          dep = tt._tt_word(ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.UNPACK0|tensix.Wait.UNPACK1),dep)
          dep = tt._consume(tt._lw_abs(hw.PC_BUF+4,dep))
          dep = tt._fence(tt._sw_abs(seq+1,free,dep))
      dep = dep.end(k)
      if role == "brisc":
        for slot in range(slots-lag,slots): dep = publish(flat*slots+slot,dep)
      if role == "trisc1":
        dep = tt._tt_word(ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC|tensix.Stall.SFPU,wait=tensix.Wait.MATH),dep)
        dep = tt._consume(tt._lw_abs(hw.PC_BUF+4,dep))
        dep = tt._fence(tt._sw_abs(flat+1,math_done,dep))
      if role == "trisc0" and l.loads: dep = tt._wait_ring(math_done,flat+1,dep,uid)
    if (not l.loads and role in ("brisc","trisc0")) or (role=="trisc1" and direct_store) or (role=="brisc" and l.resident_inputs):
      for r in reversed(outer): dep = dep.end(r)
      roles[role] = dep.sink()
      continue
    if not direct_store and role=="trisc1": dep = tt._math_setup(l,dep,l.sfpu_store,False)
    if not direct_store and role=="trisc0": dep = tt._unpack_setup(tt.Selection(l,dep,flat,_cc(0),indices),False)
    if direct_store and role == "trisc2": dep = tt._wait_ring(math_done,flat+1,dep,uid)
    face = UOp.range(_cc(faces).after(dep),next(uid),AxisType.LOOP,dtype=dtypes.int32) if faces>1 else _cc(0)
    index = flat*faces+face
    if faces>1: dep = face
    if not direct_store and role in ("trisc0","trisc1"):
      dep = tt._wait_ring(l.out_ring.wr_ptr,index*l.out_tile_bytes,dep,uid)
    if ar is not None: indices[ar] += face.alu(Ops.TRUNCDIV,_cc(block_faces))
    if mr is not None: indices[mr] += face.alu(Ops.TRUNCDIV,_cc(n)).alu(Ops.TRUNCMOD,_cc(m))
    if nr is not None: indices[nr] += face.alu(Ops.TRUNCMOD,_cc(n))
    if role == "trisc1":
      dep = tt._tt_word(ins(tensix.SETRWC,mask=15),dep)
      if groups_m>1: dep = tt._tt_word(ins(tensix.SETC16,word=cfg.THREAD.dst_offset.word,value=0),dep)
      for reg in range(4):
        load = immediate(ins(tensix.SFPLOAD,lreg=reg,format=tensix.SfpuFormat.FP32,addr=matrix_row+2*reg))
        dep = tt._push_tt_reg(load+(face<<3),dep)
      for reg in range(4):
        dep = tt._tt_word(ins(tensix.SFPSTORE,lreg=reg,format=tensix.SfpuFormat.FP32,addr=l.dst_alloc.row(acc)+2*reg),dep)
      dep = tt._tt_word(ins(tensix.STALLWAIT,stall=tensix.Stall.SYNC,wait=tensix.Wait.SFPU),dep)
    if direct_store:
      if role == "trisc2":
        dep = tt._wait_ring_space(done,index,tt.RING_DEPTH,dep,uid)
        dep = tt._pack(tt.Selection(l,dep,index,_cc(0),indices),(half<<8)+(face<<3))
        dep = tt._fence(tt._sw_abs(index+1,l.out_ring.wr_ptr,tt._consume(tt._lw_abs(hw.PC_BUF+4,dep))))
      else:
        dep = tt._wait_ring(l.out_ring.wr_ptr,index+1,dep,uid)
        store = UOp.ins(tt.TTOps.DMA_STORE,(st.src[0].src[0],l.out_acc.base_elem.substitute(indices)*l.out_acc.dtype.itemsize),dtypes.void)
        dep = tt._dma_store(tt.Selection(l,dep,index,_cc(0),indices),store)
    else:
      projected = tt.project(graph,l,role,dep,indices,batch_index=index)
      if projected is not None: dep = tt.select_role(role,projected,l)
    if direct_store and role == "ncrisc": dep = tt._fence(tt._sw_abs(index+1,done,dep))
    if faces>1: dep = dep.end(face)
    for r in reversed(outer): dep = dep.end(r)
    if role=="ncrisc":
      for slot in range(tt.RING_DEPTH): dep = tt._kapi(hw.KAPI_DMA_WAIT,(tt._async_tid(_cc(slot)),_cc(2),_cc(1)),dep)
    roles[role] = dep.sink()
  return roles,rings.ctrl_bytes
