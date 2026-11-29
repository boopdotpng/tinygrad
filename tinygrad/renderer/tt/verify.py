"""verifier and linter for hand-written / lowered Tenstorrent Blackhole UIR kernels.

rules checked (errors reject invalid IR; lints flag performance / implicit-staging issues):
  1. Memory isolation: GLOBAL and HOST params only appear at STORE boundaries (or top-level WHERE(cond, global, 0) DMA-or-zero-fill).
     Compute ops (ALU, WMMA, REDUCE) never read GLOBAL/HOST directly.
  2. Stream ranges: GLOBAL/HOST accesses never sit inside a REDUCE body or inside a WMMA-only compute range.
  3. Transfer size (LINT): GLOBAL/HOST stores moving < 2 KiB emit a performance lint, not an error.
  4. Loop-carried state: any REG or LOCAL buffer both read and written inside a RANGE's END body must be read through an AFTER
     that depends on that RANGE (or a store inside the same iteration), preventing stale loop-invariant reads.
  5. Non-negative RANGE bounds: every bounded RANGE must satisfy bound.vmin >= 0.
  6. Structured IF / BARRIER well-formedness.
  7. Dst capacity: total REG buffer max_numel <= 8192 (8 FP32/INT32 tiles).
  8. SCALAR / HOST discipline: SCALAR (RISC SMEM) never enters WMMA; HOST never enters WMMA or REDUCE.
"""
from dataclasses import dataclass, field
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop import Ops, GroupOp
from tinygrad.uop.ops import UOp

DST_MAX_ELEMS = 8 * 1024   # 512 x 16 = 8192 32-bit Dst elements (both halves)
MIN_NOC_BYTES = 2048       # Rule 3 performance lint threshold

@dataclass
class VerifyResult:
  errors: list[str] = field(default_factory=list)
  lints: list[str] = field(default_factory=list)
  @property
  def ok(self) -> bool: return len(self.errors) == 0

def _storage_root(u:UOp) -> UOp|None:
  """follow movement / INDEX / AFTER / BITCAST chains back to the underlying PARAM or BUFFER, or None"""
  cur = u
  while cur.op in (GroupOp.Movement | {Ops.INDEX, Ops.AFTER, Ops.BITCAST, Ops.UNSHARD}):
    cur = cur.src[0]
  return cur if cur.op in (Ops.PARAM, Ops.BUFFER) else None

def _is_ext_mem(u:UOp|None) -> bool:
  return u is not None and u.op is Ops.PARAM and u.addrspace in (AddrSpace.GLOBAL, AddrSpace.HOST)

def _nbytes(u:UOp) -> int|None:
  try: return u.dtype.nbytes(u.max_numel())
  except (AssertionError, TypeError, ValueError): return None

def _where(root:UOp|None) -> str: return "?" if root is None else f"{root.arg.addrspace.name} slot={root.arg.slot}"

def _is_zero(u:UOp) -> bool:
  while u.op is Ops.CAST: u = u.src[0]
  return u.op is Ops.CONST and u.val == 0

def verify_tt_uir(sink:UOp, name:str="") -> VerifyResult:
  """verify a TT UIR kernel SINK against hardware/IR invariants and collect performance lints"""
  res = VerifyResult()
  pfx = f"{name}: " if name else ""
  topo = list(sink.toposort())

  # collect consumers so we can inspect how GLOBAL/HOST nodes are used
  consumers: dict[UOp, list[UOp]] = {u: [] for u in topo}
  for u in topo:
    for s in u.src:
      if s in consumers: consumers[s].append(u)

  # 1. Rule 1: GLOBAL/HOST isolation + Rule 3: transfer size lint
  ext_nodes: set[UOp] = set()
  for u in topo:
    if _is_ext_mem(u): ext_nodes.add(u)
    elif u.op in (GroupOp.Movement | {Ops.INDEX, Ops.AFTER, Ops.BITCAST}) and u.src and u.src[0] in ext_nodes:
      ext_nodes.add(u)

  for u in topo:
    if u.op is Ops.STORE:
      dst_root, src_root = _storage_root(u.src[0]), _storage_root(u.src[1])
      dst_ext = _is_ext_mem(dst_root)
      # allow WHERE(cond, global_slice, 0) as predicated DMA-or-zero-fill into L1/SMEM
      src_val = u.src[1]
      src_ext = src_val in ext_nodes or (src_val.op is Ops.WHERE and src_val.src[1] in ext_nodes and _is_zero(src_val.src[2]))
      if dst_ext and src_ext:
        res.errors.append(f"{pfx}Rule 1: direct GLOBAL/HOST -> GLOBAL/HOST store without L1/SMEM staging")
      if dst_ext and not src_ext and (src_root is None or src_root.addrspace not in (AddrSpace.LOCAL, AddrSpace.SCALAR)):
        res.lints.append(f"{pfx}Rule 1 lint: direct compute/Dst store to {_where(dst_root)} (implicit Pack->L1 CB)")
      if dst_ext or src_ext:
        nb = _nbytes(u.src[0])
        if nb is not None and nb < MIN_NOC_BYTES:
          which = dst_root if dst_ext else _storage_root(src_val.src[1] if src_val.op is Ops.WHERE else src_val)
          res.lints.append(f"{pfx}Rule 3 lint: small transfer ({nb} B < 2 KiB) on {_where(which)}")
    elif u.op in (GroupOp.ALU | {Ops.WMMA, Ops.REDUCE, Ops.CAST}):
      # allow WHERE(cond, global_slice, 0) ONLY if every consumer is a STORE into LOCAL/SCALAR
      if u.op is Ops.WHERE and u.src[1] in ext_nodes and _is_zero(u.src[2]):
        if all(c.op is Ops.STORE and c.src[1] is u and (r:=_storage_root(c.src[0])) is not None
               and r.addrspace in (AddrSpace.LOCAL, AddrSpace.SCALAR) for c in consumers[u]):
          continue
      for s in u.src:
        if s in ext_nodes:
          res.errors.append(f"{pfx}Rule 1: {u.op.name} directly reads {_where(_storage_root(s))} without L1/SMEM staging")

  # 2. Rule 2: No GLOBAL/HOST direct read inside REDUCE (walking through AFTER.src[0] only, not pre-load stores)
  for u in topo:
    if u.op is Ops.REDUCE:
      red_rngs = set(u.src[1:])
      seen: set[UOp] = set()
      stack = [u.src[0]]
      while stack:
        n = stack.pop()
        if n in seen: continue
        seen.add(n)
        if n in ext_nodes:
          res.errors.append(f"{pfx}Rule 2: GLOBAL/HOST access inside REDUCE body")
          break
        if n.op is Ops.AFTER:
          stack.append(n.src[0])
          # only enter side-effect deps that actually run inside this reduce's ranges
          for dep in n.src[1:]:
            if set(dep.ranges) & red_rngs: stack.append(dep)
        else:
          stack.extend(n.src)

  # 3. Rule 4: Loop-carried state integrity for REG / LOCAL buffers
  def _effect_stores(root:UOp, rngs:set[UOp]) -> list[UOp]:
    """collect STOREs that actually execute inside the loop body (on the effect spine or depending on rngs)"""
    out: list[UOp] = []
    seen: set[UOp] = set()
    stack = [root]
    while stack:
      n = stack.pop()
      if n in seen: continue
      seen.add(n)
      if n.op is Ops.STORE:
        out.append(n)
        stack.append(n.src[1])
      elif n.op is Ops.AFTER:
        # empty-stack AFTER is UOp.group(*effects): all srcs are in-body effects
        if n.src[0].op is Ops.STACK and len(n.src[0].src) == 0:
          stack.extend(n.src[1:])
        else:
          stack.append(n.src[0])
          for dep in n.src[1:]:
            if set(dep.ranges) & rngs: stack.append(dep)
      elif n.op is Ops.IF:
        stack.append(n.src[1])
      elif n.op is Ops.END:
        stack.append(n.src[0])
      elif n.op is Ops.BARRIER:
        stack.append(n.src[0])
      else:
        stack.extend(n.src)
    return out

  for u in topo:
    if u.op is not Ops.END: continue
    rngs = set(u.src[1:])
    stores_in_loop = _effect_stores(u.src[0], rngs)
    # buffers stored inside this END body
    mutated: dict[UOp, list[UOp]] = {}
    for x in stores_in_loop:
      root = _storage_root(x.src[0])
      if root is not None and root.op is Ops.BUFFER and root.addrspace in (AddrSpace.REG, AddrSpace.LOCAL):
        mutated.setdefault(root, []).append(x)
    if not mutated: continue
    # walk value expressions evaluated inside this loop (without crossing into pre-loop AFTER side-effects)
    val_nodes: list[UOp] = []
    seen_v: set[UOp] = set()
    stack_v = [u.src[0]]
    while stack_v:
      n = stack_v.pop()
      if n in seen_v: continue
      seen_v.add(n)
      val_nodes.append(n)
      if n.op is Ops.AFTER and not (n.src[0].op is Ops.STACK and len(n.src[0].src) == 0):
        stack_v.append(n.src[0])
        for dep in n.src[1:]:
          if set(dep.ranges) & rngs: stack_v.append(dep)
      elif n.op is Ops.STORE:
        # only enter the stored value (src[1]) and index expressions (src[0].src[1:]), not the target buffer itself
        stack_v.append(n.src[1])
        cur = n.src[0]
        while cur.op in (GroupOp.Movement | {Ops.INDEX, Ops.AFTER, Ops.BITCAST}):
          if cur.op is Ops.INDEX: stack_v.extend(cur.src[1:])
          cur = cur.src[0]
      else:
        stack_v.extend(n.src)
    val_set = set(val_nodes)
    # check every value read of a mutated buffer inside body
    for x in val_nodes:
      read_srcs = (x.src[1],) if x.op is Ops.STORE else x.src
      for s in read_srcs:
        if s not in val_set: continue
        if x.op in (GroupOp.Movement | {Ops.INDEX, Ops.AFTER, Ops.BITCAST}) and s is x.src[0]: continue
        root = _storage_root(s)
        if root not in mutated: continue
        # if every store to root inside this END indexes into root using all of rngs, and this read also indexes using rngs,
        # iterations touch disjoint slices (in-place per-slice update, e.g. o[v] = f(o[v])), not loop-carried state
        if rngs <= set(s.ranges) and all(rngs <= set(st.src[0].ranges) for st in mutated[root]): continue
        # trace AFTER dependencies along the chain from s back to root
        after_deps: set[UOp] = set()
        cur = s
        while cur is not root:
          if cur.op is Ops.AFTER: after_deps.update(cur.src[1:])
          cur = cur.src[0]
        has_loop_dep = any((d in rngs) or bool(set(d.ranges) & rngs) or any(r in rngs for r in d.toposort()) for d in after_deps)
        if not has_loop_dep:
          res.errors.append(
            f"{pfx}Rule 4: loop-carried {root.addrspace.name} buffer slot={root.arg.slot} is read inside range "
            f"{sorted(r.arg[1] for r in rngs)} without .after(range)")
          mutated.pop(root, None)   # report once per (END, buffer)

  # 4. Rule 5: Non-negative RANGE bounds
  for u in topo:
    if u.op is Ops.RANGE and dtypes.is_int(u.dtype):
      bnd = u.src[0]
      if bnd.vmin < 0:
        res.errors.append(f"{pfx}Rule 5: RANGE slot={u.arg[1]} has possibly negative bound (vmin={bnd.vmin}, vmax={bnd.vmax})")

  # 5. Rule 6: Structured IF and BARRIER well-formedness
  for u in topo:
    if u.op is Ops.IF:
      if len(u.src) != 2 or u.src[0].dtype != dtypes.bool or u.src[1].dtype != dtypes.void:
        res.errors.append(f"{pfx}Rule 6: malformed IF (expected bool cond and void body)")
    elif u.op is Ops.BARRIER:
      if len(u.src) < 1 or u.src[0].dtype != dtypes.void or (len(u.src) > 1 and not all(dtypes.is_int(s.dtype) for s in u.src[1:])):
        res.errors.append(f"{pfx}Rule 6: malformed BARRIER (expected void send + optional int count)")

  # 6. Rule 7: Dst capacity (8192 32-bit elements)
  dst_elems = 0
  for u in topo:
    if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG:
      dst_elems += u.max_numel()
  if dst_elems > DST_MAX_ELEMS:
    res.errors.append(f"{pfx}Rule 7: Dst buffers require {dst_elems} elements > {DST_MAX_ELEMS} hardware limit")

  # 7. Rule 8: SCALAR (SMEM) and HOST engine discipline (walk data path only; SMEM driving addresses/bounds/conds is valid PrefetchScalar)
  def _data_roots(u:UOp) -> set[UOp]:
    roots, seen, stack = set(), set(), [u]
    while stack:
      n = stack.pop()
      if n in seen: continue
      seen.add(n)
      if n.op in (Ops.BUFFER, Ops.PARAM): roots.add(n)
      elif n.op is Ops.INDEX: stack.append(n.src[0])
      elif n.op is Ops.AFTER: stack.append(n.src[0])
      elif n.op is Ops.WHERE: stack.extend(n.src[1:])
      elif n.op in (Ops.RANGE, Ops.SPECIAL, Ops.CONST): continue
      else: stack.extend(n.src)
    return roots

  for u in topo:
    if u.op is Ops.WMMA:
      for s in u.src:
        for n in _data_roots(s):
          if n.addrspace in (AddrSpace.SCALAR, AddrSpace.HOST):
            res.errors.append(f"{pfx}Rule 8: {n.addrspace.name} slot={n.arg.slot} cannot feed WMMA data directly")
    elif u.op is Ops.REDUCE:
      for n in _data_roots(u.src[0]):
        if n.addrspace is AddrSpace.HOST:
          res.errors.append(f"{pfx}Rule 8: HOST slot={n.arg.slot} cannot feed REDUCE data directly")

  return res
