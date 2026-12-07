# Offline evaluator for tiled-storage layout rules (tinygrad/codegen/tile.py).
#
# For every kernel a workload schedules (NULL device, TT scheduling properties, nothing runs) it evaluates the index
# expressions numerically and classifies each global load by how it maps onto the tiles of the kernel's output:
#   unit = (output tile rows) x (output tile cols) x (up to two 16-blocks of reduce ranges)
#   the load address over that unit is fit to  base + sum(c_i * x_i)
# and reports how many contiguous runs (= unpacks) cover the unit. It also totals padded vs logical bytes per buffer.
#
#   python3 extra/tt/layout_eval.py --rule mat --workloads mnist,llama [-v] [--json out.json]
#   python3 extra/tt/layout_eval.py --table            # every rule x every workload, one subprocess each
from __future__ import annotations
import argparse, collections, json, os, random, subprocess, sys, traceback
import numpy as np
sys.path.insert(0, os.getcwd())

# ***** candidate rules: shape -> (kb, kc, r) = lead dims shape[:kb], rows shape[kb:kc], cols shape[kc:], r rows per tile *****

def _cols(shape, tc):
  kc, c = len(shape) - 1, shape[-1]
  while c < tc and kc > 0: kc -= 1; c *= shape[kc]
  return kc

def _prod(x):
  p = 1
  for v in x: p *= v
  return p

def rule_old(shape, ts):
  # the original policy: pad each of the last two dims (no widening)
  if len(shape) == 1: return 0, 0, 1
  return len(shape) - 2, len(shape) - 1, (1 if shape[-2] == 1 else ts[0])

def rule_flat(shape, ts):
  # columns = last dim widened to >= tc, rows = everything else flattened
  kc = _cols(shape, ts[1])
  return 0, kc, (1 if _prod(shape[:kc]) == 1 else ts[0])

def rule_mat(shape, ts):
  # columns widened, rows = the one dim before them (padded to tr), lead dims kept
  kc = _cols(shape, ts[1]); kb = max(kc - 1, 0)
  return kb, kc, (1 if _prod(shape[kb:kc]) == 1 else ts[0])

def rule_matw(shape, ts):
  # like mat, rows widened leftwards to >= tr (unless the row dim is 1)
  kc = _cols(shape, ts[1]); kb = max(kc - 1, 0)
  if _prod(shape[kb:kc]) == 1: return kb, kc, 1
  while _prod(shape[kb:kc]) < ts[0] and kb > 0: kb -= 1
  return kb, kc, ts[0]

def _var_r(R, tr, tol=8):
  # largest power-of-two rows-per-tile whose row padding wastes at most 1/tol
  r = tr
  while r > 1 and (-R % r) * tol > R: r //= 2
  return r

def rule_matr(shape, ts):
  # like mat with variable rows per tile (16/8/4/2/1) so row padding is <= 12.5%
  kc = _cols(shape, ts[1]); kb = max(kc - 1, 0)
  return kb, kc, _var_r(_prod(shape[kb:kc]), ts[0])

def rule_mats(shape, ts):
  # like mat, but a matrix with fewer than tr rows is one short tile (r = R) instead of being padded
  kc = _cols(shape, ts[1]); kb = max(kc - 1, 0)
  R = _prod(shape[kb:kc])
  return kb, kc, (R if R < ts[0] else ts[0])

def _cols2(shape, tc):
  # like _cols, but trailing size-1 dims are free and the widening always leaves a non-1 dim for the rows
  kc, c = len(shape) - 1, shape[-1]
  while kc > 0 and (c == 1 or (c < tc and any(d != 1 for d in shape[:kc-1]))): kc -= 1; c *= shape[kc]
  return kc

def rule_tile4(shape, ts):
  # tile with 16-, 8- or 4-row tiles for matrices of 16+ rows: the tallest that keeps row padding within 1/8
  kc = 0 if _prod(shape) <= ts[1] else _cols2(shape, ts[1]); kb = max(kc - 1, 0)
  R = _prod(shape[kb:kc])
  if R < ts[0]: return kb, kc, R
  return kb, kc, next((r for r in (ts[0], ts[0] // 2) if (-R % r) * 8 <= R), ts[0] // 4)

def rule_tile8(shape, ts):
  # tile with 16- or 8-row tiles (8 = the FPU's M granule) for matrices of 16+ rows
  kc = 0 if _prod(shape) <= ts[1] else _cols2(shape, ts[1]); kb = max(kc - 1, 0)
  R = _prod(shape[kb:kc])
  if R < ts[0]: return kb, kc, R
  return kb, kc, (ts[0] if (-R % ts[0]) * 8 <= R or -(-R // 8) * 8 == -(-R // ts[0]) * ts[0] else ts[0] // 2)

def rule_tile(shape, ts):
  # the rule in tinygrad/codegen/tile.py: lead dims kept, 16-row tiles, a matrix with fewer than 16 rows is one short tile
  kc = 0 if _prod(shape) <= ts[1] else _cols2(shape, ts[1]); kb = max(kc - 1, 0)
  R = _prod(shape[kb:kc])
  return kb, kc, (R if R < ts[0] else ts[0])

RULES = {"tile": rule_tile, "tile8": rule_tile8, "tile4": rule_tile4, "old": rule_old, "flat": rule_flat, "mat": rule_mat, "matw": rule_matw, "matr": rule_matr, "mats": rule_mats}

# ***** numeric evaluation of index UOps *****

def make_ev(Ops, Invalid):
  def ev(u, env, memo):
    """-> (int64/bool ndarray broadcastable over the env grid, validity ndarray or True)"""
    if u in memo: return memo[u]
    op = u.op
    if op in (Ops.RANGE, Ops.SPECIAL): r = (env[u], True)
    elif op is Ops.PARAM: r = (np.int64((int(u.vmin) + int(u.vmax)) // 2), True)   # a symbolic scalar (e.g. start_pos): any value in range
    elif op is Ops.CONST: r = (np.int64(0), False) if u.arg is Invalid else (np.asarray(u.arg), True)
    elif op in (Ops.CAST, Ops.BITCAST, Ops.AFTER): r = ev(u.src[0], env, memo)
    elif op is Ops.WHERE:
      (c, cv), (a, av), (b, bv) = (ev(s, env, memo) for s in u.src)
      r = (np.where(c, a, b), np.logical_and(cv, np.where(c, av, bv)))
    else:
      vals = [ev(s, env, memo) for s in u.src]
      a = [np.asarray(v[0]) for v in vals]
      ok = True
      for v in vals: ok = np.logical_and(ok, v[1])
      with np.errstate(all="ignore"):
        if op is Ops.ADD: v = a[0] + a[1]
        elif op is Ops.SUB: v = a[0] - a[1]
        elif op is Ops.MUL: v = a[0] * a[1]
        elif op is Ops.NEG: v = -a[0]
        elif op.name in ("IDIV", "FLOORDIV", "DIV"): v = np.floor_divide(a[0], np.where(a[1] == 0, 1, a[1]))
        elif op is Ops.MOD: v = np.mod(a[0], np.where(a[1] == 0, 1, a[1]))
        elif op.name == "TRUNCDIV": d = np.where(a[1] == 0, 1, a[1]); v = np.sign(a[0]) * np.sign(d) * (np.abs(a[0]) // np.abs(d))
        elif op.name == "TRUNCMOD": d = np.where(a[1] == 0, 1, a[1]); v = np.sign(a[0]) * (np.abs(a[0]) % np.abs(d))
        elif op is Ops.SHL: v = a[0] << a[1]
        elif op is Ops.SHR: v = a[0] >> a[1]
        elif op is Ops.AND: v = a[0] & a[1]
        elif op is Ops.OR: v = a[0] | a[1]
        elif op is Ops.XOR: v = a[0] ^ a[1]
        elif op is Ops.MAX: v = np.maximum(a[0], a[1])
        elif op is Ops.CMPLT: v = a[0] < a[1]
        elif op is Ops.CMPNE: v = a[0] != a[1]
        elif op is Ops.CMPEQ: v = a[0] == a[1]
        else: raise NotImplementedError(str(op))
      r = (v, ok)
    memo[u] = r
    return r
  return ev

# ***** per-kernel classification *****

FRIENDLY = ("scalar", "tile", "bcast", "mm", "sk")          # one contiguous unpack per unit (or no unit axis at all)
def bucket(label:str) -> str:
  kind = label.split(":")[0]
  if kind in FRIENDLY or kind == "masked": return "A"
  if kind == "data": return "D"
  if kind == "shuffle": return "B"
  runs, distinct = (int(v) for v in label.split(":")[1].split("/"))
  cost = runs / max(1.0, distinct / 256)   # contiguous runs (unpacks) per tile's worth of data
  if cost <= 1: return "A"       # still whole tiles, just several of them per unit
  if cost <= 2: return "B"       # 2 partial unpacks per tile (row-shifted / straddling tile)
  if cost <= 16: return "C"      # one unpack per row (row gather)
  return "D"                     # scattered / strided / data-dependent

def affine_runs(A:np.ndarray, valid:np.ndarray):
  """A: address array over the unit box, valid: mask. -> (affine?, coeffs or None, runs, distinct)"""
  pts = A[valid]
  if pts.size == 0: return True, None, 0, 0
  dist = np.unique(pts)
  set_runs = int(1 + np.count_nonzero(np.diff(dist) != 1))
  coeffs = []
  for ax in range(A.ndim):
    if A.shape[ax] == 1: coeffs.append(0); continue
    lo, hi = [slice(None)] * A.ndim, [slice(None)] * A.ndim
    lo[ax], hi[ax] = slice(0, -1), slice(1, None)
    both = valid[tuple(lo)] & valid[tuple(hi)]
    d = (A[tuple(hi)] - A[tuple(lo)])[both]
    if d.size == 0: coeffs.append(0); continue
    if np.any(d != d[0]): return False, None, set_runs, int(dist.size)
    coeffs.append(int(d[0]))
  # exact affine check
  idx = np.indices(A.shape)
  first = tuple(int(x[0]) for x in np.nonzero(valid))
  fit = A[first] + sum(c * (idx[i] - first[i]) for i, c in enumerate(coeffs))
  if np.any(fit[valid] != A[valid]): return False, None, set_runs, int(dist.size)
  return True, coeffs, set_runs, int(dist.size)

def unit_label(A:np.ndarray, valid:np.ndarray, has_reduce:bool):
  """classify one load over one unit box with axes (row, col, k1, k2)"""
  aff, coeffs, set_runs, distinct = affine_runs(A, valid)
  if distinct == 0: return "masked"
  if distinct == 1: return "scalar"
  if not aff:
    # everything the unit needs sits inside one or two tiles' worth of contiguous memory: an in-tile lane shuffle / select
    span = int(A[valid].max() - A[valid].min()) + 1
    if span <= 512 and distinct >= 16: return f"shuffle:{set_runs}/{distinct}"
    return f"nonaffine:{set_runs}/{distinct}"
  active = sorted([(abs(c), c, A.shape[i], i) for i, c in enumerate(coeffs) if c != 0])
  if active[0][1] != 1: return f"strided:{set_runs}/{distinct}"     # first coefficient isn't +1: no contiguous run at all
  # dense nest: 1, n1, n1*n2, ... gives one contiguous run. A partial row of a 16-wide tile (n1 < 16 valid columns, next
  # coefficient 16) is still one unpack: the gap is that tile's own padding.
  run, dense = 1, []
  for ac, c, n, i in active:
    if c > 0 and run <= ac <= (run if run == 1 or run % 16 == 0 else -(-run // 16) * 16): run = ac * n; dense.append(i)
    else: break
  idx = np.indices(A.shape)
  resid = A - sum(coeffs[i] * idx[i] for i in dense)
  runs = int(np.unique(resid[valid]).size)
  if runs > 1: return f"rows:{runs}/{distinct}"
  axes = {i for _, _, _, i in active}
  if has_reduce and len(axes) == 2 and len(axes & {0, 1}) == 1 and len(axes & {2, 3}) == 1: return "mm"   # (row|col) x k operand tile
  if axes <= {0, 1}: return "tile" if len(axes) == 2 or A.shape[0] == 1 or A.shape[1] == 1 else "bcast"
  if not axes & {0, 1}: return "sk"   # one value per reduce step for the whole output tile (scalar x tile accumulate)
  return "tile"   # contiguous over lanes and reduce blocks (tile accumulate)

class Evaluator:
  def __init__(self):
    from tinygrad.uop.ops import Ops
    from tinygrad.dtype import Invalid
    self.Ops, self.ev = Ops, make_ev(Ops, Invalid)
    self.rnd = random.Random(0)

  def idx_of(self, x):
    Ops = self.Ops
    while x.op in (Ops.CAST, Ops.AFTER): x = x.src[0]
    if x.op is not Ops.INDEX: return None
    b = x.src[0]
    while b.op in (Ops.AFTER, Ops.CAST, Ops.RESHAPE): b = b.src[0]
    if b.op is not Ops.PARAM or len(x.src) != 2: return None
    return b, x.src[1]

  def classify(self, body, store_r:int|None, tc:int=16):
    Ops = self.Ops
    topo = body.toposort()
    stores = [u for u in topo if u.op is Ops.STORE and self.idx_of(u.src[0]) is not None]
    if not stores: return None
    st = stores[0]
    sbuf, sidx = self.idx_of(st.src[0])
    targets = {s.src[0] for s in stores}
    loads = [u for u in topo if u.op is Ops.INDEX and u not in targets and self.idx_of(u) is not None]
    if sbuf.max_numel() == 1 or store_r is None: store_r = 16
    T = store_r * tc
    allr = sorted({u for u in topo if u.op is Ops.RANGE}, key=lambda r: str(r.arg))
    size = {r: int(r.vmax) + 1 for r in allr}
    sranges = [r for r in allr if r in sidx.toposort() and size[r] > 1]
    rranges = [r for r in allr if r not in sidx.toposort() and size[r] > 1]
    zero = {r: np.int64(0) for r in allr}
    # order store ranges by how fast they move the store address, enumerate the fastest ones exhaustively
    def coef(idx, r, base):
      e = dict(base); e[r] = np.int64(min(1, size[r] - 1))
      try: (v, ok), (v0, ok0) = self.ev(idx, e, {}), self.ev(idx, base, {})
      except NotImplementedError: return 1 << 50   # data-dependent index
      return abs(int(v) - int(v0)) if bool(ok) and bool(ok0) else 1 << 50
    order = sorted(sranges, key=lambda r: coef(sidx, r, zero))
    inner, n = [], 1
    for r in order:
      if n >= 1 << 14: break
      inner.append(r); n *= size[r]
    outer = [r for r in allr if r not in inner and r not in rranges]
    labels = collections.defaultdict(collections.Counter)
    for sample in range(3):
      env = dict(zero)
      for r in outer: env[r] = np.int64(0 if sample == 0 else self.rnd.randrange(size[r]))
      grids = np.meshgrid(*[np.arange(size[r], dtype=np.int64) for r in inner], indexing="ij") if inner else []
      for r, g in zip(inner, grids): env[r] = g.reshape(-1)
      try: sv, sok = self.ev(sidx, env, {})
      except NotImplementedError as ex:
        if os.environ.get("DBG"): print("STORE IDX:", ex, sidx.render()[:400])
        return {"loads": {"data:store": 1}, "divmod": 0, "where": 0, "reduce": 0, "out": sbuf.max_numel(), "T": T, "nranges": len(allr)}
      sv = np.broadcast_to(np.asarray(sv, dtype=np.int64), (n,)); sok = np.broadcast_to(np.asarray(sok, dtype=bool), (n,))
      if not sok.any(): continue
      tids, counts = np.unique(sv[sok] // T, return_counts=True)
      # the fullest tile, plus the last (edge) tile
      pick = dict.fromkeys([int(tids[np.argmax(counts)]), int(tids[-1])] if sample == 0 else [int(self.rnd.choice(list(tids)))])
      for tid in pick:
        sel = np.nonzero(sok & (sv // T == tid))[0]
        lane = sv[sel] % T
        lane_env = {r: (env[r][sel] if r in inner else env[r]) for r in allr}
        for ld in loads:
          lbuf, lidx = self.idx_of(ld)
          deps = [r for r in rranges if r in lidx.toposort()]
          base = {r: (v if isinstance(v, np.ndarray) and v.ndim else np.int64(v)) for r, v in lane_env.items()}
          for r in rranges: base[r] = np.int64(0 if sample == 0 else self.rnd.randrange(size[r]))
          # the two reduce ranges that move this load's address the least become unit axes (16-blocks)
          pt = {r: (np.int64(v.reshape(-1)[0]) if isinstance(v, np.ndarray) and v.ndim else v) for r, v in base.items()}
          ks = sorted(deps, key=lambda r: coef(lidx, r, pt))[:2]
          e = dict(base)
          for r in inner: e[r] = lane_env[r].reshape(-1, 1, 1)
          blocks = []
          for j, k in enumerate(ks):
            nb = min(16, size[k])
            start = 0 if sample == 0 else self.rnd.randrange(max(1, size[k] // nb)) * nb
            shp = (1, nb, 1) if j == 0 else (1, 1, nb)
            e[k] = (start + np.arange(nb, dtype=np.int64)).reshape(shp); blocks.append(nb)
          while len(blocks) < 2: blocks.append(1)
          try: lv, lok = self.ev(lidx, e, {})
          except NotImplementedError as ex: labels[ld][f"data:{ex}"] += 1; continue   # data-dependent index (true gather)
          full = (len(sel), blocks[0], blocks[1])
          lv = np.broadcast_to(np.asarray(lv, dtype=np.int64), full); lok = np.broadcast_to(np.asarray(lok, dtype=bool), full)
          A = np.zeros((store_r, tc, blocks[0], blocks[1]), dtype=np.int64); V = np.zeros(A.shape, dtype=bool)
          A[lane // tc, lane % tc] = lv; V[lane // tc, lane % tc] = lok
          labels[ld][unit_label(A, V, bool(deps))] += 1
    out = collections.Counter()
    order_ = {"A": 0, "B": 1, "C": 2, "D": 3}
    for ld, c in labels.items():
      real = [k for k in c if k != "masked"] or ["masked"]
      out[max(real, key=lambda k: (order_.get(bucket(k), 0) if k != "masked" else -1, c[k]))] += 1
    div = sum(1 for u in sidx.toposort() if u.op.name in ("IDIV", "FLOORDIV", "MOD", "TRUNCDIV", "TRUNCMOD", "WHERE"))
    return {"loads": dict(out), "divmod": div, "where": sum(1 for u in topo if u.op is Ops.WHERE),
            "reduce": sum(1 for u in topo if u.op is Ops.REDUCE), "out": sbuf.max_numel(), "T": T, "nranges": len(allr)}

# ***** the harness *****

G: dict = {}   # pattern matcher callbacks can't be closures, so the hook state is module level
def _split_store_hook(x):
  from tinygrad.uop.ops import Ops
  ret = G["orig_split"](x)
  if ret is None or ret.op is not Ops.CALL: return ret
  evaluator = G["evaluator"]
  try:
    body = ret.src[0]
    bufs = {}
    for i, a in enumerate(ret.src[1:]):
      b = a
      while b.op is Ops.AFTER: b = b.src[0]
      bufs[i] = b.base
    st = next((u for u in body.toposort() if u.op is Ops.STORE and evaluator.idx_of(u.src[0]) is not None), None)
    store_r = None
    if st is not None:
      sbuf = evaluator.idx_of(st.src[0])[0]
      if (lay := G["by_buf"].get(bufs.get(sbuf.arg.slot))) is not None: store_r = lay.r
      elif len(rs := G["r_by_numel"].get(sbuf.max_numel(), ())) == 1: store_r = next(iter(rs))
      elif len(rs) > 1: store_r = max(rs)
    res = evaluator.classify(body, store_r)
    if res is not None: G["records"].append((G["current"], res, body if G["verbose"] else None))
  except Exception as e:
    G["records"].append((G["current"], {"error": f"{type(e).__name__}: {e}"}, None))
    if G["verbose"] > 1: traceback.print_exc()
  return ret

def run(rule:str, workloads:list[str], verbose:int=0):
  from tinygrad import Context, Device
  from tinygrad.device import select_renderer
  from tinygrad.runtime.ops_null import NullDevice, NullRenderer
  from tinygrad.uop.ops import Ops, PatternMatcher, UPat
  from tinygrad.renderer.tt import TTRenderer
  from dataclasses import replace
  import tinygrad.codegen as CG, tinygrad.codegen.tile as tile, tinygrad.codegen.rangeify as rangeify, tinygrad.codegen.prepare as prepare
  import tinygrad.tensor as tensor_mod
  from extra.tt import layout_workloads

  tile.tile_rule = RULES[rule]
  class _SchedTT(TTRenderer):   # TT scheduling properties, never used to render
    def __init__(self, target):
      self.null_target = target
      super().__init__(replace(target, device="TT"))
  NullDevice.tile_shape = (16, 16); NullDevice.renderers = [_SchedTT]; select_renderer.cache_clear(); Device["NULL"]
  stock: dict = {}
  orig_program = CG.do_to_program
  def cheap_program(ast, renderer):
    if isinstance(renderer, _SchedTT):
      if renderer.null_target not in stock: stock[renderer.null_target] = NullRenderer(renderer.null_target)
      renderer = stock[renderer.null_target]
    return orig_program(ast, renderer)
  CG.do_to_program = cheap_program

  # registry of tiled buffers: buffer uop -> layout, numel -> rows-per-tile
  by_buf: dict = {}; r_by_numel = collections.defaultdict(set); buf_bytes: dict = {}
  orig_untile = tile.untile
  def untile(phys, shape, ts):
    if (lay := tile.tile_layout(shape, ts)) is not None:
      base = phys.base
      while base.op is Ops.AFTER: base = base.src[0].base
      if base.op in (Ops.BUFFER, Ops.ALLOC):
        by_buf[base] = lay
        buf_bytes[(tuple(shape), phys.dtype)] = (_prod(shape) * phys.dtype.itemsize, _prod(lay.pshape) * phys.dtype.itemsize)
      r_by_numel[_prod(lay.pshape)].add(lay.r)
    return orig_untile(phys, shape, ts)
  for m in (tile, rangeify, prepare, tensor_mod): m.untile = untile

  G.update(evaluator=Evaluator(), records=[], current="", by_buf=by_buf, r_by_numel=r_by_numel, verbose=verbose, orig_split=rangeify.split_store)
  records = G["records"]
  rangeify.split_kernels = PatternMatcher([(UPat((Ops.STORE, Ops.END), name="x"), _split_store_hook)])

  summary = {}
  for w in workloads:
    G["current"] = w; n0 = len(records); b0 = set(buf_bytes)
    err = None
    try:
      with Context(DEV="NULL", PARALLEL=0, SPEC=0): layout_workloads.WORKLOADS[w]()
    except Exception as e:
      err = f"{type(e).__name__}: {str(e)[:200]}"
      if verbose > 1: traceback.print_exc()
    recs = records[n0:]
    kb = collections.Counter(); loads = collections.Counter(); dirty = 0; errs = 0
    for _, res, body in recs:
      if "error" in res: errs += 1; continue
      loads.update(res["loads"])
      worst = max((bucket(k) for k in res["loads"]), default="A")
      kb[worst] += 1
      dirty += bool(res["divmod"])
      if verbose and worst in "BCD":
        print(f"  [{w}] {worst} out={res['out']} T={res['T']} red={res['reduce']} divmod={res['divmod']} loads={res['loads']}")
        if verbose > 2:
          for u in body.toposort():
            if u.op.name == "INDEX": print("      idx:", u.src[1].render()[:260])
    new = [buf_bytes[k] for k in buf_bytes if k not in b0]
    summary[w] = {"kernels": len(recs), "A": kb["A"], "B": kb["B"], "C": kb["C"], "D": kb["D"], "errors": errs, "divmod_kernels": dirty,
                  "loads": dict(loads), "logical": sum(a for a, _ in new), "padded": sum(b for _, b in new), "fail": err}
  return summary

def fmt(rule, w, s):
  ratio = s["padded"] / s["logical"] if s["logical"] else 1.0
  mm = s["loads"].get("mm", 0)
  return f"{rule:5} {w:14} k={s['kernels']:4} A={s['A']:4} B={s['B']:3} C={s['C']:3} D={s['D']:3} err={s['errors']:2} divmod={s['divmod_kernels']:4} " \
         f"mm={mm:3} bytes={s['padded']/1e6:9.2f}MB x{ratio:5.2f}" + (f"  FAIL {s['fail']}" if s["fail"] else "")

if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--rule", default="tile"); ap.add_argument("--workloads", default="all")
  ap.add_argument("-v", action="count", default=0); ap.add_argument("--json"); ap.add_argument("--table", action="store_true")
  ap.add_argument("--rules", default=",".join(RULES))
  args = ap.parse_args()
  if args.table:
    from extra.tt import layout_workloads
    names = list(layout_workloads.WORKLOADS) if args.workloads == "all" else args.workloads.split(",")
    from concurrent.futures import ThreadPoolExecutor
    def one(rw):
      p = subprocess.run([sys.executable, __file__, "--rule", rw[0], "--workloads", rw[1], "--json", "-"], capture_output=True, text=True)
      try: return rw, json.loads(p.stdout.strip().splitlines()[-1])[rw[1]]
      except Exception: return rw, None
    jobs = [(r, w) for w in names for r in args.rules.split(",")]
    results = {}
    with ThreadPoolExecutor(int(os.environ.get("JOBS", "10"))) as ex:
      for rw, res in ex.map(one, jobs):
        results[rw] = res
        print(fmt(rw[0], rw[1], res) if res is not None else f"{rw[0]:5} {rw[1]:14} CRASH", flush=True)
    if args.json: json.dump({f"{r}/{w}": v for (r, w), v in results.items()}, open(args.json, "w"))
    print("\ntotals (A = one contiguous unpack per tile, B = two, C = one per row, D = scattered / strided):")
    for r in args.rules.split(","):
      rs = [v for (rr, _), v in results.items() if rr == r and v is not None]
      tot = {k: sum(v[k] for v in rs) for k in ("kernels", "A", "B", "C", "D", "logical", "padded")}
      print(f"  {r:6} kernels={tot['kernels']:4} A={tot['A']:4} ({100*tot['A']/max(1,tot['kernels']):4.1f}%) B={tot['B']:3} C={tot['C']:3} D={tot['D']:3} "
            f"mm={sum(v['loads'].get('mm', 0) for v in rs):3} padded={tot['padded']/1e6:9.1f}MB logical={tot['logical']/1e6:8.1f}MB "
            f"x{tot['padded']/max(1,tot['logical']):.2f}")
    sys.exit(0)
  from extra.tt import layout_workloads
  names = list(layout_workloads.WORKLOADS) if args.workloads == "all" else args.workloads.split(",")
  summary = run(args.rule, names, args.v)
  if args.json == "-": print(json.dumps(summary))
  else:
    for w, s in summary.items():
      print(fmt(args.rule, w, s))
      if args.v: print("    loads:", s["loads"])
    if args.json: json.dump(summary, open(args.json, "w"))
