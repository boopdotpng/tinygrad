"""Instruction selection for role-owned Blackhole tile operations."""
from math import prod
from tinygrad.codegen.opt import KernelOptError
from tinygrad.dtype import dtypes
from tinygrad.renderer.tt.ops import TTOps, tile_ins, tile_pattern
from tinygrad.renderer.tt.rv32 import RVOps, S0
from tinygrad.runtime.autogen.tt import hw
from tinygrad.uop.ops import PatternMatcher, UOp

def kapi(entry, *args):
  operands = tuple(a if isinstance(a,UOp) else UOp.cconst(a,dtypes.int32) for a in (entry,*args))
  return UOp.ins(RVOps.CALL_KAPI,operands,dtypes.void)

def dma(ctx, x):
  if (ins:=tile_ins(x)) is None or ins.op not in (TTOps.READ,TTOps.WRITE): return None
  buf, offset = x.src_without_body[:2]
  size = prod(ins.shape)*buf.dtype.itemsize
  if size > 16384: raise KernelOptError("TT transfer exceeds NoC burst")
  write = int(ins.op is TTOps.WRITE)
  arg = UOp.ins(RVOps.ADDI,(S0,UOp.cconst(8*buf.arg.slot,dtypes.int32)),dtypes.int32)
  return kapi(hw.KAPI_DMA,offset,arg,ctx[x],size,0,write,1-write)

pm_dma = PatternMatcher([(tile_pattern,dma)])
