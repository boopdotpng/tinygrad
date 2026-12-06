"""Symbolic Tensix instructions. Encoding and inline rotation belong to the per-role assembler."""
from __future__ import annotations
from dataclasses import dataclass
from functools import partial
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import UOp
from tinygrad.runtime.autogen.tt import tensix

@dataclass(frozen=True)
class TensixInsn:
  op: tensix.TensixOp
  operands: tuple[tuple[str, int], ...]

  @classmethod
  def named(cls, name:str, **fields):
    return cls(tensix.TensixOp[name], tuple(sorted((k,int(v)) for k,v in fields.items() if v)))

  def field(self, name:str, default:int=0) -> int: return dict(self.operands).get(name, default)
  def encode(self) -> int: return getattr(tensix, self.op.name)(**dict(self.operands))
  def __repr__(self): return f"TensixInsn.named({self.op.name!r}{''.join(f', {k}={v}' for k,v in self.operands)})"

def ins(factory:partial, **fields) -> UOp:
  return UOp.ins(TensixInsn.named(factory.args[0].name, **fields), (), dtypes.void)

def modify(u:UOp, **fields) -> UOp:
  i = u.body.arg.code
  return ins(getattr(tensix, i.op.name), **(dict(i.operands) | fields))

def immediate(u:UOp|int) -> UOp:
  return UOp.ins(u.body.arg.code, (), dtypes.int32) if isinstance(u, UOp) else UOp.cconst(u, dtypes.int32)
