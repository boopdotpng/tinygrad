"""Slim spec-only tinygrad frontend (Tensor, UOp, autograd, symbolic, indexing, simplify)."""
from tinygrad.tensor import Tensor                                              # noqa: F401
from tinygrad.function import function                                          # noqa: F401
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat, graph_rewrite      # noqa: F401
from tinygrad.dtype import dtypes                                               # noqa: F401
from tinygrad.helpers import Context, getenv                                    # noqa: F401

Variable = UOp.variable
