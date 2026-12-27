"""CPU pools for contractions, differentiation and iterative solvers."""

from pathlib import Path as _Path

from ._binding import (
    CVectors,
    Pool,
    configure_default_pool,
    get_default_pool,
    is_available,
    probe,
)
from ._block import BlockTerm, CBlockLapack, CBlockTape
from ._plan import KrylovConvergenceError, Plan
from ._vjp import ContractionPlan, compile_contract, last_trace

CPlan = Plan
CVjpPlan = ContractionPlan
__version__ = "0.1.0"
__all__ = [
    "BlockTerm",
    "CBlockLapack",
    "CBlockTape",
    "CPlan",
    "CVectors",
    "CVjpPlan",
    "ContractionPlan",
    "KrylovConvergenceError",
    "Plan",
    "Pool",
    "__version__",
    "compile_contract",
    "configure_default_pool",
    "contract",
    "get_c_api_capsule",
    "get_default_pool",
    "include_dir",
    "is_available",
    "last_trace",
    "probe",
]


def include_dir():
    """Return the include directory for renocore_capi.h."""
    return str(_Path(__file__).resolve().parent)


def get_c_api_capsule():
    """Return the process-local v1 table backed by the ctypes library."""
    import ctypes as ct
    from ._binding import _lib
    _lib.renocore_c_api.restype = ct.c_void_p
    capsule = ct.pythonapi["PyCapsule_New"]
    capsule.argtypes = (ct.c_void_p, ct.c_char_p, ct.c_void_p)
    capsule.restype = ct.py_object
    return capsule(_lib.renocore_c_api(), b"renocore._C_API", None)


def contract(subscripts, *operands, conj=None, constants=(), optimize="auto", pool=None):
    """CPU einsum with optional conjugation and first-order autodiff."""
    if isinstance(subscripts, str) and not operands:
        raise ValueError("expected at least one operand")
    first = operands[0] if isinstance(subscripts, str) else subscripts
    module = type(first).__module__.split(".", 1)[0]
    if module in ("jax", "jaxlib"):
        from .jax import contract as run
    elif module == "torch":
        from .torch import contract as run
    else:
        from ._vjp import contract as run
    return run(subscripts, *operands, conj=conj, constants=constants, optimize=optimize, pool=pool)
