from contextlib import nullcontext
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike


def is_low_precision(dtype: DTypeLike) -> bool:
    """
    Whether a forward pass with parameters in ``dtype`` runs in reduced precision,
    i.e. below single precision, or in single precision with reduced-precision
    matmuls like TF32, which is the default on GPU.
    """
    bits = jnp.finfo(dtype).bits
    # CPU computes single-precision matmuls and convolutions in full precision whatever
    # the precision setting is
    if bits != 32 or jax.default_backend() == "cpu":
        return bits < 32
    precision = jax.config.jax_default_matmul_precision
    return precision not in ("highest", "float32", "F32_F32_F32", "F64_F64_F64")


def double_precision(dtype: DTypeLike) -> jnp.dtype:
    """
    The double-precision counterpart of ``dtype``: complex128 for a complex dtype and
    float64 otherwise, also if x64 is disabled in JAX.
    """
    if jnp.issubdtype(dtype, jnp.complexfloating):
        return jnp.dtype(jnp.complex128)
    return jnp.dtype(jnp.float64)


def precision_context(dtype: DTypeLike | None):
    """
    Context manager that enables x64 for a double-precision ``dtype`` and disables it
    for a lower precision. ``None`` leaves the x64 setting unchanged.
    """
    if dtype is None:
        return nullcontext()
    # also disabled for single precision, so that python scalars inside lax primitives
    # are not promoted to float64
    return jax.enable_x64(jnp.finfo(dtype).bits == 64)
