"""
Matrix products in full precision, by chunks if this saves time or memory, and a QR
decomposition based on them.
"""

from functools import partial
import math
import numpy as np
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike, DTypeLike
from numpy.lib.array_utils import normalize_axis_index
from .array import array_extend
from .function import shmap, chunk_map
from .precision import double_precision, precision_context

# The entries of A that every device holds converted to another dtype, 0.5 GB in float64.
# A smaller chunk is slower, also one in the cache of a GPU: the Gram matrix of 4096
# columns takes 2.7x longer for 2^20 entries, and only 5 % less for 2^28.
_CONVERTED_SIZE = 2**26

# The bytes of a vector multiplied at a time by `matmul`. Every row of A reads the whole
# vector, which takes up to twice as long if it exceeds the cache of a GPU. The best value
# is between 2 and 16 MiB for all the caches of 40 to 128 MiB tested.
_VECTOR_BYTES = 2**22


def _aligned(size: int) -> int:
    # Rounded down to a multiple of 64, or of 1024 from 2^15 on, unless it is smaller:
    # products on a GPU are up to 1.3x slower for other sizes, and several times slower
    # if they sum over many entries.
    if size >= 2**15:
        return size - size % 1024
    return size if size < 64 else size - size % 64


def _converted_chunk(A: jax.Array, axis: int) -> int:
    # the length of a chunk of A along the given axis that is converted to another dtype
    size = math.prod(A.shape[:axis] + A.shape[axis + 1 :])
    return max(_aligned(_CONVERTED_SIZE // max(size, 1)), 1)


def _convert_chunk(A: jax.Array, dtype: DTypeLike) -> jax.Array:
    # a chunk of A sliced by `chunk_map`, in `dtype`
    # Keeps the slice apart from the products. Otherwise the autotuner of XLA, which
    # allocates random inputs for the products it times, asks for a second A.
    return jax.lax.optimization_barrier(A).astype(dtype)


def _gram(A: jax.Array, adjoint: bool) -> jax.Array:
    # the Gram matrix in the precision of A, see `gram`
    if adjoint:
        return jnp.matmul(A, A.conj().mT, precision="highest")
    return jnp.matmul(A.conj().mT, A, precision="highest")


@partial(jax.jit, static_argnames=("adjoint", "dtype"))
def _gram_blocks(
    A: jax.Array, adjoint: bool, dtype: DTypeLike
) -> list[list[jax.Array]]:
    # The Gram matrix in `dtype`, see `gram`, as blocks: only the ones (i, j >= i), as it
    # is Hermitian. 8 rows of blocks take 9/16 of the operations of the whole matrix, and
    # more, smaller or unaligned ones run slower on a GPU. So do blocks of 320 to 448 on
    # some GPUs, by up to 1.2x, compared to fewer rows of 512.
    axis = A.ndim - 2 if adjoint else A.ndim - 1
    n = A.shape[axis]
    size = max(-(-n // 512) * 64, 256)
    size = 512 if 256 < size < 512 else size
    parts = [
        part.astype(dtype) for part in jnp.split(A, np.arange(size, n, size), axis)
    ]
    if len(parts) > 1:
        # The barrier makes each part an array of its own, converted once: XLA would copy
        # the slices for every product. A single part needs none: its product converts
        # the entries as it reads them.
        parts = jax.lax.optimization_barrier(parts)

    def product(X, Y):
        if adjoint:
            return jnp.matmul(X, Y.conj().mT, precision="highest")
        return jnp.matmul(X.conj().mT, Y, precision="highest")

    return [[product(X, Y) for Y in parts[i:]] for i, X in enumerate(parts)]


@jax.jit
def _merge_gram(blocks: list[list[jax.Array]]) -> jax.Array:
    # the whole Gram matrix from the ones of `_gram_blocks`
    first = blocks[0][0]
    if len(blocks) == 1:
        return first
    size = first.shape[-1]
    n = sum(block.shape[-1] for block in blocks[0])
    out = jnp.zeros((*first.shape[:-2], n, n), first.dtype)
    for i, row in enumerate(blocks):
        for j, block in enumerate(row, i):
            rows, cols = (slice(k * size, (k + 1) * size) for k in (i, j))
            if j > i:
                out = out.at[..., cols, rows].set(block.conj().mT)
            out = out.at[..., rows, cols].set(block)
    return out


@partial(jax.jit, static_argnames=("adjoint", "dtype", "sharding_axis"))
def gram(
    A: jax.Array,
    adjoint: bool = False,
    dtype: DTypeLike | None = None,
    sharding_axis: int | None = None,
) -> jax.Array:
    """
    The Gram matrix :math:`A^† A`, or :math:`A A^†` with ``adjoint=True``, computed
    without the reduced precision of TF32.

    :param A:
        The matrix :math:`A`, or a batch of matrices in its last two axes, which gives
        the batch of their Gram matrices.

    :param adjoint:
        Whether to compute :math:`A A^†` instead of :math:`A^† A`, default to False.

    :param dtype:
        The dtype of the Gram matrix, default to the one of :math:`A`. A complex
        :math:`A` needs a complex dtype. With a given dtype, also the one of :math:`A`,
        :math:`A` is distributed over the devices along ``sharding_axis`` and converted
        by chunks, without a converted copy of the whole :math:`A`.

    :param sharding_axis:
        The axis of :math:`A` distributed over the devices for a given dtype, whose size
        has to be a multiple of the device count. By default it is the axis that is
        summed over, and the Gram matrices are replicated. It can also be a batch axis,
        along which the Gram matrices are then distributed.
    """
    if A.ndim < 2:
        raise ValueError(f"`gram` needs matrices, not an array of shape {A.shape}.")
    if dtype is None:
        return _gram(A, adjoint)
    dtype = jax.dtypes.canonicalize_dtype(dtype)  # float32 for float64 without x64

    summed = A.ndim - 1 if adjoint else A.ndim - 2  # the axis summed over
    axis = summed
    if sharding_axis is not None:
        axis = normalize_axis_index(sharding_axis, A.ndim)
    if axis != summed and axis >= A.ndim - 2:
        raise ValueError(
            "`sharding_axis` of `gram` should be the axis summed over or a batch axis."
        )
    chunk = _converted_chunk(A, axis)
    if axis == summed:
        # At most the aligned part of the entries of a device, whose rest is a short last
        # chunk: a sum over an unaligned size is slower.
        chunk = max(_aligned(min(chunk, A.shape[axis] // jax.device_count())), 1)
    fn = lambda A: _gram_blocks(A, adjoint, dtype)
    out_axes = None if axis == summed else axis  # the batch axis of the Gram matrices
    return _merge_gram(chunk_map(fn, axis, out_axes, chunk, shard_batch=True)(A))


def _product(A: jax.Array, B: jax.Array, adjoint: bool) -> jax.Array:
    # the product in the precision of A, see `matmul`
    if B.ndim == 1 and A.ndim > 1:
        # Written as a sum: since jaxlib 0.12.2, a matmul with a vector becomes a GEMV
        # on GPU, whose autotuner asks for a second A when it is compiled. The sum is as
        # fast, and the CPU backend doesn't hold a transposed copy of A for A^† B.
        if adjoint:
            return jnp.sum(A.conj() * B[:, None], axis=-2)
        return jnp.sum(A * B, axis=-1)
    if adjoint:
        A = A.mT if A.ndim > 1 else A
        if jnp.iscomplexobj(A):
            # A^† B as the conjugate of A^T conj(B): XLA would hold a conjugated copy of A
            return jnp.matmul(A, B.conj(), precision="highest").conj()
    if jnp.iscomplexobj(B):
        # Keeps a slice of B apart from the product. Otherwise XLA merges them on a GPU
        # and doesn't autotune the product, which is up to 1.5x slower on an A100. Real
        # products don't need it with the Triton GEMMs of XLA, on by default, which read
        # the slice in place. There are no complex ones.
        B = jax.lax.optimization_barrier(B)
    return jnp.matmul(A, B, precision="highest")


def _product_by_chunks(A: jax.Array, B: jax.Array, adjoint: bool) -> jax.Array:
    # `_product` as a sum over chunks of B where a GPU is faster this way
    axis = A.ndim - 2 if adjoint else A.ndim - 1  # the axis of A summed over
    rows = max(B.ndim - 2, 0)  # the one of B
    size = B.shape[rows]
    if B.ndim == 1:
        chunk = _VECTOR_BYTES // B.dtype.itemsize
    elif size % 1024 and size > 2**15:
        # A matrix product that sums over any other number of entries than a multiple of
        # 1024 is up to 4x slower.
        chunk = -(-size // 2048) * 1024
    else:
        chunk = size
    nchunks = -(-size // chunk)
    if nchunks <= 1:
        return _product(A, B, adjoint)

    # Equal chunks of an aligned size. The last one starts at size - chunk and shares some
    # entries with the one before, which are added twice and therefore halved. If the
    # product is in a loop, XLA would hold a copy of the slice of A of a shorter one, which
    # is the same in every iteration.
    chunk = min(-(-size // nchunks // 1024) * 1024, chunk)
    shared = slice(size - chunk, (nchunks - 1) * chunk)
    B = B.at[(slice(None),) * rows + (shared,)].multiply(0.5)

    def add_chunk(i, out):
        take = lambda x, axis: jax.lax.dynamic_slice_in_dim(x, i * chunk, chunk, axis)
        return out + _product(take(A, axis), take(B, rows), adjoint)

    out = jax.eval_shape(partial(_product, adjoint=adjoint), A, B)
    return jax.lax.fori_loop(0, nchunks, add_chunk, jnp.zeros(out.shape, out.dtype))


@partial(jax.jit, static_argnames=("adjoint", "dtype", "sharding_axis"))
def matmul(
    A: jax.Array,
    B: jax.Array,
    adjoint: bool = False,
    dtype: DTypeLike | None = None,
    sharding_axis: int | None = None,
) -> jax.Array:
    """
    The product :math:`A B`, or :math:`A^† B` with ``adjoint=True``, of a matrix
    :math:`A` and a vector or matrix :math:`B`, computed without the reduced precision
    of TF32. Arrays of more dimensions are batches of matrices in their last two axes,
    as in `jax.numpy.matmul`.

    :param A:
        The matrix :math:`A`, or a batch of matrices.

    :param B:
        The vector or matrix :math:`B`, or a batch of matrices.

    :param adjoint:
        Whether to compute :math:`A^† B` instead of :math:`A B`, default to False.

    :param dtype:
        The dtype in which the product is computed. By default :math:`A` and :math:`B`
        are multiplied as they are, as in `jax.numpy.matmul`. A complex :math:`A` or
        :math:`B` needs a complex dtype. No converted copy of :math:`A` is held for
        another dtype than the one of :math:`A`, but :math:`A` is then distributed over
        the devices along ``sharding_axis``, and :math:`B` is a vector or has the batch
        dimensions of :math:`A`.

    :param sharding_axis:
        The axis of :math:`A` distributed over the devices, whose size has to be a
        multiple of the device count. The product is replicated if this axis is summed
        over, and distributed along its rows or the same batch axis otherwise. For another
        dtype than the one of :math:`A`, it is 0 by default. For the dtype of :math:`A`,
        give it if the sum has many entries, more than about 10^5: the product can then be
        computed by chunks, which is up to 4 times faster on a GPU.
    """
    if dtype is not None:
        dtype = jax.dtypes.canonicalize_dtype(dtype)  # float32 for float64 without x64
        B = B.astype(dtype)
        dtype = None if dtype == A.dtype else dtype
    if dtype is None and sharding_axis is None:
        return _product(A, B, adjoint)
    summed = A.ndim - 2 if adjoint else A.ndim - 1  # the axis of A summed over
    rows = max(B.ndim - 2, 0)  # the one of B
    # the products by chunks would accept some wrong shapes without an error
    if (
        A.ndim < 2
        or B.ndim < 1
        or (B.ndim > 1 and B.shape[:-2] != A.shape[:-2])
        or B.shape[rows] != A.shape[summed]
    ):
        raise ValueError(
            f"Shapes {A.shape} and {B.shape} don't fit a product of matrices and a "
            "vector, or matrices of the same batch dimensions."
        )
    axis = normalize_axis_index(sharding_axis or 0, A.ndim)
    if dtype is None:
        fn = lambda A, B: _product_by_chunks(A, B, adjoint)
        if axis == summed:  # on every device, followed by the sum over them
            fn = shmap(fn, (axis, rows), None)
        return fn(A, B)

    chunk = _converted_chunk(A, axis)
    if B.ndim == 1:
        # A sum, see `_product`, which converts the entries of A as it reads them instead
        # of a copied chunk. Its compilation asks for two more A unless the fusion
        # autotuner of XLA is disabled.
        fn = lambda A, B: _product(A.astype(dtype), B, adjoint)
    else:
        fn = lambda A, B: _product(_convert_chunk(A, dtype), B, adjoint)
    if axis == summed:  # summed over, with the rows of B
        in_axes, out_axes = (axis, rows), None
    elif axis >= A.ndim - 2:  # the rows of the product
        in_axes, out_axes = (axis, None), A.ndim - 2
    else:  # a batch axis, also of B unless it is a vector
        in_axes, out_axes = (axis, None if B.ndim == 1 else axis), axis
    return chunk_map(fn, in_axes, out_axes, chunk, shard_batch=True)(A, B)


@partial(jax.jit, static_argnames="sharding_axis")
def cholesky_qr(
    X: jax.Array, shift: ArrayLike = 0.0, sharding_axis: int | None = None
) -> tuple[jax.Array, jax.Array]:
    r"""
    The QR decomposition :math:`X = QR` of a matrix with many more rows than columns, from
    the Cholesky decomposition of :math:`X^† X` in double precision. On a GPU it is several
    times faster than `jax.numpy.linalg.qr`. If the rows of :math:`X` are distributed over
    the devices, only a matrix of the size of :math:`R` is summed over them.

    :param X:
        The matrix :math:`X`, or a batch of matrices in its last two axes, which gives the
        batch of their decompositions.

    :param shift:
        The shift added to the diagonal of :math:`X^† X`, default to 0, or an array with
        one shift per matrix of the batch. If :math:`X` can have dependent columns, give
        the squared size of its rounding errors: :math:`Q` then has short columns in these
        directions instead of normalized noise.

    :param sharding_axis:
        The axis of :math:`X` distributed over the devices, by default the one of the rows.
        It can also be a batch axis, whose size has to be a multiple of the device count.

    :return:
        :math:`Q` with orthonormal columns and an upper triangular :math:`R` with a positive
        diagonal, both in the dtype of :math:`X`.

    .. note::
        :math:`Q^† Q` differs from the identity by up to about
        :math:`2 \times 10^{-14} k \kappa^2` for :math:`k` columns and a condition number
        :math:`\kappa` of :math:`X`, besides the rounding errors in the dtype of :math:`X`.
        For :math:`\kappa` up to about :math:`10^6`, decomposing :math:`Q` once more makes
        it orthonormal.
    """
    if X.ndim < 2:
        raise ValueError(
            f"`cholesky_qr` needs matrices, not an array of shape {X.shape}."
        )
    dtype = double_precision(X.dtype)
    with precision_context(dtype):
        rows = X.ndim - 2
        axis = rows
        if sharding_axis is not None:
            axis = normalize_axis_index(sharding_axis, X.ndim)
        # rows of zeros for an even distribution, which don't change the Gram matrix
        X_even = array_extend(X, jax.device_count(), rows) if axis == rows else X
        G = gram(X_even, dtype=dtype, sharding_axis=axis)
        # The rounding errors of G can give negative eigenvalues, down to about -10 eps
        # Tr(G) for dependent columns, for which the Cholesky decomposition fails.
        trace = jnp.trace(G, axis1=-2, axis2=-1).real
        shift = 100 * jnp.finfo(dtype).eps * trace + jnp.asarray(shift, trace.dtype)
        shift = jnp.where(shift == 0, 1, shift)  # X = 0
        identity = jnp.identity(G.shape[-1], dtype)
        R = jnp.linalg.cholesky(G + shift[..., None, None] * identity, upper=True)
        identity = jnp.broadcast_to(identity, R.shape)
        R_inv = jax.scipy.linalg.solve_triangular(R, identity)
        Q = matmul(X, R_inv.astype(X.dtype))
    return Q, R.astype(X.dtype)
