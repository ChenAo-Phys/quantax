from functools import partial, cache
import math
import numpy as np
import jax
import jax.numpy as jnp
from jax.core import Tracer
from jax.sharding import NamedSharding
from jax.typing import ArrayLike, DTypeLike
from numpy.lib.array_utils import normalize_axis_index
from jax.experimental.multihost_utils import (
    global_array_to_host_local_array,
    host_local_array_to_global_array,
)
from .sharding import (
    make_mesh,
    get_distributed_P,
    get_distributed_sharding,
    get_replicated_sharding,
)


def is_sharded_array(array: ArrayLike) -> bool:
    """
    Whether the input array is sharded across more than one device. Anything
    that is not a :class:`jax.Array` is considered not sharded.
    """
    if isinstance(array, jax.Array):
        return len(array.sharding.device_set) > 1
    else:
        return False


def to_distributed_array(array: ArrayLike) -> jax.Array:
    """
    Place the array on all devices, sharded along its first dimension. See
    `~quantax.utils.get_distributed_sharding` for the sharding. It can also be used on a
    traced array in a jitted function.

    .. note::
        This expects a global array. In multi-host jobs use
        `~quantax.utils.local_to_global` to assemble host-local arrays into a
        global one instead.
    """
    sharding = get_distributed_sharding()
    array = jnp.asarray(array)  # a numpy input is traced under jit
    if isinstance(array, Tracer):
        # device_put leaves the sharding of a traced array to the compiler
        return jax.lax.with_sharding_constraint(array, sharding)
    return jax.device_put(array, sharding)


def to_replicated_array(array: ArrayLike) -> jax.Array:
    """
    Place a full copy of the array on every device. See
    `~quantax.utils.get_replicated_sharding` for the sharding. It can also be used on a
    traced array in a jitted function.
    """
    sharding = get_replicated_sharding()
    array = jnp.asarray(array)  # a numpy input is traced under jit
    if isinstance(array, Tracer):
        # device_put leaves the sharding of a traced array to the compiler
        return jax.lax.with_sharding_constraint(array, sharding)
    return jax.device_put(array, sharding)


def global_to_local(array: jax.Array) -> jax.Array:
    """
    Convert a distributed global array into the host-local array holding only
    this process's shards. In single-process jobs the array is returned unchanged.
    """
    if jax.process_count() > 1:
        array = global_array_to_host_local_array(
            array, make_mesh(), get_distributed_P()
        )
    return array


def local_to_global(array: ArrayLike) -> jax.Array:
    """
    Assemble the host-local arrays of all processes into a single global array sharded
    along its first dimension (see `~quantax.utils.get_distributed_sharding`). In
    single-process jobs this is equivalent to `~quantax.utils.to_distributed_array`.
    """
    if jax.process_count() == 1:
        array = to_distributed_array(array)
    else:
        array = host_local_array_to_global_array(
            array, make_mesh(), get_distributed_P()
        )
        array = jnp.asarray(array)
    return array


def local_to_replicated(array: ArrayLike) -> jax.Array:
    """
    Assemble identical host-local arrays into a global array replicated on every device
    (see `~quantax.utils.get_replicated_sharding`). Every process must supply the same
    local array. In single-process jobs this is equivalent to
    `~quantax.utils.to_replicated_array`.
    """
    if jax.process_count() == 1:
        array = to_replicated_array(array)
    else:
        array = host_local_array_to_global_array(array, make_mesh(), jax.P())
        array = jnp.asarray(array)
    return array


def to_replicated_numpy(array: jax.Array) -> np.ndarray:
    """
    Gather a (possibly distributed) array into a numpy array holding
    the full data, identical on every process.
    """
    if jax.process_count() > 1:
        array = to_replicated_array(array)
    return np.asarray(array, order="C")


# The entries of A multiplied at a time, on every device, by `gram` and `matmul` in a
# given dtype: 0.5 GB in double precision. The jitted functions read it when they are
# traced.
_CHUNK_SIZE = 2**26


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


def _aligned(size: int) -> int:
    # Rounded down to a multiple of 64 unless it is smaller: products on a GPU are up to
    # 1.3x slower for other sizes.
    return size if size < 64 else size - size % 64


@partial(jax.jit, static_argnames=("adjoint", "dtype"))
def _gram_blocks(
    A: jax.Array, adjoint: bool, dtype: DTypeLike
) -> list[list[jax.Array]]:
    # The Gram matrix in `dtype`, see `gram`, as blocks: only the ones (i, j >= i), as it
    # is Hermitian. 8 rows of blocks take 9/16 of the operations of the whole matrix, and
    # more, smaller or unaligned ones run slower on a GPU.
    axis = A.ndim - 2 if adjoint else A.ndim - 1
    n = A.shape[axis]
    size = max(-(-n // 512) * 64, 256)
    # The barrier makes each part an array of its own, converted once. XLA would copy the
    # slices for every product.
    parts = [
        jax.lax.optimization_barrier(part.astype(dtype))
        for part in jnp.split(A, np.arange(size, n, size), axis)
    ]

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

    from .function import chunk_map  # it imports this module

    summed = A.ndim - 1 if adjoint else A.ndim - 2  # the axis summed over
    axis = summed
    if sharding_axis is not None:
        axis = normalize_axis_index(sharding_axis, A.ndim)
    if axis != summed and axis >= A.ndim - 2:
        raise ValueError(
            "`sharding_axis` of `gram` is the axis summed over or a batch axis."
        )
    chunk = _CHUNK_SIZE // math.prod(A.shape[:axis] + A.shape[axis + 1 :])
    chunk = max(_aligned(chunk), 1)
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
        A = A.conj().mT if A.ndim > 1 else A.conj()
    return jnp.matmul(A, B, precision="highest")


@partial(jax.jit, static_argnames=("adjoint", "dtype", "sharding_axis"))
def matmul(
    A: jax.Array,
    B: jax.Array,
    adjoint: bool = False,
    dtype: DTypeLike | None = None,
    sharding_axis: int = 0,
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
        The axis of :math:`A` distributed over the devices for another dtype than the
        one of :math:`A`, default to 0, whose size has to be a multiple of the device
        count. The product is replicated if this axis is summed over, and distributed
        along its rows or the same batch axis otherwise.
    """
    if dtype is not None:
        dtype = jax.dtypes.canonicalize_dtype(dtype)  # float32 for float64 without x64
    if dtype is None or dtype == A.dtype:
        return _product(A, B if dtype is None else B.astype(dtype), adjoint)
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
    from .function import chunk_map  # it imports this module

    axis = normalize_axis_index(sharding_axis, A.ndim)
    chunk = _CHUNK_SIZE // math.prod(A.shape[:axis] + A.shape[axis + 1 :])
    chunk = max(_aligned(chunk), 1)
    fn = lambda A, B: _product(_convert_chunk(A, dtype), B, adjoint)
    if axis == summed:  # summed over, with the rows of B
        in_axes, out_axes = (axis, rows), None
    elif axis >= A.ndim - 2:  # the rows of the product
        in_axes, out_axes = (axis, None), A.ndim - 2
    else:  # a batch axis, also of B unless it is a vector
        in_axes, out_axes = (axis, None if B.ndim == 1 else axis), axis
    return chunk_map(fn, in_axes, out_axes, chunk, shard_batch=True)(A, B.astype(dtype))


def array_extend(
    array: jax.Array, multiple_of_num: int, axis: int = 0, padding_values: complex = 0
) -> jax.Array:
    """
    Extend the array.

    :param array:
        The array to be extended.

    :param multiple_of_num:
        Specify the size of the extended axis to be a multiple of this number.

    :param axis:
        The axis to be extended, default to 0 (the first dimension).

    :param padding_values:
        The padding values, default to 0.
    """
    n_res = array.shape[axis] % multiple_of_num
    if n_res == 0:
        return array  # fast return when the extension is not needed

    n_extend = multiple_of_num - n_res
    pad_width = [(0, 0)] * array.ndim
    pad_width[axis] = (0, n_extend)
    array = jnp.pad(array, pad_width, constant_values=padding_values)
    return array


def array_set(array: jax.Array, inds: ArrayLike, array_set: jax.Array) -> jax.Array:
    """
    Equivalent to ``array.at[inds].set(array_set)``, but significantly faster
    for complex-valued inputs.

    :param array:
        The original array.

    :param inds:
        The indices to be set.

    :param array_set:
        The values to be set.
    """
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        real = array.real.at[inds].set(array_set.real)
        imag = array.imag.at[inds].set(array_set.imag)
        return jax.lax.complex(real, imag)
    else:
        return array.at[inds].set(array_set)


@partial(jax.jit, donate_argnums=0)
def _alltoall_columns(array: jax.Array) -> jax.Array:
    # Resharded from the rows to the columns by an all-to-all, in the donated buffer of
    # the same size. The number of columns is a multiple of the device count.
    sharding = NamedSharding(make_mesh(), get_distributed_P(axis=1))
    return jax.lax.with_sharding_constraint(array, sharding)


@cache
def _pair_rounds(n: int) -> tuple[tuple[int, ...], ...]:
    # n - 1 rounds that pair the n devices (n even), each pair exactly once: the
    # partner of every device in each round. With consecutive devices on a node of
    # 2, 4 or 8 devices (any of them dividing n), each round pairs only devices of
    # the same node or only devices of different nodes.
    b = next(b for b in (8, 4, 2) if n % b == 0)
    # In aligned blocks of b devices: i ^ k for k < b. For b = 8, the rounds k < 4
    # stay in groups of 4, and the others pair the two groups of 4 of a block.
    rounds = [tuple(i ^ k for i in range(n)) for k in range(1, b)]
    # Between blocks: a round-robin of the 2 nb halves of the nb blocks, without its
    # round 0, which pairs the two halves of each block. Each pair of halves is then
    # done in h rounds, element u of one with element u ^ s of the other.
    nb, h = n // b, b // 2
    L = 2 * nb

    def half(label):  # the first device of a half-block, from its round-robin label
        if label == L - 1:
            return h
        if label < nb:
            return label * b
        return (L - 1 - label) * b + h

    for r in range(1, L - 1):
        pairs = [(r, L - 1)] + [
            ((r + t) % (L - 1), (r - t) % (L - 1)) for t in range(1, nb)
        ]
        for s in range(h):
            partner = [0] * n
            for A, B in pairs:
                for u in range(h):
                    i, j = half(A) + u, half(B) + (u ^ s)
                    partner[i], partner[j] = j, i
            rounds.append(tuple(partner))
    return tuple(rounds)


@partial(jax.jit, donate_argnums=0)
def _exchange_columns(array: jax.Array) -> jax.Array:
    # The reshard of `_alltoall_columns` in place, for an even device count, with a
    # peak of J + 2 J / (n c) on a device of J instead of 2 J: the local rows, seen as
    # [R, n, C], hold in slot d the block of device d. In each round of
    # `_pair_rounds`, every device swaps the slot of its partner with it, in c chunks
    # of rows, and writes what it receives back in that slot. The rows come out
    # permuted: row r n + s holds row s R + r, see `_exchange_rows`.
    n = jax.device_count()
    # c, more chunks for fewer devices to limit the extra memory of 2 J / (n c)
    if n <= 4:
        exchange_chunks = 16
    elif n <= 8:
        exchange_chunks = 8
    else:
        exchange_chunks = 4
    mesh = make_mesh()
    axes = mesh.axis_names
    R, C = array.shape[0] // n, array.shape[1] // n
    bounds = [j * R // exchange_chunks for j in range(exchange_chunks + 1)]

    def exchange(x: jax.Array) -> jax.Array:
        x = x.reshape(R, n, C)
        i = jax.lax.axis_index(axes)
        for partner in _pair_rounds(n):
            # in the default int dtype like the other indices, also with x64
            p = jnp.asarray(partner)[i]
            perm = list(enumerate(partner))
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                if hi > lo:  # fewer rows than chunks leave some empty
                    blk = jax.lax.dynamic_slice(x, (lo, p, 0), (hi - lo, 1, C))
                    blk = jax.lax.ppermute(blk, axes, perm)
                    x = jax.lax.dynamic_update_slice(x, blk, (lo, p, 0))
        return x.reshape(R * n, C)

    # check_vma=False: the specs leave out the mesh axes of size 1, over which the
    # index of the device still counts as varying
    fn = jax.shard_map(
        exchange,
        mesh=mesh,
        in_specs=get_distributed_P(),
        out_specs=get_distributed_P(axis=1),
        check_vma=False,
    )
    return fn(array)


@partial(jax.jit, donate_argnums=0)
def _exchange_rows(array: jax.Array) -> jax.Array:
    # The array in the row order of `_exchange_columns`: row r n + s holds row s R + r.
    # A replicated array stays replicated, without communication.
    n = jax.device_count()
    R = array.shape[0] // n
    return array.reshape(n, R, *array.shape[1:]).swapaxes(0, 1).reshape(array.shape)


def to_columns(array: jax.Array, *args: jax.Array) -> tuple[jax.Array, ...]:
    r"""
    Reshard a matrix from its rows, as in `~quantax.utils.to_distributed_array`, to its
    columns. The numbers of rows and columns should be multiples of the device count.

    :param array:
        The 2D array to be resharded, e.g. :math:`\bar O`.

    :param args:
        Other replicated arrays with the same rows as ``array``, e.g.
        :math:`\bar \epsilon`.

    :return:
        The tuple ``(array, *args)``, also without ``args``.

    .. warning::
        To save memory, the rows of ``array`` and ``args`` may be permuted alike. Pass
        every array whose rows have to match the ones of ``array``, and don't rely on
        their order. The inputs are donated and must not be used after the call.
    """
    # The all-to-all needs 2 J on a device holding J of the array. The exchanges, which
    # pair the devices, are chosen if J is at least a third of the memory limit of XLA
    # (unknown on CPU), only for an even device count and outside a compiled function,
    # where the current sharding is known. They took 2.3x the time of the all-to-all
    # within a node, 1.5x on 2 nodes and 1.1-1.2x on 4 nodes.
    n = jax.device_count()
    if not isinstance(array, Tracer) and n % 2 == 0:
        stats = [d.memory_stats() or {} for d in jax.local_devices()]
        limit = min(s.get("bytes_limit", np.inf) for s in stats)
        if array.nbytes / n >= limit / 3:
            return _exchange_columns(array), *(_exchange_rows(arg) for arg in args)
    return _alltoall_columns(array), *args
