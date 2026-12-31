from functools import partial, cache
import numpy as np
import jax
import jax.numpy as jnp
from jax.core import Tracer
from jax.sharding import NamedSharding
from jax.typing import ArrayLike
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
