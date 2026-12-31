import re
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from jax.sharding import NamedSharding
from quantax.utils import (
    make_mesh,
    get_distributed_P,
    is_sharded_array,
    to_distributed_array,
    to_replicated_array,
    global_to_local,
    local_to_global,
    local_to_replicated,
    to_replicated_numpy,
    get_distributed_sharding,
    get_replicated_sharding,
    to_columns,
    array_extend,
    array_set,
)
from quantax.utils import array as array_module
from quantax.utils.array import (
    _alltoall_columns,
    _exchange_columns,
    _exchange_rows,
    _pair_rounds,
)

from _jaxlib import needs_new_jaxlib_memory

NDEV = jax.device_count()


def test_distributed_and_replicated_arrays():
    x = np.arange(4.0 * NDEV).reshape(2 * NDEV, 2)
    dist_sharding, repl_sharding = get_distributed_sharding(), get_replicated_sharding()
    # in a single process, local and global arrays coincide
    dist = [to_distributed_array(x), local_to_global(x)]
    repl = [to_replicated_array(x), local_to_replicated(x)]
    assert all(a.sharding.is_equivalent_to(dist_sharding, 2) for a in dist)
    assert all(a.sharding.is_equivalent_to(repl_sharding, 2) for a in repl)
    assert global_to_local(dist[0]) is dist[0]
    # gathered back into one contiguous host array
    for arr in dist + repl:
        out = to_replicated_numpy(arr)
        assert isinstance(out, np.ndarray) and out.flags.c_contiguous
        np.testing.assert_array_equal(out, x)

    # only jax arrays spread over more than one device count as sharded, not
    # host or single-device arrays
    assert is_sharded_array(dist[0]) == (NDEV > 1)
    assert is_sharded_array(repl[0]) == (NDEV > 1)
    assert not is_sharded_array(jax.device_put(x, jax.devices()[0]))
    assert not any(is_sharded_array(a) for a in (x, 5, [1, 2, 3]))


def test_distributed_and_replicated_arrays_in_jit():
    # A traced array, or a numpy constant, is constrained to the sharding, which
    # device_put would leave to the compiler.
    x = np.arange(2.0 * NDEV)
    dist, repl = get_distributed_sharding(), get_replicated_sharding()

    @jax.jit
    def f(a_repl, a_dist):
        out_dist = (to_distributed_array(a_repl), to_distributed_array(x))
        out_repl = (to_replicated_array(a_dist), to_replicated_array(x))
        return out_dist, out_repl

    out_dist, out_repl = f(to_replicated_array(x), to_distributed_array(x))
    for outs, sharding in ((out_dist, dist), (out_repl, repl)):
        for out in outs:
            assert out.sharding.is_equivalent_to(sharding, 1)
            np.testing.assert_array_equal(out, x)
    # Outputs of jitted functions are spelled like the two shardings, so they are
    # returned as they are instead of being put again.
    assert to_distributed_array(out_dist[0]) is out_dist[0]
    assert to_replicated_array(out_repl[0]) is out_repl[0]


@pytest.mark.parametrize("n", [2, 4, 6, 8, 10, 12, 16, 24, 40, 64])
def test_pair_rounds_pair_every_device_once(n):
    # n - 1 rounds pair the n devices, every pair once. With consecutive devices on
    # nodes of 2, 4 or 8 devices (any of them dividing n), each round pairs only
    # devices of the same node or only devices of different nodes.
    rounds = _pair_rounds(n)
    assert len(rounds) == n - 1
    pairs = set()
    for p in rounds:
        assert all(p[i] != i and p[p[i]] == i for i in range(n))
        pairs |= {(min(i, p[i]), max(i, p[i])) for i in range(n)}
        for g in (2, 4, 8):
            if n % g == 0:
                assert len({i // g == p[i] // g for i in range(n)}) == 1
    assert len(pairs) == n * (n - 1) // 2


@pytest.mark.skipif(NDEV % 2, reason="the exchange pairs the devices")
@pytest.mark.parametrize("rows", [2, 18])  # per device: fewer than chunks, no multiple
@pytest.mark.parametrize("dtype", [jnp.complex64, jnp.float32])
def test_exchange_permutes_the_rows_of_the_alltoall(rows, dtype):
    # The exchange gives the reshard of the all-to-all with the rows permuted, row
    # r n + s holding row s R + r of the R rows per device, and Ebar alike.
    nrows, ncols = rows * NDEV, 3 * NDEV
    rng = np.random.default_rng(rows)
    A = rng.standard_normal((nrows, ncols)) + 1j * rng.standard_normal((nrows, ncols))
    A = np.asarray(A if dtype == jnp.complex64 else A.real, dtype)
    E = (rng.standard_normal(nrows) + 1j * rng.standard_normal(nrows)).astype(
        np.complex64
    )
    x = to_distributed_array(jnp.asarray(A))
    out = _exchange_columns(x)
    E_out = _exchange_rows(to_distributed_array(jnp.asarray(E)))

    perm = np.arange(nrows).reshape(NDEV, rows).T.reshape(-1)
    np.testing.assert_array_equal(np.asarray(out), A[perm])
    np.testing.assert_array_equal(np.asarray(E_out), E[perm])
    sharding = NamedSharding(make_mesh(), get_distributed_P(axis=1))
    assert out.sharding.is_equivalent_to(sharding, 2)


@needs_new_jaxlib_memory
@pytest.mark.skipif(NDEV % 2, reason="the exchange pairs the devices")
def test_exchange_needs_less_memory_than_the_alltoall():
    # On a device holding J of the matrix, the exchange works in the donated buffer,
    # with small buffers for the communication instead of the J of the all-to-all.
    shape = 256 * NDEV, 16 * NDEV
    x = jax.ShapeDtypeStruct(shape, jnp.float32, sharding=get_distributed_sharding())
    J = 4 * np.prod(shape) / NDEV
    exchange, alltoall = (
        fn.lower(x).compile().memory_analysis()
        for fn in (_exchange_columns, _alltoall_columns)
    )
    assert exchange.alias_size_in_bytes == J
    assert exchange.temp_size_in_bytes < alltoall.temp_size_in_bytes - 0.8 * J


@pytest.mark.parametrize("margin", [None, 1, 0])
def test_to_columns(margin, set_memory_limit):
    # The matrix is resharded to its columns in its donated buffer. The all-to-all, which
    # needs twice the local part J of the matrix, is chosen while J is less than a third
    # of the memory limit (3 J + margin), without a known limit (CPU), and for an odd
    # device count, which the exchanges can't pair. These permute the rows of the matrix
    # and the other arrays alike. Replicated arrays stay replicated without communication.
    rows = 3
    nrows, ncols = rows * NDEV, 2 * NDEV
    A = np.arange(nrows * ncols, dtype=np.float32).reshape(nrows, ncols)
    set_memory_limit(None if margin is None else 3 * A.nbytes / NDEV + margin)
    b, c = np.arange(nrows), A[:, :2] + 1
    x = to_distributed_array(A)
    memory = _alltoall_columns.lower(x).compile().memory_analysis()
    assert memory.alias_size_in_bytes == memory.argument_size_in_bytes > 0
    hlo = _exchange_rows.lower(to_replicated_array(b)).compile().as_text()
    assert not re.search(r"\s(all-|collective-|reduce-scatter)", hlo)
    out = to_columns(
        x, *(to_replicated_array(a) for a in (b, c)), to_distributed_array(b)
    )
    assert x.is_deleted()

    perm = np.arange(nrows)
    if margin == 0 and NDEV % 2 == 0:
        perm = perm.reshape(NDEV, rows).T.reshape(-1)
    columns = NamedSharding(make_mesh(), get_distributed_P(axis=1))
    assert len(out) == 4
    for o, ref in zip(out, (A, b, c, b)):
        np.testing.assert_array_equal(np.asarray(o), ref[perm])
    assert out[0].sharding.is_equivalent_to(columns, 2)
    assert out[1].sharding.is_fully_replicated and out[2].sharding.is_fully_replicated

    # a tuple also without other arrays
    (out,) = to_columns(to_distributed_array(A))
    np.testing.assert_array_equal(np.asarray(out), A[perm])


def test_to_columns_in_jit(set_memory_limit):
    # A compiled function doesn't know the sharding of its inputs. There the rows are
    # never permuted, also without the memory for the all-to-all, and a matrix that is
    # already distributed over its columns needs no communication.
    set_memory_limit(0)
    A = np.arange(6.0 * NDEV**2, dtype=np.float32).reshape(3 * NDEV, 2 * NDEV)
    b = to_distributed_array(np.arange(3 * NDEV))
    columns = NamedSharding(make_mesh(), get_distributed_P(axis=1))
    fn = jax.jit(lambda *args: to_columns(*args))
    for x in (to_distributed_array(A), jax.device_put(A, columns)):
        out, b_out = fn(x, b)
        np.testing.assert_array_equal(np.asarray(out), A)
        np.testing.assert_array_equal(np.asarray(b_out), np.asarray(b))
        assert out.sharding.is_equivalent_to(columns, 2)
    hlo = fn.lower(x, b).compile().as_text()
    assert not re.search(r"\s(all-to-all|collective-permute|all-gather)", hlo)


def test_array_extend():
    # pads the axis up to the next multiple with padding_values
    out = array_extend(jnp.arange(5), 4)
    np.testing.assert_array_equal(out, [0, 1, 2, 3, 4, 0, 0, 0])
    out = array_extend(jnp.ones((2, 3)), 4, axis=1, padding_values=7)
    np.testing.assert_array_equal(out, [[1, 1, 1, 7], [1, 1, 1, 7]])
    # fast return without a copy when the size is already a multiple
    x = jnp.arange(8)
    assert array_extend(x, 4) is x


def test_array_set():
    # complex arrays are set through the real and imaginary parts separately
    inds = np.array([1, 2])
    a = np.arange(4.0, dtype=np.float32)
    for a, vals in [
        (a, np.array([5.0, 6.0])),
        (a * (1 - 1j), np.array([1 + 2j, 3 - 1j])),
    ]:
        vals = vals.astype(a.dtype)
        out = jax.jit(array_set)(a, inds, vals)
        expected = a.copy()
        expected[inds] = vals
        assert out.dtype == a.dtype
        np.testing.assert_array_equal(out, expected)
