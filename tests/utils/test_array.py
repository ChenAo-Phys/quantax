import itertools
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
    gram,
    matmul,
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


def _random(rng, shape, is_complex, dtype=np.float64):
    x = rng.standard_normal(shape).astype(dtype)
    return x + 1j * rng.standard_normal(shape).astype(dtype) if is_complex else x


@pytest.mark.parametrize("is_complex", [False, True])
def test_gram(is_complex, x64):
    # A^† A and A A^† in the precision of A
    A = _random(np.random.default_rng(0), (6, 5), is_complex)
    for adjoint, ref in ((False, A.conj().T @ A), (True, A @ A.conj().T)):
        M = gram(jnp.asarray(A), adjoint)
        assert M.dtype == ref.dtype
        np.testing.assert_allclose(np.asarray(M), ref, rtol=1e-12)


@pytest.mark.parametrize("is_complex", [False, True])
def test_gram_in_higher_precision_by_chunks(is_complex, x64, monkeypatch):
    # The double-precision Gram matrices of a single-precision A, converted chunk by
    # chunk on every device, are the ones of A converted as a whole: the products of
    # single-precision numbers are exact in double precision. Every device holds 10
    # entries of the summed axis, cut into chunks of 4 (two in the loop and the rest),
    # 5, 10 and into a single piece.
    n, size = 6, 10 * jax.device_count()
    A = _random(np.random.default_rng(0), (n, size), is_complex, np.float32)
    chunks = (4, 5, 10, 16)
    dtype = jnp.complex128 if is_complex else jnp.float64

    @jax.jit
    def grams(A):
        out = []
        for chunk in chunks:
            monkeypatch.setattr(array_module, "_CHUNK_SIZE", chunk * n)
            # the plain function, as the jitted one keeps its first trace
            out.append(gram.__wrapped__(A, True, dtype))
            out.append(gram.__wrapped__(A.T, False, dtype))
        return out

    out = grams(jnp.asarray(A))
    A = A.astype(np.complex128 if is_complex else np.float64)
    refs = [A @ A.conj().T, A.T.conj().T @ A.T] * len(chunks)
    for T, ref in zip(out, refs):
        assert T.dtype == ref.dtype
        np.testing.assert_allclose(np.asarray(T), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("in_dtype", [np.float32, np.float64])
def test_gram_by_blocks(is_complex, in_dtype, x64):
    # A Gram matrix of more than 256 rows is computed by blocks from the diagonal on: it
    # is the whole product, also with a shorter last block and for a batch.
    n = 1100
    A = _random(np.random.default_rng(0), (n, 2 * NDEV), is_complex, in_dtype)
    dtype = jnp.complex128 if is_complex else jnp.float64
    ref = A.astype(dtype) @ A.astype(dtype).conj().T
    At = A.conj().T
    outs = [
        gram(jnp.asarray(A), True, dtype),
        gram(jnp.asarray(At), False, dtype),
        *gram(jnp.asarray(np.stack([A] * NDEV)), True, dtype, sharding_axis=0),
    ]
    for T in map(np.asarray, outs):
        assert T.dtype == ref.dtype
        np.testing.assert_allclose(T, ref, rtol=1e-12, atol=1e-12)


def test_gram_computes_half(x64):
    # 9/16 of the operations of the whole product on every device, and a few per entry.
    # Only lowered, for a matrix cut into more than the smallest blocks.
    n, size = 5000, 16
    A = jax.ShapeDtypeStruct((size * NDEV, n), jnp.float32)
    cost = gram.lower(A, dtype=jnp.float64).cost_analysis()
    if cost is None:
        pytest.skip("no cost analysis on this backend")
    assert 0.5 < cost["flops"] / (2 * size * n**2) < 0.62


@pytest.mark.parametrize("is_complex", [False, True])
def test_matmul(is_complex, x64):
    # A B and A^† B are the ones of jnp.matmul in value, shape and dtype, for a vector
    # and a matrix B, A and B in either precision, also a complex B of a real A, which
    # keeps its imaginary part by default.
    rng = np.random.default_rng(0)
    precisions = (np.float32, np.float64)
    As = [_random(rng, (6, 5), is_complex, p) for p in precisions]
    cases = list(
        itertools.product(
            range(len(As)), (False, True), ((), (3,)), {is_complex, True}, precisions
        )
    )
    Bs = [
        _random(rng, ((6 if adjoint else 5), *columns), B_complex, p)
        for _, adjoint, columns, B_complex, p in cases
    ]

    @jax.jit
    def products(As, Bs):
        out = []
        for (i, adjoint, *_), B in zip(cases, Bs):
            M = As[i].conj().T if adjoint else As[i]
            out.append((matmul(As[i], B, adjoint), jnp.matmul(M, B)))
        return out

    for x, ref in products([jnp.asarray(A) for A in As], [jnp.asarray(B) for B in Bs]):
        assert x.shape == ref.shape and x.dtype == ref.dtype
        rtol = 1e-12 if jnp.finfo(x.dtype).bits == 64 else 1e-6
        np.testing.assert_allclose(np.asarray(x), np.asarray(ref), rtol=rtol)


@pytest.mark.parametrize("is_complex", [False, True])
def test_matmul_in_higher_precision_by_chunks(is_complex, x64, monkeypatch):
    # The double-precision products A B and A^† B of a single-precision A, converted
    # chunk by chunk on every device, are the ones of jnp.matmul of A converted as a
    # whole, for an A distributed over its columns or its rows: the distributed axis is
    # either summed over, with B distributed along it, or gives the rows of the
    # product. Every device holds 10 entries of it, cut into chunks of 4 (two in the
    # loop and the rest) and into a single piece.
    n, size = 6, 10 * jax.device_count()
    rng = np.random.default_rng(0)
    A = _random(rng, (n, size), is_complex, np.float32)
    # a vector and a matrix for each number of rows
    Bs = {k: [_random(rng, s, is_complex) for s in ((k,), (k, 3))] for k in (n, size)}
    cases = [
        (M, sharding_axis, adjoint, B)
        for M, sharding_axis in ((A, 1), (A.T, 0))
        for adjoint in (False, True)
        for B in Bs[M.shape[0] if adjoint else M.shape[1]]
    ]

    dtype = jnp.complex128 if is_complex else jnp.float64

    @jax.jit
    def products(A, Bs):
        out = []
        for chunk in (4, 16):
            monkeypatch.setattr(array_module, "_CHUNK_SIZE", chunk * n)
            for (_, sharding_axis, adjoint, _), B in zip(cases, Bs):
                M = A if sharding_axis == 1 else A.T
                # the plain function, as the jitted one keeps its first trace
                out.append(matmul.__wrapped__(M, B, adjoint, dtype, sharding_axis))
        return out

    out = products(jnp.asarray(A), [jnp.asarray(B) for *_, B in cases])
    for x, (M, _, adjoint, B) in zip(out, cases * 2):
        M = jnp.asarray(M, dtype)
        ref = jnp.matmul(M.conj().T if adjoint else M, jnp.asarray(B, dtype))
        assert x.shape == ref.shape and x.dtype == ref.dtype
        np.testing.assert_allclose(
            np.asarray(x), np.asarray(ref), rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("is_complex", [False, True])
def test_gram_and_matmul_of_batches(is_complex, x64):
    # Arrays of more dimensions are batches of matrices in their last two axes: the
    # Gram matrices are the ones of every matrix, and the products are the ones of
    # jnp.matmul in value, shape and dtype, for a vector B, a matrix B, and batches of
    # the same and of broadcast dimensions. A vector A is still accepted.
    rng = np.random.default_rng(0)
    A = _random(rng, (2, 3, 6, 5), is_complex)
    shapes = ((), (4,), (3, 4), (2, 1, 4))  # around the axis summed over
    Bs = [
        _random(rng, (shape[:-1] + (6 if adjoint else 5,) + shape[-1:]), is_complex)
        for adjoint in (False, True)
        for shape in shapes
    ]
    a = _random(rng, (5,), is_complex)

    @jax.jit
    def results(A, Bs, a):
        At = A.conj().mT
        out = [(gram(A), jnp.matmul(At, A)), (gram(A, True), jnp.matmul(A, At))]
        for i, B in enumerate(Bs):
            adjoint = i >= len(shapes)
            out.append((matmul(A, B, adjoint), jnp.matmul(At if adjoint else A, B)))
        for adjoint in (False, True):
            ref = jnp.matmul(a.conj() if adjoint else a, Bs[1])
            out.append((matmul(a, Bs[1], adjoint), ref))
        return out

    for x, ref in results(jnp.asarray(A), [jnp.asarray(B) for B in Bs], jnp.asarray(a)):
        assert x.shape == ref.shape and x.dtype == ref.dtype
        np.testing.assert_allclose(np.asarray(x), np.asarray(ref), rtol=1e-12)


@pytest.mark.parametrize("is_complex", [False, True])
def test_batches_in_higher_precision_by_chunks(is_complex, x64, monkeypatch):
    # The double-precision Gram matrices and products of a batch of single-precision
    # matrices, converted chunk by chunk on every device, are the ones of jnp.matmul of
    # the converted batch, for the batch distributed along each of its axes: the batch
    # axis, the axis summed over, and the other axis of the matrices for the products.
    # Every device holds 2 entries of each axis, cut into chunks of 1, also for a chunk
    # size below one entry, and into a single piece.
    size = 2 * NDEV
    rng = np.random.default_rng(0)
    A = _random(rng, (size, size, size), is_complex, np.float32)
    Bs = [_random(rng, shape, is_complex) for shape in ((size,), (size, size, 3))]
    dtype = jnp.complex128 if is_complex else jnp.float64
    gram_cases = list(itertools.product((False, True), (None, 0, -3)))
    matmul_cases = list(itertools.product((False, True), (0, 1, -1), range(len(Bs))))

    @jax.jit
    def results(A, Bs):
        out = []
        for chunk_size in (1, 4 * size**2):
            monkeypatch.setattr(array_module, "_CHUNK_SIZE", chunk_size)
            # the plain functions, as the jitted ones keep their first trace
            for adjoint, sharding_axis in gram_cases:
                out.append(gram.__wrapped__(A, adjoint, dtype, sharding_axis))
            for adjoint, sharding_axis, i in matmul_cases:
                out.append(matmul.__wrapped__(A, Bs[i], adjoint, dtype, sharding_axis))
        return out

    out = results(jnp.asarray(A), [jnp.asarray(B) for B in Bs])
    A = jnp.asarray(A, dtype)
    At = A.conj().mT
    refs = [
        jnp.matmul(A, At) if adjoint else jnp.matmul(At, A) for adjoint, _ in gram_cases
    ]
    refs += [
        jnp.matmul(At if adjoint else A, jnp.asarray(Bs[i], dtype))
        for adjoint, _, i in matmul_cases
    ]
    for x, ref in zip(out, refs * 2):
        assert x.shape == ref.shape and x.dtype == ref.dtype
        np.testing.assert_allclose(
            np.asarray(x), np.asarray(ref), rtol=1e-12, atol=1e-12
        )


def test_batch_axis_by_chunks_needs_no_communication(x64):
    # Matrices distributed along their batch axis, e.g. one of each device, are
    # converted and multiplied on their own device: the results are distributed alike
    # and the devices don't communicate.
    rng = np.random.default_rng(0)
    A = _random(rng, (NDEV, 4, 3), False, np.float32)
    B = _random(rng, (NDEV, 4, 1), False)
    At = A.astype(np.float64).transpose(0, 2, 1)
    fns = [
        (lambda A, B: gram(A, dtype=jnp.float64, sharding_axis=0), At @ A),
        (lambda A, B: matmul(A, B, True, jnp.float64, 0), At @ B),
    ]
    A, B = to_distributed_array(A), to_distributed_array(B)
    for fn, ref in fns:
        fn = jax.jit(fn)
        out = fn(A, B)
        assert out.sharding.is_equivalent_to(get_distributed_sharding(), out.ndim)
        np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-12)
        hlo = fn.lower(A, B).compile().as_text()
        assert not re.search(r"\s(all-\w+|collective-\w+)\(", hlo)


def test_gram_and_matmul_double_dtype_without_x64():
    # Without x64 a double dtype is single precision, as everywhere in JAX. `matmul` then
    # multiplies A of single precision as it is, and the 5 rows needn't be a multiple of
    # the device count.
    rng = np.random.default_rng(0)
    with jax.enable_x64(False):
        for is_complex, dtype in ((False, jnp.float64), (True, jnp.complex128)):
            A = jnp.asarray(_random(rng, (5, 3), is_complex, np.float32))
            b = jnp.asarray(_random(rng, (5,), is_complex, np.float32))
            x = matmul(A, b, adjoint=True, dtype=dtype)
            ref = matmul(A, b, adjoint=True)
            assert x.dtype == ref.dtype == A.dtype
            np.testing.assert_array_equal(np.asarray(x), np.asarray(ref))

            A = jnp.tile(A, (NDEV, 1))
            x, ref = gram(A, dtype=dtype), gram(A)
            assert x.dtype == ref.dtype == A.dtype
            np.testing.assert_allclose(np.asarray(x), np.asarray(ref), rtol=1e-5)


def test_matmul_by_chunks_checks_shapes(x64):
    # The products by chunks raise for shapes that are not matrices and a vector, or
    # matrices of the same batch dimensions, with matching rows, which they would
    # otherwise accept with a wrong result: too many rows of B, summed over or not,
    # other batch dimensions of B than the ones of A, and a vector A. The Gram
    # matrices can't be distributed along the axis that isn't summed over, an axis
    # that A doesn't have is no sharding axis, and a vector has no Gram matrix.
    n = 4 * jax.device_count()
    A = jnp.ones((n, 2 * n), jnp.float32)
    cases = [
        (A, jnp.ones(2 * n), True, 0),
        (A, jnp.ones((3 * n, 3)), False, 1),
        (A, jnp.ones((2, 2 * n, 3)), False, 0),
        (A[None], jnp.ones((2, 2 * n, 3)), False, 1),
        (A[0], jnp.ones(n), True, 0),
    ]
    for M, B, adjoint, sharding_axis in cases:
        with pytest.raises(ValueError, match="Shapes"):
            matmul(M, B, adjoint, jnp.float64, sharding_axis)
    for adjoint in (False, True):
        with pytest.raises(ValueError, match="sharding_axis"):
            gram(A, adjoint, jnp.float64, sharding_axis=0 if adjoint else 1)
    with pytest.raises(ValueError, match="out of bounds"):
        gram(A, False, jnp.float64, sharding_axis=2)
    with pytest.raises(ValueError, match="out of bounds"):
        matmul(A, jnp.ones(2 * n), False, jnp.float64, sharding_axis=-3)
    for dtype in (None, jnp.float64):
        with pytest.raises(ValueError, match="matrices"):
            gram(A[0], dtype=dtype)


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
