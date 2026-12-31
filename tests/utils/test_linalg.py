import itertools
import re
import warnings
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from quantax.utils import (
    gram,
    matmul,
    cholesky_qr,
    to_distributed_array,
    get_distributed_sharding,
)
from quantax.utils import linalg as linalg_module

NDEV = jax.device_count()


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
            monkeypatch.setattr(linalg_module, "_CONVERTED_SIZE", chunk * n)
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


def test_gram_in_higher_precision_with_a_short_last_chunk(x64):
    # The entries of a device along the summed axis that are no multiple of 64, or of 1024
    # from 2^15 on, are cut into an aligned chunk and a short last one, here 70 = 64 + 6
    # and 2^15 + 8: the Gram matrices are still the ones of A converted as a whole.
    rng = np.random.default_rng(0)
    As = [_random(rng, (3, k * NDEV), True, np.float32) for k in (70, 2**15 + 8)]

    @jax.jit
    def grams(As):
        dtype = jnp.complex128
        return [T for A in As for T in (gram(A, True, dtype), gram(A.T, False, dtype))]

    out = grams([jnp.asarray(A) for A in As])
    As = [A.astype(np.complex128) for A in As]
    refs = [ref for A in As for ref in (A @ A.conj().T, A.T.conj().T @ A.T)]
    for T, ref in zip(out, refs):
        assert T.dtype == ref.dtype
        # the rounding errors of double precision, relative to the largest entry
        atol = 1e-13 * np.max(np.abs(ref))
        np.testing.assert_allclose(np.asarray(T), ref, rtol=0, atol=atol)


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


def test_gram_block_sizes():
    # Up to 8 rows of blocks of 256 or of a multiple of 64 above, with 512 instead of the
    # sizes in between, and the rest in the last row. Only traced.
    cases = ((255, 256), (2048, 256), (2049, 512), (4096, 512), (4097, 576))
    for (n, size), adjoint in itertools.product(cases, (False, True)):
        A = jax.ShapeDtypeStruct((n, 2) if adjoint else (2, n), jnp.float32)
        fn = lambda A: linalg_module._gram_blocks(A, adjoint, jnp.float32)
        blocks = jax.eval_shape(fn, A)
        nrows = -(-n // size)
        assert [len(row) for row in blocks] == list(range(nrows, 0, -1))
        assert all(row[0].shape == (size, size) for row in blocks[:-1])
        assert all(row[-1].shape[1] == n - (nrows - 1) * size for row in blocks)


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
def test_matmul_by_chunks(is_complex, x64, monkeypatch):
    # With the distributed axis of A, the products in the dtype of A can be summed by
    # chunks, and are the ones of numpy: for an A distributed over its rows, its columns or
    # its batch axis. A vector B is cut into chunks of 4 entries here, and a matrix or a
    # batch B of more than 2^15 rows into two chunks, which share some rows.
    monkeypatch.setattr(linalg_module, "_VECTOR_BYTES", 4 * (16 if is_complex else 8))
    rng = np.random.default_rng(0)
    small, size = 2 * NDEV, 10 * NDEV
    rows = -(-(2**15 + 1) // NDEV) * NDEV
    large = (2**15 + 1) * NDEV  # also cut on every device
    A = _random(rng, (size, size), is_complex)
    batch = _random(rng, (NDEV, size, size), is_complex)
    long, longer = (_random(rng, (small, n), is_complex) for n in (rows, large))
    vector = _random(rng, (size,), is_complex)
    cases = [
        *itertools.product([A], [vector], (False, True), (0, 1, -1)),
        *itertools.product([batch], [vector], (False, True), (0, 1, 2)),
        (long, _random(rng, (rows, 3), is_complex), False, 0),
        (long.T, _random(rng, (rows, 3), is_complex), True, 1),
        (longer, _random(rng, (large, 3), is_complex), False, 1),
        (longer.T, _random(rng, (large, 3), is_complex), True, 0),
        (
            np.stack([long[:2]] * NDEV),
            _random(rng, (NDEV, rows, 3), is_complex),
            False,
            0,
        ),
    ]

    @jax.jit
    def products(args):
        # the plain function, as the jitted one keeps its first trace
        return [
            matmul.__wrapped__(M, B, adjoint, None, axis)
            for (M, B), (*_, adjoint, axis) in zip(args, cases)
        ]

    out = products([(jnp.asarray(M), jnp.asarray(B)) for M, B, *_ in cases])
    for x, (M, B, adjoint, _) in zip(out, cases):
        ref = np.matmul(np.swapaxes(M.conj(), -1, -2) if adjoint else M, B)
        assert x.shape == ref.shape and x.dtype == ref.dtype
        np.testing.assert_allclose(np.asarray(x), ref, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("ndim", [1, 2])
def test_matmul_by_chunks_covers_every_entry_once(ndim):
    # The last two chunks share entries, which are not counted twice, for any size of a
    # vector and a matrix: the product of ones is the number of entries
    for size in (1, 1025, 2**15, 2**15 + 1, 40961, 50000, 2**17 - 3, 2**22 + 5):
        A, B = np.ones((1, size), np.float32), np.ones((size, 1)[:ndim], np.float32)
        x = linalg_module._product_by_chunks(jnp.asarray(A), jnp.asarray(B), False)
        assert x.item() == size


@pytest.mark.skipif(jax.default_backend() == "cpu", reason="CPU copies the chunks")
@pytest.mark.parametrize("columns", [(), (8,)])
def test_matmul_by_chunks_in_a_loop_holds_no_copy(columns, monkeypatch):
    # The products by chunks in a loop, as in the iterative solvers, don't hold the slices
    # of A, which are the same in every iteration
    n, m = 256, 2**16 + 8
    monkeypatch.setattr(linalg_module, "_VECTOR_BYTES", 5 * 2**13 * 4)

    def normal_product(A, B):
        AB = matmul.__wrapped__(A, B, sharding_axis=0)
        return matmul.__wrapped__(A, AB, adjoint=True)

    @jax.jit
    def loop(A, B):
        return jax.lax.fori_loop(0, 5, lambda _, B: normal_product(A, B), B)

    A = jax.ShapeDtypeStruct((n, m), jnp.float32)
    B = jax.ShapeDtypeStruct((m, *columns), jnp.float32)
    memory = loop.lower(A, B).compile().memory_analysis()
    assert memory.temp_size_in_bytes < 0.2 * 4 * n * m


def test_matmul_keeps_a_complex_slice_apart():
    # XLA would merge the slice of B with the product on a GPU, which it then doesn't
    # autotune. Real products read the slice in place.
    for dtype, barrier in [(jnp.complex64, True), (jnp.float32, False)]:
        A = jnp.ones((64, 1024), jnp.float32)
        B = jnp.ones((1088, 8), dtype)
        lowered = jax.jit(lambda A, B: matmul(A, B[:1024])).lower(A.astype(dtype), B)
        assert ("optimization_barrier" in lowered.as_text()) == barrier
        if barrier and jax.default_backend() != "cpu":
            assert "dynamic_slice_fusion" not in lowered.compile().as_text()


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
            monkeypatch.setattr(linalg_module, "_CONVERTED_SIZE", chunk * n)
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


@pytest.mark.skipif(jax.default_backend() == "cpu", reason="CPU copies the chunks")
def test_higher_precision_holds_no_chunk(x64, monkeypatch):
    # The products with a vector and the Gram matrix of a single block convert the entries
    # of A as they read them: no chunk of A is held, converted or not. Only compiled, for
    # A cut into 4 chunks per device.
    n, m = 256 * NDEV, 2**16 * NDEV
    chunk_entries = n * m // (4 * NDEV)
    monkeypatch.setattr(linalg_module, "_CONVERTED_SIZE", chunk_entries)
    A = jax.ShapeDtypeStruct((n, m), jnp.float32)
    X = jax.ShapeDtypeStruct((4 * chunk_entries // 32 * NDEV, 32), jnp.float32)
    y, b = (jax.ShapeDtypeStruct((k,), jnp.float64) for k in (n, m))
    # the plain functions, as the jitted ones keep their first trace
    fns = [
        lambda A, X, y, b: matmul.__wrapped__(A, y, True, jnp.float64, 1),
        lambda A, X, y, b: matmul.__wrapped__(A, y, True, jnp.float64, 0),
        lambda A, X, y, b: matmul.__wrapped__(A, b, False, jnp.float64, 0),
        lambda A, X, y, b: gram.__wrapped__(X, False, jnp.float64),
    ]
    for fn in fns:
        memory = jax.jit(fn).lower(A, X, y, b).compile().memory_analysis()
        assert memory.temp_size_in_bytes < 0.2 * 4 * chunk_entries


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
            monkeypatch.setattr(linalg_module, "_CONVERTED_SIZE", chunk_size)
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


def _orthonormality(Q):
    Q = np.asarray(Q)
    return np.linalg.norm(Q.conj().T @ Q - np.eye(Q.shape[1]))


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_cholesky_qr(dtype):
    # The unique decomposition with a positive diagonal of R, in the dtype of X, with x64
    # disabled and without a warning about it, also for a number of rows that is no
    # multiple of the device count.
    is_complex = np.iscomplexobj(dtype(0))
    X = _random(np.random.default_rng(0), (12 * NDEV + 1, 5), is_complex, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Q, R = cholesky_qr(jnp.asarray(X))
    assert Q.dtype == R.dtype == dtype
    Q_ref, R_ref = np.linalg.qr(X.astype(np.complex128))
    phase = np.diag(R_ref) / np.abs(np.diag(R_ref))
    np.testing.assert_allclose(np.asarray(Q), Q_ref * phase, atol=1e-6)
    np.testing.assert_allclose(np.asarray(R), R_ref / phase[:, None], atol=1e-5)
    np.testing.assert_array_equal(np.asarray(R), np.triu(np.asarray(R)))


def test_cholesky_qr_of_ill_conditioned_columns(x64):
    # The documented loss of the orthonormality, and its recovery by a second decomposition
    rng = np.random.default_rng(0)
    U, W = (np.linalg.qr(rng.normal(size=(n, 8)))[0] for n in (40 * NDEV, 8))
    for cond in (1e2, 1e5):
        X = (U * np.geomspace(1, 1 / cond, 8)) @ W
        Q, R = cholesky_qr(jnp.asarray(X))
        assert _orthonormality(Q) < 2e-14 * 8 * cond**2
        Q, R2 = cholesky_qr(Q)
        assert _orthonormality(Q) < 1e-11
        np.testing.assert_allclose(np.asarray(Q) @ np.asarray(R2 @ R), X, atol=1e-13)


def test_cholesky_qr_of_dependent_columns():
    # The direction without a component of X, up to the squared rounding errors given as
    # the shift, has a short column in Q, and Q R is still X. X = 0 and a single column
    # work as well.
    X = np.random.default_rng(0).normal(size=(12 * NDEV, 5)).astype(np.float32)
    X[:, 4] = X[:, 0] + X[:, 1]
    shift = (30 * np.finfo(np.float32).eps * np.linalg.norm(X)) ** 2
    Q, R = map(np.asarray, cholesky_qr(jnp.asarray(X), shift))
    np.testing.assert_allclose(Q @ R, X, atol=1e-5)
    assert _orthonormality(Q[:, :4]) < 1e-5
    assert np.linalg.norm(Q[:, 4]) < 0.2

    Q, R = map(np.asarray, cholesky_qr(jnp.zeros((12, 5))))
    assert not Q.any() and np.isfinite(R).all()
    Q, R = map(np.asarray, cholesky_qr(jnp.full((4, 1), -2.0)))
    np.testing.assert_allclose(Q, np.full((4, 1), -0.5), rtol=1e-6)
    np.testing.assert_allclose(R, [[4.0]], rtol=1e-6)
    with pytest.raises(ValueError, match="matrices"):
        cholesky_qr(jnp.ones(4))
    # X can't be distributed over its columns
    with pytest.raises(ValueError, match="sharding_axis"):
        cholesky_qr(jnp.ones((4, 4)), sharding_axis=-1)


def test_cholesky_qr_of_batches():
    # The decompositions of a batch are the ones of its matrices, with one shift for all
    # of them or one for each: here only the first matrix has dependent columns, X = 0
    # among the others
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 3, 20, 4)).astype(np.float32)
    X[0, 0, :, 3] = X[0, 0, :, 0]
    X[1, 2] = 0
    shifts = np.zeros((2, 3))
    shifts[0, 0] = (30 * np.finfo(np.float32).eps * np.linalg.norm(X[0, 0])) ** 2
    for shift in (shifts, 1e-6):
        Q, R = map(np.asarray, cholesky_qr(jnp.asarray(X), shift))
        assert Q.shape == X.shape and R.shape == (2, 3, 4, 4)
        for i in np.ndindex(2, 3):
            shift_i = np.broadcast_to(shift, (2, 3))[i]
            Q_ref, R_ref = cholesky_qr(jnp.asarray(X[i]), shift_i)
            np.testing.assert_allclose(Q[i] @ R[i], X[i], atol=1e-5)
            np.testing.assert_allclose(Q[i][:, :3], np.asarray(Q_ref)[:, :3], atol=1e-5)
            np.testing.assert_allclose(R[i][:3], np.asarray(R_ref)[:3], atol=1e-5)
        assert np.linalg.norm(Q[0, 0][:, 3]) < 0.2


@pytest.mark.parametrize("sharding_axis", [0, -3, None])
def test_cholesky_qr_of_a_distributed_batch(sharding_axis):
    # With their batch axis given, the matrices are decomposed on their own devices without
    # communication. The result is the same without it.
    X = np.random.default_rng(0).normal(size=(2 * NDEV, 7, 3)).astype(np.float32)
    X = to_distributed_array(X)
    Q, R = cholesky_qr(X, sharding_axis=sharding_axis)
    np.testing.assert_allclose(np.asarray(Q) @ np.asarray(R), np.asarray(X), atol=1e-5)
    assert all(_orthonormality(q) < 1e-5 for q in np.asarray(Q))
    if sharding_axis is not None:
        assert Q.sharding.is_equivalent_to(X.sharding, 3)
        hlo = cholesky_qr.lower(X, sharding_axis=sharding_axis).compile().as_text()
        assert not re.search(r"\s(all-\w+|collective-\w+)\(", hlo)


@pytest.mark.skipif(NDEV == 1, reason="needs several devices")
def test_cholesky_qr_of_distributed_rows():
    # Q is distributed like X, and only the Gram matrix is communicated
    X = np.random.default_rng(0).normal(size=(20 * NDEV, 3)).astype(np.float32)
    X = to_distributed_array(X)
    Q, _ = cholesky_qr(X)
    assert Q.sharding.is_equivalent_to(X.sharding, 2)
    hlo = cholesky_qr.lower(X).compile().as_text()
    assert not re.search(r"\s(all-gather|all-to-all|collective-\w+)\(", hlo)
    assert set(re.findall(r"= (\S+?)(?:\{\S*)? all-reduce\(", hlo)) == {"f64[3,3]"}
