"""
Characterization tests for the solvers in quantax/optimizer/solver.py.
"""

import re
import sys
import types
import warnings
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import pytest
from quantax.sites import Chain
from quantax.state import Variational
from quantax.nn import Sequential
from quantax.optimizer import (
    lsmr,
    lsqr,
    block_lsqr,
    block_lsmr,
    minnorm_shift_eig,
    lstsq_shift_eig,
    auto_shift_eig,
    minnorm_pinv_eig,
    lstsq_pinv_eig,
    auto_pinv_eig,
    block_pinv_eig,
    pinvh_solve,
    sgd_solver,
    Solver,
    SOLVER_TYPE,
)
from quantax.optimizer import solver as solver_module
from quantax.optimizer.solver import (
    _jaxmg_grid,
    _pad_above_spectrum,
    _golub_kahan,
    _block_golub_kahan,
)
from quantax.utils import linalg as linalg_module, to_distributed_array

from _dtype import use_dtype
from _jaxlib import needs_new_jaxlib_memory


def _problem(n, m, dtype, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, m))
    b = rng.standard_normal(n)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        A = A + 1j * rng.standard_normal((n, m))
        b = b + 1j * rng.standard_normal(n)
    return jnp.asarray(A, dtype), jnp.asarray(b, dtype)


def _spread_problem(n, m, dtype, cond=10**1.5, seed=1):
    """
    A with singular values from 1 to 1 / cond, by default so that the eigenvalues of
    A^† A and A A^† span the regularization cutoffs below, and a generic b.
    """
    rng = np.random.default_rng(seed)

    def G(*shape):
        x = rng.standard_normal(shape)
        if jnp.issubdtype(dtype, jnp.complexfloating):
            x = x + 1j * rng.standard_normal(shape)
        return x

    U, _ = np.linalg.qr(G(n, n))
    V, _ = np.linalg.qr(G(m, m))
    k = min(n, m)
    A = (U[:, :k] * np.logspace(0, -np.log10(cond), k)) @ V[:, :k].conj().T
    return jnp.asarray(A, dtype), jnp.asarray(G(n), dtype)


def _to64(A, b):
    A = np.asarray(A).astype(np.complex128 if np.iscomplexobj(A) else np.float64)
    return A, np.asarray(b).astype(A.dtype)


def _ref_shift_eig(A, b, rshift, ashift):
    """
    The shifted normal equations, x = (A^† A + eps)^-1 A^† b (SR) for tall A and
    x = A^† (A A^† + eps)^-1 b (MinSR) for wide A, with
    eps = Tr(A^† A) * rshift / sqrt(min(n, m)) + ashift.
    """
    A, b = _to64(A, b)
    n, m = A.shape
    eps = rshift * np.sum(np.abs(A) ** 2) / np.sqrt(min(n, m)) + ashift
    if n < m:
        return A.conj().T @ np.linalg.solve(A @ A.conj().T + eps * np.eye(n), b)
    return np.linalg.solve(A.conj().T @ A + eps * np.eye(m), A.conj().T @ b)


def _ref_minnorm(A, b, rshift):
    """The solution of `_ref_shift_eig` for a wide A, from A A^†"""
    A, b = _to64(A, b)
    T = A @ A.conj().T
    eps = rshift * np.trace(T).real / np.sqrt(len(T))
    return A.conj().T @ np.linalg.solve(T + eps * np.eye(len(T)), b)


def _ref_snr_sum(rho, tol_snr):
    """Sum over the sample axis 0, damping the components of low signal-to-noise."""
    x = rho.sum(axis=0)
    mean = x / rho.shape[0]
    noise = np.sqrt(np.mean(np.abs(rho - mean) ** 2, axis=0) / rho.shape[0])
    if tol_snr > 0:
        x = x / (1 + (tol_snr * noise / np.abs(mean)) ** 6)
    return x


def _ref_pinv_eig(A, b, rtol, atol=0.0, tol_snr=0.0):
    """
    The pseudo-inverse solution from the eigendecomposition of A A^† (MinSR, wide A)
    or A^† A (SR, tall A), with the eigenvalues lambda smoothly truncated as
    1 / (lambda (1 + ((rtol max|lambda| + atol) / |lambda|)^6)).
    """
    A, b = _to64(A, b)
    n, m = A.shape
    vals, U = np.linalg.eigh(A @ A.conj().T if n < m else A.conj().T @ A)
    cut = rtol * np.max(np.abs(vals)) + atol
    inv = 1 / (vals * (1 + (cut / np.abs(vals)) ** 6))
    if n < m:  # per-sample contributions conj(U_ts) b_t to U^† b
        rho = _ref_snr_sum(U.conj() * b[:, None], tol_snr)
        return A.conj().T @ U @ (inv * rho)
    # per-sample contributions to U^† A^† b
    rho = _ref_snr_sum((A @ U).conj() * b[:, None], tol_snr)
    return U @ (inv * rho)


def _rel_err(x, x_ref):
    return np.linalg.norm(np.asarray(x) - x_ref) / np.linalg.norm(x_ref)


def _lsqr_residuals(A, b, x, eps):
    """
    The residual |A^† b - (A^† A + eps) x| of the shifted normal equation solved by
    lsqr, and the function f = |A x - b|^2 + eps |x|^2 minimized by it.
    """
    A, b = _to64(A, b)
    x = np.asarray(x).astype(A.dtype)
    r = b - A @ x
    f = np.linalg.norm(r) ** 2 + eps * np.linalg.norm(x) ** 2
    return np.linalg.norm(A.conj().T @ r - eps * x), f


def _lsmr_stopping_ratio(A, b, x):
    """
    The LSMR stopping criterion at x: |A^† r| / (|A| |r|) for the least-square
    problem of tall A without an exact solution, and |r| / (|A| |x| + |b|) for the
    consistent problem of wide A, with r = A x - b. The Frobenius norm |A| bounds
    the estimate of |A| in LSMR from above.
    """
    A, b = _to64(A, b)
    x = np.asarray(x).astype(A.dtype)
    r = A @ x - b
    norm_A = np.linalg.norm(A)
    if A.shape[0] > A.shape[1]:
        return np.linalg.norm(A.conj().T @ r) / (norm_A * np.linalg.norm(r))
    return np.linalg.norm(r) / (norm_A * np.linalg.norm(x) + np.linalg.norm(b))


# ====================================================================
# Iterative solvers
# ====================================================================


@pytest.mark.parametrize(
    "make,solver_type,dtype",
    [
        (lambda: lsqr(), SOLVER_TYPE.iterative, None),
        (lambda: lsqr(dtype=jnp.float64), SOLVER_TYPE.iterative, jnp.float64),
        (lambda: lsmr(), SOLVER_TYPE.iterative, None),
        (lambda: block_lsqr(), SOLVER_TYPE.iterative, None),
        (lambda: block_lsmr(), SOLVER_TYPE.iterative, None),
        (lambda: minnorm_shift_eig(), SOLVER_TYPE.minnorm, None),
        (lambda: lstsq_shift_eig(), SOLVER_TYPE.lstsq, None),
        (lambda: auto_shift_eig(dtype=jnp.float32), SOLVER_TYPE.auto, jnp.float32),
        (lambda: minnorm_pinv_eig(), SOLVER_TYPE.minnorm, None),
        (lambda: lstsq_pinv_eig(), SOLVER_TYPE.lstsq, None),
        (lambda: auto_pinv_eig(), SOLVER_TYPE.auto, None),
        (lambda: pinvh_solve(), SOLVER_TYPE.unspecified, None),
        # stored as given, also a complex dtype
        (
            lambda: pinvh_solve(dtype=jnp.complex64),
            SOLVER_TYPE.unspecified,
            jnp.complex64,
        ),
        (lambda: sgd_solver(), SOLVER_TYPE.unspecified, None),
    ],
)
def test_solvers_state_their_type_and_dtype(make, solver_type, dtype):
    solver = make()
    assert isinstance(solver, Solver)
    assert solver.solver_type == solver_type
    assert solver.dtype == (None if dtype is None else jnp.dtype(dtype))


def test_solver_subclass_defines_call():
    # a subclass solves the equation in __call__; the defaults assume nothing
    # about it
    class Transpose(Solver):
        def __call__(self, A, b):
            return A.T @ b

    solver = Transpose()
    assert solver.solver_type == SOLVER_TYPE.unspecified and solver.dtype is None
    A, b = jnp.arange(6.0).reshape(3, 2), jnp.ones(3)
    np.testing.assert_array_equal(np.asarray(solver(A, b)), [6.0, 9.0])
    with pytest.raises(NotImplementedError):
        Solver()(A, b)


@pytest.mark.parametrize(
    "dtype", [jnp.float32, jnp.float64, jnp.complex64, jnp.complex128]
)
def test_iterative_solvers_keep_input_dtype_under_x64(dtype, x64):
    # By default the solvers iterate in the input dtype, also in single precision
    # under global x64, return it and leave x64 enabled. They converge to the exact
    # solution within the precision of the dtype, for tall and wide A: LSQR and the block
    # solvers to the solution of the shifted normal equations, which is the one of SR
    # (tall) and of MinSR (wide), LSMR to the unshifted least-square (tall) and min-norm
    # (wide) solutions.
    single = jnp.finfo(dtype).bits == 32
    tol, rtol = (1e-5, 1e-6) if single else (1e-8, 1e-12)
    tall, wide = _problem(40, 10, dtype), _problem(10, 40, dtype)
    rshift, ashift = 1e-2, 1e-1
    solve_lsqr = lsqr(rshift=rshift, ashift=ashift, rtol=rtol, maxiter=2000)
    solve_lsmr = lsmr(rtol=rtol, maxiter=2000)
    block_kwargs = dict(rshift=rshift, ashift=ashift, rtol=rtol, block_size=4)
    cases = [
        (solver, problem, _ref_shift_eig(*problem, rshift, ashift))
        for solver in (block_lsqr(**block_kwargs), block_lsmr(**block_kwargs))
        for problem in (tall, wide)
    ]
    cases += [
        (solve_lsqr, tall, _ref_shift_eig(*tall, rshift, ashift)),
        (solve_lsqr, wide, _ref_shift_eig(*wide, rshift, ashift)),
        (solve_lsmr, tall, np.linalg.lstsq(*_to64(*tall))[0]),
        (solve_lsmr, wide, np.linalg.lstsq(*_to64(*wide))[0]),
    ]
    for solver, (A, b), x_ref in cases:
        x = solver(A, b)
        assert x.dtype == dtype
        assert _rel_err(x, x_ref) < tol
    assert jnp.zeros(()).dtype == jnp.float64


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_iterative_solvers_default_stopping(dtype):
    # The production setting: single precision, x64 disabled and the default
    # tolerances. The iterations must run until the documented criteria are met, for
    # tall and wide A: the residual of the shifted normal equation of LSQR at most
    # rtol sqrt(eps f) with rtol = 0.1 and eps from rshift = 1e-5, and rtol / sqrt(n)
    # with rtol = 0.01 of LSMR, with n the number of rows (samples). LSQR stops on an
    # estimate of the residual, which is exact within 10% in single precision for the
    # tall A. For the wide A it runs until the Krylov space is exhausted.
    tall, wide = _problem(40, 10, dtype), _problem(10, 40, dtype)
    default_lsqr, default_lsmr = lsqr(), lsmr()
    for A, b in (tall, wide):
        x = default_lsqr(A, b)
        assert x.dtype == dtype
        eps = 1e-5 * np.linalg.norm(A) ** 2 / np.sqrt(10)
        g, f = _lsqr_residuals(A, b, x, eps)
        assert g < 0.11 * np.sqrt(eps * f)
        x = default_lsmr(A, b)
        assert x.dtype == dtype
        assert _lsmr_stopping_ratio(A, b, x) < 0.01 / np.sqrt(A.shape[0])
    assert jnp.zeros(()).dtype == jnp.float32


@pytest.mark.parametrize("shape", [(40, 100), (100, 40)])
def test_lsqr_stops_at_the_tolerance(shape, x64):
    # LSQR stops at the first iteration whose residual g of the shifted normal equation
    # is at most max(rtol sqrt(eps f), atol). The minimized function f then exceeds its
    # minimum by at most rtol^2 f, or atol^2 / eps.
    A, b = _spread_problem(*shape, jnp.float64, cond=1e2)
    eps = 1e-3
    solve = jax.jit(_golub_kahan, static_argnames="maxiter")
    run = lambda rtol, atol, maxiter: solve(A, b, rtol, atol, maxiter, jnp.asarray(eps))
    f_min = _lsqr_residuals(A, b, _ref_shift_eig(A, b, 0.0, eps), eps)[1]
    g0, f0 = _lsqr_residuals(A, b, np.zeros(shape[1]), eps)

    # the last case has two equal tolerances
    cases = [(0.1, 0), (0, 0.01), (0.1, 0.1 * np.sqrt(eps * f_min) / g0)]
    for rtol, atol in cases:

        def tol(f):
            return max(rtol * np.sqrt(eps * f), atol * g0)

        x, k = run(rtol, atol * g0, 500)
        g, f = _lsqr_residuals(A, b, x, eps)
        assert g <= tol(f) and f - f_min <= tol(f) ** 2 / eps
        x_prev, _ = run(0.0, 0.0, int(k) - 1)
        g, f = _lsqr_residuals(A, b, x_prev, eps)
        assert g > tol(f)
        # the solver passes the tolerances
        x_solver = lsqr(rshift=0.0, ashift=eps, rtol=rtol, atol=atol * g0)(A, b)
        assert _rel_err(x_solver, np.asarray(x)) < 1e-10

    # x = 0 is returned if it is already within the tolerance
    assert run(0.0, 1.1 * g0, 500)[1] == 0
    assert run(1.1 * g0 / np.sqrt(eps * f0), 0.0, 500)[1] == 0


@pytest.mark.parametrize("shape", [(40, 100), (100, 40)])
def test_lsmr_stops_at_the_tolerance(shape, x64):
    # LSMR stops at the first iteration k with |A^† r| <= atol + rtol |A| |r| or
    # |r| <= atol + rtol (|A| |x| + |b|), r = b - A x, with rtol and atol of the solver
    # divided by the square root of the number of rows. The first one ends the iteration
    # for tall A and the second one for wide A. The references are the iterates of exact
    # arithmetic, which minimize |A^† r| in the Krylov space, and |A| is the norm of A on
    # this space.
    A, b = _spread_problem(*shape, jnp.float64, cond=10)
    A = 30 * A
    A64, b64 = _to64(A, b)
    norm = np.linalg.norm
    c = A64.T @ b64
    V = c[:, None] / norm(c)
    refs = []  # x, |A^† r|, |A| |r|, |r|, |A| |x| + |b| of every iteration
    for _ in range(20):
        AV = A64 @ V
        x = V @ np.linalg.lstsq(A64.T @ AV, c)[0]
        r = b64 - A64 @ x
        scale = norm(AV) * norm(r), norm(AV) * norm(x) + norm(b64)
        refs.append((x, norm(A64.T @ r), scale[0], norm(r), scale[1]))
        v = A64.T @ AV[:, -1]
        for _ in range(2):
            v -= V @ (V.T @ v)
        V = np.column_stack([V, v / norm(v)])

    solve = jax.jit(_golub_kahan, static_argnames="maxiter")
    for rtol, atol in [(0.02, 0.0), (0.0, 2.0), (0.02, 0.5)]:
        stops = [
            g <= atol + rtol * g_scale or r <= atol + rtol * r_scale
            for _, g, g_scale, r, r_scale in refs
        ]
        k_ref = stops.index(True) + 1
        x, k = solve(A, b, rtol, atol, 500)
        assert k == k_ref > 3
        assert _rel_err(x, refs[k_ref - 1][0]) < 1e-8
    sqrt_n = np.sqrt(shape[0])
    x = lsmr(rtol=rtol * sqrt_n, atol=atol * sqrt_n)(A, b)
    assert _rel_err(x, refs[k_ref - 1][0]) < 1e-8


@pytest.mark.parametrize("shift", [None, 1e-3])
def test_iterative_solvers_take_at_most_min_dim_iterations(shift):
    # the Krylov space is exhausted after as many iterations as the smaller dimension
    # of A, which bounds the number of stored vectors as well
    A, b = _problem(12, 20, jnp.float32)
    shift = None if shift is None else jnp.asarray(shift, A.dtype)
    assert _golub_kahan(A, b, 0.0, 0.0, 500, shift)[1] <= 12


def _ref_krylov(A, b, k, rshift=None):
    """
    The solution after k iterations in exact arithmetic, from a fully orthogonalized
    basis of the Krylov space of A^† A and A^† b. It minimizes over this space
    |A^† (b - A x)| for LSMR, and |A x - b|^2 + eps |x|^2 for LSQR, with eps from rshift
    as above.
    """
    A, b = _to64(A, b)
    c = A.conj().T @ b
    V = c[:, None] / np.linalg.norm(c)
    for _ in range(k - 1):
        v = A.conj().T @ (A @ V[:, -1])
        for _ in range(2):
            v = v - V @ (V.conj().T @ v)
        V = np.column_stack([V, v / np.linalg.norm(v)])
    AV = A @ V
    if rshift is None:
        return V @ np.linalg.lstsq(A.conj().T @ AV, c)[0]
    eps = rshift * np.sum(np.abs(A) ** 2) / np.sqrt(min(A.shape))
    return V @ np.linalg.solve(AV.conj().T @ AV + eps * np.eye(k), V.conj().T @ c)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_iterative_solvers_follow_exact_arithmetic(dtype):
    # The orthogonalization lets LSQR and LSMR in single precision reproduce the
    # iterates of exact arithmetic on an ill-conditioned A, wide and tall, within 1e-3
    # (at most 1e-4 for 20 seeds). Without it the error is above 0.7. They stop at
    # maxiter, as the tolerances are 0.
    k, rshift = 40, 1e-5
    solve_lsqr = lsqr(rshift, rtol=0.0, maxiter=k)
    solve_lsmr = lsmr(rtol=0.0, maxiter=k)
    for shape in ((60, 100), (100, 60)):
        A, b = _spread_problem(*shape, dtype, cond=1e3)
        assert _rel_err(solve_lsqr(A, b), _ref_krylov(A, b, k, rshift)) < 1e-3
        assert _rel_err(solve_lsmr(A, b), _ref_krylov(A, b, k)) < 1e-3


@pytest.mark.parametrize("shape", [(100, 300), (300, 100)])
def test_iterative_solvers_never_increase_the_residual(shape):
    # In single precision, the rounding errors of a very ill-conditioned A end the
    # convergence before a tight tolerance is reached. LSMR, and LSQR with a small
    # shift eps, then stop at about the smallest residual, which includes sqrt(eps) x.
    # If they went on, the solution would diverge.
    A, b = _spread_problem(*shape, jnp.float32, cond=1e5)
    A64, b64 = _to64(A, b)
    solve = jax.jit(
        partial(_golub_kahan, rtol=0.0, atol=0.0), static_argnames="maxiter"
    )
    for eps in (None, 1e-8):

        def residual(x):
            x = np.asarray(x)
            damped = np.sqrt(eps or 0.0) * np.linalg.norm(x)
            return np.hypot(np.linalg.norm(A64 @ x - b64), damped)

        shift = None if eps is None else jnp.asarray(eps, A.dtype)
        x, k = solve(A, b, maxiter=500, shift=shift)
        assert 20 < k < 100
        assert residual(x) < 1.02 * min(residual(lsmr()(A, b)), residual(x * 0))
        # The last step, which increased the residual, is rejected. Another maxiter is
        # another program, which only on CPU has the same rounding errors.
        if jax.default_backend() == "cpu":
            x_prev, _ = solve(A, b, maxiter=int(k) - 1, shift=shift)
            assert residual(x) < 1.002 * residual(x_prev)


@pytest.mark.parametrize(
    "solver",
    [
        lsmr(rtol=0.0),
        lsmr(),
        lsqr(rshift=0.0, rtol=0.0),
        lsqr(rshift=1e-7, rtol=0.0),
        lsqr(rshift=1e-7),
        block_lsqr(rshift=1e-7),
        block_lsmr(rshift=1e-7),
        block_lsqr(rshift=1e-7, rtol=0.0, block_size=5),
        block_lsmr(rshift=1e-7, rtol=0.0, block_size=5),
    ],
)
def test_iterative_solvers_trivial_problems(solver):
    # A vanishing b, A or A^† b gives x = 0, and an exact solution after one iteration
    # stays exact without a tolerance, all without dividing by zero.
    n, m = 12, 20
    A, b = _problem(n, m, jnp.float32)
    x = np.arange(1.0, n + 1, dtype=np.float32)
    # the last sample doesn't depend on the parameters
    unreachable = A.at[-1].set(0), jnp.zeros(n).at[-1].set(1)
    for (M, y), x_ref in [
        ((A, 0 * b), np.zeros(m)),
        ((0 * A, b), np.zeros(m)),
        (unreachable, np.zeros(m)),
        ((jnp.eye(n, m), jnp.asarray(x)), np.pad(x, (0, m - n))),
    ]:
        np.testing.assert_allclose(
            np.asarray(solver(M, y)), x_ref, rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize("solver", [lsmr(rtol=1e-5), lsqr(rshift=1e-8, rtol=1e-2)])
def test_iterative_solvers_with_many_columns(solver, monkeypatch):
    # If x is larger than the cache, A x is summed over chunks of 1024 columns here, the
    # last two of which share columns, with large entries on both sides of the boundary.
    # The devices holding the rows of A don't reshard them.
    monkeypatch.setattr(linalg_module, "_VECTOR_BYTES", 2**12)
    linalg_module.matmul.clear_cache()
    n, m = 4 * jax.device_count(), 2**12 + 3
    A = np.random.default_rng(0).standard_normal((n, m), dtype=np.float32)
    A[:, -4:] *= 300
    b = np.arange(1.0, n + 1, dtype=np.float32)
    x_ref = A.T @ np.linalg.solve(np.float64(A) @ A.T, b)
    A, b = to_distributed_array(A), to_distributed_array(b)
    error = np.linalg.norm(np.asarray(solver(A, b)) - x_ref)
    assert error < 1e-3 * np.linalg.norm(x_ref)
    hlo = type(solver).__call__.lower(solver, A, b).compile().as_text()
    assert not re.search(r"\s(all-to-all|all-gather|collective-permute)", hlo)


def _ref_block_krylov(A, b, eps, s, k):
    """
    The solutions of block_lsqr and block_lsmr after k iterations with blocks of s vectors
    in exact arithmetic: the minimum of |A x - b|^2 + eps |x|^2, and of its gradient, over
    the block Krylov space of A^† A and A^† [b, random vectors].
    """
    dtype = b.dtype
    random = jax.random.normal(jax.random.key(0), (b.size, s - 1), dtype)
    A, b = _to64(A, b)
    S = A.conj().T @ A + eps * np.eye(A.shape[1])
    V = np.zeros((A.shape[1], 0))
    block = A.conj().T @ np.column_stack([b, np.asarray(random)])
    for _ in range(k):
        for _ in range(2):
            block = np.linalg.qr(block - V @ (V.conj().T @ block))[0]
        V = np.column_stack([V, block])
        block = S @ block
    c = A.conj().T @ b
    x_lsqr = V @ np.linalg.solve(V.conj().T @ S @ V, V.conj().T @ c)
    return x_lsqr, V @ np.linalg.lstsq(S @ V, c)[0]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
@pytest.mark.parametrize("shape", [(96, 301), (301, 96)])
def test_block_solvers_follow_exact_arithmetic(shape, dtype):
    # In single precision, the block solvers reproduce the solutions of exact arithmetic
    # on an ill-conditioned A within 1e-3. Without the orthogonalization of the
    # parameter-space vectors, the error for the wide A is above ERR.
    A, b = _spread_problem(*shape, dtype, cond=1e3)
    rshift, s, k = 1e-5, 8, 7
    eps = rshift * np.linalg.norm(A) ** 2 / np.sqrt(96)
    refs = _ref_block_krylov(A, b, eps, s, k)
    for make, x_ref in zip([block_lsqr, block_lsmr], refs):
        x = make(rshift, rtol=0.0, block_size=s, maxiter=k)(A, b)
        assert x.dtype == dtype
        assert _rel_err(x, x_ref) < 1e-3


def test_block_solvers_stop_at_the_tolerance():
    # They stop at the first iteration whose gradient g is at most
    # max(rtol sqrt(eps f), atol), with f the smallest value of the minimized function in
    # the block Krylov space, which is the one of block_lsqr. The function then exceeds
    # its minimum by at most rtol^2 f, or atol^2 / eps.
    A, b = _spread_problem(96, 301, jnp.float32, cond=1e3)
    eps, s = 1e-5 * np.linalg.norm(A) ** 2 / np.sqrt(96), 8
    f_min = _lsqr_residuals(A, b, _ref_shift_eig(A, b, 0.0, eps), eps)[1]
    g0, f0 = _lsqr_residuals(A, b, np.zeros(301), eps)
    refs = [(np.zeros(301),) * 2]
    refs += [_ref_block_krylov(A, b, eps, s, k) for k in range(1, 13)]
    g_lsqr, f_lsqr = np.transpose([_lsqr_residuals(A, b, x, eps) for x, _ in refs])
    g_lsmr, _ = np.transpose([_lsqr_residuals(A, b, x, eps) for _, x in refs])

    solve = jax.jit(_block_golub_kahan, static_argnums=(6, 7, 8))
    trace = jnp.sum(A**2)
    stops = []
    for rtol, atol in [(r, 0.0) for r in np.geomspace(0.03, 30, 11)] + [
        (0.0, g0 / 1e3)
    ]:
        for min_gradient, g_ref in [(False, g_lsqr), (True, g_lsmr)]:
            with jax.enable_x64(True):
                args = A, b, trace, jnp.asarray(eps), rtol, atol
                x, k = solve(*args, s, 50, min_gradient)
            tol = np.maximum(rtol * np.sqrt(eps * f_lsqr), atol)
            assert int(k) == np.argmax(g_ref <= tol)
            g, f = _lsqr_residuals(A, b, x, eps)
            assert g < 1.01 * tol[k] and f - f_min < 1.01 * tol[k] ** 2 / eps
            stops.append(int(k))
    # LSMR never stops later, and x = 0 is returned if it is within the tolerance
    assert np.all(np.diff(np.reshape(stops, (-1, 2))) <= 0)
    assert len(set(stops)) > 5
    assert not np.any(np.asarray(block_lsqr(1e-5, atol=1.1 * g0)(A, b)))


@pytest.mark.parametrize("shape", [(12, 20), (20, 12), (40, 45)])
def test_block_solvers_exhaust_the_space(shape):
    # The iteration ends when the blocks span the whole space, also if the block size
    # exceeds or doesn't divide the smaller dimension of A
    A, b = _spread_problem(*shape, jnp.float32)
    x_ref = _ref_shift_eig(A, b, 1e-5, 0.0)
    for make in (block_lsqr, block_lsmr):
        for s, kmax in [(32, -(-min(shape) // 32)), (7, -(-min(shape) // 7))]:
            x, k = jax.jit(make(1e-5, rtol=0.0, block_size=s)._solve)(A, b)
            assert int(k) == kmax
            assert _rel_err(x, x_ref) < 1e-3


def test_block_solvers_with_many_columns():
    # more columns than 2^15, which are not a multiple of 1024: A V is summed by chunks
    A, b = _problem(40, 2**15 + 9, jnp.float32)
    for make in (block_lsqr, block_lsmr):
        x = make(rtol=1e-3, block_size=8)(A, b)
        assert _rel_err(x, _ref_minnorm(A, b, 1e-5)) < 1e-5


@pytest.mark.skipif(jax.device_count() == 1, reason="needs several devices")
def test_block_solvers_distribute_the_parameter_space():
    # A^† U is only summed over the devices for the part of the parameters held by each
    # of them, for any number of parameters
    n, m = 8 * jax.device_count(), 1001
    A, b = _problem(n, m, jnp.float32)
    A, b = to_distributed_array(A), to_distributed_array(b)
    solver = block_lsqr(block_size=4)
    assert _rel_err(solver(A, b), _ref_shift_eig(A, b, 1e-5, 0.0)) < 1e-2
    hlo = block_lsqr.__call__.lower(solver, A, b).compile().as_text()
    assert " reduce-scatter(" in hlo or " reduce-scatter-start(" in hlo
    sizes = re.findall(r"= \w+\[(\d+),\d+\]\S* all-reduce(?:-start)?\(", hlo)
    assert max(map(int, sizes)) < m


@pytest.mark.parametrize(
    "min_gradient,dtype", [(True, jnp.float32), (False, jnp.complex64)]
)
def test_block_solvers_skip_the_unfilled_blocks(min_gradient, dtype, monkeypatch):
    # From a size per device on, the stored blocks are projected out only up to the
    # filled ones, read up to the next eighth of maxiter. Neither the solution nor the
    # number of iterations depends on it, for a solve that stops early or takes all the
    # iterations, and on several devices, where the blocks stay distributed.
    n, m, s, maxiter = 96 + (-96) % jax.device_count(), 301, 8, 8
    A, b = _spread_problem(n, m, dtype, cond=1e3)
    A, b = to_distributed_array(A), to_distributed_array(b)
    trace = jnp.sum(jnp.abs(A) ** 2)
    eps = 1e-5 * trace / np.sqrt(n)
    rtols = 0.0, 10.0, 30.0
    # for both stored bases, only the larger one of the parameters, and none
    min_sizes = 0, n * maxiter * s // jax.device_count() + 1, 2**62
    results = []
    for skipped, min_size in zip((2, 1, 0), min_sizes):
        monkeypatch.setattr(solver_module, "_MIN_SKIP_SIZE", min_size)
        # a new function, which is traced with this size
        solve = lambda *args: _block_golub_kahan(*args, 0.0, s, maxiter, min_gradient)
        with jax.enable_x64(True):
            compiled = jax.jit(solve).lower(A, b, trace, eps, 0.0).compile()
            results.append([compiled(A, b, trace, eps, rtol) for rtol in rtols])
        hlo = compiled.as_text()
        # one choice among the eighths per skipped basis
        branches = re.findall(r" conditional\(.*branch_computations=\{(.*?)\}", hlo)
        assert len(branches) == skipped
        assert all(len(regions.split(",")) == 8 for regions in branches)
        gathered = re.findall(r"= \w+\[\d+,(\d+)\]\S* all-gather(?:-start)?\(", hlo)
        assert all(int(columns) <= s for columns in gathered)
    for result in results[:2]:
        for (x, k), (x_ref, k_ref) in zip(result, results[2]):
            assert int(k) == int(k_ref)
            assert _rel_err(x, x_ref) < 1e-3
    # the tolerances stop after different numbers of blocks
    assert int(results[0][0][1]) == maxiter and 0 < int(results[0][-1][1]) < maxiter


@pytest.mark.parametrize("make", [lsmr, lsqr, block_lsqr])
def test_iterative_solvers_follow_the_precision_of_A(make, x64):
    # b can be in a higher precision than A, e.g. the Ebar of `Supervised` with x64
    # and a single-precision default dtype
    A, b = _problem(12, 20, jnp.float32)
    x = make()(A, b.astype(jnp.float64))
    assert x.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(x), np.asarray(make()(A, b)))


# ====================================================================
# Eigendecomposition (shift and pseudo-inverse) solvers
# ====================================================================

# The MinSR (wide) and SR (tall) branches, with sizes not divisible by the device
# count (parameter padding in the MinSR branch)
EIG_SHAPES = [(12, 50), (50, 13)]


@pytest.mark.parametrize(
    "make,wide",
    [
        pytest.param(minnorm_shift_eig, True, marks=needs_new_jaxlib_memory),
        pytest.param(minnorm_pinv_eig, True, marks=needs_new_jaxlib_memory),
        (lstsq_shift_eig, False),
        (lstsq_pinv_eig, False),
    ],
)
def test_eig_solvers_hold_no_double_precision_copy(make, wide, monkeypatch):
    # The eigendecomposition solvers form the double-precision Gram matrix of a
    # single-precision A and the products with A chunk by chunk, so they hold no
    # double-precision copy of A (twice |A|, spread over the devices). Measured as
    # in test_solvers_hold_no_copy, by the growth of the temporary memory of a device
    # with the larger dimension of A, here cut into chunks of 256.
    ndevices = jax.device_count()
    small, large = 64, 4096 + (-4096) % ndevices  # no padding of the larger one
    monkeypatch.setattr(linalg_module, "_CONVERTED_SIZE", small * 256)
    # no trace in another chunk size
    linalg_module.gram.clear_cache()
    linalg_module.matmul.clear_cache()
    solver = make()

    def temp(large):
        shape = (small, large) if wide else (large, small)
        A = jax.ShapeDtypeStruct(shape, jnp.float32)
        b = jax.ShapeDtypeStruct(shape[:1], jnp.float32)
        compiled = jax.jit(solver).lower(A, b).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    assert temp(2 * large) - temp(large) < 0.25 * small * large * 4 / ndevices


@pytest.mark.parametrize("is_complex", [False, True])
def test_lstsq_pinv_eig_sums_the_samples_like_the_noise_filter(is_complex, x64):
    # Without the noise truncation, lstsq_pinv_eig sums V^† A^† b directly instead
    # of the Jacobian-sized per-sample components, which a tol_snr far below the
    # signal-to-noise ratios gives too.
    dtype = jnp.complex128 if is_complex else jnp.float64
    A, b = _problem(64, 8, dtype)
    x = lstsq_pinv_eig()(A, b)
    x_snr = lstsq_pinv_eig(tol_snr=1e-5)(A, b)
    np.testing.assert_allclose(np.asarray(x), np.asarray(x_snr), rtol=1e-10)
    # a parameter without influence is no 0/0 of its signal and noise
    x = lstsq_pinv_eig(tol_snr=1.0)(A.at[:, 0].set(0), b)
    assert x[0] == 0 and np.all(np.isfinite(np.asarray(x)))


@pytest.mark.parametrize(
    "make,shape",
    [
        (minnorm_shift_eig, (64, 4096)),
        (lstsq_shift_eig, (4096, 64)),
        (minnorm_pinv_eig, (64, 4096)),
        (lstsq_pinv_eig, (4096, 64)),
        # besides the `maxiter` vectors stored by the iterative solvers
        (partial(lsqr, maxiter=4), (64, 4096)),
        (partial(lsqr, maxiter=4), (4096, 64)),
        (partial(lsmr, maxiter=4), (64, 4096)),
        (partial(lsmr, maxiter=4), (4096, 64)),
        (partial(block_lsqr, block_size=2, maxiter=2), (64, 4096)),
        (partial(block_lsqr, block_size=2, maxiter=2), (4096, 64)),
        (sgd_solver, (64, 4096)),
    ],
)
def test_solvers_hold_no_copy(make, shape, x64, monkeypatch):
    # The compiled solvers hold nothing Jacobian-sized besides a float64 A. Measured by
    # the growth of the temporary memory with the larger dimension of A, in units of
    # the growth of |A|, which drops the fixed workspaces of the GPU libraries. The
    # dimensions are multiples of the device count, without a padded copy of A. The
    # vectors of the iterative solvers are larger than the cache.
    monkeypatch.setattr(linalg_module, "_VECTOR_BYTES", 2**13)
    linalg_module.matmul.clear_cache()
    solver = make()
    shape = tuple(d + (-d) % jax.device_count() for d in shape)

    def temp(shape):
        A = jax.ShapeDtypeStruct(shape, jnp.float64)
        b = jax.ShapeDtypeStruct(shape[:1], jnp.float64)
        compiled = jax.jit(solver).lower(A, b).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    n, m = shape
    doubled = (n, 2 * m) if m > n else (2 * n, m)
    growth = temp(doubled) - temp(shape)
    assert growth < 0.25 * n * m * 8


@pytest.mark.parametrize("is_complex", [False, True])
def test_eig_solvers_reference(is_complex, x64):
    # Both branches of auto_shift_eig (relative and absolute shifts large enough to matter)
    # and auto_pinv_eig (smooth eigenvalue truncation with rtol and atol, and the
    # signal-to-noise damping of tol_snr) reproduce the numpy references.
    shift_solver = auto_shift_eig(rshift=1e-2, ashift=1e-3)
    pinv_solver = auto_pinv_eig(rtol=1e-2, atol=1e-3, tol_snr=1.0)
    for shape in EIG_SHAPES:
        A, b = _spread_problem(*shape, jnp.complex128 if is_complex else jnp.float64)
        x = shift_solver(A, b)
        assert x.shape == (shape[1],) and x.dtype == A.dtype
        x_ref = _ref_shift_eig(A, b, rshift=1e-2, ashift=1e-3)
        np.testing.assert_allclose(np.asarray(x), x_ref, rtol=1e-8)

        x = pinv_solver(A, b)
        assert x.shape == (shape[1],) and x.dtype == A.dtype
        x_ref = _ref_pinv_eig(A, b, rtol=1e-2, atol=1e-3, tol_snr=1.0)
        np.testing.assert_allclose(np.asarray(x), x_ref, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("is_complex", [False, True])
def test_eig_solvers_single_precision_under_x64(is_complex, x64):
    # A single-precision dtype disables x64 inside the solver, so the solution must
    # be cast back to the input dtype outside, without a dtype truncation warning,
    # and x64 stays enabled.
    dtype = jnp.complex64 if is_complex else jnp.float32
    shift_solver = auto_shift_eig(dtype=dtype)
    pinv_solver = auto_pinv_eig(dtype=dtype)
    for shape in EIG_SHAPES:
        A, b = _problem(*shape, jnp.complex128 if is_complex else jnp.float64)
        refs = [
            _ref_shift_eig(A, b, rshift=1e-6, ashift=1e-6),
            _ref_pinv_eig(A, b, rtol=1e-6),
        ]
        for solver, x_ref in zip([shift_solver, pinv_solver], refs):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                x = solver(A, b)
            assert x.dtype == A.dtype
            assert _rel_err(x, x_ref) < 1e-5
    assert jnp.zeros(()).dtype == jnp.float64


@pytest.mark.parametrize("is_complex", [False, True])
def test_double_precision_solvers_with_x64_disabled(is_complex):
    # The eigendecomposition solvers work in the double precision of real or complex
    # inputs by default, and LSQR and LSMR accept a double-precision dtype, also with
    # x64 disabled as by default: x64 is enabled inside the solver only, so
    # the single-precision inputs of an ill-conditioned problem are solved in double
    # precision (single precision is off by more than 1e-6), cast back without a dtype
    # truncation warning, and x64 stays disabled.
    shift_solver, pinv_solver = auto_shift_eig(), auto_pinv_eig()
    dtype64 = jnp.complex128 if is_complex else jnp.float64
    lsmr_solver = lsmr(rtol=1e-12, maxiter=4000, dtype=dtype64)
    lsqr_solver = lsqr(rshift=1e-8, rtol=1e-12, maxiter=4000, dtype=dtype64)
    block_solver = block_lsqr(rshift=1e-8, rtol=1e-8, block_size=4, dtype=dtype64)
    for shape in EIG_SHAPES:
        dtype = jnp.complex64 if is_complex else jnp.float32
        A, b = _spread_problem(*shape, dtype, cond=10**2.5)
        cases = [
            (lsqr_solver, _ref_shift_eig(A, b, rshift=1e-8, ashift=0.0)),
            (block_solver, _ref_shift_eig(A, b, rshift=1e-8, ashift=0.0)),
            (shift_solver, _ref_shift_eig(A, b, rshift=1e-12, ashift=1e-6)),
            (pinv_solver, _ref_pinv_eig(A, b, rtol=1e-12)),
            (lsmr_solver, np.linalg.lstsq(*_to64(A, b))[0]),
        ]
        for solver, x_ref in cases:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                x = solver(A, b)
            assert x.dtype == dtype
            assert _rel_err(x, x_ref) < 1e-6
    assert jnp.zeros(()).dtype == jnp.float32


@pytest.mark.parametrize("is_complex", [False, True])
def test_pinvh_solve(is_complex):
    # The Hermitian equation H x = b of single-precision inputs is solved in double
    # precision by default, with the cutoff 1e-12 of the eigenvalues, also with x64
    # disabled, and in single precision with its cutoff 1e-6 for the single-precision
    # dtype. The solution is in the dtype of the inputs, complex if one of them is.
    dtype = jnp.complex64 if is_complex else jnp.float32
    A, b = _spread_problem(30, 12, dtype, cond=10**2.5)
    H = A.conj().T @ A
    H, b = (H + H.conj().T) / 2, b[:12]  # exactly Hermitian
    H64, b64 = _to64(H, b)
    vals, U = np.linalg.eigh(H64)
    for solver, rtol, tol in [
        (pinvh_solve(), 1e-12, 1e-6),
        (pinvh_solve(rtol=1e-2), 1e-2, 1e-6),
        (pinvh_solve(rtol=1e-2, dtype=dtype), 1e-2, 1e-3),
    ]:
        inv = 1 / (vals * (1 + (rtol * np.max(np.abs(vals)) / np.abs(vals)) ** 6))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            x = solver(H, b)
        assert x.dtype == dtype
        assert _rel_err(x, U @ (inv * (U.conj().T @ b64))) < tol
    x = pinvh_solve()(H.real, b)
    assert x.dtype == dtype
    assert jnp.zeros(()).dtype == jnp.float32


# ====================================================================
# Dense problems distributed over the GPUs by jaxmg
# ====================================================================


def _jaxmg_can_run():
    try:
        import jaxmg  # noqa: F401
    except ImportError:
        return False
    return jax.default_backend() == "gpu" and jax.local_device_count() == 1


needs_jaxmg = pytest.mark.skipif(
    not _jaxmg_can_run(), reason="needs jaxmg and one process per GPU"
)


@pytest.mark.skipif(_jaxmg_can_run(), reason="jaxmg can run here")
def test_use_jaxmg_fails_when_building_the_solver():
    # jaxmg needs GPUs with one process per GPU. Without them, as in the CPU tests,
    # building the solver already fails with a message naming the option, instead of
    # the first optimization step.
    solvers = [
        minnorm_shift_eig,
        lstsq_shift_eig,
        auto_shift_eig,
        minnorm_pinv_eig,
        lstsq_pinv_eig,
        auto_pinv_eig,
    ]
    for solver in solvers:
        with pytest.raises((ImportError, RuntimeError), match="use_jaxmg"):
            solver(use_jaxmg=True)


@pytest.mark.parametrize("version", ["1.4.2", "1.4.10", "0.0.9"])
def test_use_jaxmg_refuses_old_jaxmg(version, monkeypatch):
    # jaxmg < 1.5.0 is refused when building the solver, before any GPU check
    monkeypatch.setitem(
        sys.modules, "jaxmg", types.SimpleNamespace(__version__=version)
    )
    with pytest.raises(ImportError, match=f"jaxmg>=1.5.0`, got {version}"):
        auto_shift_eig(use_jaxmg=True)


@pytest.mark.parametrize("version", ["1.5", "1.5.0rc1", "1.10.0", "2.0.0"])
def test_use_jaxmg_accepts_new_jaxmg(version, monkeypatch):
    # A short version string counts as zero-padded, so "1.5" is 1.5.0. Building the
    # solver may still fail on CPU or with several GPUs per process, but not because
    # of the version.
    monkeypatch.setitem(
        sys.modules, "jaxmg", types.SimpleNamespace(__version__=version)
    )
    try:
        auto_shift_eig(use_jaxmg=True)
    except (ImportError, RuntimeError) as e:
        assert "jaxmg>=1.5.0" not in str(e)


def test_use_jaxmg_checks_the_devices_and_keeps_x64(monkeypatch):
    # On a GPU, building the solver fails with several GPUs in the process. With one of
    # them it loads the backend of jaxmg, which enables x64 globally, and restores it.
    enable = lambda: jax.config.update("jax_enable_x64", True)
    setup = types.SimpleNamespace(ensure_init_jaxmg_backend=enable)
    jaxmg = types.SimpleNamespace(__version__="1.5.0", _setup=setup)
    monkeypatch.setitem(sys.modules, "jaxmg", jaxmg)
    monkeypatch.setitem(sys.modules, "jaxmg._setup", setup)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "local_device_count", lambda: 4)
    with pytest.raises(RuntimeError, match="one process per GPU"):
        auto_shift_eig(use_jaxmg=True)
    monkeypatch.setattr(jax, "local_device_count", lambda: 1)
    auto_shift_eig(use_jaxmg=True)
    x64 = jax.enable_x64.get_global()
    jax.config.update("jax_enable_x64", False)  # not left enabled if the test fails
    assert not x64


def test_jaxmg_grid():
    # By default, the most square process grid with rows <= columns, the matrix size
    # padded to a multiple of both, and the largest tile up to the given bound that
    # divides the local block of every device.
    assert _jaxmg_grid(1024, 1, 512) == (1, 1, 1024, 512)
    assert _jaxmg_grid(13, 1, 512) == (1, 1, 13, 13)
    assert _jaxmg_grid(2048, 8, 1024) == (2, 4, 2048, 512)
    assert _jaxmg_grid(16384, 64, 1024) == (8, 8, 16384, 1024)
    assert _jaxmg_grid(1000, 16, 512) == (4, 4, 1000, 250)
    assert _jaxmg_grid(3, 16, 512) == (4, 4, 4, 1)
    # local blocks of 27 x 18 without a common divisor of a reasonable size: the tile
    # is the smaller dimension, and jaxmg pads the blocks to a multiple of it
    assert _jaxmg_grid(50, 6, 512) == (2, 3, 54, 18)

    # With a maximum number of columns, the widest grid within it for which every
    # device still holds a full tile of columns, or else the most square one.
    assert _jaxmg_grid(4096, 16, 256, 16) == (1, 16, 4096, 256)
    assert _jaxmg_grid(8192, 32, 256, 16) == (2, 16, 8192, 256)
    assert _jaxmg_grid(16384, 64, 256, 16) == (4, 16, 16384, 256)
    assert _jaxmg_grid(2048, 64, 256, 16) == (8, 8, 2048, 256)
    assert _jaxmg_grid(1024, 64, 256, 16) == (8, 8, 1024, 128)
    assert _jaxmg_grid(4096, 17, 256, 16) == (1, 17, 4097, 241)
    assert _jaxmg_grid(1000, 6, 256, 16) == (2, 3, 1002, 167)

    for max_cols in (None, 16):
        for ndevices in range(1, 33):
            for n in (1, 7, 100, 1024, 4099):
                nrows, ncols, n_pad, tile = _jaxmg_grid(n, ndevices, 512, max_cols)
                assert nrows * ncols == ndevices and nrows <= ncols
                assert n <= n_pad < n + nrows * ncols
                assert n_pad % nrows == 0 and n_pad % ncols == 0
                # every row and column of the process grid owns at least one tile
                assert 1 <= tile <= min(512, n_pad // ncols)


@pytest.mark.parametrize("is_complex", [False, True])
def test_jaxmg_padding_keeps_eigenpairs(is_complex, x64):
    # A matrix whose size isn't a multiple of the process grid is padded by decoupled
    # diagonal entries above its spectrum. The leading eigenpairs of the padded
    # matrix, cut to the original size, are then the ones of the matrix itself, also
    # for a rank-deficient one with zero eigenvalues.
    A, _ = _spread_problem(12, 7, jnp.complex128 if is_complex else jnp.float64)
    T = np.asarray(A) @ np.asarray(A).conj().T  # rank 7
    vals, _ = np.linalg.eigh(T)
    vals_pad, U_pad = np.linalg.eigh(
        np.asarray(_pad_above_spectrum(jnp.asarray(T), 16))
    )
    np.testing.assert_allclose(vals_pad[:12], vals, atol=1e-13)
    assert np.all(vals_pad[12:] >= 2 * vals[-1])
    np.testing.assert_allclose(U_pad[12:, :12], 0, atol=1e-13)
    U = U_pad[:12, :12]
    np.testing.assert_allclose((U * vals) @ U.conj().T, T, atol=1e-13)


@pytest.fixture
def jaxmg_calls(monkeypatch):
    """
    Where jaxmg can't run, e.g. on CPU, replace it by dense solves which check the layout
    of the matrix, and return the list of the calls. None if jaxmg itself is used.
    """
    if _jaxmg_can_run():
        return None
    calls = []

    def check(M, tile, mesh, specs):
        nrows, ncols = mesh.devices.shape
        assert nrows <= ncols and nrows * ncols == jax.device_count()
        assert M.shape[0] % nrows == M.shape[0] % ncols == 0
        assert 1 <= tile <= M.shape[0] // ncols
        assert specs == jax.P(*mesh.axis_names)

    def potrs_jit_ctx(M, b, tile, mesh, specs):
        check(M, tile, mesh, specs)
        calls.append("potrs")
        L = jnp.linalg.cholesky(M)
        x = jax.scipy.linalg.cho_solve((L, True), b)
        return jnp.full_like(M, jnp.nan), x, jnp.zeros(())

    def syevd_jit_ctx(M, tile, mesh, specs):
        check(M, tile, mesh, specs)
        calls.append("syevd")
        vals, U = jnp.linalg.eigh(M)
        return jnp.full_like(M, jnp.nan), vals, U, jnp.zeros(())

    jaxmg = types.SimpleNamespace(
        potrs_jit_ctx=potrs_jit_ctx, syevd_jit_ctx=syevd_jit_ctx
    )
    monkeypatch.setitem(sys.modules, "jaxmg", jaxmg)
    monkeypatch.setattr(solver_module, "_jaxmg_setup", lambda: None)
    # tiles small enough for the widest process grid of the eigensolver
    monkeypatch.setattr(solver_module, "_JAXMG_TILE_SYEVD", 2)
    return calls


@pytest.mark.parametrize("is_complex", [False, True])
def test_jaxmg_eig_solvers_reference(is_complex, x64, jaxmg_calls):
    # With use_jaxmg, both branches of auto_shift_eig and auto_pinv_eig reproduce
    # the same numpy references as without it. The matrix of size 13 is padded to a
    # multiple of the process grid.
    shift_solver = auto_shift_eig(rshift=1e-2, ashift=1e-3, use_jaxmg=True)
    pinv_solver = auto_pinv_eig(rtol=1e-2, atol=1e-3, tol_snr=1.0, use_jaxmg=True)
    for shape in EIG_SHAPES:
        A, b = _spread_problem(*shape, jnp.complex128 if is_complex else jnp.float64)
        x = shift_solver(A, b)
        assert x.shape == (shape[1],) and x.dtype == A.dtype
        x_ref = _ref_shift_eig(A, b, rshift=1e-2, ashift=1e-3)
        np.testing.assert_allclose(np.asarray(x), x_ref, rtol=1e-8)

        x = pinv_solver(A, b)
        assert x.shape == (shape[1],) and x.dtype == A.dtype
        x_ref = _ref_pinv_eig(A, b, rtol=1e-2, atol=1e-3, tol_snr=1.0)
        np.testing.assert_allclose(np.asarray(x), x_ref, rtol=1e-8, atol=1e-12)
    assert jaxmg_calls in (None, ["potrs", "syevd"] * 2)


@needs_jaxmg
def test_jaxmg_solvers_keep_x64_disabled():
    # jaxmg enables x64 globally when it loads its backend. The solvers keep it
    # disabled as by default, and solve single-precision inputs in double precision
    # as without jaxmg.
    shift_solver = auto_shift_eig(use_jaxmg=True)
    pinv_solver = auto_pinv_eig(use_jaxmg=True)
    assert jnp.zeros(()).dtype == jnp.float32
    for shape in EIG_SHAPES:
        A, b = _spread_problem(*shape, jnp.float32, cond=10**2.5)
        cases = [
            (shift_solver, _ref_shift_eig(A, b, rshift=1e-12, ashift=1e-6)),
            (pinv_solver, _ref_pinv_eig(A, b, rtol=1e-12)),
        ]
        for solver, x_ref in cases:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                x = solver(A, b)
            assert x.dtype == jnp.float32
            assert _rel_err(x, x_ref) < 1e-6
    assert jnp.zeros(()).dtype == jnp.float32


class _Affine(eqx.Module):
    weight: jax.Array
    bias: jax.Array

    def __call__(self, x):
        return self.weight @ x + self.bias


@pytest.mark.parametrize("non_holomorphic", [False, True])
def test_block_pinv_eig_solves_each_layer(non_holomorphic, x64):
    # Each layer with parameters is solved independently with Ebar / (number of
    # those layers); the parameter-free activation layers don't form blocks. The
    # columns of a non-holomorphic state are the real parts of the parameters of all
    # layers and then the imaginary ones.
    if non_holomorphic:
        use_dtype(jnp.complex128)
    Chain(4)
    ones = partial(np.ones, dtype=np.complex128 if non_holomorphic else np.float64)
    layers = [
        _Affine(ones((3, 4)), ones(3)),  # 15 parameters
        jnp.tanh,
        _Affine(ones((2, 3)), ones(2)),  # 8 parameters
        _Affine(ones((2, 2)), ones(2)),  # 6 parameters
        jnp.sum,
    ]
    state = Variational(Sequential(layers))
    # 12 samples: MinSR for the first block and SR for the other ones
    nparts = 2 if non_holomorphic else 1
    A, b = _problem(12 * nparts, 29 * nparts, jnp.float64)
    kwargs = dict(rtol=1e-2, atol=1e-3, tol_snr=1.0)
    x = np.asarray(block_pinv_eig(state, **kwargs)(A, b)).reshape(nparts, 29)
    A = np.asarray(A).reshape(-1, nparts, 29)
    for cols in (slice(0, 15), slice(15, 23), slice(23, 29)):
        Ai = A[:, :, cols].reshape(len(A), -1)
        x_ref = _ref_pinv_eig(Ai, b / 3, **kwargs)
        np.testing.assert_allclose(x[:, cols].reshape(-1), x_ref, rtol=1e-8)


def test_block_pinv_eig_requires_sequential(x64):
    # the parameter blocks are only defined by the layers of a Sequential model
    Chain(4)
    state = Variational(_Affine(np.ones((1, 4)), np.ones(1)))
    with pytest.raises(ValueError, match="Sequential"):
        block_pinv_eig(state)
