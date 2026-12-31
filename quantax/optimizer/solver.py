from typing import Callable
from enum import Enum
from functools import partial
import math
import re
import numpy as np
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from jax.sharding import Mesh, AxisType
from jax.scipy.linalg import eigh
from ..nn import Sequential
from ..state import Variational, VS_TYPE
from ..utils import (
    array_extend,
    tree_fully_flatten,
    precision_context,
    to_columns,
    gram,
    matmul,
    cholesky_qr,
    double_precision,
    make_mesh,
    shmap,
    to_distributed_array,
    to_replicated_array,
)


class SOLVER_TYPE(Enum):
    """
    The types of the solvers of :math:`Ax = b` by the way they use :math:`A`. The
    optimizer passes :math:`A` distributed over its columns to the solvers forming
    :math:`A A^†`, and over its rows to the others.

    0: unspecified
        Unknown, e.g. for a user function.

    1: auto
        Chooses lstsq for at least as many rows as columns and minnorm otherwise,
        like `~quantax.optimizer.auto_shift_eig`.

    2: lstsq
        Forms :math:`A^† A`.

    3: minnorm
        Forms :math:`A A^†`.

    4: iterative
        Applies :math:`A` and :math:`A^†` as matrix-vector products.
    """

    unspecified = 0
    auto = 1
    lstsq = 2
    minnorm = 3
    iterative = 4


class Solver:
    """
    Base class of the solvers of the linear equation :math:`Ax = b`, e.g.
    `~quantax.optimizer.auto_shift_eig`. A subclass sets ``solver_type`` and implements
    ``__call__(A, b)``, which returns the solution x and should be compiled by
    ``@partial(jax.jit, static_argnums=0)``. The attributes of a solver can't be changed
    after its first call.

    For non-holomorphic and real-to-complex states, :math:`A` and b are real, with the
    real and imaginary parts of each sample in two adjacent rows, see
    `~quantax.state.VS_TYPE`. The solvers forming :math:`A A^†` shouldn't rely on this
    order: they may get :math:`A` and b with their rows permuted alike. They and the
    iterative solvers may get :math:`A` with zero columns appended.
    """

    solver_type: SOLVER_TYPE = SOLVER_TYPE.unspecified
    """The type of the solver, see `~quantax.optimizer.SOLVER_TYPE`."""

    def __init__(self, dtype: DTypeLike | None = None):
        """
        :param dtype:
            The dtype used in the solve. Complex inputs need a complex dtype. By
            default, the iterative solvers keep the dtype of the inputs, and the others
            use the double precision of :math:`A`.
        """
        self.dtype = None if dtype is None else jnp.dtype(dtype)

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        raise NotImplementedError


class _FunctionSolver(Solver):
    """A solver of type unspecified applying a function of A and b, compiled."""

    def __init__(self, fn: Callable[[jax.Array, jax.Array], jax.Array]):
        super().__init__()
        self.fn = fn

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        return self.fn(A, b)


def _to_dtype(arr: jax.Array, dtype: DTypeLike | None) -> jax.Array:
    return arr if dtype is None else arr.astype(dtype)


def _get_rtol(dtype: DTypeLike) -> float:
    real_dtype = jnp.finfo(dtype).dtype
    if real_dtype == jnp.float64:
        rtol = 1e-12
    elif real_dtype == jnp.float32:
        rtol = 1e-6
    elif real_dtype == jnp.float16:
        rtol = 1e-3
    else:
        raise ValueError(f"Invalid dtype {dtype} for determining eigenvalue tolerance.")
    return rtol


def _shift(trace: jax.Array, n: int, rshift: float | None, ashift: float) -> jax.Array:
    # Tr(A^† A) * rshift / sqrt(n) + ashift, with Tr(A^† A) = Tr(A A^†) and n the
    # smaller dimension of A
    if rshift is None:
        rshift = _get_rtol(trace.dtype)
    return rshift * trace / jnp.sqrt(n) + ashift


# =================================================================================
#                                Iterative solvers
# =================================================================================


def _givens(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The cosine a / r and sine b / r of a plane rotation, and r = sqrt(a^2 + b^2)."""
    r = jnp.hypot(a, b)
    r_safe = jnp.where(r == 0, 1, r)
    return a / r_safe, b / r_safe, r


def _golub_kahan(
    A: jax.Array,
    b: jax.Array,
    rtol: float,
    atol: float,
    maxiter: int,
    shift: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """
    The solution x of a least-square problem and the number of iterations: of min |Ax -
    b|^2 by LSMR, or with a shift of min |Ax - b|^2 + shift |x|^2 by LSQR, with the
    tolerances of `lsmr` and `lsqr`.
    """
    # The Golub-Kahan iterations and their notation are the ones of the LSMR paper,
    # https://arxiv.org/abs/1006.0758, with two changes for single precision: every new u
    # is orthogonalized against all the previous ones, without which the iteration takes
    # several times more steps or stops too early, and the residual is updated with x
    # instead of being estimated from the rotations.

    # In exact arithmetic the Krylov space is exhausted after min(A.shape) iterations.
    maxiter = min(maxiter, *A.shape)

    def norm(x):
        return jnp.sqrt(jnp.vdot(x, x, precision="highest").real)

    def normalize(x):
        x_norm = norm(x)
        return x / jnp.where(x_norm == 0, 1, x_norm), x_norm

    def axpy(a, x, y):
        return jax.tree.map(lambda x, y: a * x + y, x, y)

    def lsqr_tol(normr):
        return jnp.maximum(rtol * damp * normr, atol)

    u, beta = normalize(b)
    v, alpha = normalize(matmul(A, u, adjoint=True))
    normb, normAb = beta, alpha * beta
    zero, one = jnp.zeros_like(beta), jnp.ones_like(beta)
    damp = zero if shift is None else jnp.sqrt(shift)
    Q = jnp.zeros((maxiter, b.size), b.dtype)  # the previous u^† as rows
    # x, h and hbar are pairs of a vector and its product with A
    x = h = hbar = (jnp.zeros_like(v), jnp.zeros_like(b))
    # besides h: hbar, zetabar, rhobar, cbar and sbar of LSMR, or phibar of LSQR
    aux = (hbar, normAb, one, one, zero) if shift is None else beta
    # the vectors, alphabar, theta, rho, the above, |A|^2, and the smallest |r|
    init = (Q, u, v, alpha, x, h, alpha, zero, one, aux, alpha**2, normb)

    def cond(value):
        _, k, stop = value
        return ~stop & (k < maxiter)

    def body(value):
        state, k, _ = value
        Q, u, v, alpha, x, h, alphabar, theta, rho_old, aux, normA2, min_normr = state

        # Golub-Kahan bidiagonalization, beta u = A v - alpha u, alpha v = A^† u - beta v
        Av = matmul(A, v, sharding_axis=0)
        h = axpy(-theta / rho_old, h, (v, Av))
        Q = Q.at[k].set(u.conj())
        u = Av - alpha * u
        u, beta = normalize(u - matmul(Q, matmul(Q, u), adjoint=True))
        v, alpha = normalize(matmul(A, u, adjoint=True) - beta * v)

        # the rotations of the bidiagonal matrix, with the damping, to R
        c_damp, _, alphahat = _givens(alphabar, damp)
        c, s, rho = _givens(alphahat, beta)
        theta, alphabar = s * alpha, c * alpha

        if shift is None:  # LSMR, with the rotations of R^T to Rbar
            hbar, zetabar, rhobar_old, cbar, sbar = aux
            thetabar = sbar * rho
            cbar, sbar, rhobar = _givens(cbar * rho, theta)
            zeta, zetabar = cbar * zetabar, -sbar * zetabar
            hbar = axpy(-thetabar * rho / (rho_old * rhobar_old), hbar, h)
            x_new = axpy(zeta / (rho * rhobar), hbar, x)
            aux, normAr = (hbar, zetabar, rhobar, cbar, sbar), jnp.abs(zetabar)
        else:  # LSQR
            phi, phibar = c * c_damp * aux, -s * c_damp * aux
            x_new = axpy(phi / rho, h, x)
            aux, normAr = phibar, jnp.abs(alphabar * phibar)

        # The residual r of A and b, with the rows damp * I and 0 appended for the shift.
        # |r| never increases in exact arithmetic. As v is not orthogonalized, it does
        # when the rounding errors, growing with the condition number squared of the
        # bidiagonal matrix, take over. This step, or one that is not finite, is
        # rejected and the last one.
        normx = norm(x_new[0])
        normr = jnp.hypot(norm(b - x_new[1]), damp * normx)
        failed = ~(normr <= 1.01 * min_normr)
        x = jax.tree.map(partial(jnp.where, failed), x, x_new)

        # the stopping rules, with |A^† r| from the rotations
        normA = jnp.sqrt(normA2 + beta**2)
        if shift is None:
            stop = normAr <= atol + rtol * normA * normr
            stop |= normr <= atol + rtol * (normA * normx + normb)
        else:
            stop = normAr <= lsqr_tol(normr)

        normA2, min_normr = normA**2 + alpha**2, jnp.minimum(min_normr, normr)
        state = (Q, u, v, alpha, x, h, alphabar, theta, rho, aux, normA2, min_normr)
        return state, k + 1, stop | failed

    stop = normAb <= (zero if shift is None else lsqr_tol(normb))
    value = (init, jnp.asarray(0), stop)
    state, k, _ = jax.lax.while_loop(cond, body, value)
    return state[4][0], k


class lsqr(Solver):
    r"""
    The solver for the linear equation :math:`Ax=b` using diagonal shift, with the
    solution obtained by the `LSQR <https://doi.org/10.1145/355984.355989>`_ method. It
    solves the least-square problem :math:`\min_x \|Ax - b\|^2 + \epsilon \|x\|^2`
    without forming :math:`A^† A`. Its solution

    .. math::

        x = (A^† A + \epsilon I)^{-1} A^† b = A^† (A A^† + \epsilon I)^{-1} b

    is the one of both SR and MinSR with the same shift, so the solver is suitable for
    overdetermined and underdetermined problems alike. Stopping the iteration earlier
    gives a shorter and more regularized solution.

    On several devices, :math:`A` is assumed to be distributed over its rows.
    """

    solver_type = SOLVER_TYPE.iterative

    def __init__(
        self,
        rshift: float = 1e-5,
        ashift: float = 0.0,
        rtol: float = 0.1,
        atol: float = 0.0,
        maxiter: int = 500,
        dtype: DTypeLike | None = None,
    ):
        r"""
        :param rshift:
            The relative diagonal shift, entering the shift as
            :math:`\epsilon = \mathrm{Tr}(A^† A) \times \mathrm{rshift} / \sqrt{d} + \mathrm{ashift}`,
            with :math:`d` the smaller one of the numbers of rows and columns of
            :math:`A`. Default to 1e-5.

        :param ashift:
            The absolute diagonal shift, default to 0.

        :param rtol:
            The relative tolerance, default to 0.1. The iteration stops when
            :math:`\|g\| \le \mathrm{rtol} \sqrt{\epsilon f}`, with
            :math:`g = A^† b - (A^† A + \epsilon I) x` and the minimized function
            :math:`f = \|Ax - b\|^2 + \epsilon \|x\|^2`, which then exceeds its minimum
            by at most :math:`\mathrm{rtol}^2 f`.

            .. note::
                The tolerance vanishes without a shift. Use `~quantax.optimizer.lsmr`
                in this case.

        :param atol:
            The absolute tolerance of :math:`\|g\|`, default to 0.

        :param maxiter:
            The maximum number of iterations, default to 500. As many vectors of the
            size of :math:`b` are stored.

        :param dtype:
            The dtype used in the iteration, default to the one of :math:`A`. A complex
            :math:`A` needs a complex dtype. Another dtype holds a converted copy of
            :math:`A`. Use double precision for a much smaller shift than the default
            one.
        """
        super().__init__(dtype)
        self.rshift = rshift
        self.ashift = ashift
        self.rtol = rtol
        self.atol = atol
        self.maxiter = maxiter

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        input_dtype = A.dtype
        dtype = input_dtype if self.dtype is None else self.dtype

        # x64 follows the dtype of A by default, to which b is converted
        with precision_context(dtype):
            A = _to_dtype(A, dtype)
            b = _to_dtype(b, dtype)

            trace = jnp.sum(jnp.abs(A) ** 2)
            shift = _shift(trace, min(A.shape), self.rshift, self.ashift)
            x, _ = _golub_kahan(A, b, self.rtol, self.atol, self.maxiter, shift)
        return x.astype(input_dtype)


class lsmr(Solver):
    r"""
    The least-square solver for the linear equation :math:`Ax=b` solved by the
    `LSMR <https://arxiv.org/abs/1006.0758>`_ method.

    It solves the pure least-square problem :math:`\min_x \|Ax - b\|^2` without a
    diagonal shift. The solution is regularized by early stopping instead, as the
    iteration first resolves the dominant singular directions of :math:`A`. The solver
    is suitable for overdetermined and underdetermined problems alike.
    `~quantax.optimizer.lsqr` is the similar solver with a diagonal shift.

    On several devices, :math:`A` is assumed to be distributed over its rows.
    """

    solver_type = SOLVER_TYPE.iterative

    def __init__(
        self,
        rtol: float = 0.01,
        atol: float = 0.0,
        maxiter: int = 500,
        dtype: DTypeLike | None = None,
    ):
        r"""
        :param rtol:
            The relative tolerance, default to 0.01. With
            :math:`\eta = \mathrm{rtol} / \sqrt{n}` for the :math:`n` rows of :math:`A`
            and the residual :math:`r = b - Ax`, the iteration stops when
            :math:`\|r\| \le \eta (\|A\| \|x\| + \|b\|)` or
            :math:`\|A^† r\| \le \eta \|A\| \|r\|`. A larger value stops earlier, at a
            shorter and more regularized solution. For fewer rows than columns, the
            default one regularizes about as much as the default shift of
            `~quantax.optimizer.lsqr`.

        :param atol:
            The absolute tolerance, default to 0. It is divided by :math:`\sqrt{n}` like
            ``rtol`` and added to the right-hand sides of both criteria.

        :param maxiter:
            The maximum number of iterations, default to 500. As many vectors of the
            size of :math:`b` are stored.

        :param dtype:
            The dtype used in the iteration, default to the one of :math:`A`. A complex
            :math:`A` needs a complex dtype. Another dtype holds a converted copy of
            :math:`A`. Use double precision for an ``rtol`` much smaller than the
            default one.
        """
        super().__init__(dtype)
        self.rtol = rtol
        self.atol = atol
        self.maxiter = maxiter

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        input_dtype = A.dtype
        dtype = input_dtype if self.dtype is None else self.dtype
        sqrt_n = A.shape[0] ** 0.5

        # x64 follows the dtype of A by default, as in `lsqr`
        with precision_context(dtype):
            A = _to_dtype(A, dtype)
            b = _to_dtype(b, dtype)
            rtol, atol = self.rtol / sqrt_n, self.atol / sqrt_n
            x, _ = _golub_kahan(A, b, rtol, atol, self.maxiter)
        return x.astype(input_dtype)


# The entries of the stored blocks of `_block_golub_kahan` on a device from which only the
# filled ones are read. Choosing how many to read costs a GPU as much as reading 8 to 30
# million entries.
_MIN_SKIP_SIZE = 2**25


def _block_golub_kahan(
    A: jax.Array,
    b: jax.Array,
    trace: jax.Array,
    shift: jax.Array,
    rtol: float,
    atol: float,
    block_size: int,
    maxiter: int,
    min_gradient: bool,
) -> tuple[jax.Array, jax.Array]:
    """
    The solution x of min |Ax - b|^2 + shift |x|^2 and the number of iterations, with
    trace = Tr(A^† A). See `block_lsqr` and, with `min_gradient`, `block_lsmr`.
    """
    # A V_k = U_k L_k^† + U_{k+1} R_{k+1} and A^† U_{k+1} = V_k R_{k+1}^† + V_{k+1} L_{k+1}
    # with blocks U_k and V_k of s orthonormal columns. They give the block tridiagonal
    # matrix T = V^† (A^† A + shift) V, with L_k L_k^† + R_{k+1}^† R_{k+1} + shift on the
    # diagonal and E_{k+1} = L_{k+1} R_{k+1} below it. x = V y then solves T y = c with
    # c = V^† A^† b (LSQR), or minimizes |T y - c| including the row of E_{k+1} (LSMR).
    # T is reduced to a triangular matrix by a QR decomposition, one column at a time.
    ndevices = jax.device_count()
    A = array_extend(A, ndevices, axis=0)
    b = array_extend(b, ndevices, axis=0)
    n, m = A.shape
    s = min(block_size, n, m)
    # In exact arithmetic the blocks span the whole space after min(A.shape) / s steps.
    maxiter = min(maxiter, -(-min(n, m) // s))
    dtype, dtype_double = A.dtype, double_precision(A.dtype)
    # Above the squared rounding errors of the products with A. The blocks have directions
    # with only rounding errors if the space is exhausted, e.g. for A of a low rank.
    shift_qr = (30 * jnp.finfo(dtype).eps) ** 2 * trace

    def product(V):
        return matmul(A, to_replicated_array(V)[:m], sharding_axis=0)

    def adjoint_product(U):
        # A^† U distributed over its rows, which are padded to a multiple of 1024 on every
        # device for the speed of the products with V^†. An all-reduce would send as much
        # as this and the gathering of V in `product`.
        def fn(A, U):
            AU = array_extend(matmul(A, U, adjoint=True), 1024 * ndevices)
            return jax.lax.psum_scatter(AU, make_mesh().axis_names, tiled=True)

        return shmap(fn, (0, 0), 0)(A, U)

    def orthonormalize(X, basis, k):
        # the QR decomposition of the part of X orthogonal to the first k blocks of `basis`
        def project(X, start, blocks):
            B = jax.lax.dynamic_slice_in_dim(basis, start, blocks * s, axis=1)
            return X - matmul(B, matmul(B, X, adjoint=True))

        # The other blocks are still zero, so a large basis is only read up to the next
        # eighth of `maxiter`. A small one is read faster as a whole.
        sizes = [maxiter]
        if basis.size >= _MIN_SKIP_SIZE * ndevices:
            sizes = sorted({-(-maxiter * i // 8) for i in range(1, 9)})
        branches = [partial(project, blocks=blocks) for blocks in sizes]
        # A product of real matrices on a GPU reads a slice in place if its start is not
        # known when it is compiled, and a copy of it otherwise. A product of complex
        # ones always reads a copy, which takes less time than the blocks skipped.
        start = jax.lax.optimization_barrier(jnp.zeros((), jnp.int32))
        X = jax.lax.switch(jnp.sum(jnp.asarray(sizes) < k), branches, X, start)
        Q, R = cholesky_qr(X, shift_qr)
        return Q, R.astype(dtype_double)

    def norm(x):
        return jnp.sqrt(jnp.vdot(x, x).real)

    def converged(g, f):
        return norm(g) <= jnp.maximum(rtol * jnp.sqrt(shift * f), atol)

    # b and random vectors, which find the largest singular values of A early
    norm_b = norm(b.astype(dtype_double))
    b = b / jnp.where(norm_b == 0, 1, norm_b).astype(b.dtype)
    # In 32 bits, as JAX can't generate them in 64 bits if x64 is disabled globally.
    single = jnp.complex64 if jnp.iscomplexobj(b) else jnp.float32
    key = jax.random.key(jnp.uint32(0))
    random = jax.random.normal(key, (n, s - 1), single) / math.sqrt(n)
    U = jnp.concatenate([b[:, None], random.astype(dtype)], axis=1)

    # all the blocks U_k and V_k as columns, distributed over the rows
    Us = to_distributed_array(jnp.zeros((n, maxiter * s), dtype))
    U, R = cholesky_qr(U)
    V, L = cholesky_qr(adjoint_product(U), shift_qr)
    L = L.astype(dtype_double)
    Vs = to_distributed_array(jnp.zeros((V.shape[0], maxiter * s), dtype))

    # c, non-zero in the first block only, and the objective |A x - b|^2 + shift |x|^2
    phibar = w = norm_b * (L @ R[:, 0])
    f = norm_b**2
    zeros = jnp.zeros((s, s), dtype_double)
    E, G1 = zeros, jnp.identity(2 * s, dtype_double)
    G2 = G1
    # The triangular matrix, after 2 s rows of zeros and with ones in the unused columns,
    # and its right-hand side
    H = jnp.eye((maxiter + 2) * s, maxiter * s, -2 * s, dtype_double)
    z = jnp.zeros(maxiter * s, dtype_double)
    # the last diagonal block and entries of z for LSQR
    last = (jnp.identity(s, dtype_double), jnp.zeros_like(phibar))
    init = (Us, Vs, U, V, L, E, G1, G2, phibar, w, f, H, z, last)

    def cond(value):
        _, k, stop = value
        return ~stop & (k < maxiter)

    def body(value):
        state, k, _ = value
        Us, Vs, U, V, L, E, G1, G2, phibar, w, f, H, z, _ = state
        Us = jax.lax.dynamic_update_slice_in_dim(Us, U, k * s, axis=1)
        Vs = jax.lax.dynamic_update_slice_in_dim(Vs, V, k * s, axis=1)
        # The blocks are orthogonalized against all the previous ones. Without that of V,
        # the solution can be wrong while the residual of T y = c is small. The large
        # component along the last block is subtracted first, for its rounding errors.
        U_new = product(V) - matmul(U, L.conj().T.astype(dtype))
        U, R = orthonormalize(U_new, Us, k + 1)
        V_new = adjoint_product(U) - matmul(V, R.conj().T.astype(dtype))
        V, L_new = orthonormalize(V_new, Vs, k + 1)

        # the column of T, transformed like the last two ones
        diag = L @ L.conj().T + R.conj().T @ R + shift * jnp.identity(s)
        upper = G2.conj().T @ jnp.concatenate([zeros, E.conj().T])
        lower = G1.conj().T @ jnp.concatenate([upper[s:], diag])
        E = L_new @ R
        G, rho = jnp.linalg.qr(jnp.concatenate([lower[s:], E]), mode="complete")
        last = (lower[s:], phibar)

        # The solution of LSQR: its last block y, minimum f, and gradient -V_{k+1} w
        y = jnp.linalg.solve(*last)
        f = jnp.maximum(f - jnp.vdot(w, y).real, 0.0)
        w = -E @ y

        zeta = G.conj().T @ jnp.concatenate([phibar, jnp.zeros_like(phibar)])
        phibar = zeta[s:]
        column = jnp.concatenate([upper[:s], lower[:s], rho[:s]])
        H = jax.lax.dynamic_update_slice(H, column, (k * s, k * s))
        z = jax.lax.dynamic_update_slice_in_dim(z, zeta[:s], k * s, axis=0)

        stop = converged(phibar if min_gradient else w, f)
        state = (Us, Vs, U, V, L_new, E, G, G1, phibar, w, f, H, z, last)
        return state, k + 1, stop

    value = (init, jnp.asarray(0), converged(phibar, f))
    state, k, _ = jax.lax.while_loop(cond, body, value)
    Vs, (H, z, last) = state[1], state[-3:]
    if not min_gradient:
        G, rho = jnp.linalg.qr(last[0])
        zeta = G.conj().T @ last[1]
        H = jax.lax.dynamic_update_slice(H, rho, ((k + 1) * s, (k - 1) * s))
        z = jax.lax.dynamic_update_slice_in_dim(z, zeta, (k - 1) * s, axis=0)
    y = jax.scipy.linalg.solve_triangular(H[2 * s :], z)
    return to_replicated_array(matmul(Vs, y.astype(dtype)))[:m], k


class block_lsqr(Solver):
    r"""
    The solver of the same least-square problem as `~quantax.optimizer.lsqr`,
    :math:`\min_x \|Ax - b\|^2 + \epsilon \|x\|^2`, by a block version of the `LSQR
    <https://doi.org/10.1145/355984.355989>`_ method. It multiplies :math:`A` with b and
    random vectors at the same time. This takes several times fewer iterations, each of
    which is only 2-4 times slower on a GPU, where the products are limited by reading
    :math:`A` from the memory.

    On several devices, :math:`A` is assumed to be distributed over its rows.
    """

    solver_type = SOLVER_TYPE.iterative
    _min_gradient = False

    def __init__(
        self,
        rshift: float = 1e-5,
        ashift: float = 0.0,
        rtol: float = 0.1,
        atol: float = 0.0,
        block_size: int = 32,
        maxiter: int = 80,
        dtype: DTypeLike | None = None,
    ):
        r"""
        :param rshift:
            The relative diagonal shift, entering the shift as
            :math:`\epsilon = \mathrm{Tr}(A^† A) \times \mathrm{rshift} / \sqrt{d} + \mathrm{ashift}`,
            with :math:`d` the smaller one of the numbers of rows and columns of
            :math:`A`. Default to 1e-5.

        :param ashift:
            The absolute diagonal shift, default to 0.

        :param rtol:
            The relative tolerance, default to 0.1. The iteration stops when
            :math:`\|g\| \le \mathrm{rtol} \sqrt{\epsilon f}`, with
            :math:`g = A^† b - (A^† A + \epsilon I) x` and the minimized function
            :math:`f = \|Ax - b\|^2 + \epsilon \|x\|^2`, which then exceeds its minimum
            by at most :math:`\mathrm{rtol}^2 f`.

            .. note::
                The shift should be positive, as the tolerance vanishes without it.

        :param atol:
            The absolute tolerance of :math:`\|g\|`, default to 0.

        :param block_size:
            The number of vectors multiplied with :math:`A` at the same time, default to
            32.

        :param maxiter:
            The maximum number of iterations, default to 80. As many blocks of vectors of
            the sizes of b and x are stored, distributed over the devices.

        :param dtype:
            The dtype used in the iteration, default to the one of :math:`A`. A complex
            :math:`A` needs a complex dtype. Another dtype holds a converted copy of
            :math:`A`.
        """
        super().__init__(dtype)
        self.rshift = rshift
        self.ashift = ashift
        self.rtol = rtol
        self.atol = atol
        self.block_size = block_size
        self.maxiter = maxiter

    def _solve(self, A: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
        """The solution and the number of iterations"""
        input_dtype = A.dtype
        dtype = input_dtype if self.dtype is None else self.dtype

        # x64 for the small matrices, also with A and b in single precision
        with precision_context(double_precision(dtype)):
            A = _to_dtype(A, dtype)
            b = _to_dtype(b, dtype)

            trace = jnp.sum(jnp.abs(A) ** 2)
            x, k = _block_golub_kahan(
                A,
                b,
                trace,
                _shift(trace, min(A.shape), self.rshift, self.ashift),
                self.rtol,
                self.atol,
                self.block_size,
                self.maxiter,
                self._min_gradient,
            )
        return x.astype(input_dtype), k

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        return self._solve(A, b)[0]


class block_lsmr(block_lsqr):
    r"""
    The solver of the same problem as `~quantax.optimizer.block_lsqr` by a block version
    of the `LSMR <https://arxiv.org/abs/1006.0758>`_ method. The iterations are the same,
    but :math:`x` minimizes the residual :math:`\|g\|` of the shifted normal equation in
    the space spanned by them, instead of the function :math:`f`.

    On several devices, :math:`A` is assumed to be distributed over its rows.
    """

    _min_gradient = True

    def __init__(
        self,
        rshift: float = 1e-5,
        ashift: float = 0.0,
        rtol: float = 0.05,
        atol: float = 0.0,
        block_size: int = 32,
        maxiter: int = 80,
        dtype: DTypeLike | None = None,
    ):
        """
        The parameters of `~quantax.optimizer.block_lsqr`, with a default ``rtol`` of
        0.05, which gives about the same accuracy as 0.1 there.
        """
        super().__init__(rshift, ashift, rtol, atol, block_size, maxiter, dtype)


# =================================================================================
#                                Non-iterative solvers
# =================================================================================


_JAXMG_MIN_VERSION = (1, 5, 0)
_JAXMG_AXES = ("jaxmg_row", "jaxmg_col")
# Tile sizes of the block-cyclic layout of cuSOLVERMp. The Cholesky solver is faster
# with large tiles, and the eigensolver with small ones.
_JAXMG_TILE_POTRS = 1024
_JAXMG_TILE_SYEVD = 256
# The eigensolver is faster on a process grid with few rows, up to about 16 columns.
_JAXMG_COLS_SYEVD = 16


def _jaxmg_setup() -> None:
    """
    Check that `JAXMg <https://github.com/flatironinstitute/jaxmg>`_ can run in the
    current job and load its backend.
    """
    try:
        import jaxmg  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(
            "`use_jaxmg=True` requires `jaxmg>=1.5.0`, see "
            "https://github.com/flatironinstitute/jaxmg for the installation."
        ) from e
    # The first three numbers of the version, e.g. (1, 5, 0) for "1.5.0rc1"
    version = tuple(int(v) for v in re.findall(r"\d+", jaxmg.__version__)[:3])
    version += (0,) * (3 - len(version))
    if version < _JAXMG_MIN_VERSION:
        raise ImportError(
            f"`use_jaxmg=True` requires `jaxmg>=1.5.0`, got {jaxmg.__version__}."
        )
    if jax.default_backend() != "gpu":
        raise RuntimeError("`use_jaxmg=True` is only available on GPUs.")
    if jax.local_device_count() != 1:
        raise RuntimeError(
            "`use_jaxmg=True` requires one process per GPU, but this process holds "
            f"{jax.local_device_count()} GPUs. Launch as many processes as GPUs, and "
            "call `jax.distributed.initialize` with one local device in each of them."
        )

    # jaxmg enables x64 globally when its backend is loaded in the first solve.
    # Load it here instead, and keep the current global setting.
    x64 = jax.enable_x64.get_global()
    try:
        from jaxmg._setup import (  # pyright: ignore[reportMissingImports]
            ensure_init_jaxmg_backend,
        )

        ensure_init_jaxmg_backend()
    except ImportError:
        pass
    jax.config.update("jax_enable_x64", x64)


def _jaxmg_grid(
    n: int, ndevices: int, max_tile: int, max_cols: int | None = None
) -> tuple[int, int, int, int]:
    """
    The numbers of rows and columns of the process grid of jaxmg for an n x n matrix,
    the matrix size padded to be distributed evenly over them, and the tile size.
    """
    # The most square grid with nrows <= ncols, or with `max_cols` the widest one with up
    # to `max_cols` columns whose local blocks still hold a full tile, if there is any.
    # They are listed from the most square to the widest one.
    grids = [(ndevices // i, i) for i in range(1, ndevices + 1) if ndevices % i == 0]
    grids = [(nrows, ncols) for nrows, ncols in grids if nrows <= ncols]
    nrows, ncols = grids[0]
    if max_cols is not None:
        for grid in grids:
            if grid[1] <= max_cols and n // grid[1] >= max_tile:
                nrows, ncols = grid
    lcm = math.lcm(nrows, ncols)
    n_pad = lcm * math.ceil(n / lcm)

    # The largest tile dividing the local block of every device, which needs no
    # tile padding. Without a reasonably large one, jaxmg pads the local blocks.
    local = math.gcd(n_pad // nrows, n_pad // ncols)
    tile = max(i for i in range(1, min(local, max_tile) + 1) if local % i == 0)
    if tile < min(64, n_pad // ncols):
        tile = min(max_tile, n_pad // ncols)
    return nrows, ncols, n_pad, tile


def _jaxmg_mesh(nrows: int, ncols: int) -> Mesh:
    """The mesh of the process grid, with all devices in the order of quantax."""
    devices = np.array(jax.devices()).reshape(nrows, ncols)
    return Mesh(devices, _JAXMG_AXES, axis_types=(AxisType.Auto, AxisType.Auto))


def _pad_diag(M: jax.Array, n_pad: int, diag: jax.Array) -> jax.Array:
    """Extend the square matrix M to n_pad rows, with `diag` on the new diagonal."""
    n = M.shape[0]
    M = jnp.pad(M, ((0, n_pad - n), (0, n_pad - n)))
    idx = jnp.arange(n, n_pad)
    return M.at[idx, idx].set(diag.astype(M.dtype))


def _pad_above_spectrum(M: jax.Array, n_pad: int) -> jax.Array:
    """
    Extend the Hermitian matrix M to n_pad rows by decoupled diagonal entries above
    its spectrum (twice the Gershgorin bound), so that the first eigenpairs of the
    extended matrix in ascending order are the ones of M.
    """
    bound = jnp.max(jnp.sum(jnp.abs(M), axis=1))
    return _pad_diag(M, n_pad, jnp.where(bound > 0, 2 * bound, 1))


def _jaxmg_solve(M: jax.Array, b: jax.Array) -> jax.Array:
    """
    The solution of M x = b for a Hermitian positive-definite M, computed by the
    Cholesky solver of jaxmg distributed over all devices.
    """
    import jaxmg  # pyright: ignore[reportMissingImports]

    n = M.shape[0]
    nrows, ncols, n_pad, tile = _jaxmg_grid(n, jax.device_count(), _JAXMG_TILE_POTRS)
    dtype = jnp.result_type(M, b)  # jaxmg requires the same dtype
    M, b = M.astype(dtype), b.astype(dtype)
    if n_pad > n:
        # decoupled rows with a positive diagonal, without changing the solution
        M = _pad_diag(M, n_pad, jnp.mean(jnp.diagonal(M).real))
        b = jnp.pad(b, (0, n_pad - n))
    mesh = _jaxmg_mesh(nrows, ncols)
    # (work buffer, solution, status), filled with NaN if the factorization fails
    out = jaxmg.potrs_jit_ctx(M, b, tile, mesh, jax.P(*_JAXMG_AXES))
    return out[1][:n]


def _jaxmg_eigh(M: jax.Array) -> tuple[jax.Array, jax.Array]:
    """
    The eigenvalues in ascending order and the eigenvectors of a Hermitian M,
    computed by the eigensolver of jaxmg distributed over all devices.
    """
    import jaxmg  # pyright: ignore[reportMissingImports]

    n = M.shape[0]
    nrows, ncols, n_pad, tile = _jaxmg_grid(
        n, jax.device_count(), _JAXMG_TILE_SYEVD, _JAXMG_COLS_SYEVD
    )
    if n_pad > n:
        M = _pad_above_spectrum(M, n_pad)
    mesh = _jaxmg_mesh(nrows, ncols)
    # (work buffer, eigenvalues, eigenvectors, status)
    out = jaxmg.syevd_jit_ctx(M, tile, mesh, jax.P(*_JAXMG_AXES))
    # the eigenpairs of the padding are the last ones
    return out[1][:n], out[2][:n, :n]


class minnorm_shift_eig(Solver):
    r"""
    The MinSR branch of `~quantax.optimizer.auto_shift_eig`, computing
    :math:`x = A^† (A A^† + \epsilon I)^{-1} b` by directly forming the shifted
    matrix and solving it with a Cholesky solver. Suitable for underdetermined
    problems where the number of parameters exceeds the number of samples.
    """

    solver_type = SOLVER_TYPE.minnorm

    def __init__(
        self,
        rshift: float | None = None,
        ashift: float = 1e-6,
        dtype: DTypeLike | None = None,
        *,
        use_jaxmg: bool = False,
    ):
        r"""
        :param rshift:
            The relative diagonal shift, entering the shift as
            :math:`\epsilon = \mathrm{Tr}(A A^†) \times \mathrm{rshift} / \sqrt{d} + \mathrm{ashift}`,
            with :math:`d` the smaller one of the numbers of rows and columns of
            :math:`A`. Default to :math:`10^{-12}` for double precision and
            :math:`10^{-6}` for single precision.

        :param ashift:
            The absolute diagonal shift, default to 1e-6.

        :param dtype:
            The dtype of the Gram matrix and the solve, default to the double precision
            of :math:`A`. A complex :math:`A` needs a complex dtype.

        :param use_jaxmg:
            Whether to solve the shifted matrix distributed over all GPUs with
            `JAXMg <https://github.com/flatironinstitute/jaxmg>`_, default to False. See
            `~quantax.optimizer.auto_shift_eig` for the requirements.
        """
        if use_jaxmg:
            _jaxmg_setup()
        super().__init__(dtype)
        self.rshift = rshift
        self.ashift = ashift
        self.use_jaxmg = use_jaxmg

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        input_dtype = A.dtype
        dtype = double_precision(A.dtype) if self.dtype is None else self.dtype
        n, m = A.shape
        # distributed over the parameters, evenly
        A = array_extend(A, jax.device_count(), axis=1)
        A, b = to_columns(A, b)

        with precision_context(dtype):
            # A keeps its dtype: T and x = A^† y are computed from it chunk by chunk,
            # without a copy of A in dtype.
            b = _to_dtype(b, dtype)

            T = gram(A, adjoint=True, dtype=dtype)
            shift = _shift(jnp.trace(T).real, min(n, m), self.rshift, self.ashift)
            T += shift * jnp.identity(n, T.dtype)
            if self.use_jaxmg:
                T_inv_b = _jaxmg_solve(T, b)
            else:
                # cholesky solver is used internally
                T_inv_b = jax.scipy.linalg.solve(T, b, assume_a="pos")

            x = matmul(A, T_inv_b, adjoint=True, dtype=dtype, sharding_axis=1)

        # cast back outside the precision context, which may disable x64
        return x[:m].astype(input_dtype)


class lstsq_shift_eig(Solver):
    r"""
    The SR branch of `~quantax.optimizer.auto_shift_eig`, computing
    :math:`x = (A^† A + \epsilon I)^{-1} A^† b` by directly forming the shifted
    matrix and solving it with a Cholesky solver. Suitable for overdetermined
    problems where the number of samples exceeds the number of parameters.
    """

    solver_type = SOLVER_TYPE.lstsq

    def __init__(
        self,
        rshift: float | None = None,
        ashift: float = 1e-6,
        dtype: DTypeLike | None = None,
        *,
        use_jaxmg: bool = False,
    ):
        r"""
        :param rshift:
            The relative diagonal shift, entering the shift as
            :math:`\epsilon = \mathrm{Tr}(A^† A) \times \mathrm{rshift} / \sqrt{d} + \mathrm{ashift}`,
            with :math:`d` the smaller one of the numbers of rows and columns of
            :math:`A`. Default to :math:`10^{-12}` for double precision and
            :math:`10^{-6}` for single precision.

        :param ashift:
            The absolute diagonal shift, default to 1e-6.

        :param dtype:
            The dtype of the Gram matrix and the solve, default to the double precision
            of :math:`A`. A complex :math:`A` needs a complex dtype.

        :param use_jaxmg:
            Whether to solve the shifted matrix distributed over all GPUs with
            `JAXMg <https://github.com/flatironinstitute/jaxmg>`_, default to False. See
            `~quantax.optimizer.auto_shift_eig` for the requirements.
        """
        if use_jaxmg:
            _jaxmg_setup()
        super().__init__(dtype)
        self.rshift = rshift
        self.ashift = ashift
        self.use_jaxmg = use_jaxmg

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        input_dtype = A.dtype
        dtype = double_precision(A.dtype) if self.dtype is None else self.dtype
        n, m = A.shape
        # distributed over the samples, evenly
        A = array_extend(A, jax.device_count(), axis=0)
        b = array_extend(b, jax.device_count(), axis=0)

        with precision_context(dtype):
            # A keeps its dtype: S and F = A^† b are computed from it chunk by chunk,
            # without a copy of A in dtype.
            b = _to_dtype(b, dtype)
            S = gram(A, dtype=dtype)
            F = matmul(A, b, adjoint=True, dtype=dtype, sharding_axis=0)
            shift = _shift(jnp.trace(S).real, min(n, m), self.rshift, self.ashift)
            S += shift * jnp.identity(m, S.dtype)
            if self.use_jaxmg:
                x = _jaxmg_solve(S, F)
            else:
                # cholesky solver is used internally
                x = jax.scipy.linalg.solve(S, F, assume_a="pos")

        # cast back outside the precision context, which may disable x64
        return x.astype(input_dtype)


class auto_shift_eig(Solver):
    r"""
    The least-square minimum-norm solver for the linear equation :math:`Ax=b` using
    diagonal shift. It automatically chooses between :math:`x = (A^† A)^{-1} A^† b` and
    :math:`x = A^† (A A^†)^{-1} b`, which respectively correspond to SR and MinSR.

    Given :math:`M = A^† A` or :math:`M = A A^†` of dimension :math:`n`, the diagonal
    shift modifies it to :math:`M' = M + \epsilon I` for stable inversion, with
    :math:`\epsilon = \mathrm{Tr}(M) \times \mathrm{rshift} / \sqrt{n} + \mathrm{ashift}`.
    """

    solver_type = SOLVER_TYPE.auto

    def __init__(
        self,
        rshift: float | None = None,
        ashift: float = 1e-6,
        dtype: DTypeLike | None = None,
        *,
        use_jaxmg: bool = False,
    ):
        """
        :param rshift:
            The relative diagonal shift. Default to be :math:`10^{-12}` for
            double precision and :math:`10^{-6}` for single precision.

        :param ashift:
            The absolute diagonal shift, default to 1e-6.

        :param dtype:
            The dtype of the Gram matrix and the solve, default to the double precision
            of :math:`A`. A complex :math:`A` needs a complex dtype.

        :param use_jaxmg:
            Whether to solve the shifted matrix :math:`M'` distributed over all GPUs
            with `JAXMg <https://github.com/flatironinstitute/jaxmg>`_, default to
            False. It is meant for matrices too large for the memory of a single GPU,
            and is slower for smaller ones.

            It requires ``jaxmg>=1.5.0``, one process per GPU, and about 5 GB on every
            GPU outside the memory pool of JAX, e.g. by setting the environment variable
            ``XLA_PYTHON_CLIENT_MEM_FRACTION=0.8``.
        """
        super().__init__(dtype)
        self.minnorm_solver = minnorm_shift_eig(
            rshift, ashift, dtype, use_jaxmg=use_jaxmg
        )
        self.lstsq_solver = lstsq_shift_eig(rshift, ashift, dtype, use_jaxmg=use_jaxmg)

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        if A.shape[0] < A.shape[1]:
            return self.minnorm_solver(A, b)
        else:
            return self.lstsq_solver(A, b)


@jax.jit
def _get_eigs_inv(vals: jax.Array, rtol: float | None, atol: float) -> jax.Array:
    vals_abs = jnp.abs(vals)
    if rtol is None:
        rtol = _get_rtol(vals_abs.dtype)
    inv_factor = 1 + ((rtol * jnp.max(vals_abs) + atol) / vals_abs) ** 6
    eigs_inv = 1 / (vals * inv_factor)
    return jnp.where(vals_abs > 0.0, eigs_inv, 0.0)


class pinvh_solve(Solver):
    r"""
    Solver for a Hermitian linear equation :math:`H x = b` via the pseudo-inverse
    of :math:`H` obtained from its eigendecomposition. Unlike the other solvers,
    the input is the Hermitian matrix :math:`H` itself rather than the
    rectangular :math:`A`, so this is used to solve the :math:`S \dot\theta = F`
    equation in `~quantax.optimizer.TimeEvol`.
    """

    def __init__(
        self,
        rtol: float | None = None,
        atol: float = 0.0,
        dtype: DTypeLike | None = None,
    ):
        """
        :param rtol:
            The relative tolerance for the pseudo-inverse. Eigenvalues smaller than
            ``rtol * max|eigenvalue| + atol`` are smoothly truncated. Default to
            :math:`10^{-12}` for double precision and :math:`10^{-6}` for single
            precision.

        :param atol:
            The absolute tolerance for the pseudo-inverse, default to 0.

        :param dtype:
            The dtype of the solve, default to the double precision of the inputs.
            Complex inputs need a complex dtype.
        """
        super().__init__(dtype)
        self.rtol = rtol
        self.atol = atol

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        # A is the Hermitian matrix H
        input_dtype = jnp.result_type(A, b)
        dtype = double_precision(input_dtype) if self.dtype is None else self.dtype
        with precision_context(dtype):
            A = _to_dtype(A, dtype)
            b = _to_dtype(b, dtype)
            eig_vals, U = eigh(A)
            eig_inv = _get_eigs_inv(eig_vals, self.rtol, self.atol)
            x = jnp.einsum("rs,s,ts,t->r", U, eig_inv, U.conj(), b, precision="highest")

        # cast back outside the precision context, which may disable x64
        return x.astype(input_dtype)


@jax.jit
def _sum_without_noise(inputs: jax.Array, tol_snr: float) -> jax.Array:
    """
    Noise truncation, see https://arxiv.org/abs/2108.03409
    """
    x = jnp.sum(inputs, axis=0)
    x_mean = x / inputs.shape[0]
    x_var = jnp.abs(inputs - x_mean[None, :]) ** 2
    x_var = jnp.sqrt(jnp.mean(x_var, axis=0) / inputs.shape[0])
    # the inverse of the SNR, 0 instead of 0/0 for a component without contributions
    noise = x_var / jnp.where(x == 0, 1, jnp.abs(x_mean))
    x = jnp.where(tol_snr > 1e-6, x / (1 + (tol_snr * noise) ** 6), x)
    return x


class minnorm_pinv_eig(Solver):
    """
    The MinSR branch of `~quantax.optimizer.auto_pinv_eig`, computing
    :math:`x = A^† (A A^†)^{-1} b` via the pseudo-inverse of :math:`A A^†` from its
    eigendecomposition. Suitable for underdetermined problems where the number of
    parameters exceeds the number of samples.
    """

    solver_type = SOLVER_TYPE.minnorm

    def __init__(
        self,
        rtol: float | None = None,
        atol: float = 0.0,
        tol_snr: float = 0.0,
        dtype: DTypeLike | None = None,
        *,
        use_jaxmg: bool = False,
    ):
        """
        :param rtol:
            The relative tolerance for pseudo-inverse. Default to be
            :math:`10^{-12}` for double precision and :math:`10^{-6}` for single
            precision.

        :param atol:
            The absolute tolerance for pseudo-inverse, default to 0.

        :param tol_snr:
            The tolerance of signal-to-noise ratio (SNR), default to 0 which means no
            regularization based on SNR. For details see
            `Phys. Rev. Lett. 125, 100503 <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.125.100503>`_.

        :param dtype:
            The dtype of the Gram matrix and the solve, default to the double precision
            of :math:`A`. A complex :math:`A` needs a complex dtype.

        :param use_jaxmg:
            Whether to diagonalize the matrix distributed over all GPUs with
            `JAXMg <https://github.com/flatironinstitute/jaxmg>`_, default to False. See
            `~quantax.optimizer.auto_pinv_eig` for the requirements.
        """
        if use_jaxmg:
            _jaxmg_setup()
        super().__init__(dtype)
        self.rtol = rtol
        self.atol = atol
        self.tol_snr = tol_snr
        self.use_jaxmg = use_jaxmg

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        input_dtype = A.dtype
        dtype = double_precision(A.dtype) if self.dtype is None else self.dtype
        n, m = A.shape
        # distributed over the parameters, evenly
        A = array_extend(A, jax.device_count(), axis=1)
        A, b = to_columns(A, b)

        with precision_context(dtype):
            # A keeps its dtype, as in `minnorm_shift_eig`
            b = _to_dtype(b, dtype)

            T = gram(A, adjoint=True, dtype=dtype)
            # x = A^† U eig_inv U^† b, with the noise of the components U^† b of the
            # samples truncated
            eig_vals, U = _jaxmg_eigh(T) if self.use_jaxmg else eigh(T)
            eig_inv = _get_eigs_inv(eig_vals, self.rtol, self.atol)
            rho_ts = jnp.einsum("ts,t->ts", U.conj(), b, precision="highest")
            rho = _sum_without_noise(rho_ts, self.tol_snr)
            y = jnp.matmul(U, eig_inv * rho, precision="highest")
            x = matmul(A, y, adjoint=True, dtype=dtype, sharding_axis=1)

        # cast back outside the precision context, which may disable x64
        return x[:m].astype(input_dtype)


class lstsq_pinv_eig(Solver):
    """
    The SR branch of `~quantax.optimizer.auto_pinv_eig`, computing
    :math:`x = (A^† A)^{-1} A^† b` via the pseudo-inverse of :math:`A^† A` from its
    eigendecomposition. Suitable for overdetermined problems where the number of
    samples exceeds the number of parameters.
    """

    solver_type = SOLVER_TYPE.lstsq

    def __init__(
        self,
        rtol: float | None = None,
        atol: float = 0.0,
        tol_snr: float = 0.0,
        dtype: DTypeLike | None = None,
        *,
        use_jaxmg: bool = False,
    ):
        """
        :param rtol:
            The relative tolerance for pseudo-inverse. Default to be
            :math:`10^{-12}` for double precision and :math:`10^{-6}` for single
            precision.

        :param atol:
            The absolute tolerance for pseudo-inverse, default to 0.

        :param tol_snr:
            The tolerance of signal-to-noise ratio (SNR), default to 0 which means no
            regularization based on SNR. For details see
            `Phys. Rev. Lett. 125, 100503 <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.125.100503>`_.
            A positive value needs the memory for a copy of :math:`A` in ``dtype``.

        :param dtype:
            The dtype of the Gram matrix and the solve, default to the double precision
            of :math:`A`. A complex :math:`A` needs a complex dtype.

        :param use_jaxmg:
            Whether to diagonalize the matrix distributed over all GPUs with
            `JAXMg <https://github.com/flatironinstitute/jaxmg>`_, default to False. See
            `~quantax.optimizer.auto_pinv_eig` for the requirements.
        """
        if use_jaxmg:
            _jaxmg_setup()
        super().__init__(dtype)
        self.rtol = rtol
        self.atol = atol
        self.tol_snr = tol_snr
        self.use_jaxmg = use_jaxmg

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        input_dtype = A.dtype
        dtype = double_precision(A.dtype) if self.dtype is None else self.dtype
        n = A.shape[0]
        # distributed over the samples, evenly
        A = array_extend(A, jax.device_count(), axis=0)
        b = array_extend(b, jax.device_count(), axis=0)

        with precision_context(dtype):
            # A keeps its dtype, as in `lstsq_shift_eig`
            b = _to_dtype(b, dtype)
            S = gram(A, dtype=dtype)
            eig_vals, V = _jaxmg_eigh(S) if self.use_jaxmg else eigh(S)
            eig_inv = _get_eigs_inv(eig_vals, self.rtol, self.atol)
            # rho = V^† A^† b, summed over the samples s of rho_sk = (A V)^*_sk b_s
            if self.tol_snr > 1e-6:
                # the noise truncation needs the Jacobian-sized rho_sk, in dtype
                rho_sk = matmul(A, V, dtype=dtype, sharding_axis=0).conj() * b[:, None]
                rho = _sum_without_noise(rho_sk[:n], self.tol_snr)
            else:
                F = matmul(A, b, adjoint=True, dtype=dtype, sharding_axis=0)
                rho = jnp.matmul(V.conj().T, F, precision="highest")
            x = jnp.einsum("kl,l,l->k", V, eig_inv, rho, precision="highest")

        # cast back outside the precision context, which may disable x64
        return x.astype(input_dtype)


class auto_pinv_eig(Solver):
    """
    The least-square minimum-norm solver for the linear equation :math:`Ax=b` using
    pseudo-inverse. It automatically chooses between :math:`x = (A^† A)^{-1} A^† b` and
    :math:`x = A^† (A A^†)^{-1} b`, which respectively correspond to SR and MinSR.
    """

    solver_type = SOLVER_TYPE.auto

    def __init__(
        self,
        rtol: float | None = None,
        atol: float = 0.0,
        tol_snr: float = 0.0,
        dtype: DTypeLike | None = None,
        *,
        use_jaxmg: bool = False,
    ):
        """
        :param rtol:
            The relative tolerance for pseudo-inverse. Default to be
            :math:`10^{-12}` for double precision and :math:`10^{-6}` for single
            precision.

        :param atol:
            The absolute tolerance for pseudo-inverse, default to 0.

        :param tol_snr:
            The tolerance of signal-to-noise ratio (SNR), default to 0 which means no
            regularization based on SNR. For details see
            `Phys. Rev. Lett. 125, 100503 <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.125.100503>`_.

        :param dtype:
            The dtype of the Gram matrix and the solve, default to the double precision
            of :math:`A`. A complex :math:`A` needs a complex dtype.

        :param use_jaxmg:
            Whether to diagonalize :math:`A^† A` or :math:`A A^†` distributed over all
            GPUs with `JAXMg <https://github.com/flatironinstitute/jaxmg>`_, default to
            False. It isn't faster, but works for large matrices, for which the
            single-GPU eigensolver fails, e.g. for more than 11585 rows in float64 with
            cuSOLVER 12.4.

            It requires ``jaxmg>=1.5.0``, one process per GPU, and about 5 GB on every
            GPU outside the memory pool of JAX, e.g. by setting the environment variable
            ``XLA_PYTHON_CLIENT_MEM_FRACTION=0.8``.
        """
        super().__init__(dtype)
        self.minnorm_solver = minnorm_pinv_eig(
            rtol, atol, tol_snr, dtype, use_jaxmg=use_jaxmg
        )
        self.lstsq_solver = lstsq_pinv_eig(
            rtol, atol, tol_snr, dtype, use_jaxmg=use_jaxmg
        )

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        if A.shape[0] < A.shape[1]:
            return self.minnorm_solver(A, b)
        else:
            return self.lstsq_solver(A, b)


class block_pinv_eig(Solver):
    """
    The layerwise least-square minimum-norm solver for the linear equation :math:`Ax=b`
    using pseudo-inverse. See
    `LayerSR <https://journals.aps.org/prb/abstract/10.1103/PhysRevB.108.054410>`_ or
    `block QGT <https://arxiv.org/abs/2510.08430>`_ for details.

    It automatically chooses between :math:`x = (A^† A)^{-1} A^† b` and
    :math:`x = A^† (A A^†)^{-1} b`, which respectively correspond to SR and MinSR.
    """

    def __init__(
        self,
        state: Variational,
        rtol: float | None = None,
        atol: float = 0.0,
        tol_snr: float = 0.0,
        dtype: DTypeLike | None = None,
    ):
        r"""
        :param state:
            The variational state, used to identify the parameter blocks.

        :param rtol:
            The relative tolerance for pseudo-inverse. Default to be
            :math:`10^{-12}` for double precision and :math:`10^{-6}` for single
            precision.

        :param atol:
            The absolute tolerance for pseudo-inverse, default to 0.

        :param tol_snr:
            The tolerance of signal-to-noise ratio (SNR), default to 0 which means no
            regularization based on SNR. For details see
            `Phys. Rev. Lett. 125, 100503 <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.125.100503>`_.

        :param dtype:
            The dtype of the Gram matrices and the solves, as in
            `~quantax.optimizer.auto_pinv_eig`.
        """
        if not isinstance(state.model, Sequential):
            raise ValueError(
                "`block_pinv_eig` solver only works for `Sequential` models."
            )
        super().__init__(dtype)

        Np_layer = []
        idx = 0
        params, static = state.partition()
        for p in params.layers:
            p = tree_fully_flatten(p)
            if p.size > 0:
                idx += p.size
                Np_layer.append(idx)

        # the derivatives w.r.t. the real and then the imaginary parts, see VS_TYPE
        self.nparts = 2 if state.vs_type == VS_TYPE.non_holomorphic else 1
        self.nlayers = len(Np_layer)
        self.Np_layer = Np_layer[:-1]
        self.block_solver = auto_pinv_eig(rtol, atol, tol_snr, dtype)

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        b = b / self.nlayers
        A = A.reshape(A.shape[0], self.nparts, -1)
        x = []
        for start, stop in zip([0, *self.Np_layer], [*self.Np_layer, A.shape[2]]):
            Ai = A[:, :, start:stop].reshape(A.shape[0], -1)
            if A.shape[0] % jax.device_count() == 0:
                # Kept on the rows. XLA otherwise reshards the whole A to its columns
                # and brings every block from there to all devices.
                Ai = to_distributed_array(Ai)
            xi = self.block_solver(Ai, b)
            # one block after the other, so that their copies don't add up
            xi, A, b = jax.lax.optimization_barrier((xi, A, b))
            x.append(xi.reshape(self.nparts, -1))
        return jnp.concatenate(x, axis=1).reshape(-1)


class sgd_solver(Solver):
    """
    The plain stochastic gradient descent solver, returning
    :math:`x = A^† b / N_s` without any preconditioning, with :math:`N_s` the
    number of rows of :math:`A`. Used in a
    `~quantax.optimizer.QNGD` optimizer, it recovers ordinary SGD on the energy
    instead of the natural gradient.
    """

    def __init__(self):
        super().__init__()

    @partial(jax.jit, static_argnums=0)
    def __call__(self, A: jax.Array, b: jax.Array) -> jax.Array:
        return matmul(A, b, adjoint=True) / b.shape[0]
