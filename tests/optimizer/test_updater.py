"""
Unit tests for the update-strategy layer in quantax/optimizer/updater.py. These
pin the pieces that the end-to-end optimizer tests in test_sr.py only exercise
indirectly: the solver each updater holds, the buffer contracts of each updater,
the system each one passes to the solver (including the diagonal right
preconditioning of MARCH and AdamSR), the protection of the buffers against
non-finite steps, and the donation that lets the preconditioned matrix reuse the
buffer of Obar.

Obar and Ebar are complex, or for non-holomorphic and real-to-complex states real,
with the real and imaginary parts of each sample in two adjacent rows (see
`quantax.state.VS_TYPE`). The tests run both, the real rows built from the same
complex Obar and Ebar with `to_rows`: the steps and buffers of real rows are real.
"""

import re
import types
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from quantax.optimizer import (
    PlainUpdater,
    SpringUpdater,
    MarchUpdater,
    AdamUpdater,
    Solver,
    SOLVER_TYPE,
    auto_shift_eig,
    lstsq_pinv_eig,
    minnorm_pinv_eig,
)
from quantax.state import VS_TYPE
from quantax.utils import (
    array_extend,
    to_distributed_array,
    to_replicated_array,
    to_columns,
)

from _dtype import use_dtype
from _refs import (
    to_rows,
    ref_solve,
    ref_spring_step,
    ref_march_step,
    ref_adam_step,
)

NDEV = jax.device_count()

# Obar and Ebar complex, or as their real rows
ROWS = pytest.mark.parametrize("rows", [False, True], ids=["complex", "real_rows"])

# ====================================================================
# solver: held by the updater
# ====================================================================


def test_updater_holds_its_solver():
    # a Solver is kept as it is, a function is wrapped in a Solver of unspecified
    # type applying it, and the default is auto_shift_eig
    solver = auto_shift_eig()
    assert SpringUpdater(solver, 0.5).solver is solver
    f = lambda A, b: A.T @ b
    wrapped = AdamUpdater(f).solver
    assert isinstance(wrapped, Solver)
    assert wrapped.solver_type == SOLVER_TYPE.unspecified and wrapped.dtype is None
    A, b = jnp.arange(6.0).reshape(3, 2), jnp.ones(3)
    np.testing.assert_array_equal(np.asarray(wrapped(A, b)), [6.0, 9.0])
    default = PlainUpdater().solver
    assert default.solver_type == SOLVER_TYPE.auto
    assert default.dtype is None
    # the solver comes first: a momentum factor in its place is refused
    with pytest.raises(TypeError, match="solver"):
        MarchUpdater(0.9)


# ====================================================================
# init: buffer contracts
# ====================================================================


@pytest.mark.parametrize(
    "updater,keys,ones_keys",
    [
        (PlainUpdater(), set(), set()),
        (SpringUpdater(), {"phi"}, set()),
        # MARCH's "v" (second-order momentum) starts at 1, not 0, so the
        # diagonal preconditioner (v**0.25) is neutral on the first step.
        (MarchUpdater(), {"phi", "v"}, {"v"}),
        (AdamUpdater(), {"m", "v", "t"}, set()),
    ],
)
def test_init_buffer_keys_shapes_and_zero(updater, keys, ones_keys):
    nparams = 4
    bufs = updater.init(nparams)
    assert set(bufs) == keys
    for name, buf in bufs.items():
        expected = 1 if name in ones_keys else 0
        np.testing.assert_array_equal(np.asarray(buf), expected)
        if name == "t":
            assert buf.shape == ()
            assert jnp.issubdtype(buf.dtype, jnp.integer)
        else:
            assert buf.shape == (nparams,)
        # replicated on all devices; a single-device array also counts as replicated
        assert buf.sharding.is_fully_replicated
        assert len(buf.sharding.device_set) == jax.device_count()


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_init_buffer_dtypes(dtype, x64):
    # The "momentum-of-the-step" buffers follow the default dtype; the
    # second-order (squared-magnitude) buffers are always real.
    use_dtype(dtype)
    real = jnp.finfo(dtype).dtype
    assert SpringUpdater().init(4)["phi"].dtype == dtype
    march = MarchUpdater().init(4)
    assert march["phi"].dtype == dtype and march["v"].dtype == real
    adam = AdamUpdater().init(4)
    assert adam["m"].dtype == dtype and adam["v"].dtype == real
    # an explicit dtype, e.g. real steps of the real and imaginary parts of the
    # parameters of a non-holomorphic state, overrides the default dtype
    adam = AdamUpdater().init(8, real)
    assert adam["m"].dtype == real and adam["m"].shape == (8,)


# ====================================================================
# update: the solved system and momentum bookkeeping (isolated)
# ====================================================================


def _to_bits(x):
    # The real and imaginary parts as uint32 words. A callback runs outside the x64
    # context of the test, which would truncate 64-bit arrays passed to it.
    parts = jnp.real(x), jnp.imag(x)
    return [jax.lax.bitcast_convert_type(p, jnp.uint32) for p in parts]


def _from_bits(bits, dtype):
    real_dtype = np.finfo(dtype).dtype
    real, imag = (np.ascontiguousarray(b).view(real_dtype) for b in bits)
    if real_dtype.itemsize == 8:  # two words per entry
        real, imag = real[..., 0], imag[..., 0]
    return (real + 1j * imag if np.iscomplexobj(np.empty(0, dtype)) else real).astype(
        dtype
    )


class _TypedSolver(Solver):
    """A solver of the given type and dtype, applying the function f."""

    def __init__(self, f, solver_type, dtype=None):
        super().__init__(dtype)
        self.f = f
        self.solver_type = solver_type

    def __call__(self, A, b):
        return self.f(A, b)


class _RecordingSolve:
    """
    A stub solver that returns a fixed step and records the system of each call. It
    records at run time with ``jax.debug.callback``, as the updaters call it inside
    their compiled pieces, with the dtypes of the traced arrays.
    """

    def __init__(self, step):
        self.step = jnp.asarray(step)
        self._calls = []

    def __call__(self, Obar, Ebar):
        dtypes = np.dtype(Obar.dtype), np.dtype(Ebar.dtype)

        def record(*bits):
            A, b = (
                _from_bits(bits[2 * i : 2 * i + 2], d) for i, d in enumerate(dtypes)
            )
            self._calls.append({"Obar": A, "Ebar": b})

        jax.debug.callback(record, *_to_bits(Obar), *_to_bits(Ebar))
        # a new array per call, like a real solve: the updaters donate the step
        return jnp.copy(self.step)

    @property
    def calls(self):
        jax.effects_barrier()  # the callbacks run asynchronously
        return self._calls


def _fresh(Obar, Ebar):
    """Copies of Obar and Ebar for one update, which consumes (donates) them."""
    return jnp.copy(Obar), jnp.copy(Ebar)


def _synth(nsamples=6, nparams=4, seed=0, rows=False):
    """
    A complex Obar and Ebar, or with ``rows`` their real rows, as for a
    non-holomorphic or real-to-complex state.
    """
    use_dtype(jnp.complex128)
    rng = np.random.default_rng(seed)
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    O, E = cplx(nsamples, nparams), cplx(nsamples)
    if rows:
        O, E = to_rows(O), to_rows(E)
    return jnp.asarray(O), jnp.asarray(E), nparams


def _columns(Obar, Ebar):
    """Obar over its columns and Ebar replicated, as QNGD.solve passes them for MinSR."""
    return to_columns(Obar, to_replicated_array(Ebar))


def _step_dtype(rows):
    # the steps and the momentum buffers: real for the real equation of real rows
    return np.dtype(np.float64 if rows else np.complex128)


def _step(g, rows):
    # a step returned by the solver stub, real for the real equation of real rows
    return np.real(g).copy() if rows else np.asarray(g)


@ROWS
def test_plain_update_solves_once_and_keeps_no_buffers(rows, x64):
    Obar, Ebar, nparams = _synth(rows=rows)
    g = _step(np.arange(1, nparams + 1) + 0.5j, rows)
    solver = _RecordingSolve(g)
    upd = PlainUpdater(solver)
    bufs = upd.init(nparams, _step_dtype(rows))
    step, bufs = upd.update(*_fresh(Obar, Ebar), bufs)

    calls = solver.calls
    assert len(calls) == 1
    # the system as it is, real rows as a real system
    for key, ref in [("Obar", Obar), ("Ebar", Ebar)]:
        assert calls[0][key].dtype == ref.dtype
        np.testing.assert_array_equal(calls[0][key], np.asarray(ref))
    assert step.dtype == _step_dtype(rows)
    np.testing.assert_array_equal(np.asarray(step), g)
    assert bufs == {}  # no persistent buffers


@ROWS
def test_spring_update_centers_ebar_and_accumulates_momentum(rows, x64):
    Obar, Ebar, nparams = _synth(rows=rows)
    O, E = np.asarray(Obar), np.asarray(Ebar)
    g = _step(np.full(nparams, 0.5 + 0.5j), rows)
    solver = _RecordingSolve(g)
    mu = 0.9
    upd = SpringUpdater(solver, mu)
    bufs = upd.init(nparams, _step_dtype(rows))

    # first step: phi == 0, so Ebar is unchanged and step == g
    step1, bufs = upd.update(*_fresh(Obar, Ebar), bufs)
    np.testing.assert_array_equal(solver.calls[0]["Obar"], O)
    np.testing.assert_allclose(solver.calls[0]["Ebar"], E)
    np.testing.assert_allclose(np.asarray(step1), g)
    np.testing.assert_allclose(np.asarray(bufs["phi"]), g)

    # second step: Ebar is shifted by -mu*(Obar@phi) and momentum adds mu*phi, real
    # for real rows
    phi = np.asarray(step1)
    step2, bufs = upd.update(*_fresh(Obar, Ebar), bufs)
    np.testing.assert_array_equal(solver.calls[1]["Obar"], O)
    assert solver.calls[1]["Ebar"].dtype == E.dtype
    np.testing.assert_allclose(solver.calls[1]["Ebar"], E - mu * (O @ phi))
    np.testing.assert_allclose(np.asarray(step2), g + mu * phi)
    np.testing.assert_allclose(np.asarray(bufs["phi"]), g + mu * phi)
    for x in [step1, step2, bufs["phi"]]:
        assert x.dtype == _step_dtype(rows)


@ROWS
def test_march_preconditions_obar(rows, x64):
    # MARCH solves Obar / V with Ebar - mu (Obar @ phi), V = v**0.25 + 1e-8, and
    # rescales the solver output by 1 / V. The first step (phi = 0, v = 1) is plain.
    Obar, Ebar, nparams = _synth(rows=rows)
    O, E = np.asarray(Obar), np.asarray(Ebar)
    g = _step(np.full(nparams, 1.0 + 0.5j), rows)  # |g| >= 1: V - 1 > 0.1
    solver = _RecordingSolve(g)
    mu, beta = 0.9, 0.99
    upd = MarchUpdater(solver, mu, beta)
    bufs = upd.init(nparams, _step_dtype(rows))

    step1, bufs = upd.update(*_fresh(Obar, Ebar), bufs)
    np.testing.assert_allclose(solver.calls[0]["Obar"], O / (1 + 1e-8), rtol=1e-14)
    np.testing.assert_allclose(solver.calls[0]["Ebar"], E, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(step1), g / (1 + 1e-8), rtol=1e-14)
    np.testing.assert_allclose(
        np.asarray(bufs["v"]), beta + np.abs(np.asarray(step1)) ** 2, rtol=1e-14
    )

    phi, v = np.asarray(bufs["phi"]), np.asarray(bufs["v"])
    V = v**0.25 + 1e-8
    assert np.all(np.abs(V - 1) > 0.1)  # a non-trivial preconditioner now
    step2, bufs = upd.update(*_fresh(Obar, Ebar), bufs)
    np.testing.assert_allclose(solver.calls[1]["Obar"], O / V, rtol=1e-12)
    np.testing.assert_allclose(
        solver.calls[1]["Ebar"], E - mu * (O @ phi), rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(np.asarray(step2), g / V + mu * phi, rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(bufs["v"]),
        beta * v + np.abs(np.asarray(step2) - phi) ** 2,
        rtol=1e-12,
    )
    assert step2.dtype == bufs["phi"].dtype == _step_dtype(rows)
    assert bufs["v"].dtype == np.float64


@ROWS
def test_adam_does_two_solves_with_preconditioner_on_the_second(rows, x64):
    Obar, Ebar, nparams = _synth(rows=rows)
    O, E = np.asarray(Obar), np.asarray(Ebar)
    g = _step(np.full(nparams, 0.3 + 0.1j), rows)
    solver = _RecordingSolve(g)
    mu = 0.95
    upd = AdamUpdater(solver, mu, 0.995)
    bufs = upd.init(nparams, _step_dtype(rows))
    step, bufs = upd.update(*_fresh(Obar, Ebar), bufs)

    calls = solver.calls
    assert len(calls) == 2
    # the gradient solve sees the plain system
    np.testing.assert_array_equal(calls[0]["Obar"], O)
    np.testing.assert_array_equal(calls[0]["Ebar"], E)
    # first step: mhat == g and vhat == |g|^2, so V = |g|^(1/2) + 1e-8; the second
    # solve sees Obar / V and Ebar - Obar @ mhat, and its output is rescaled by 1/V
    V = np.abs(g) ** 0.5 + 1e-8
    np.testing.assert_allclose(calls[1]["Obar"], O / V, rtol=1e-12)
    np.testing.assert_allclose(calls[1]["Ebar"], E - O @ g, rtol=1e-12, atol=1e-14)
    assert int(np.asarray(bufs["t"])) == 1
    np.testing.assert_allclose(np.asarray(step), g / V + g, rtol=1e-12)
    assert step.dtype == bufs["m"].dtype == _step_dtype(rows)
    assert bufs["v"].dtype == np.float64


# ====================================================================
# update: real solves of the real equation of real rows
# ====================================================================


# the reference packing of QNGD.solve into real rows
_ROWS_STATE = types.SimpleNamespace(vs_type=VS_TYPE.real_to_complex)


def _np_lstsq(A, b):
    # the least-squares solution of minimal norm of the real equation
    return np.linalg.lstsq(np.asarray(A), np.asarray(b), rcond=None)[0]


def _np_update(cls, O, E, bufs, mu, beta):
    # one update of cls with the numpy references of _refs, which pack the complex O
    # and E into the real equation of their real rows
    st, f = _ROWS_STATE, _np_lstsq
    if cls is PlainUpdater:
        return ref_solve(st, f, O, E), bufs
    if cls is SpringUpdater:
        return ref_spring_step(st, f, O, E, bufs, mu)
    if cls is MarchUpdater:
        return ref_march_step(st, f, O, E, bufs, mu, beta)
    return ref_adam_step(st, f, O, E, bufs, mu, beta)


@pytest.mark.parametrize(
    "cls", [PlainUpdater, SpringUpdater, MarchUpdater, AdamUpdater]
)
@pytest.mark.parametrize(
    "solver,nsamples,nparams",
    [
        # 2 nsamples > nparams: the unique least-squares solution
        (lstsq_pinv_eig(), 4 * NDEV, 5),
        # 2 nsamples < nparams: the min-norm solution, of Obar with zero columns up to
        # a multiple of the device count, distributed over its columns
        (minnorm_pinv_eig(), 2 * NDEV, 4 * NDEV + 3),
    ],
    ids=["lstsq", "minnorm"],
)
def test_real_rows_updates_solve_the_real_equation(cls, solver, nsamples, nparams, x64):
    # Two updates with exact solvers of quantax, given the real rows of Obar and Ebar
    # distributed over the rows, against the numpy references solving the real
    # equation by least squares. The steps and buffers are real. In float64 with
    # well-conditioned random systems, the entries agree to a relative 2e-11 at
    # worst over 20 seeds (AdamSR, minnorm); rtol 1e-9.
    mu, beta = 0.8, 0.9
    hyper = {PlainUpdater: (), SpringUpdater: (mu,)}.get(cls, (mu, beta))
    upd = cls(solver, *hyper)
    bufs = upd.init(nparams, jnp.float64)
    ref_bufs = {k: np.asarray(v) for k, v in bufs.items()}
    for seed in range(2):
        Obar, Ebar, _ = _synth(nsamples, nparams, seed)
        O, E = np.asarray(Obar), np.asarray(Ebar)
        Obar, Ebar = (jnp.asarray(to_rows(x)) for x in (O, E))
        is_minnorm = solver.solver_type == SOLVER_TYPE.minnorm
        if is_minnorm:  # as in get_Obar
            Obar = array_extend(Obar, NDEV, axis=1)
        Obar, Ebar = to_distributed_array(Obar), to_distributed_array(Ebar)
        if is_minnorm:  # as in QNGD.solve
            Obar, Ebar = _columns(Obar, Ebar)
        step, bufs = upd.update(Obar, Ebar, bufs)
        ref_step, ref_bufs = _np_update(cls, O, E, ref_bufs, mu, beta)

        # the step may keep the entries of the zero columns, dropped by the optimizer
        assert step.dtype == np.float64
        np.testing.assert_allclose(np.asarray(step)[:nparams], ref_step, rtol=1e-9)
        np.testing.assert_array_equal(np.asarray(step)[nparams:], 0)
        assert set(bufs) == set(ref_bufs)
        for k, ref in ref_bufs.items():
            assert bufs[k].dtype == (np.int32 if k == "t" else np.float64)
            np.testing.assert_allclose(np.asarray(bufs[k]), ref, rtol=1e-9)


# ====================================================================
# update: non-finite steps must not poison the buffers
# ====================================================================


@ROWS
def test_spring_buffers_survive_nonfinite_step(rows, x64):
    Obar, Ebar, nparams = _synth(rows=rows)
    g = _step(np.full(nparams, 0.5 + 0.5j), rows)
    bad = _step(np.array([np.nan] + [0.1] * (nparams - 1)) + 0j, rows)
    mu = 0.9
    # the same update with a clean and a failing solver, sharing the buffers
    upd = SpringUpdater(_RecordingSolve(g), mu)
    upd_bad = SpringUpdater(_RecordingSolve(bad), mu)
    bufs = upd.init(nparams, _step_dtype(rows))

    step1, bufs = upd.update(*_fresh(Obar, Ebar), bufs)
    phi = np.asarray(bufs["phi"])

    # a solve returning NaN: the step surfaces unchanged (so the driver can
    # reject it) but the momentum buffer keeps its previous finite value
    step2, bufs = upd_bad.update(*_fresh(Obar, Ebar), bufs)
    assert not np.all(np.isfinite(np.asarray(step2)))
    np.testing.assert_array_equal(np.asarray(bufs["phi"]), phi)

    # the next clean solve proceeds as if the bad iteration never happened
    step3, bufs = upd.update(*_fresh(Obar, Ebar), bufs)
    assert np.all(np.isfinite(np.asarray(step3)))
    np.testing.assert_allclose(np.asarray(step3), g + mu * phi)


@ROWS
@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_march_buffers_survive_nonfinite_step(bad_value, rows, x64):
    Obar, Ebar, nparams = _synth(rows=rows)
    g = _step(np.full(nparams, 0.5 + 0.5j), rows)
    bad = _step(np.array([bad_value] + [0.1] * (nparams - 1)) + 0j, rows)
    upd = MarchUpdater(_RecordingSolve(g))
    upd_bad = MarchUpdater(_RecordingSolve(bad))
    bufs = upd.init(nparams, _step_dtype(rows))

    _, bufs = upd.update(*_fresh(Obar, Ebar), bufs)
    phi, v = np.asarray(bufs["phi"]), np.asarray(bufs["v"])
    assert np.all(np.isfinite(v))

    step, bufs = upd_bad.update(*_fresh(Obar, Ebar), bufs)
    assert not np.all(np.isfinite(np.asarray(step)))
    np.testing.assert_array_equal(np.asarray(bufs["phi"]), phi)
    np.testing.assert_array_equal(np.asarray(bufs["v"]), v)


@ROWS
def test_adam_buffers_survive_nonfinite_gradient(rows, x64):
    Obar, Ebar, nparams = _synth(rows=rows)
    g = _step(np.full(nparams, 0.3 + 0.1j), rows)
    bad = _step(np.full(nparams, np.nan + 0j), rows)
    mu = 0.95
    upd = AdamUpdater(_RecordingSolve(g), mu, 0.995)
    upd_bad = AdamUpdater(_RecordingSolve(bad), mu, 0.995)

    # a failing FIRST update: t stays 0 and the buffers stay zero
    bufs = upd.init(nparams, _step_dtype(rows))
    _, bufs = upd_bad.update(*_fresh(Obar, Ebar), bufs)
    assert int(np.asarray(bufs["t"])) == 0
    np.testing.assert_array_equal(np.asarray(bufs["m"]), 0)
    np.testing.assert_array_equal(np.asarray(bufs["v"]), 0)

    # recovery: the next clean update behaves like a true first step
    step, bufs = upd.update(*_fresh(Obar, Ebar), bufs)
    assert int(np.asarray(bufs["t"])) == 1
    assert np.all(np.isfinite(np.asarray(step)))
    V = np.abs(g) ** 0.5 + 1e-8
    np.testing.assert_allclose(np.asarray(step), g / V + g, rtol=1e-12)

    # a later failure keeps m, v, t at their accumulated values
    m, v = np.asarray(bufs["m"]), np.asarray(bufs["v"])
    _, bufs = upd_bad.update(*_fresh(Obar, Ebar), bufs)
    assert int(np.asarray(bufs["t"])) == 1
    np.testing.assert_array_equal(np.asarray(bufs["m"]), m)
    np.testing.assert_array_equal(np.asarray(bufs["v"]), v)


# ====================================================================
# donation: the preconditioned matrix reuses the buffer of Obar
# ====================================================================


@pytest.mark.parametrize("cls", [MarchUpdater, AdamUpdater])
def test_preconditioned_obar_reuses_the_obar_buffer(cls):
    # Obar / V is built in the donated buffer of Obar instead of a second Jacobian-sized
    # one: the solver gets a matrix at the address of Obar, and nothing Jacobian-sized
    # is allocated besides.
    def address(A):
        return [s.data.unsafe_buffer_pointer() for s in A.addressable_shards]

    addresses = []

    def record_address(A, b):
        addresses.append(address(A))
        return A.conj().T @ b

    nrows, nparams = 1024 * NDEV, 64
    updater = cls(_TypedSolver(record_address, SOLVER_TYPE.unspecified))
    Obar = to_distributed_array(jnp.ones((nrows, nparams), jnp.float32))
    Ebar = to_distributed_array(jnp.ones(nrows, jnp.float32))
    expected = address(Obar)
    bufs = updater.init(nparams)
    g = (bufs["m"],) if cls is AdamUpdater else ()
    compiled = cls._precondition.lower(updater, *g, Obar, Ebar, bufs).compile()
    temp = compiled.compiled.memory_analysis().temp_size_in_bytes
    assert temp < 0.1 * Obar.nbytes / NDEV
    updater.update(Obar, Ebar, bufs)
    assert addresses and all(a == expected for a in addresses)


@pytest.mark.parametrize("cls", [SpringUpdater, MarchUpdater, AdamUpdater])
def test_products_with_obar_are_sums(cls):
    # A matmul of Obar with a vector becomes a GEMV on GPU, whose autotuner asks for a
    # second Obar when it is compiled, see `_product` in quantax/utils/linalg.py.
    updater = cls(lambda A, b: jnp.full(A.shape[1], b[0], A.dtype))
    Obar = to_distributed_array(jnp.ones((2 * NDEV, 3), jnp.float32))
    Ebar = to_distributed_array(jnp.ones(2 * NDEV, jnp.float32))
    bufs = updater.init(3)
    fn = cls.update if cls is SpringUpdater else cls._precondition
    g = (bufs["m"],) if cls is AdamUpdater else ()
    # lowered inside another jit, which ignores the donation: nothing in the step of
    # SPRING can reuse Obar, about which JAX warns on a single device
    lowered = jax.jit(partial(fn, updater)).lower(*g, Obar, Ebar, bufs)
    assert "dot_general" not in lowered.as_text()


# ====================================================================
# Obar distributed over its columns, as from QNGD.solve
# ====================================================================


def _row_sharded(nrows, ncols, dtype, seed=0, rows=False, pad=False):
    # a random complex matrix in dtype distributed over its rows, or with ``rows`` its
    # 2 nrows real rows. With ``pad``, zero columns are appended up to a multiple of the
    # device count, as in `StochasticQNGD.get_Obar`.
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((nrows, ncols)) + 1j * rng.standard_normal((nrows, ncols))
    A = np.asarray(jnp.asarray(A, dtype))
    A = jnp.asarray(to_rows(A) if rows else A)
    return to_distributed_array(array_extend(A, NDEV, axis=1) if pad else A)


@ROWS
def test_adam_solves_the_columns_of_obar(rows):
    # Without x64, a double-precision minnorm solver gets Obar in its own complex64
    # (float32 for real rows), with its zero columns, in both solves, the second one
    # preconditioned. The steps and buffers stay in complex64, or float32 for real
    # rows, without entries for the zero columns, and x64 is still disabled afterwards.
    assert not jax.enable_x64.get_global()
    nsamples, nparams = 4 * NDEV, 5
    Obar = _row_sharded(nsamples, nparams, jnp.complex64, 0, rows, pad=True)
    Ebar = _row_sharded(nsamples, 1, jnp.complex64, 1, rows)[:, 0]
    shape = Obar.shape
    assert shape[1] == -(-nparams // NDEV) * NDEV
    O, E = np.asarray(Obar)[:, :nparams], np.asarray(Ebar)
    dtype = O.dtype
    g = _step(np.full(nparams, 0.3 + 0.1j, np.complex64), rows)
    record = _RecordingSolve(g)
    upd = AdamUpdater(_TypedSolver(record, SOLVER_TYPE.minnorm, jnp.float64))
    bufs = upd.init(nparams, dtype)
    step, bufs = upd.update(*_columns(Obar, Ebar), bufs)

    assert not jax.enable_x64.get_global()
    assert step.dtype == dtype
    assert bufs["m"].dtype == dtype and bufs["v"].dtype == jnp.float32
    calls = record.calls
    assert len(calls) == 2
    solved = []
    for call in calls:
        A = call["Obar"]
        assert A.dtype == call["Ebar"].dtype == dtype
        assert A.shape == shape
        np.testing.assert_array_equal(A[:, nparams:], 0)
        solved.append(A[:, :nparams])
    np.testing.assert_array_equal(solved[0], O)
    V = np.abs(g.astype(np.complex128)) ** 0.5 + 1e-8  # the first step
    np.testing.assert_allclose(solved[1], O / V, rtol=1e-6)
    np.testing.assert_allclose(calls[1]["Ebar"], E - O @ g, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(step), g / V + g, rtol=1e-6)


@pytest.mark.parametrize(
    "cls", [PlainUpdater, SpringUpdater, MarchUpdater, AdamUpdater]
)
def test_step_and_buffers_are_replicated(cls):
    # The parameters of the state are replicated, so the step and the buffers are
    # replicated on all devices, also for a solver returning a distributed solution, here
    # with Obar distributed over its columns and no zero column appended. XLA
    # could then distribute the preconditioner of MARCH and AdamSR, and the momentum
    # of AdamSR, like these columns, and with them the step and the buffers, which
    # compiles the update again in the next step.
    nsamples, nparams = 2 * NDEV, 4 * NDEV
    upd = cls(minnorm_pinv_eig())
    bufs = upd.init(nparams, jnp.complex64)
    for seed in range(2):
        Obar = _row_sharded(nsamples, nparams, jnp.complex64, seed)
        Ebar = _row_sharded(nsamples, 1, jnp.complex64, seed + 2)[:, 0]
        step, bufs = upd.update(*_columns(Obar, Ebar), bufs)
        for x in [step, *bufs.values()]:
            assert x.sharding.is_fully_replicated
            assert len(x.sharding.device_set) == NDEV


@pytest.mark.skipif(NDEV == 1, reason="no communication on a single device")
@ROWS
def test_columns_of_obar_need_no_alltoall_in_the_update(rows, x64):
    # The MinSR branch of auto_shift_eig reshards Obar from its rows (samples) to its
    # columns (parameters), an all-to-all of the whole Jacobian in every solve.
    # QNGD.solve does it once per step before the update, without converting the
    # complex64 Obar (or the float32 one of real rows): no updater needs an all-to-all
    # for the resharded Obar. With Ebar distributed over its rows instead of replicated,
    # SpringUpdater would bring Obar back to its rows for Ebar - mu Obar @ phi. The
    # columns outnumber the rows, also the 2 nsamples real rows.
    solver = auto_shift_eig()
    nsamples, ncols = 8 * NDEV, 17 * NDEV
    Obar = _row_sharded(nsamples, ncols, jnp.complex64, rows=rows)
    Ebar = to_distributed_array(jnp.ones(Obar.shape[0], Obar.dtype))
    hlo_type = "f32" if rows else "c64"

    def all_to_alls(fn, *args):
        # the element types of the results of the all-to-alls in the compiled HLO
        hlo = jax.jit(fn).lower(*args).compile().as_text()
        lines = [
            l for l in hlo.splitlines() if re.search(r"\sall-to-all(-start)?\(", l)
        ]
        return [
            re.findall(r"\b([a-z]+\d+)\[", l.split(" all-to-all")[0]) for l in lines
        ]

    assert all_to_alls(lambda O, E: solver(O, E), Obar, Ebar)
    types_ = all_to_alls(to_columns, Obar)
    assert types_ and all(set(t) == {hlo_type} for t in types_)
    dtype = Obar.dtype
    Obar, Ebar = _columns(Obar, Ebar)
    assert Obar.dtype == dtype
    for cls in (PlainUpdater, SpringUpdater, MarchUpdater, AdamUpdater):
        upd = cls(solver)
        update = lambda O, E, bufs: upd.update(O, E, bufs)
        assert not all_to_alls(update, Obar, Ebar, upd.init(ncols, dtype))
