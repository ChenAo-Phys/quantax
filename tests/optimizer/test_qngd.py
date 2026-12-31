"""
Characterization tests for the shared QNGD mechanics in quantax/optimizer/qngd.py:
the Obar/Ebar estimation pipeline, the vs_type packing around the solver, the
reshard of Obar for the solver, the handling of NaN Jacobian rows, and buffer
serialization.

Unless the state is real or holomorphic, its Jacobian and Obar are real with the
real and imaginary parts of each sample in two adjacent rows, whose equation is
solved for a real step, see `quantax.state.VS_TYPE`.
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest
from jax.sharding import NamedSharding
import quantax as qtx
from quantax.sites import Chain
from quantax.model import SingleDense, RBM_Dense
from quantax.operator import Ising
from quantax.sampler import Samples
from quantax.optimizer import SR, SPRING, MARCH, AdamSR, sgd_solver, auto_shift_eig
from quantax.optimizer import lsmr, lstsq_shift_eig, minnorm_shift_eig, pinvh_solve
from quantax.state import Variational, VS_TYPE
from quantax.utils import array as array_module
from quantax.utils import to_distributed_array, get_distributed_sharding
from quantax.utils import array_extend, make_mesh, get_distributed_P

from _dtype import use_dtype
from _refs import (
    R2C_ACT,
    make_state,
    make_samples,
    ncols,
    check_ebar,
    check_obar,
    ref_obar,
    ref_energy_ebar,
    ref_sgd_step,
    ref_solve,
    ref_unpack,
    to_rows,
)

NDEV = jax.device_count()
NS = -(-32 // NDEV) * NDEV  # samples per step, 32 rounded up to a multiple of NDEV


def _is_replicated(x):
    # an array on a single device also counts as fully replicated
    return x.sharding.is_fully_replicated and len(x.sharding.device_set) == NDEV


def _assert_step_layout(step, state):
    # the step has the default precision, is real for real parameters, and is replicated
    # on all devices
    dtype = np.dtype(qtx.get_default_dtype())
    if state.vs_type == VS_TYPE.real_to_complex:
        dtype = np.finfo(dtype).dtype
    assert step.dtype == dtype
    assert step.shape == (state.nparams,)
    assert _is_replicated(step)


@pytest.mark.parametrize(
    "kind", ["real", "holomorphic", "non_holomorphic", "real_to_complex"]
)
def test_get_step_full_pipeline(kind, x64):
    # End-to-end pin of get_step = Ebar/Obar estimation + vs_type packing + solve +
    # unpacking. get_Obar and get_Ebar return arrays of the default dtype, or for
    # non-holomorphic and real-to-complex states real ones with the real and
    # imaginary parts of each sample in adjacent rows. The closed-form sgd_solver
    # x = A^† b / len(b), for these states Re(Obar^† b) / (2 N_s) of the 2 N_s real
    # rows, pins every branch of the vs_type / imag_time packing in QNGD.solve, which
    # multiplies Ebar by i in real time for every vs_type; real-time evolution of a
    # purely real state is ill-defined and not covered.
    state = make_state(kind)
    H = Ising(h=1.0)
    samples = make_samples(state, NS)
    Obar = ref_obar(state, samples)
    Ebar, _, _ = ref_energy_ebar(state, H, samples)
    for imag_time in (True,) if kind == "real" else (True, False):
        opt = SR(state, H, imag_time=imag_time, solver=sgd_solver())
        step = opt.get_step(samples)
        _assert_step_layout(step, state)
        expected = ref_sgd_step(state, Obar, Ebar, imag_time)
        np.testing.assert_allclose(np.asarray(step), expected, rtol=1e-10, atol=1e-12)
    check_ebar(opt.get_Ebar(samples), state, Ebar, rtol=1e-10, atol=1e-14)
    Obar_cpl = check_obar(opt.get_Obar(samples), state, NS)
    np.testing.assert_allclose(Obar_cpl, Obar, rtol=1e-12, atol=1e-15)

    # The same auto_shift_eig instance applied to the reference system, the real
    # equation with the rows Re Obar_s x = Re b_s and Im Obar_s x = Im b_s of each
    # sample s, must reproduce get_step, including the reweighted Obar/Ebar factors,
    # the factor of a sample on both of its rows. Checked on the real-rows states
    # only, in imaginary and real time.
    if state.vs_type != VS_TYPE.real_or_holomorphic:
        solver = auto_shift_eig()
        samples = make_samples(state, NS, reweight=True)
        Obar = ref_obar(state, samples)
        Ebar, _, _ = ref_energy_ebar(state, H, samples)
        for imag_time in (True, False):
            opt = SR(state, H, imag_time=imag_time, solver=solver)
            step = opt.get_step(samples)
            _assert_step_layout(step, state)
            expected = ref_solve(state, solver, Obar, Ebar, imag_time)
            np.testing.assert_allclose(
                np.asarray(step), expected, rtol=1e-8, atol=1e-12
            )
        Obar_cpl = check_obar(opt.get_Obar(samples), state, NS)
        np.testing.assert_allclose(Obar_cpl, Obar, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("cls", [SR, AdamSR])
def test_get_obar_pads_columns_for_the_solver(cls, x64, monkeypatch):
    # Zero columns are appended to Obar up to a multiple of NDEV for the solvers
    # forming A A^†, whatever the updater: those of type minnorm, and those of type auto
    # if there are fewer rows than columns. A non-holomorphic state has two rows per
    # sample and two columns per parameter. The Jacobian is a stub of the right shape.
    state = make_state("non_holomorphic", features=NDEV // 5 + 1)
    few = NDEV  # samples with fewer rows than columns
    many = -(-state.nparams // NDEV) * NDEV
    assert 2 * few < ncols(state) <= 2 * many

    def jacobian(s, pad_nparams):
        J = jnp.ones((2 * s.shape[0], ncols(state) + pad_nparams))
        return to_distributed_array(J)

    monkeypatch.setattr(state, "jacobian", jacobian)
    H = Ising(h=1.0)
    padded = -ncols(state) % NDEV
    for solver, npad_few, npad_many in [
        (None, padded, 0),  # auto_shift_eig
        (minnorm_shift_eig(), padded, padded),
        (lstsq_shift_eig(), 0, 0),
        (lsmr(), 0, 0),
        (sgd_solver(), 0, 0),
        (pinvh_solve(), 0, 0),  # of TimeEvol, which solves S x = F
        (lambda A, b: A.T @ b, 0, 0),
    ]:
        opt = cls(state, H, solver=solver)
        for n, npad in [(few, npad_few), (many, npad_many)]:
            spins = to_distributed_array(jnp.ones((n, state.Nmodes), jnp.int8))
            assert opt.get_Obar(spins).shape == (2 * n, ncols(state) + npad)

    # for the iterative solvers, up to a multiple of 1024 for more than 2^15 columns, and
    # of 1024 per device for more than 2^15 per device
    opt = cls(state, H, solver=lsmr())
    for columns, npad in [
        (2**15 - 5, 0),
        (2**15 + 5, 1019),
        (2**16, 0),
        (2**15 * NDEV + 5, 1024 * NDEV - 5),
        (2**16 * NDEV, 0),
    ]:
        monkeypatch.setattr(opt, "_ncols", columns)
        assert opt._pad_nparams(few) == opt._pad_nparams(many) == npad


@pytest.mark.parametrize("kind", ["holomorphic", "real_to_complex"])
def test_get_obar_zeroes_nan_jacobian_entries(kind, x64, monkeypatch):
    # NaN entries of the Jacobian (e.g. from a NaN psi sample) are zeroed before the
    # centering, with a warning counting the affected samples, so a single corrupted
    # sample can't turn the whole Obar into NaN. The mean runs over all samples.
    # A complex entry with a NaN part is zeroed as a whole, while the real and
    # imaginary rows of a sample of a real-to-complex state are zeroed entry by
    # entry: a NaN in one row keeps the entry of the other row. A sample is counted
    # once, whichever of its rows have NaN entries, i.e. 3 samples, not 4 rows.
    state = make_state(kind)
    rng = np.random.default_rng(0)
    Jr, Ji = rng.normal(size=(2, NS, ncols(state)))
    Jr[3, 1] = np.nan  # in the real part only
    Ji[5, 2] = np.nan  # in the imaginary part only
    Jr[7, :] = Ji[7, :] = np.nan  # a whole sample in both parts
    if state.vs_type == VS_TYPE.real_or_holomorphic:
        J = Jr + 1j * Ji
        O0 = np.where(np.isnan(J), 0, J)
    else:
        # rows 2 i and 2 i + 1 are the real and imaginary parts of sample i
        J = np.stack([Jr, Ji], axis=1).reshape(2 * NS, -1)
        O0 = np.where(np.isnan(Jr), 0, Jr) + 1j * np.where(np.isnan(Ji), 0, Ji)
    J = to_distributed_array(jnp.asarray(J))
    monkeypatch.setattr(state, "jacobian", lambda s, pad_nparams: J)
    spins = to_distributed_array(jnp.ones((NS, state.Nmodes), jnp.int8))
    w = rng.uniform(0.5, 1.5, size=NS)
    samples = Samples(spins, r=to_distributed_array(jnp.asarray(w / w.mean())))

    opt = SR(state, Ising(h=1.0), solver=sgd_solver())
    with pytest.warns(UserWarning, match=r"^3 sample\(s\) with NaN detected"):
        Obar = check_obar(opt.get_Obar(samples), state, NS)
    expected = (O0 - O0.mean(axis=0)) * np.sqrt(w / w.mean() / NS)[:, None]
    np.testing.assert_allclose(Obar, expected, rtol=1e-12, atol=1e-15)
    assert J.is_deleted()  # Obar is built in the donated buffer of the Jacobian


def test_transform_follows_the_solver(x64):
    # Obar is resharded over its columns, a multiple of the device count, in its donated
    # buffer for the solvers forming A A^†: those of type minnorm, and those of type auto
    # if there are fewer rows than columns. It is kept as it is for the others, with any
    # number of columns. Obar keeps its dtype, also for a solver working in double
    # precision, which converts it itself without a copy of Obar. Ebar is replicated for
    # an Obar over its columns, so that no updater brings Obar back to its rows.
    state = make_state("holomorphic")
    H = Ising(h=1.0)
    nrows = 4 * NDEV
    rows = get_distributed_sharding()
    columns = NamedSharding(make_mesh(), get_distributed_P(axis=1))
    for solver, m, by_columns in [
        (None, 8 * NDEV, True),  # auto_shift_eig in the MinSR regime
        (None, nrows, False),  # lstsq for as many rows as columns
        (minnorm_shift_eig(), NDEV, True),  # even with more rows than columns
        (lstsq_shift_eig(), 35, False),
        (lsmr(), 35, False),
        (lambda A, b: A.T @ b, 35, False),
    ]:
        opt = SR(state, H, solver=solver)
        A = np.arange(nrows * m, dtype=np.complex64).reshape(nrows, m)
        b = np.arange(nrows, dtype=np.complex64)
        Obar, Ebar = to_distributed_array(A), to_distributed_array(b)
        O, E = opt._transform_Obar_Ebar(Obar, Ebar)
        assert Obar.is_deleted() == by_columns
        assert O.sharding.is_equivalent_to(columns if by_columns else rows, 2)
        assert _is_replicated(E) if by_columns else E.sharding.is_equivalent_to(rows, 1)
        assert O.dtype == E.dtype == np.complex64
        np.testing.assert_array_equal(np.asarray(O), A)
        np.testing.assert_array_equal(np.asarray(E), b)


@pytest.mark.skipif(NDEV % 2, reason="the exchange pairs the devices")
@pytest.mark.parametrize("cls", [SR, SPRING, MARCH, AdamSR])
def test_steps_do_not_depend_on_the_reshard(cls, x64, monkeypatch, set_memory_limit):
    # Without the memory for the all-to-all, Obar is resharded in place, with its rows
    # and those of Ebar permuted alike. The steps and buffers of two solves of random
    # equations in the MinSR regime are those of the all-to-all.
    state = make_state("non_holomorphic", features=7)
    m, n = ncols(state), 2 * NDEV  # 70 columns
    assert 2 * n < m
    H = Ising(h=1.0)

    def run():
        opt = cls(state, H)
        steps = []
        rng = np.random.default_rng(0)
        for _ in range(2):
            Or, Oi = rng.standard_normal((2, n, m))
            Er, Ei = rng.standard_normal((2, n))
            O, E = to_rows(Or + 1j * Oi), to_rows(Er + 1j * Ei)
            Obar = to_distributed_array(array_extend(jnp.asarray(O), NDEV, axis=1))
            step = opt.solve(Obar, to_distributed_array(jnp.asarray(E)))
            steps.append(np.asarray(step))
        return steps + [np.asarray(b) for b in opt._buffers.values()]

    expected = run()
    exchanged = []
    exchange = array_module._exchange_columns
    set_memory_limit(0)
    monkeypatch.setattr(
        array_module,
        "_exchange_columns",
        lambda O: exchanged.append(1) or exchange(O),
    )
    results = run()
    assert len(exchanged) == 2  # once per step, not again in the solver
    for x, ref in zip(results, expected):
        np.testing.assert_allclose(x, ref, rtol=0, atol=1e-10 * np.abs(ref).max())


@pytest.mark.parametrize(
    "model,default,expected",
    [
        (lambda: SingleDense(2, jnp.cosh, dtype=jnp.float32), "float64", "float64"),
        (lambda: SingleDense(2, R2C_ACT, dtype=jnp.float32), "complex128", "float64"),
        (lambda: RBM_Dense(2, dtype=jnp.complex64), "complex128", "complex128"),
    ],
    ids=["real", "real_to_complex", "holomorphic"],
)
def test_params_step_dtype(model, default, expected, x64):
    # The step is real or complex like the parameters, but in the default precision
    # instead of theirs: `Variational.update` casts it only after the user has scaled or
    # combined it. The entries of the zero columns of Obar are dropped.
    use_dtype(jnp.dtype(default))
    Chain(4, boundary=1)
    state = Variational(model())
    opt = SR(state, Ising(h=1.0))
    raw = jnp.arange(state.nparams + 3, dtype=expected) / 3
    step = opt._params_step(raw)
    assert state.dtype != step.dtype == np.dtype(expected)
    np.testing.assert_array_equal(np.asarray(step), np.asarray(raw)[: state.nparams])


def test_save_load_roundtrip(tmp_path, x64):
    # The buffers written by save() restore a fresh optimizer exactly, so it
    # continues the same trajectory: the step is a pure function of (Obar, Ebar,
    # buffers). This also pins the buffer dict layout, which is the serialization
    # format of previously saved files. SR keeps no buffers but must round-trip too.
    state = make_state("holomorphic")
    H = Ising(h=1.0)
    solver = auto_shift_eig()
    samples = make_samples(state, NS)
    for cls, keys in [
        (SR, set()),
        (SPRING, {"phi"}),
        (MARCH, {"phi", "v"}),
        (AdamSR, {"m", "v", "t"}),
    ]:
        opt = cls(state, H, solver=solver)
        assert set(opt._buffers) == keys
        if keys:
            opt.get_step(samples)  # non-trivial buffers
        file = tmp_path / f"{cls.__name__}.eqx"
        opt.save(file)

        loaded = cls(state, H, solver=solver, file=file)._buffers
        assert set(loaded) == keys
        for k in keys:
            assert loaded[k].dtype == opt._buffers[k].dtype
            assert _is_replicated(loaded[k])
            np.testing.assert_array_equal(np.asarray(loaded[k]), opt._buffers[k])
        if "t" in keys:
            assert int(loaded["t"]) == 1


@pytest.mark.parametrize(
    "kind", ["real", "holomorphic", "non_holomorphic", "real_to_complex"]
)
def test_buffers_live_in_the_columns_of_obar(kind, x64):
    # The updaters work in the space of the columns of Obar: the parameters, or for
    # non-holomorphic states their real and imaginary parts, 2 nparams numbers. The
    # steps of the real equation of the real and imaginary rows, i.e. unless the
    # state is real or holomorphic, are real, and so are the buffers. get_step turns
    # those of non-holomorphic states into the complex step of the parameters.
    state = make_state(kind)
    H = Ising(h=1.0)
    solver = auto_shift_eig()
    real = np.dtype(np.float64)
    dtype = np.dtype(np.complex128) if kind == "holomorphic" else real
    for cls, layout in [
        (SPRING, {"phi": dtype}),
        (MARCH, {"phi": dtype, "v": real}),
        (AdamSR, {"m": dtype, "v": real, "t": np.dtype(np.int32)}),
    ]:
        buffers = cls(state, H, solver=solver)._buffers
        assert {k: b.dtype for k, b in buffers.items()} == layout
        for k, b in buffers.items():
            assert b.shape == (() if k == "t" else (ncols(state),))
            assert _is_replicated(b)
    if state.vs_type == VS_TYPE.real_or_holomorphic:
        return

    # A function solver receives the real Obar and Ebar as they are, in real time
    # with the rows of i times the complex Ebar; its real solution, here
    # A^T b = Re(Obar^† b), is turned into the complex step.
    seen = set()

    def solver(A, b):
        seen.add((A.dtype, A.shape, b.dtype, b.shape))
        return A.T @ b

    rng = np.random.default_rng(0)
    Or, Oi = rng.standard_normal((2, NS, ncols(state)))
    Ebar = rng.standard_normal(NS) + 1j * rng.standard_normal(NS)
    for imag_time in (True, False):
        opt = SR(state, H, imag_time=imag_time, solver=solver)
        # new arrays for each solve, which donates them
        Obar = to_distributed_array(jnp.asarray(to_rows(Or + 1j * Oi)))
        step = opt.solve(Obar, to_distributed_array(jnp.asarray(to_rows(Ebar))))
        _assert_step_layout(step, state)
        b = Ebar if imag_time else 1j * Ebar
        expected = ref_unpack(state.vs_type, Or.T @ b.real + Oi.T @ b.imag)
        np.testing.assert_allclose(np.asarray(step), expected, rtol=1e-12)
    assert seen == {(real, (2 * NS, ncols(state)), real, (2 * NS,))}
