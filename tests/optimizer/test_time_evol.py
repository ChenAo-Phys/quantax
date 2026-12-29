"""
Characterization tests for TimeEvol in quantax/optimizer/sr.py: the S/F construction
(direct and memory-efficient chunked paths), the solve_SF packing of every vs_type,
the equivalence with real-time SR, and the check that the samples are not reweighted.

Unless the state is real or holomorphic, its Jacobian is real with the real and
imaginary parts of each sample in adjacent rows, and S and F are only the real parts
of Obar^† Obar and i Obar^† Ebar, the ones solve_SF uses.
"""

import math
import warnings
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from quantax.sites import Chain
from quantax.state import Variational, VS_TYPE
from quantax.model import RBM_Dense, SingleDense
from quantax.operator import Heisenberg, sigma_z
from quantax.sampler import Samples
from quantax.optimizer import TimeEvol, SR, lstsq_pinv_eig, pinvh_solve
from quantax.symmetry import TransND
from quantax.utils import to_distributed_array

from _dtype import use_dtype
from _refs import make_state, make_samples, prob_only, ref_obar, ref_energy_ebar
from _refs import NONHOLO_ACT, R2C_ACT

NDEV = jax.device_count()
# At least 16 samples, more than the 10 parameters as TimeEvol assumes, with an even
# number of at least 4 per device: more than max_parallel=2, so a chunked state takes
# the memory-efficient path, in whole chunks
NS = NDEV * max(4, 2 * math.ceil(8 / NDEV))


def _assert_sf_matches_reference(te, state, H, samples, S, F):
    """
    S = Obar^† Obar, F = i Obar^† Ebar and the statistics of the unweighted samples.
    Unless the state is real or holomorphic, S and F are their real parts.
    """
    unweighted = Samples(samples.spins, psi=samples.psi)
    Obar = ref_obar(state, unweighted)
    Ebar, energy, VarE = ref_energy_ebar(state, H, unweighted, clip=None)
    S_ref = Obar.conj().T @ Obar
    F_ref = 1j * (Obar.conj().T @ Ebar)
    if state.vs_type != VS_TYPE.real_or_holomorphic:
        for ref in (S_ref, F_ref):
            assert np.max(np.abs(ref.imag)) > 1e-3 * np.max(np.abs(ref))
        S_ref, F_ref = S_ref.real, F_ref.real
    assert S.dtype == S_ref.dtype and F.dtype == F_ref.dtype
    tol = dict(rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(np.asarray(S), S_ref, **tol)
    np.testing.assert_allclose(np.asarray(F), F_ref, **tol)
    np.testing.assert_allclose(float(np.asarray(te.energy)), energy, rtol=1e-10)
    np.testing.assert_allclose(float(np.asarray(te.VarE)), VarE, rtol=1e-10)


@pytest.mark.parametrize(
    "kind, rtol",
    [("holomorphic", None), ("non_holomorphic", None), ("real_to_complex", 0.1)],
)
def test_step_matches_reference_and_real_time_sr(kind, rtol, x64):
    # TimeEvol solves S theta = F of F = i Obar^† Ebar, projected onto the real
    # parameters as Re S theta = Re F for non-holomorphic and real_to_complex states,
    # whose get_SF gives the real parts only;
    # real-time SR solves the same system in least-squares form, so with matching
    # pinv regularization the steps agree. A user solver replaces the default
    # pinvh_solve(): rtol=0.1 truncates part of the spectrum of S, changing the step.
    state = make_state(kind)
    H = Heisenberg()
    te = TimeEvol(state, H, solver=None if rtol is None else pinvh_solve(rtol))
    # local-energy clipping is biased and must stay off in real-time dynamics,
    # regardless of SR's default
    assert te._grad._clip is None

    samples = make_samples(state, NS)
    S, F = te.get_SF(samples)
    _assert_sf_matches_reference(te, state, H, samples, S, F)

    step = np.asarray(te.solve_SF(S, F))
    sr = SR(state, H, imag_time=False, solver=lstsq_pinv_eig(rtol), clip=None)
    sr_step = np.asarray(sr.get_step(samples))
    assert step.shape == (state.nparams,)
    assert step.dtype == sr_step.dtype == state.dtype
    np.testing.assert_allclose(step, sr_step, rtol=1e-8, atol=1e-10)
    # raw spins are accepted as samples, also a numpy array that isn't on the devices
    raw = np.asarray(samples.spins)
    np.testing.assert_allclose(np.asarray(te.get_step(raw)), step, rtol=1e-12)


def _force_chunked(te, monkeypatch):
    def direct(samples):
        raise AssertionError("the direct S/F path is taken")

    monkeypatch.setattr(te, "_get_SF_direct", direct)


@pytest.mark.parametrize("max_parallel", [None, 2])
def test_reweight_check(max_parallel, x64, monkeypatch):
    # The samples must be drawn from |psi|^2 and are used with r = 1, on the direct
    # and the chunked path alike. The check runs after the local energy, which fills
    # psi and r of the samples carrying only prob.
    state = make_state("holomorphic")
    if max_parallel is not None:
        state = Variational(state.model, max_parallel=max_parallel)
    H = Heisenberg()
    te = TimeEvol(state, H)
    if max_parallel is not None:
        # more samples than max_parallel per device must take the chunked path
        _force_chunked(te, monkeypatch)
    samples = make_samples(state, NS)
    spins, psi = samples.spins, samples.psi

    # r = 1 up to a few percent, e.g. from a low-precision sweep reweighted towards
    # the direct forward pass, is ignored, and so is r = 0 of a sample whose
    # |psi|^2 / prob is not finite
    r = 1 + 0.03 * np.random.default_rng(0).uniform(-1, 1, NS)
    r /= r.mean()
    r[3] = 0.0
    noisy = Samples(spins, psi=psi, r=to_distributed_array(jnp.asarray(r)))
    S, F = te.get_SF(noisy)
    _assert_sf_matches_reference(te, state, H, samples, S, F)

    # samples drawn from |psi|^2 carrying only prob are accepted with r = 1
    born = Samples(spins, prob=jnp.abs(jnp.asarray(psi)) ** 2)
    S, F = te.get_SF(born)
    np.testing.assert_allclose(np.asarray(born.r), 1.0, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(born.psi), np.asarray(psi), rtol=1e-12)
    _assert_sf_matches_reference(te, state, H, samples, S, F)

    # reweighted samples raise, whether r is given or only known from prob
    with pytest.raises(ValueError, match="non-reweighted"):
        te.get_step(make_samples(state, NS, reweight=True))
    with pytest.raises(ValueError, match="non-reweighted"):
        te.get_step(prob_only(samples)[0])
    # also with a diagonal Hamiltonian, whose local energy doesn't fill psi
    with pytest.raises(ValueError, match="non-reweighted"):
        TimeEvol(state, sigma_z(0)).get_SF(prob_only(samples)[0])


@pytest.mark.filterwarnings("ignore:.*non-finite local energy")
def test_chunked_sf_matches_direct_with_nan_jacobian(x64):
    # The memory-efficient path splits each device's samples into chunks of max_parallel,
    # with a shorter last chunk for an odd number of samples per device, which enters S, F
    # and the mean Jacobian like the others.
    # In the k = pi sector psi vanishes on the translation-invariant configurations,
    # whose Jacobian is NaN and whose local energy isn't finite. The chunked path
    # zeroes the NaN entries with the warning of the direct path, so that such a
    # sample can't turn S and F into NaN, and the two paths agree.
    model = make_state("real_to_complex").model
    state = Variational(model, symm=TransND(sector=2), max_parallel=2)
    n = NS + NDEV  # NS / NDEV is even
    rng = np.random.default_rng(0)
    spins = rng.choice([-1, 1], size=(n, state.Nmodes)).astype(np.int8)
    spins[1] = 1
    spins = to_distributed_array(jnp.asarray(spins))
    # the samples with NaN in one of the two rows of the Jacobian
    is_nan = np.isnan(np.asarray(state.jacobian(spins))).reshape(n, -1)
    n_nan = np.count_nonzero(is_nan.any(axis=1))
    assert n_nan > 0
    te = TimeEvol(state, Heisenberg())
    match = rf"^{n_nan} sample\(s\) with NaN detected"
    with pytest.warns(UserWarning, match=match):
        S_ref, F_ref = te._get_SF_direct(Samples(spins))
    with pytest.warns(UserWarning, match=match):
        S, F = te._get_SF_indirect(Samples(spins))
    assert np.all(np.isfinite(np.asarray(S))) and np.all(np.isfinite(np.asarray(F)))
    tol = dict(rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(np.asarray(S), np.asarray(S_ref), **tol)
    np.testing.assert_allclose(np.asarray(F), np.asarray(F_ref), **tol)


def test_chunked_sf_of_many_parameters(x64):
    # S of more than 256 parameters is summed over the chunks as its half, by blocks
    use_dtype(jnp.complex128)
    Chain(4)
    state = Variational(SingleDense(130, R2C_ACT, dtype=jnp.float64), max_parallel=2)
    assert state.nparams > 256
    samples = make_samples(state, NS)
    S, _ = TimeEvol(state, Heisenberg())._get_SF_indirect(samples)
    J = np.asarray(state.jacobian(samples.spins))
    J = J[::2] + 1j * J[1::2]
    J = (J - J.mean(axis=0)) / np.sqrt(NS)
    S_ref = (J.conj().T @ J).real
    np.testing.assert_allclose(np.asarray(S), S_ref, rtol=0, atol=1e-12 * S_ref.max())


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("kind", ["holomorphic", "non_holomorphic", "real_to_complex"])
def test_sf_in_double_precision(kind, chunked, monkeypatch):
    # S and F of a single-precision Jacobian are the products in double precision, also
    # with x64 disabled. Every solver takes them: the default pinvh_solve(), one in
    # double or single precision and a function. The step is in the precision of the
    # parameters. Nothing is truncated with a warning. The Jacobian of the chunked
    # path is still in single precision.
    use_dtype(jnp.complex64)
    Chain(4)
    if kind == "holomorphic":
        model = RBM_Dense(2, dtype=jnp.complex64)
    elif kind == "non_holomorphic":
        model = SingleDense(2, NONHOLO_ACT, holomorphic=False, dtype=jnp.complex64)
    else:
        model = SingleDense(2, R2C_ACT, dtype=jnp.float32)
    state = Variational(model, max_parallel=2 if chunked else None)
    H = Heisenberg()
    # Whole chunks in the chunked path: a shorter last chunk is another batch size of
    # the Jacobian, whose rounding may differ from the one of all samples below.
    n = NS if chunked else NS + NDEV
    samples = make_samples(state, n)

    # the references in double precision from the same single-precision numbers
    to64 = lambda x: np.asarray(x).astype(np.complex128)
    opt = SR(state, H)
    E = to64(opt.get_Ebar(samples))
    J = to64(state.jacobian(samples.spins) if chunked else opt.get_Obar(samples))
    if kind != "holomorphic":  # the complex rows from the real ones
        J, E = J[::2] + 1j * J[1::2], E[::2] + 1j * E[1::2]
    if chunked:  # the chunked path centers the Jacobian in double precision
        J = (J - J.mean(axis=0)) / np.sqrt(n)
    S_ref, F_ref = J.conj().T @ J, 1j * (J.conj().T @ E)
    if kind != "holomorphic":
        S_ref, F_ref = S_ref.real, F_ref.real

    # the equation solved is complex for holomorphic states and real otherwise
    if kind == "holomorphic":
        eq64, eq32 = jnp.complex128, jnp.complex64
    else:
        eq64, eq32 = jnp.float64, jnp.float32
    jacobian, jac_dtypes = state.jacobian, []

    def record_dtype(*args, **kwargs):
        # the model is evaluated without x64, as in all other functions
        assert not jax.config.jax_enable_x64
        J = jacobian(*args, **kwargs)
        jac_dtypes.append(J.dtype)
        return J

    monkeypatch.setattr(state, "jacobian", record_dtype)
    solvers = [None, pinvh_solve(dtype=eq64), pinvh_solve(dtype=eq32), lambda S, F: F]
    te = TimeEvol(state, H)
    if chunked:
        _force_chunked(te, monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        S, F = te.get_SF(samples)
        steps = [TimeEvol(state, H, solver).solve_SF(S, F) for solver in solvers]
    assert S.dtype == F.dtype == eq64
    for x, ref in ((S, S_ref), (F, F_ref)):
        atol = 1e-12 * np.max(np.abs(ref))
        np.testing.assert_allclose(np.asarray(x), ref, rtol=0, atol=atol)
    for step in steps:
        assert step.shape == (state.nparams,) and step.dtype == state.dtype
    assert jac_dtypes and all(dtype == eq32 for dtype in jac_dtypes)
    assert jnp.zeros(()).dtype == jnp.float32
