"""
Construction-level tests for the mean-field models in ``quantax.model.fermion_mf``.

These complement the amplitude-level checks in ``test_fermion_mf_call.py`` and
``test_fermion_mf_ref.py`` by pinning the parameter-init logic: the Fermi-sea default
orbitals and their spin block structure, the storage of complex parameters as real
numbers, the sublattice-constrained pairing matrices, and the input-validation error
paths. They also guard the shared initializers ``_init_det_orbs`` /
``_init_paired_orbs`` that the determinant and Pfaffian models build on, on spinful
and spinless systems.
"""

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import pytest
from quantax.sites import Chain, Sites
from quantax.symmetry import Translation
from quantax.global_defs import PARTICLE_TYPE
from quantax.model import GeneralDet, GeneralPf, SingletPair
from quantax.model.fermion_mf import _init_det_orbs, _init_paired_orbs


# --------------------------------------------------------------------------- #
# helpers (one lattice per test; conftest resets Sites._SITES between tests)
# --------------------------------------------------------------------------- #
def _spinless_chain(L=6, N=3):
    return Chain(
        L, boundary=1, particle_type=PARTICLE_TYPE.spinless_fermion, Nparticles=N
    )


def _spinful_chain(L=4, Nparticles=(2, 2)):
    return Chain(
        L,
        boundary=1,
        particle_type=PARTICLE_TYPE.spinful_fermion,
        Nparticles=Nparticles,
    )


def _hopping(L):
    """Nearest-neighbour hopping matrix of a periodic chain, h_ij = -1."""
    h = np.zeros((L, L))
    i = np.arange(L)
    h[i, (i + 1) % L] = h[(i + 1) % L, i] = -1.0
    return h


def _orbital_energy(U, h):
    """Hopping energy tr(h rho) of the Slater determinant of the columns of U."""
    U = np.asarray(U)
    rho = U @ np.linalg.inv(U.conj().T @ U) @ U.conj().T
    return np.trace(h @ rho).real


# --------------------------------------------------------------------------- #
# Fermi-sea default orbitals
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "Nparticles, Nup, Ndn",
    [((2, 1), 2, 1), (4, 2, 2), (3, 1, 2)],
    ids=["tuple", "int-even", "int-odd"],
)
def test_init_det_orbs_spinful_shape_and_block_diagonal(Nparticles, Nup, Ndn):
    # For spinful systems the orbital matrix is block-diagonal in spin: the spin-up
    # rows carry no weight on the spin-down columns and vice versa. The int case
    # splits Ntotal as (Ntotal // 2, Ntotal - Ntotal // 2), matching GeneralDet.
    # on a non-lattice Sites the spinless orbitals are random instead of a Fermi sea
    sites = Sites(4, particle_type=PARTICLE_TYPE.spinful_fermion, Nparticles=Nparticles)
    L = sites.Nsites
    U = np.asarray(_init_det_orbs(jnp.float32))
    assert U.shape == (sites.Nfmodes, sites.Ntotal) == (8, Nup + Ndn)
    # up rows (0:L) must be zero on the down columns (Nup:)
    assert np.abs(U[:L, Nup:]).max() == 0.0
    # down rows (L:) must be zero on the up columns (:Nup)
    assert np.abs(U[L:, :Nup]).max() == 0.0


# spinful Nparticles or the number of spinless fermions
_FERMI_SEA_CASES = {"spinless": 3, "spinful": (3, 1)}


@pytest.mark.parametrize("case", _FERMI_SEA_CASES)
def test_default_orbitals_fill_the_fermi_sea(case):
    # The default orbitals are the lowest tight-binding orbitals plus 10% noise, so
    # the hopping energy is close to the exact Fermi sea. The 6-site chain is closed
    # shell for 3 and 1 fermions (levels -2 | -1, -1 | 1, 1, 2): a wrong orbital
    # choice costs >= 1 (>= 2 for 3 fermions), while the noise costs < 0.14 (60
    # seeds).
    Nparticles = _FERMI_SEA_CASES[case]
    L = 6
    h = _hopping(L)
    E0 = np.cumsum(np.linalg.eigvalsh(h))  # E0[n - 1]: Fermi sea of n fermions
    if isinstance(Nparticles, int):
        _spinless_chain(L, Nparticles)
        hopping, E_sea = h, E0[2]
    else:
        # unequal populations tell the spin-up and spin-down orbitals apart
        _spinful_chain(L, Nparticles)
        hopping, E_sea = np.kron(np.eye(2), h), E0[2] + E0[0]

    U = GeneralDet().U_full
    # the lower bound is variational, up to the float32 rounding of the orbitals
    assert E_sea - 1e-6 < _orbital_energy(U, hopping) < E_sea + 0.5


# --------------------------------------------------------------------------- #
# complex parameters stored as real numbers (real dtype, complex out_dtype)
# --------------------------------------------------------------------------- #
def _cplx(rng, shape):
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


# model factories on a (2, 2) spinful 4-site chain: Nfmodes = 8, Ntotal = 4
_REAL_TO_CPL_CASES = {
    "generaldet": lambda rng, **kw: GeneralDet(U=_cplx(rng, (8, 4)), **kw),
    "generalpf": lambda rng, **kw: GeneralPf(F=_cplx(rng, (8, 8)), **kw),
    "singletpair": lambda rng, **kw: SingletPair(F=_cplx(rng, (4, 4)), **kw),
}


@pytest.mark.parametrize("case", _REAL_TO_CPL_CASES)
def test_real_dtype_complex_out_dtype_stores_real_and_imag(case):
    # With a real dtype and a complex out_dtype the complex parameters are stored as
    # stacked (real, imag) parts; the full matrices must reproduce the complex input
    # exactly, and the model is not holomorphic in its real parameters.
    _spinful_chain(4, (2, 2))
    make = _REAL_TO_CPL_CASES[case]

    @eqx.filter_jit
    def build(**dtypes):
        # with explicit parameters the construction is a pure function, so it is
        # jitted: one compilation instead of a dozen eager ones
        model = make(np.random.default_rng(0), **dtypes)
        names = [name for name in ("U_full", "F_full") if hasattr(model, name)]
        return model, [getattr(model, name) for name in names]

    cpl, cpl_full = build(dtype=jnp.complex64)
    split, split_full = build(dtype=jnp.float32, out_dtype=jnp.complex64)
    assert cpl.holomorphic and not split.holomorphic

    params = jax.tree.leaves(eqx.filter(split, eqx.is_inexact_array))
    assert all(p.dtype == jnp.float32 for p in params)
    assert len(jax.tree.leaves(split_full)) > 0
    for x, y in zip(jax.tree.leaves(cpl_full), jax.tree.leaves(split_full)):
        assert y.dtype == jnp.complex64
        np.testing.assert_allclose(y, x, rtol=1e-6)


# --------------------------------------------------------------------------- #
# input validation
# --------------------------------------------------------------------------- #
# wrong parameter shapes on a (2, 2) spinful 4-site chain: Nfmodes = 8, Ntotal = 4
_WRONG_SHAPES = {
    "generaldet": (lambda: GeneralDet(U=jnp.zeros((8, 3))), "Expected U"),
    "generalpf": (lambda: GeneralPf(F=jnp.zeros((8, 9))), "Expected F"),
    "singletpair": (lambda: SingletPair(F=jnp.zeros((4, 5))), "Expected F"),
}


@pytest.mark.parametrize("case", _WRONG_SHAPES)
def test_rejects_wrong_parameter_shape(case):
    _spinful_chain(4, (2, 2))
    make, match = _WRONG_SHAPES[case]
    with pytest.raises(ValueError, match=match):
        make()


# unsupported systems: (lattice, constructor, error, message)
_UNSUPPORTED = {
    "generaldet-no-fixed-N": (
        lambda: Chain(4, particle_type=PARTICLE_TYPE.spinless_fermion),
        GeneralDet,
        ValueError,
        "fixed amount of particles",
    ),
    "singletpair-spinless": (
        _spinless_chain,
        SingletPair,
        ValueError,
        "SingletPair only works for spinful",
    ),
}


@pytest.mark.parametrize("case", _UNSUPPORTED)
def test_rejects_unsupported_system(case):
    make_sites, make_model, error, match = _UNSUPPORTED[case]
    make_sites()
    with pytest.raises(error, match=match):
        make_model()


# --------------------------------------------------------------------------- #
# Pfaffian families: default pairing, sublattice constraint
# --------------------------------------------------------------------------- #
def test_default_spinful_pairing_is_a_singlet():
    # The default pairing is a singlet, F = [[0, F0], [-F0^T, 0]] with a symmetric
    # F0: the same-spin blocks and the antisymmetric part of F0 carry only the 10%
    # noise, and SingletPair starts from the same F0 as GeneralPf. These ratios stay
    # below 0.15 (60 seeds), and pairing up_k with down_{k+1} instead gives an
    # antisymmetric part >= 0.9.
    # The pairs carry zero momentum, so F0 is translation invariant up to the noise
    # (relative change < 0.2, 60 seeds).
    L = 4
    _spinful_chain(L, (2, 2))
    models = [GeneralPf(), SingletPair()]
    # one compilation instead of many eager ones
    F_full = eqx.filter_jit(lambda ms: [m.F_full for m in ms])(models)
    F_pf, F_singlet = map(np.asarray, F_full)
    F0 = F_pf[:L, L:]
    singlet = np.abs(F0).mean()
    assert np.abs(F_pf[:L, :L]).mean() < 0.3 * singlet
    assert np.abs(F_pf[L:, L:]).mean() < 0.3 * singlet
    T = (np.arange(L) + 1) % L  # translation by one site
    for F in [F0, F_singlet]:
        assert np.linalg.norm(F - F.T) < 0.3 * np.linalg.norm(F + F.T)
        assert np.linalg.norm(F[T][:, T] - F) < 0.5 * np.linalg.norm(F)
    assert np.linalg.norm(F_singlet - F0) < 0.3 * np.linalg.norm(F0)

    # Complex orbitals are plane waves, so zero momentum needs phi_k(up) paired with
    # phi_k^*(down), i.e. k with -k; pairing phi_k(up) with phi_k(down) has momentum
    # 2k and gives F0 = delta_{x+y,0}. The noise-free F0 is checked to save the
    # compilations of the complex models.
    F0 = np.asarray(_init_paired_orbs(jnp.complex64))
    np.testing.assert_allclose(F0, F0.T, atol=1e-6)
    np.testing.assert_allclose(F0[T][:, T], F0, atol=1e-6)


def test_default_spinless_pairing_is_random():
    # Spinless fermions have no singlets to pair, so the default Pfaffian is a random
    # antisymmetric matrix, with an independent draw for each model.
    sites = _spinless_chain(6, 3)
    M = sites.Nfmodes
    F1, F2 = eqx.filter_jit(lambda ms: [m.F_full for m in ms])(
        [GeneralPf(), GeneralPf()]
    )
    assert F1.shape == (M, M)
    np.testing.assert_array_equal(F1, -F1.T)
    assert np.abs(F1 - F2).max() > 0.1 * np.abs(F1).max()


def _assert_translation_invariant(F_full, L, shift_sites=2):
    """F_full(T i, T j) = F_full(i, j) for T a shift by two sites, but not by one."""
    F_full = np.asarray(F_full)
    M = F_full.shape[0]

    def shift(d):  # i -> i + d within each spin block
        return (np.arange(M) % L + d) % L + np.arange(M) // L * L

    T = shift(shift_sites)
    np.testing.assert_array_equal(F_full[T][:, T], F_full)
    # still generic within the orbit structure: one-site shifts are no symmetry
    T1 = shift(1)
    assert not np.allclose(F_full[T1][:, T1], F_full)


def test_sublattice_pairing_is_translation_invariant():
    # A sublattice (2,) shares the pairing amplitudes between pairs related by a
    # translation of two sites, with one parameter per orbit of site pairs. The spin
    # label is an extra sublattice index of GeneralPf (4 x 4 x 3 orbits), while
    # SingletPair pairs up with down sites (2 x 2 x 3 orbits).
    L = 6
    _spinful_chain(L, (3, 3))
    rng = np.random.default_rng(1)
    F = rng.standard_normal((2 * L, 2 * L))
    F = jnp.asarray(F - F.T)
    F_sp = jnp.asarray(rng.standard_normal((L, L)))
    sublattice = Translation(np.diag((2,)))

    # the construction from explicit parameters is jitted, see above
    @eqx.filter_jit
    def build():
        pf = GeneralPf(F=F, sublattice=sublattice)
        sp = SingletPair(F=F_sp, sublattice=sublattice)
        return pf.F, pf.F_full, sp.F, sp.F_full

    pf_params, pf_full, sp_params, sp_full = build()
    assert pf_params.size == 4 * 4 * 3
    _assert_translation_invariant(pf_full, L)
    assert sp_params.size == 2 * 2 * 3
    _assert_translation_invariant(sp_full, L)

    # a tuple is the shape of the unit cell
    np.testing.assert_array_equal(GeneralPf(F=F, sublattice=(2,)).F, pf_params)
    with pytest.raises(ValueError, match="Invalid sublattice type"):
        GeneralPf(F=F, sublattice=2)
