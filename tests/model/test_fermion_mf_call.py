"""
Direct evaluation (``__call__``) of the mean-field models in
``quantax.model.fermion_mf`` against closed-form equivalent models, on every
configuration of small fixed-particle-number sectors, and on a spin chain without
:math:`S^z` conservation.
"""

import itertools
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from quantax.sites import Chain, Lattice
from quantax.global_defs import PARTICLE_TYPE
from quantax.model import (
    GeneralDet,
    RestrictedDet,
    UnrestrictedDet,
    GeneralPf,
    BCS,
)

from _dtype import use_dtype
from _fermion import pfaffian


def _sector_configs(L, N):
    """All +-1 configurations of N fermions on L modes."""
    configs = []
    for occ in itertools.combinations(range(L), N):
        s = -np.ones(L)
        s[list(occ)] = 1
        configs.append(s)
    return np.stack(configs)


def _spinful_sector_configs(L, Nup, Ndn):
    up, dn = _sector_configs(L, Nup), _sector_configs(L, Ndn)
    return np.concatenate(
        [np.repeat(up, len(dn), axis=0), np.tile(dn, (len(up), 1))], axis=1
    )


def _translate_amplitudes(lattice, shift, occs, psi):
    """
    <n|T|psi> on the Fock states |n> = prod_{i in n, ascending} c^†_i |0>, for the
    translation T c^†_i T^-1 = phi_i c^†_g(i) by ``shift`` sites built from the
    convention: a creation operator crossing the anti-periodic boundary picks up a
    sign.
    """
    L = lattice.Nsites
    x = np.arange(L) + shift
    phi = float(lattice.boundary[0]) ** (x // L)
    g = np.concatenate([x % L, x % L + L])
    phi = np.concatenate([phi, phi])
    row = {occ: k for k, occ in enumerate(occs)}
    out = np.zeros(len(occs))
    for k, occ in enumerate(occs):
        new = g[list(occ)]
        order = np.argsort(new)
        pairs = itertools.combinations(order.tolist(), 2)
        inversions = sum(a > b for a, b in pairs)
        target = tuple(new[order].tolist())
        out[row[target]] += (-1) ** inversions * np.prod(phi[list(occ)]) * psi[k]
    return out


@pytest.mark.parametrize(
    "model_cls", [GeneralPf, BCS, GeneralDet, RestrictedDet, UnrestrictedDet]
)
def test_sublattice_state_is_translation_invariant(x64, model_cls):
    # Brute force on all 36 configurations of 2 + 2 fermions on 4 sites: the
    # mean-field state with a two-site sublattice is invariant under the translation
    # by two sites, including the signs of the anti-periodic boundary, and not by
    # one site.
    L = 4
    dtype = jnp.float64
    use_dtype(dtype)
    lattice = Chain(L, -1, PARTICLE_TYPE.spinful_fermion, Nparticles=(2, 2))
    model = model_cls(sublattice=(2,), dtype=dtype)

    ups = list(itertools.combinations(range(L), 2))
    occs = [u + (d[0] + L, d[1] + L) for u in ups for d in ups]
    configs = -np.ones((len(occs), 2 * L), np.float32)
    for s, occ in zip(configs, occs):
        s[list(occ)] = 1
    psi = _amplitudes(model, jnp.asarray(configs))
    assert psi.dtype == dtype  # real
    scale = np.abs(psi).max()
    T2 = _translate_amplitudes(lattice, 2, occs, psi)
    np.testing.assert_allclose(T2, psi, rtol=0, atol=1e-12 * scale)
    T1 = _translate_amplitudes(lattice, 1, occs, psi)
    assert np.abs(T1 - psi).max() > 1e-3 * scale


@pytest.mark.parametrize(
    "model_cls, sublattice, eigval",
    [
        (GeneralDet, 2, 1),
        (RestrictedDet, 2, 1),
        (UnrestrictedDet, 2, 1),
        (GeneralPf, 2, 1),
        (BCS, 2, 1),
        # The translation by one site permutes the 4 partons in one odd cycle. In a
        # determinant, the same permutation of the orbitals cancels its sign.
        (GeneralDet, 1, 1),
        (GeneralPf, 1, -1),
        (BCS, 1, -1),
    ],
)
def test_sublattice_translation_eigenvalue_for_spins(
    x64, model_cls, sublattice, eigval
):
    # psi(T s) = eigval * psi(s) on the configurations of 4 spins. Only GeneralDet and
    # GeneralPf work without Sz conservation.
    L = 4
    use_dtype(jnp.float64)
    if model_cls in (GeneralDet, GeneralPf):
        Chain(L)
        spins = np.concatenate([_sector_configs(L, Nup) for Nup in range(L + 1)])
    else:
        Chain(L, Nparticles=(2, 2))
        spins = _sector_configs(L, 2)
    model = model_cls(sublattice=(sublattice,), dtype=jnp.float64)
    translated = np.roll(spins, sublattice, axis=1)
    psi, psi_T = np.split(
        _amplitudes(model, jnp.asarray(np.concatenate([spins, translated]))), 2
    )
    scale = np.abs(psi).max()
    assert scale > 1e-6
    np.testing.assert_allclose(psi_T, eigval * psi, rtol=0, atol=1e-12 * scale)


def _amplitudes(model, spins):
    return np.asarray(jax.jit(jax.vmap(lambda s: model(s).value()))(spins))


@pytest.mark.parametrize("model_cls", [GeneralDet, GeneralPf])
def test_fermion_amplitude_matches_formula(model_cls, x64):
    r"""
    ``GeneralDet`` is :math:`\mathrm{det}(U[n])` and ``GeneralPf`` is
    :math:`\mathrm{pf}(F[n, n])`, with the occupied modes :math:`n` in ascending
    order, times the QuSpin reordering sign :math:`(-1)^{N(N-1)/2}`, which is odd
    for N = 6. Complex parameters tell a transpose from an adjoint.
    """
    use_dtype(jnp.complex128)
    L, N = 8, 6
    Chain(L, boundary=1, particle_type=PARTICLE_TYPE.spinless_fermion, Nparticles=N)
    spins = _sector_configs(L, N)  # 28 configurations
    rng = np.random.default_rng(2)
    if model_cls is GeneralDet:
        U = rng.standard_normal((L, N)) + 1j * rng.standard_normal((L, N))
        model = GeneralDet(U=jnp.asarray(U))
        amplitude = lambda idx: np.linalg.det(U[idx])
    else:
        A = rng.standard_normal((L, L)) + 1j * rng.standard_normal((L, L))
        F = A - A.T
        model = GeneralPf(F=jnp.asarray(F))
        amplitude = lambda idx: pfaffian(F[np.ix_(idx, idx)])

    expected = [-amplitude(np.flatnonzero(s > 0)) for s in spins]
    psi = _amplitudes(model, jnp.asarray(spins))
    np.testing.assert_allclose(psi, expected, rtol=1e-10)


@pytest.mark.parametrize(
    "restricted, Nparticles",
    [(True, (2, 2)), (False, (3, 1))],
    ids=["restricteddet", "unrestricteddet"],
)
def test_spin_resolved_det_matches_block_generaldet(x64, restricted, Nparticles):
    # A spin-resolved determinant is the GeneralDet of the block-diagonal orbitals
    # [[Uup, 0], [0, Udn]], with the same reordering sign. Complex orbitals tell a
    # transpose from an adjoint, and unequal populations the two spins apart.
    use_dtype(jnp.complex128)
    L = 4
    Chain(L, 1, PARTICLE_TYPE.spinful_fermion, Nparticles)
    rng = np.random.default_rng(3)

    def cplx(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    if restricted:
        Uup = Udn = cplx((L, Nparticles[0]))
        model = RestrictedDet(U=jnp.asarray(Uup))
    else:
        Uup, Udn = (cplx((L, n)) for n in Nparticles)
        model = UnrestrictedDet(U=(jnp.asarray(Uup), jnp.asarray(Udn)))
    Nup, Ndn = Nparticles
    U_block = np.block([[Uup, np.zeros((L, Ndn))], [np.zeros((L, Nup)), Udn]])
    spins = jnp.asarray(_spinful_sector_configs(L, Nup, Ndn))
    psi = _amplitudes(model, spins)
    expected = _amplitudes(GeneralDet(U=jnp.asarray(U_block)), spins)
    np.testing.assert_allclose(psi, expected, rtol=1e-10)
    assert np.abs(psi).min() > 1e-6


def test_bcs_matches_block_generalpf(x64):
    r"""
    The BCS pairing det(F[up, dn]) is the Pfaffian of [[0, F], [-F^T, 0]], since
    pf([[0, B], [-B^T, 0]]) = (-1)^{n(n-1)/2} det(B). This pins the reordering sign
    of ``BCS``, which its low-rank updates must reproduce.
    """
    use_dtype(jnp.complex128)
    L = 4
    Chain(L, boundary=1, particle_type=PARTICLE_TYPE.spinful_fermion, Nparticles=(2, 2))
    # 36 configurations, n = 2 has an odd reordering sign
    spins = jnp.asarray(_spinful_sector_configs(L, 2, 2))
    rng = np.random.default_rng(1)
    F = rng.standard_normal((L, L)) + 1j * rng.standard_normal((L, L))
    Fpf = np.block([[np.zeros((L, L)), F], [-F.T, np.zeros((L, L))]])

    psi_sp = _amplitudes(BCS(F=jnp.asarray(F)), spins)
    psi_pf = _amplitudes(GeneralPf(F=jnp.asarray(Fpf)), spins)
    np.testing.assert_allclose(psi_sp, psi_pf, rtol=1e-10)


@pytest.mark.parametrize("model_cls", [GeneralDet, GeneralPf])
def test_spin_amplitude_is_site_ordered_projection(model_cls, x64):
    """
    On a spin lattice, the mean-field amplitudes are the Gutzwiller projection with one
    parton per site created in site order, in which the spin operators have no fermion
    signs. The QuSpin ordering is the reverse, with the sign +1 for 4 partons.
    """
    use_dtype(jnp.float64)
    L = 4
    Chain(L, boundary=1)  # no Sz conservation, 16 configurations
    spins = np.array(list(itertools.product([1.0, -1.0], repeat=L)))
    rng = np.random.default_rng(3)
    if model_cls is GeneralDet:
        U = rng.standard_normal((2 * L, L))
        model = GeneralDet(U=jnp.asarray(U))
        amplitude = lambda rows: np.linalg.det(U[rows])
    else:
        A = rng.standard_normal((2 * L, 2 * L))
        F = A - A.T
        model = GeneralPf(F=jnp.asarray(F))
        amplitude = lambda rows: pfaffian(F[np.ix_(rows, rows)])

    expected = []
    for s in spins:
        rows = [i if s[i] > 0 else L + i for i in range(L)]
        expected.append(amplitude(rows))
    psi = _amplitudes(model, jnp.asarray(spins))
    np.testing.assert_allclose(psi, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("model_cls", [RestrictedDet, BCS])
def test_projected_singlet_is_spin_singlet(model_cls, x64):
    # Doubly occupied orbitals and a symmetric pairing are spin singlets, and so are
    # their Gutzwiller projections: S^+ |psi> = 0, i.e. for each of the 4 configurations
    # with 3 up spins, the amplitudes with one of them flipped down sum to zero. The
    # two sites per cell distinguish the site order from other channel-last orders.
    use_dtype(jnp.float64)
    Lattice((2,), [[1.0]], [[0.0], [0.3]], Nparticles=(2, 2))
    rng = np.random.default_rng(4)
    if model_cls is RestrictedDet:
        model = RestrictedDet(U=jnp.asarray(rng.standard_normal((4, 2))))
    else:
        F = rng.standard_normal((4, 4))
        model = BCS(F=jnp.asarray(F + F.T))
    spins = _sector_configs(4, 2)
    psi = dict(zip(map(tuple, spins), _amplitudes(model, jnp.asarray(spins))))
    scale = max(map(abs, psi.values()))
    assert scale > 1e-6
    for s in _sector_configs(4, 3):
        flipped = s - 2 * np.eye(4)[s > 0]
        total = sum(psi[tuple(x)] for x in flipped)
        np.testing.assert_allclose(total, 0, atol=1e-12 * scale)
