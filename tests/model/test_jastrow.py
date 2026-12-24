"""
Tests for ``quantax.model.jastrow``: the traditional two-body ``Jastrow`` factor and
the ``GeneralJastrowMF`` wrapper that multiplies a network factor onto a mean-field
state.

These pin the pieces that are easy to break silently:

- the sublattice-invariant parametrization of ``W`` (parameter sharing, symmetry, and
  the number of free parameters), mirroring the index logic of the mean-field models;
- the *different* forward formulas for spin and fermion systems -- spins couple the
  :math:`\\pm 1` configuration while fermions couple the :math:`0/1` occupations
  (density-density / Gutzwiller form);
- ``GeneralJastrowMF`` reducing to the plain product ``net * mf`` by default, its
  argument checks and network output sizes, the inherited ``holomorphic`` flag, and
  the accelerated ``ref_forward`` path agreeing with ``__call__``;
- the sublattice-symmetrized ``GeneralJastrowMF`` being the momentum projection of the
  product state ``J_0 * mf``, with characters and fermion signs (and without them for
  spins), for a sublattice of the whole lattice or a part of it, and its accelerated
  update of the reference states of all translated configurations.

Model evaluations are jitted and vmapped over configurations: eager evaluation compiles
every primitive separately, which costs several times more. Every check jits a fresh
closure, because the models read the global lattice while tracing: a cached trace from
a test on another lattice with equal array shapes would silently be reused.
"""

from itertools import product
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import pytest
from quantax.sites import Square, Chain
from quantax.global_defs import PARTICLE_TYPE, get_sites, get_lattice
from quantax.symmetry import TransND
from quantax.model import (
    Jastrow,
    GeneralJastrowMF,
    GeneralPf,
    BCS,
    GeneralDet,
    UnrestrictedDet,
)
from _dtype import use_dtype


# --------------------------------------------------------------------------- #
# helpers (one lattice per test; conftest resets Sites._SITES between tests)
# --------------------------------------------------------------------------- #
def _one_site():
    """The sublattice of one site along each axis, i.e. translation invariance."""
    return (1,) * get_lattice().ndim


def _spin_square():
    return Square(2, boundary=1)  # spin: Nmodes = Nsites = 4, ncells = 4


def _spin_chain():
    return Chain(4, boundary=1)  # spin: Nmodes = ncells = 4


def _spinless_chain():
    return Chain(
        4, boundary=1, particle_type=PARTICLE_TYPE.spinless_fermion, Nparticles=2
    )


def _spinful_chain():
    return Chain(
        4, boundary=1, particle_type=PARTICLE_TYPE.spinful_fermion, Nparticles=(2, 2)
    )


_LATTICES = {
    "spin": _spin_square,
    "spin chain": _spin_chain,
    "spinless": _spinless_chain,
    "spinful": _spinful_chain,
}


def _all_configs():
    """Every +-1 configuration of the modes (particle numbers are not imposed)."""
    return jnp.array(list(product([1, -1], repeat=get_sites().Nmodes)), jnp.float32)


def _spinful_configs():
    """All 36 configurations of the spinful chain with (2, 2) fermions."""
    s = np.asarray(_all_configs()) > 0
    keep = (s[:, :4].sum(axis=1) == 2) & (s[:, 4:].sum(axis=1) == 2)
    return _all_configs()[keep]


def _spinful_hops():
    """A chain of single hops on the spinful chain, an up hop and a down hop 0 -> 3,
    both across the periodic boundary. The amplitudes stay >= 2e-3 of the largest
    one, while the near-free-fermion reference is tiny on many other configs."""
    occs = [((0, 1), (0, 1)), ((1, 3), (0, 1)), ((1, 3), (1, 3))]
    configs = -np.ones((3, 8), np.float32)
    for s, (up, dn) in zip(configs, occs):
        s[list(up)] = 1
        s[4 + np.asarray(dn)] = 1
    return jnp.asarray(configs)


def _spin_hops():
    """A chain of 2-spin exchanges on the spin chain, 1100 -> 1010 -> 0011, the last
    one across the periodic boundary."""
    s = [[1, 1, -1, -1], [1, -1, 1, -1], [-1, -1, 1, 1]]
    return jnp.asarray(s, jnp.float32)


def _rows(configs, *states):
    """Positions of the states in configs, to read their direct amplitudes from one
    vmapped evaluation instead of compiling a separate call for each."""
    configs = np.asarray(configs)
    return [np.flatnonzero((configs == np.asarray(s)).all(axis=1))[0] for s in states]


def _values(model, configs):
    return eqx.filter_jit(lambda m, x: jax.vmap(m)(x).value())(model, configs)


# --------------------------------------------------------------------------- #
# Jastrow: parameter sharing and W structure
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "lattice, n_free, n_trans",
    [
        # spin 2x2: Nmodes**2 = 16 free entries, one per displacement with translations
        ("spin", 16, 4),
        # spinful fermions get distinct up/down channels, so a translation-invariant W
        # has (2 spin channels)**2 * ncells = 16 parameters, not just ncells = 4
        ("spinful", 64, 16),
    ],
)
def test_jastrow_param_sharing(lattice, n_free, n_trans):
    _LATTICES[lattice]()
    assert Jastrow(dtype=jnp.float32).W.size == n_free
    J = Jastrow(sublattice=_one_site(), dtype=jnp.float32)
    assert J.W.size == n_trans
    W = np.asarray(J.W_full)
    Nmodes = get_sites().Nmodes
    assert W.shape == (Nmodes, Nmodes)
    np.testing.assert_allclose(W, W.T, atol=1e-6)
    # invariant under every lattice translation (acting on both spin blocks), which
    # makes the amplitude exp(x W x / 2) translation invariant as well
    for p in np.asarray(TransND()._perm):
        np.testing.assert_allclose(W[np.ix_(p, p)], W, atol=1e-6)


# --------------------------------------------------------------------------- #
# Jastrow: forward formula (spin uses s_i, fermion uses occupations n_i)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "lattice, dtype",
    [
        ("spin", jnp.float32),
        ("spin", jnp.complex64),
        ("spinless", jnp.float32),
        ("spinful", jnp.float32),
    ],
)
def test_jastrow_forward_matches_quadratic_form(lattice, dtype):
    # psi = exp(x W x / 2) on every configuration, with x = s for spins and the
    # occupations n = (s + 1) / 2 for fermions. Using s for fermions would differ on
    # every config with an empty mode. A complex W gives a holomorphic factor whose
    # phase must be kept by the LogArray output.
    _LATTICES[lattice]()
    J = Jastrow(dtype=dtype)
    complex_ = jnp.issubdtype(dtype, jnp.complexfloating)
    assert J.holomorphic == complex_
    assert J.W.dtype == dtype
    configs = _all_configs()
    x = np.asarray(configs, dtype=np.float64)
    if get_sites().is_fermion:
        x = (x + 1) / 2
    W = np.asarray(J.W_full).astype(np.complex128)
    expected = np.exp(0.5 * np.einsum("bi,ij,bj->b", x, W, x))
    if complex_:  # a genuine, configuration-dependent phase
        assert np.ptp(np.angle(expected)) > 1e-3
    np.testing.assert_allclose(np.asarray(_values(J, configs)), expected, rtol=1e-5)


# --------------------------------------------------------------------------- #
# GeneralJastrowMF: flags and arguments
# --------------------------------------------------------------------------- #
def test_generaljastrowmf_holomorphic_requires_both_complex():
    # Only the `holomorphic` attributes are read; a missing one counts as False.
    _spin_square()
    real, cplx = SimpleNamespace(holomorphic=False), SimpleNamespace(holomorphic=True)
    assert GeneralJastrowMF(cplx, cplx).holomorphic is True
    assert GeneralJastrowMF(real, cplx).holomorphic is False
    assert GeneralJastrowMF(cplx, real).holomorphic is False
    assert GeneralJastrowMF(cplx, SimpleNamespace()).holomorphic is False


def test_generaljastrowmf_sublattice_arguments():
    # The sublattice is the one of the reference state, which is only summed over
    # with use_sublattice=True and needed for it. A subsector needs it too, and is
    # bounded by the sizes.
    _spin_square()
    net = SimpleNamespace()
    mf = SimpleNamespace(sublattice=(1, 2))
    assert GeneralJastrowMF(net, mf).sublattice == (1, 2)
    assert GeneralJastrowMF(net, mf, use_sublattice=True).sublattice == (1, 2)
    assert GeneralJastrowMF(net, SimpleNamespace()).sublattice is None
    GeneralJastrowMF(net, mf, use_sublattice=True, subsector=(0, 1))
    for no_subl in [SimpleNamespace(), SimpleNamespace(sublattice=None)]:
        with pytest.raises(ValueError, match="`fermion_mf` with a sublattice"):
            GeneralJastrowMF(net, no_subl, use_sublattice=True)
    with pytest.raises(ValueError, match="needs `use_sublattice=True`"):
        GeneralJastrowMF(net, mf, subsector=(0, 1))
    # an integer is the subsector of every axis, out of range for the size 1
    for subsector in [1, (0, 2), (0, -1)]:
        with pytest.raises(ValueError, match="smaller than the sublattice sizes"):
            GeneralJastrowMF(net, mf, use_sublattice=True, subsector=subsector)


def test_generaljastrowmf_sublattice_needs_translations():
    # an open axis has no translations, and the sublattice spans its whole extent
    Chain(4, boundary=0)
    mf = SimpleNamespace(sublattice=(4,))
    with pytest.raises(ValueError, match="boundaries along all axes"):
        GeneralJastrowMF(SimpleNamespace(), mf, use_sublattice=True)


@pytest.mark.parametrize("mf_cls", [GeneralPf, BCS])
def test_generaljastrowmf_rejects_sign_changing_pairing(mf_cls):
    # The translation by 3 sites permutes the 12 partons in 3 odd cycles of length 4, so
    # the paired states have the eigenvalue -1, while a sum over the cell assumes 1
    net = SimpleNamespace()
    Chain(12, Nparticles=(6, 6))
    mf = mf_cls(sublattice=(3,))
    with pytest.raises(ValueError, match="translation by 3 sites along the axis 0"):
        GeneralJastrowMF(net, mf, use_sublattice=True)
    # accepted without the sum, with the suggested sublattice (6 cycles of length 2),
    # and for a determinant
    GeneralJastrowMF(net, mf)
    GeneralJastrowMF(net, mf_cls(sublattice=(6,)), use_sublattice=True)
    GeneralJastrowMF(net, GeneralDet(sublattice=(3,)), use_sublattice=True)


def test_generaljastrowmf_accepts_pairing_of_fermions():
    # the translation of fermions is the one of the pairing, without another sign
    Chain(6, 1, PARTICLE_TYPE.spinful_fermion, Nparticles=(3, 3))
    for mf_cls in (GeneralPf, BCS):
        mf = mf_cls(sublattice=(3,))
        GeneralJastrowMF(SimpleNamespace(), mf, use_sublattice=True)


def test_generaljastrowmf_net_output_size():
    # one value without the sublattice, and one per translation within the sublattice
    # cell with it, checked while tracing
    _spinful_chain()
    pf = GeneralPf(sublattice=(2,))
    s = _spinful_hops()[0]

    def two(s):
        return jnp.ones(2)

    def trace(gj):
        jax.eval_shape(lambda s: gj(s), s)

    trace(GeneralJastrowMF(two, pf, use_sublattice=True))
    with pytest.raises(ValueError, match="network output of size 2"):
        trace(GeneralJastrowMF(Jastrow(), pf, use_sublattice=True))
    with pytest.raises(ValueError, match="network output of size 1"):
        trace(GeneralJastrowMF(two, pf))


# --------------------------------------------------------------------------- #
# GeneralJastrowMF without the sublattice: product form and accelerated update
# --------------------------------------------------------------------------- #
# The GeneralJastrowMF checks below share the spinful chain (and its TransND and
# GeneralPf constructions) with the Jastrow tests above, since every new lattice costs
# a fresh set of eager compilations.
def _product_and_ref_forward(gj, jas, pf, configs, s0, s1, s2):
    rows = _rows(configs, s0, s1, s2)

    @eqx.filter_jit
    def check(gj, jas, pf, configs):
        psi = jax.vmap(gj)(configs).value()
        product_ = jax.vmap(lambda s: pf(s) * jas(s))(configs).value()
        psi0, internal = gj.init_internal(s0)
        psi1, internal1 = gj.ref_forward(s1, s0, {"nflips": 2}, internal, True)
        psi2 = gj.ref_forward(s2, s1, {"nflips": 2}, internal1, False)
        ref = jnp.stack([x.value() for x in (psi0, psi1, psi2)])
        return psi, product_, ref, psi[np.array(rows)]

    return map(np.asarray, check(gj, jas, pf, configs))


def test_generaljastrowmf_without_sublattice_is_product():
    # By default the wavefunction is simply net(s) * mf(s), also for a reference with
    # a sublattice, and the low-rank update of the reference reproduces it along a
    # chain of hops.
    _spinful_chain()
    pf = GeneralPf(sublattice=(2,))
    jas = Jastrow(sublattice=_one_site(), dtype=jnp.float32)
    gj = GeneralJastrowMF(jas, pf)
    out = _product_and_ref_forward(gj, jas, pf, _spinful_configs(), *_spinful_hops())
    psi, product_, ref, direct = out
    np.testing.assert_allclose(psi, product_, rtol=1e-5)
    # float32 low-rank ratios lose ~1e-7 |psi_old / psi_new| relative accuracy, so the
    # tolerance is set by the largest amplitude (the chain stays above 2e-3 of it)
    np.testing.assert_allclose(ref, direct, rtol=0, atol=1e-5 * np.max(np.abs(psi)))


# --------------------------------------------------------------------------- #
# GeneralJastrowMF with the sublattice symmetrization
# --------------------------------------------------------------------------- #
def _cell_factors(w, s):
    """Translation-covariant factors J_r(s) = mean_c exp(sum_{sigma k} w_{c sigma k}
    n_{sigma, r+k}) of the cells r, i.e. J_r(s) = J_0(T_r s), like the channel mean c
    of a convolutional net built with ``trans_symm=Identity()``."""
    shape = get_lattice().shape[1:]
    n = jnp.where(s > 0, 1.0, 0.0).reshape(w.shape[1], *shape)
    axes = tuple(range(1, n.ndim))
    x = 0.0
    for k in np.ndindex(*w.shape[2:]):
        wk = w[(slice(None), slice(None)) + k].reshape(w.shape[:2] + (1,) * len(shape))
        x = x + wk * jnp.roll(n, [-i for i in k], axis=axes)
    return jnp.exp(x.sum(axis=1)).mean(axis=0)


class _CellNet(eqx.Module):
    """The factors of `_cell_factors` averaged over the cells related by the
    translations by the sublattice sizes, one per translation within a sublattice
    cell. The average is invariant under these translations."""

    w: jax.Array  # (channels, spin blocks, *kernel shape)
    sublattice: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, s):
        J = _cell_factors(self.w, s)
        for axis, size in enumerate(self.sublattice):
            J = J.reshape(*J.shape[:axis], -1, size, *J.shape[axis + 1 :]).mean(axis)
        return J


# (channels, spin blocks, *kernel shape) weights of the _CellNet factors, with a
# kernel of the square that isn't symmetric under the exchange of the axes
_CELL_W = {
    "spinful": [
        [[0.3, -0.5, 0.2], [0.1, 0.4, -0.3]],
        [[-0.2, 0.1, 0.4], [0.5, -0.1, 0.2]],
    ],
    "spin chain": [[[0.3, -0.5, 0.2]], [[-0.2, 0.1, 0.4]]],
    "spin": [[[[0.3, -0.5], [0.2, 0.1]]], [[[-0.2, 0.4], [0.1, -0.3]]]],
}
_CELL_W["spinful apbc"] = _CELL_W["spinful"]
_LATTICES["spinful apbc"] = lambda: Chain(
    4, boundary=-1, particle_type=PARTICLE_TYPE.spinful_fermion, Nparticles=(2, 2)
)


def _symmetrized_checks(gj, net, mf, symm, configs, s0, s1, s2):
    rows = _rows(configs, s0, s1, s2)
    # upper bounds of the flips, also for the two spin sectors separately
    mode = {name: 2 for name in gj.required_update_modes}

    def projected(s, factor):
        # P [factor * mf](s), the factor being J_0 or 1
        s_symm = symm.get_symm_spins(s)
        x = jax.vmap(lambda t: mf(t) * factor(t))(s_symm)
        return symm.symmetrize(x, s).value()

    @eqx.filter_jit
    def check(gj, configs):
        psi = jax.vmap(gj)(configs).value()
        J0 = lambda t: _cell_factors(net.w, t).ravel()[0]
        proj = jax.vmap(lambda s: projected(s, J0))(configs)
        proj_mf = jax.vmap(lambda s: projected(s, lambda t: 1.0))(configs)
        # the reference states of all translated configurations are updated together
        psi0, internal = gj.init_internal(s0)
        psi1, internal1 = gj.ref_forward(s1, s0, mode, internal, True)
        psi2 = gj.ref_forward(s2, s1, mode, internal1, False)
        ref = jnp.stack([x.value() for x in (psi0, psi1, psi2)])
        return psi, proj, proj_mf, ref, psi[np.array(rows)]

    return map(np.asarray, check(gj, configs))


def _fit_residual(psi, ref):
    """Largest deviation of psi from its least-squares multiple of ref."""
    c = np.vdot(ref, psi) / np.vdot(ref, ref)
    return np.max(np.abs(psi - c * ref))


@pytest.mark.parametrize(
    "mf_cls, lattice, sublattice, subsector, sector, dtype",
    [
        # k = pi on the 4-site chain: real characters +-1, also compatible with the
        # period-2 sublattice
        (GeneralPf, "spinful", (4,), 2, 2, jnp.float64),
        (GeneralPf, "spinful", (2,), 1, 2, jnp.float64),
        (GeneralPf, "spinful apbc", (4,), 2, 2, jnp.float64),
        (GeneralPf, "spinful apbc", (2,), 1, 2, jnp.float64),
        (GeneralPf, "spin chain", (4,), 2, 2, jnp.float64),
        # k = (pi, 0) pins the order of the axes
        (GeneralPf, "spin", (2, 2), (1, 0), (1, 0), jnp.float64),
        # k = pi/2 pins the dtype: a real factor and reference give a complex state
        (GeneralPf, "spinful", (4,), 1, 1, jnp.complex128),
        # the determinants are invariant under the translations by two sites
        (UnrestrictedDet, "spinful", (2,), 1, 2, jnp.float64),
        (GeneralDet, "spinful apbc", (2,), 1, 2, jnp.float64),
        (GeneralDet, "spin chain", (2,), 1, 2, jnp.float64),
    ],
)
def test_generaljastrowmf_sublattice_projects_product_state(
    x64, mf_cls, lattice, sublattice, subsector, sector, dtype
):
    # J_r(s) = J_0(T_r s) for a covariant net, and the net output averages J_r over
    # the cells related by the sublattice translations, under which the reference
    # state is invariant up to the fermion signs. So psi(s) = 1/N_sub sum_r chi_r
    # sign_r(s) J_r(s) mf(T_r s) is the momentum projection of J_0 * mf, with sign_r = 1
    # for spins, and the projection of TransND with the corresponding sector. With
    # anti-periodic boundaries the reference is invariant under the signed
    # translations.
    # The sectors of the 36 spinful / 16 spin configurations are multi-dimensional,
    # so the projection is a real constraint.
    # Double precision: the updated references include those of all translated
    # configurations, and some of them are ill-conditioned for some seeds. In float32
    # the spin-chain errors reached 9e-6 max|psi| for these exchanges (5e-4 for
    # others), even with O(1) amplitudes on the chain.
    use_dtype(dtype)
    _LATTICES[lattice]()
    symm = TransND(sector=sector)
    net = _CellNet(jnp.array(_CELL_W[lattice]), sublattice)
    mf = mf_cls(sublattice=sublattice, dtype=jnp.float64)
    gj = GeneralJastrowMF(net, mf, use_sublattice=True, subsector=subsector)
    assert gj.sublattice == sublattice
    assert gj.required_update_modes == mf.required_update_modes
    if get_sites().is_fermion:
        configs, hops = _spinful_configs(), _spinful_hops()
    else:
        configs, hops = _all_configs(), _spin_hops()
    out = _symmetrized_checks(gj, net, mf, symm, configs, *hops)
    psi, proj, proj_mf, ref, direct = out
    # The projections have nodes, so the tolerances are set by the largest amplitude
    # (errors are <~1e-13 of it).
    scale = np.max(np.abs(psi))
    np.testing.assert_allclose(psi, proj, rtol=0, atol=1e-10 * scale)
    # The sector is multi-dimensional: the projection of mf alone is a different state.
    assert _fit_residual(psi, proj_mf) > 1e-2 * scale
    np.testing.assert_allclose(ref, direct, rtol=0, atol=1e-10 * scale)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        assert np.max(np.abs(psi.imag)) > 1e-2 * scale


def test_sublattice_is_a_sequence_of_sizes():
    # The sublattice is given by its size along each axis. A sublattice only shares
    # parameters between translated sites: unlike the translation symmetry, whose
    # sectors are complex for an odd number of fermions with an anti-periodic
    # boundary, it doesn't need a complex default dtype.
    Chain(4, -1, PARTICLE_TYPE.spinful_fermion, Nparticles=(2, 1))
    jastrow = Jastrow(sublattice=[2])
    assert jastrow.sublattice == (2,)
    assert jastrow.W.shape == (4 * 4 * 2,) and jastrow.W.dtype == jnp.float32
    index = np.arange(8).reshape(2, 4)
    shift = np.roll(index, -2, axis=1).ravel()
    W = np.asarray(jastrow.W_full)
    assert np.allclose(W[shift][:, shift], W)
    assert Jastrow(sublattice=_one_site()).W.shape == (2 * 2 * 4,)
    # one size per axis, in a sequence
    for sublattice in [2, (2, 2)]:
        with pytest.raises(ValueError, match="sequence of the sublattice sizes"):
            Jastrow(sublattice=sublattice)
    with pytest.raises(ValueError, match="divide the lattice shape"):
        Jastrow(sublattice=(3,))
