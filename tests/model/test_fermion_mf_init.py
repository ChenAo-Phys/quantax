"""
Construction-level tests for the mean-field models in ``quantax.model.fermion_mf``.

These complement the amplitude-level checks in ``test_fermion_mf_call.py`` and
``test_fermion_mf_ref.py`` by pinning the parameter-init logic: the random default
parameters, the storage of complex parameters as real numbers, the
sublattice-constrained orbitals and pairing matrices, and the input-validation error
paths.
"""

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import pytest
from scipy.stats import chi2
from quantax.sites import Chain, Square, Grid, Lattice, Sites
from quantax.symmetry import Translation
from quantax.global_defs import PARTICLE_TYPE, get_sites
from quantax.model import (
    GeneralDet,
    RestrictedDet,
    UnrestrictedDet,
    GeneralPf,
    BCS,
)
from quantax.model.fermion_mf import (
    _get_pair_indices,
    _get_boundary_sign,
    _translate_orbitals,
)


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


# --------------------------------------------------------------------------- #
# random default parameters
# --------------------------------------------------------------------------- #
def _full_matrices(model):
    """The full matrices of a model: U or F, and both U of UnrestrictedDet."""
    full = model.F_full if hasattr(model, "F_full") else model.U_full
    return list(full) if isinstance(full, tuple) else [full]


def _default_stds(model):
    """
    The standard deviations sqrt(e / n) of the default entries of the full matrices of
    a model, which keep its determinants or Pfaffian of n particles of order 1.
    """
    Nparticles = get_sites().Nparticles
    if isinstance(model, UnrestrictedDet):
        ns = list(Nparticles)
    elif isinstance(model, (RestrictedDet, BCS)):
        ns = [Nparticles[0]]
    else:
        ns = [get_sites().Ntotal]
    return [np.sqrt(np.e / n) for n in ns]


def _free_entries(model):
    """
    The independent entries of the full matrices of a model, divided by the standard
    deviations of the default parameters, so that they are standard normal for these.
    The independent entries of the Pfaffian are its strict upper triangle.
    """
    fulls = [np.asarray(x) for x in _full_matrices(model)]
    stds = _default_stds(model)
    if isinstance(model, GeneralPf):
        (F,) = fulls
        np.testing.assert_array_equal(F, -F.T)
        return F[np.triu_indices(F.shape[0], k=1)] / stds[0]
    return np.concatenate([x.ravel() / std for x, std in zip(fulls, stds)])


def _assert_standard_normal(x):
    # The sum of squares of n standard normal numbers is chi-square distributed with
    # n degrees of freedom, and lies outside of these bounds with a probability of 1e-6.
    assert x.size >= 15
    lo, hi = chi2.ppf(5e-7, x.size), chi2.isf(5e-7, x.size)
    assert lo < np.sum(x**2) < hi


# the shapes of the full matrices, for (8, 8) spinful and 8 spinless fermions on a
# chain of 16 sites
_DEFAULT_CASES = {
    "spinful": (
        (8, 8),
        {
            GeneralDet: [(32, 16)],
            RestrictedDet: [(16, 8)],
            UnrestrictedDet: [(16, 8), (16, 8)],
            GeneralPf: [(32, 32)],
            BCS: [(16, 16)],
        },
    ),
    "spinless": (8, {GeneralDet: [(16, 8)], GeneralPf: [(16, 16)]}),
}


@pytest.mark.parametrize("case", _DEFAULT_CASES)
def test_default_parameters_are_random(case):
    # Without parameters the models don't prefer any orbitals: the entries of the full
    # matrices are normal with the standard deviation sqrt(e / n) of n particles, up
    # to the antisymmetry of the Pfaffian, with an independent draw for each model.
    # With >= 120 entries the chi-square bound excludes standard normal entries, the
    # unscaled ones, except for the spinless Pfaffian, where e / n = 0.34 is close to
    # their variance 1 / 2. Two draws agree within 0.1 on a normalized entry with a
    # probability of 0.06, so on all of the >= 15 entries with one below 1e-18.
    Nparticles, shapes = _DEFAULT_CASES[case]
    if isinstance(Nparticles, int):
        _spinless_chain(16, Nparticles)
    else:
        _spinful_chain(16, Nparticles)

    for cls, shape in shapes.items():
        model1, model2 = cls(), cls()
        fulls = _full_matrices(model1)
        assert [x.shape for x in fulls] == shape
        assert all(x.dtype == jnp.float32 for x in fulls)
        x1, x2 = _free_entries(model1), _free_entries(model2)
        _assert_standard_normal(x1)
        assert np.abs(x1 - x2).max() > 0.1


def test_default_parameters_follow_the_dtypes():
    # The default parameters are drawn in out_dtype. A complex normal number has
    # independent real and imaginary parts of half its variance, stored as a complex
    # number or as two real ones.
    _spinful_chain(6, (3, 3))
    kwargs = [
        dict(dtype=jnp.complex64),
        dict(dtype=jnp.float32, out_dtype=jnp.complex64),
    ]
    for cls in [GeneralDet, RestrictedDet, UnrestrictedDet, GeneralPf, BCS]:
        for kw in kwargs:
            model = cls(**kw)
            params = jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))
            assert all(p.dtype == kw["dtype"] for p in params)
            assert all(x.dtype == jnp.complex64 for x in _full_matrices(model))
            x = _free_entries(model)
            _assert_standard_normal(x.real * np.sqrt(2))
            _assert_standard_normal(x.imag * np.sqrt(2))


def test_default_seed_orbitals_follow_the_particle_number():
    # With a sublattice of 4 cells the seeds have the standard deviation sqrt(e / n) of
    # n particles, not of the n / 4 seeds, whose variance would be 4 times larger.
    _spinful_chain(16, (8, 8))
    model = GeneralDet(sublattice=(4,))
    assert model.U.shape == (32, 4)
    _assert_standard_normal(np.asarray(model.U) / np.sqrt(np.e / 16))
    model = RestrictedDet(sublattice=(4,))
    assert model.U.shape == (16, 2)
    _assert_standard_normal(np.asarray(model.U) / np.sqrt(np.e / 8))
    model = UnrestrictedDet(sublattice=(4,))
    assert [U.shape for U in model.U] == [(16, 2), (16, 2)]
    for U in model.U:
        _assert_standard_normal(np.asarray(U) / np.sqrt(np.e / 8))


# --------------------------------------------------------------------------- #
# complex parameters stored as real numbers (real dtype, complex out_dtype)
# --------------------------------------------------------------------------- #
def _cplx(rng, shape):
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


# model factories on a (2, 2) spinful 4-site chain: Nfmodes = 8, Ntotal = 4
_REAL_TO_CPL_CASES = {
    "generaldet": lambda rng, **kw: GeneralDet(U=_cplx(rng, (8, 4)), **kw),
    "generaldet-sublattice": lambda rng, **kw: GeneralDet(
        U=_cplx(rng, (8, 2)), sublattice=(2,), **kw
    ),
    "restricteddet": lambda rng, **kw: RestrictedDet(U=_cplx(rng, (4, 2)), **kw),
    "unrestricteddet": lambda rng, **kw: UnrestrictedDet(
        U=(_cplx(rng, (4, 2)), _cplx(rng, (4, 2))), **kw
    ),
    "generalpf": lambda rng, **kw: GeneralPf(F=_cplx(rng, (8, 8)), **kw),
    "bcs": lambda rng, **kw: BCS(F=_cplx(rng, (4, 4)), **kw),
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
    # with a sublattice U holds the seeds instead of all orbitals
    "generaldet-sublattice": (
        lambda: GeneralDet(U=jnp.zeros((8, 4)), sublattice=(2,)),
        r"shape \(8, 2\)",
    ),
    "restricteddet": (lambda: RestrictedDet(U=jnp.zeros((4, 3))), "Expected U"),
    "unrestricteddet-up": (
        lambda: UnrestrictedDet(U=(jnp.zeros((4, 3)), jnp.zeros((4, 2)))),
        "Expected Uup",
    ),
    "unrestricteddet-dn": (
        lambda: UnrestrictedDet(U=(jnp.zeros((4, 2)), jnp.zeros((4, 3)))),
        "Expected Udn",
    ),
    "generalpf": (lambda: GeneralPf(F=jnp.zeros((8, 9))), "Expected F"),
    "bcs": (lambda: BCS(F=jnp.zeros((4, 5))), "Expected F"),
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
    "restricteddet-spinless": (_spinless_chain, RestrictedDet, ValueError, "spinful"),
    "restricteddet-unequal": (
        lambda: _spinful_chain(4, (2, 1)),
        RestrictedDet,
        ValueError,
        "equal number of spin-up and spin-down",
    ),
    "unrestricteddet-spinless": (
        _spinless_chain,
        UnrestrictedDet,
        ValueError,
        "spinful",
    ),
    # an integer (total-only) particle number doesn't fix the spin populations
    "unrestricteddet-total-N": (
        lambda: _spinful_chain(4, 4),
        UnrestrictedDet,
        ValueError,
        "UnrestrictedDet requires",
    ),
    "bcs-spinless": (
        _spinless_chain,
        BCS,
        ValueError,
        "BCS only works for spinful",
    ),
}


@pytest.mark.parametrize("case", _UNSUPPORTED)
def test_rejects_unsupported_system(case):
    make_sites, make_model, error, match = _UNSUPPORTED[case]
    make_sites()
    with pytest.raises(error, match=match):
        make_model()


# --------------------------------------------------------------------------- #
# determinants: sublattice constraint
# --------------------------------------------------------------------------- #
def _column_permutation(U, lattice, axis, step):
    """
    The matrix P with T U = U P, for the translation T c^†_i T^-1 = phi_i c^†_g(i) by
    ``step`` sites along ``axis``, with phi_i = b across the boundary b. The entries of
    P are +-1 for the columns of T U that are +- a column of U, and 0 otherwise.
    """
    nspins = U.shape[0] // lattice.Nsites
    x = lattice.xyz_from_index[:, 1 + axis] + step
    phi = np.where(x >= lattice.shape[1 + axis], lattice.boundary[axis], 1)
    TU = np.zeros_like(U)
    g = _translation(lattice, axis, step, nspins)
    TU[g] = np.tile(phi, nspins)[:, None] * U
    same = (U[:, :, None] == TU[:, None, :]).all(axis=0)
    opposite = (U[:, :, None] == -TU[:, None, :]).all(axis=0)
    return same.astype(int) - opposite.astype(int)


@pytest.mark.parametrize(
    "make_lattice, sublattice",
    [
        (lambda *a: Grid((4, 4), (1, 1), *a), (2, 2)),
        (lambda *a: Grid((4, 6), (-1, 1), *a), (2, 3)),
        (lambda *a: Grid((4, 6), (-1, -1), *a), (4, 3)),
        # an open axis has no translations
        (lambda *a: Grid((2, 8), (0, -1), *a), (2, 2)),
        # two sites per unit cell are two positions of every sublattice cell
        (
            lambda *a: Lattice([4, 2], np.eye(2), [[0, 0], [0.5, 0.5]], (1, -1), *a),
            (2, 1),
        ),
    ],
    ids=["pbc", "apbc-pbc", "apbc", "open-apbc", "two-site-cell"],
)
def test_sublattice_orbitals_are_translated_seeds(make_lattice, sublattice):
    # The columns of U_full are the seeds and their translations, so a translation by a
    # sublattice size permutes them up to the boundary signs, with an even signed
    # permutation, and a shorter one doesn't.
    lattice = make_lattice(PARTICLE_TYPE.spinful_fermion, (8, 4))
    models = [GeneralDet(sublattice=sublattice), UnrestrictedDet(sublattice=sublattice)]
    ncells = lattice.ncells // int(np.prod(sublattice))
    assert models[0].U.shape == (2 * lattice.Nsites, 12 // ncells)
    assert [U.shape[1] for U in models[1].U] == [8 // ncells, 4 // ncells]

    for model in models:
        # UnrestrictedDet has the block-diagonal orbitals of its two determinants
        fulls = [np.asarray(U) for U in _full_matrices(model)]
        for U, w in zip(fulls, jax.tree.leaves(model.U)):
            np.testing.assert_array_equal(U[:, : w.shape[1]], w)
        for axis, size in enumerate(sublattice):
            if lattice.boundary[axis] == 0:
                continue
            for step in range(1, size + 1):
                Ps = [_column_permutation(U, lattice, axis, step) for U in fulls]
                for P in Ps:
                    is_perm = np.array_equal(P @ P.T, np.eye(len(P)))
                    # a translation by the whole axis is trivial for any orbitals
                    assert is_perm == (step == size)
            if size != lattice.shape[1 + axis]:
                assert np.prod([np.linalg.det(P) for P in Ps]) == pytest.approx(1)


@pytest.mark.parametrize(
    "L, sublattice, boundary, N, eigenvalue",
    [
        # a cycle of an even number of cells is odd, and the boundary sign makes it even
        (8, 2, 1, 4, -1),
        (8, 2, -1, 4, 1),
        (8, 2, 1, 8, 1),
        # a cycle of an odd number of cells is even
        (6, 2, 1, 3, 1),
        (6, 2, -1, 3, -1),
    ],
)
def test_sublattice_rejects_translation_odd_det(L, sublattice, boundary, N, eigenvalue):
    # The determinant is multiplied by the determinant of the permutation of its
    # orbitals under a translation, and a sublattice needs an invariant state.
    lattice = Chain(L, boundary, PARTICLE_TYPE.spinless_fermion, N)
    w = np.random.default_rng(0).standard_normal((L, N * sublattice // L))
    U = np.asarray(_translate_orbitals(jnp.asarray(w), (sublattice,)))
    P = _column_permutation(U, lattice, 0, sublattice)
    assert np.linalg.det(P) == pytest.approx(eigenvalue)
    if eigenvalue == 1:
        assert GeneralDet(sublattice=(sublattice,)).U.shape == w.shape
    else:
        with pytest.raises(ValueError, match="change the sign under the translation"):
            GeneralDet(sublattice=(sublattice,))


def test_sublattice_checks_the_product_of_dets(new_system):
    # Two determinants that both change the sign have an invariant product. A
    # sublattice of the whole lattice has no translations to check.
    Chain(8, 1, PARTICLE_TYPE.spinful_fermion, (4, 4))
    assert RestrictedDet(sublattice=(2,)).U.shape == (8, 1)
    assert UnrestrictedDet(sublattice=(2,)).U[0].shape == (8, 1)
    new_system()
    Chain(8, 1, PARTICLE_TYPE.spinful_fermion, (4, 8))
    with pytest.raises(ValueError, match="change the sign under the translation"):
        UnrestrictedDet(sublattice=(2,))
    new_system()
    Chain(6, -1, PARTICLE_TYPE.spinless_fermion, 3)
    assert GeneralDet(sublattice=(6,)).U.shape == (6, 3)


def test_sublattice_cells_divide_the_particle_number():
    # each determinant needs a whole number of seeds, not only their product
    _spinful_chain(6, (4, 2))
    assert GeneralDet(sublattice=(2,)).U.shape == (12, 2)
    with pytest.raises(ValueError, match="3 cells.* got 4"):
        UnrestrictedDet(sublattice=(2,))


# --------------------------------------------------------------------------- #
# Pfaffian families: sublattice constraint
# --------------------------------------------------------------------------- #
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


def _translation(lattice, axis, step, nspins):
    """The permutation of ``nspins`` copies of the sites by a translation."""
    xyz = lattice.xyz_from_index.copy()
    xyz[:, 1 + axis] = (xyz[:, 1 + axis] + step) % lattice.shape[1 + axis]
    g = lattice.index_from_xyz[tuple(xyz.T)]
    return np.concatenate([g + spin * lattice.Nsites for spin in range(nspins)])


@pytest.mark.parametrize("nspins", [1, 2])
@pytest.mark.parametrize(
    "make_lattice, sublattice",
    [
        (lambda: Square(4), (2, 2)),
        (lambda: Grid((4, 6)), (2, 3)),
        (lambda: Grid((4, 6)), (1, 2)),
        # two sites per unit cell are two positions of every sublattice cell
        (lambda: Lattice([4, 2], np.eye(2), [[0, 0], [0.5, 0.5]]), (2, 1)),
    ],
    ids=["square-2x2", "grid-2x3", "grid-1x2", "two-site-cell"],
)
def test_pair_indices_are_shared_over_the_sublattice(make_lattice, sublattice, nspins):
    # One parameter per orbit of pairs of modes under the translations by a multiple
    # of the sublattice sizes: the indices are invariant under these translations
    # and under no shorter ones, and every parameter is shared by one pair per
    # sublattice cell.
    lattice = make_lattice()
    M = nspins * lattice.Nsites
    ncells = lattice.ncells // int(np.prod(sublattice))
    index = _get_pair_indices(sublattice, nspins)
    assert index.shape == (M, M) and index.dtype == np.int32
    assert np.array_equal(np.bincount(index.ravel()), np.full(M * M // ncells, ncells))
    for axis, size in enumerate(sublattice):
        for step in range(1, size + 1):
            g = _translation(lattice, axis, step, nspins)
            invariant = np.array_equal(index[g][:, g], index)
            assert invariant == (step == size)
    # without a sublattice every pair is free
    free = _get_pair_indices(None, nspins)
    assert np.array_equal(free.ravel(), np.arange(M * M))


def test_sublattice_is_a_sequence_of_sizes():
    # The sublattice is given by its size along each axis. A list is stored as a
    # tuple, and a size that doesn't divide the lattice is rejected, as are an integer
    # and a Translation.
    _spinful_chain(6, (3, 3))
    assert GeneralPf(sublattice=[2]).sublattice == (2,)
    assert BCS(sublattice=(3,)).sublattice == (3,)
    for cls in [GeneralDet, RestrictedDet, UnrestrictedDet]:
        assert cls(sublattice=[2]).sublattice == (2,)
    for cls in [GeneralPf, GeneralDet]:
        assert cls().sublattice is None
        for sublattice in [2, (2, 2), Translation([2])]:
            with pytest.raises(ValueError, match="sequence of the sublattice sizes"):
                cls(sublattice=sublattice)
        for sublattice in [(4,), (0,), (-2,)]:
            with pytest.raises(ValueError, match="divide the lattice shape"):
                cls(sublattice=sublattice)


def test_sublattice_spans_an_open_axis():
    # An open boundary has no translations, so the sublattice is the full lattice
    # along its axis, which shares nothing.
    Grid((2, 4), (0, 1), PARTICLE_TYPE.spinless_fermion, 4)
    with pytest.raises(ValueError, match="open boundaries"):
        GeneralPf(sublattice=(1, 2))
    assert GeneralPf(sublattice=(2, 2)).F.size == 8 * 8 // 2
    assert GeneralPf(sublattice=(2, 4)).F.size == 8 * 8


def test_sublattice_apbc_odd_filling_stays_real():
    # A sublattice only shares parameters between translated pairs: unlike the
    # translation symmetry, whose sectors are complex for an odd number of fermions
    # with an anti-periodic boundary, it doesn't need a complex default dtype.
    Chain(4, -1, PARTICLE_TYPE.spinful_fermion, (2, 1))
    model = GeneralPf(sublattice=(2,))
    assert model.F.shape == (4 * 4 * 2,) and model.F.dtype == jnp.float32
    with pytest.raises(ValueError, match="set_default_dtype"):
        Translation([2])


def _signed_translation(lattice, shift):
    """
    The translation T c^†_i T^-1 = phi_i c^†_g(i) of all modes by ``shift`` sites,
    built from the convention only: a creation operator crossing the anti-periodic
    boundary picks up a sign.
    """
    L = lattice.Nsites
    x = np.arange(L) + shift
    phi = float(lattice.boundary[0]) ** (x // L)
    g = x % L
    return np.concatenate([g, g + L]), np.concatenate([phi, phi])


def test_sublattice_pairing_follows_the_boundary(x64):
    # With anti-periodic boundaries a translation multiplies the creation operators
    # crossing the boundary by a sign, so the pairing matrix of a translation
    # invariant state obeys F[g(i), g(j)] = phi_i phi_j F[i, j] instead of being
    # invariant under the permutation. The number of parameters is unchanged.
    L = 6
    lattice = Chain(L, -1, PARTICLE_TYPE.spinful_fermion, (3, 3))
    g, phi = _signed_translation(lattice, 2)
    g1, phi1 = _signed_translation(lattice, 1)

    def defect(F_full, g, phi):
        F_full = np.asarray(F_full)
        if F_full.shape[0] == L:  # pairs of a spin-up with a spin-down fermion
            return F_full[g[:L]][:, g[:L]] - phi[:L, None] * phi[None, L:] * F_full
        return F_full[g][:, g] - phi[:, None] * phi[None, :] * F_full

    sublattice = (2,)
    models = [
        BCS(sublattice=sublattice, dtype=jnp.float64),
        GeneralPf(sublattice=sublattice, dtype=jnp.float64),
    ]
    F_fulls = eqx.filter_jit(lambda ms: [m.F_full for m in ms])(models)
    for model, F_full, size in zip(models, F_fulls, [2 * 2 * 3, 4 * 4 * 3]):
        assert model.F.size == size
        assert F_full.dtype == jnp.float64  # real models stay real
        scale = np.abs(np.asarray(F_full)).max()
        assert np.abs(defect(F_full, g, phi)).max() < 1e-12 * scale
        # one-site shifts are no symmetry of the two-site sublattice
        assert np.abs(defect(F_full, g1, phi1)).max() > 1e-2 * scale
        # nor is the bare permutation, without the boundary signs
        assert np.abs(defect(F_full, g, np.ones(2 * L))).max() > 1e-2 * scale


def test_sublattice_folds_covariant_pairing_exactly(x64):
    # A full matrix that is translation covariant is reproduced exactly. Powers of
    # the hopping matrix A[i, i-1] = sign[i, i-1] are covariant by construction.
    L = 6
    lattice = Chain(L, -1, PARTICLE_TYPE.spinful_fermion, (3, 3))
    j = np.arange(L)
    i = (j + 1) % L
    A = np.zeros((L, L))
    A[i, j] = lattice.sign[i, j]
    G = 0.7 * np.eye(L) + 0.4 * A + 0.2 * A @ A + 0.3 * A.T
    sublattice = (1,)
    sp = BCS(F=jnp.asarray(G), sublattice=sublattice)
    assert sp.F.size == L and sp.F.dtype == jnp.float64
    np.testing.assert_allclose(sp.F_full, G, atol=1e-12)
    # pairs of equal spins: antisymmetric covariant blocks
    uu, dd = 0.5 * (A - A.T), 0.3 * (A @ A - (A @ A).T)
    F = np.block([[uu, G], [-G.T, dd]])
    pf = GeneralPf(F=jnp.asarray(F), sublattice=sublattice)
    assert pf.F.dtype == jnp.float64
    np.testing.assert_allclose(pf.F_full, F, atol=1e-12)


@pytest.mark.parametrize("boundary", [1, -1, None])
def test_sublattice_boundary_signs(boundary):
    # only anti-periodic lattices have them, and only with a sublattice
    if boundary is None:
        Sites(4, PARTICLE_TYPE.spinful_fermion, (2, 2))
        assert _get_boundary_sign(None) is None
        return
    Chain(4, boundary, PARTICLE_TYPE.spinful_fermion, (2, 2))
    assert _get_boundary_sign(None) is None
    sign = _get_boundary_sign((2,))
    if boundary == 1:
        assert sign is None
    else:
        # -1 for the pairs (i, j) with i < j
        assert sign.dtype == np.int8
        assert np.array_equal(sign, 1 - 2 * np.triu(np.ones((4, 4), dtype=int), 1))


def test_sublattice_pairing_is_translation_invariant():
    # A sublattice (2,) shares the pairing amplitudes between pairs related by a
    # translation of two sites, with one parameter per orbit of site pairs. The spin
    # label is an extra sublattice index of GeneralPf (4 x 4 x 3 orbits), while
    # BCS pairs up with down sites (2 x 2 x 3 orbits).
    L = 6
    _spinful_chain(L, (3, 3))
    rng = np.random.default_rng(1)
    F = rng.standard_normal((2 * L, 2 * L))
    F = jnp.asarray(F - F.T)
    F_sp = jnp.asarray(rng.standard_normal((L, L)))
    sublattice = (2,)

    # the construction from explicit parameters is jitted, see above
    @eqx.filter_jit
    def build():
        pf = GeneralPf(F=F, sublattice=sublattice)
        sp = BCS(F=F_sp, sublattice=sublattice)
        return pf.F, pf.F_full, sp.F, sp.F_full

    pf_params, pf_full, sp_params, sp_full = build()
    assert pf_params.size == 4 * 4 * 3
    _assert_translation_invariant(pf_full, L)
    assert sp_params.size == 2 * 2 * 3
    _assert_translation_invariant(sp_full, L)

    # A matrix that isn't invariant is folded to the entry of the last pair of each
    # parameter, whatever the backend does with the repeated indices of a scatter.
    for params, matrix, nspins in [(pf_params, F, 2), (sp_params, F_sp, 1)]:
        last = np.zeros(params.size, dtype=params.dtype)
        # numpy keeps the last assignment of a repeated index
        index = _get_pair_indices(sublattice, nspins)
        last[index.ravel()] = np.asarray(matrix).ravel()
        np.testing.assert_array_equal(np.asarray(params), last)
