import itertools
import pytest
import numpy as np
import jax
import jax.numpy as jnp
import quantax as qtx
from quantax.sites import Grid, Square
from quantax.symmetry import (
    Symmetry,
    Identity,
    Translation,
    TransND,
    Z2Inversion,
    SpinInverse,
    Flip,
    Rotation,
    C4v,
)
from quantax.operator import (
    S_x,
    S_y,
    S_z,
    create,
    annihilate,
    number,
    create_u,
    create_d,
    annihilate_u,
    annihilate_d,
    number_u,
    number_d,
    Hubbard,
    tJ,
    tV,
)
from quantax.utils import ints_to_array, LogArray
from _dtype import use_dtype
from _fock import (
    fock_reference,
    symmetrize_matrices,
    translation_phases,
    _fock_operators,
)


def _configs(Nmodes, Npart):
    combs = list(itertools.combinations(range(Nmodes), Npart))
    configs = np.full((len(combs), Nmodes), -1, dtype=np.int8)
    for i, c in enumerate(combs):
        configs[i, list(c)] = 1
    return configs


def _coefficients(symm, configs):
    # coeff[s, g] with symmetrize(psi, s) = sum_g coeff[s, g] psi[g]; symmetrize is
    # linear in psi, so feeding it the unit vectors reads off the coefficients
    eye = jnp.eye(symm.nsymm, dtype=qtx.get_default_dtype())
    coeff = jax.vmap(lambda s: jax.vmap(symm.symmetrize, in_axes=(0, None))(eye, s))
    return np.asarray(coeff(jnp.asarray(configs)))


def _dense_projector(symm, configs):
    # P[s', s] = sum_g coeff_g(s) [T_g s == s'], so that psi_symm = P^T psi
    coeff = _coefficients(symm, configs)
    gathered = np.asarray(jax.vmap(symm.get_symm_spins)(jnp.asarray(configs)))
    index = {c.tobytes(): i for i, c in enumerate(configs)}
    rows = np.array([[index[g.tobytes()] for g in gs] for gs in gathered])
    P = np.zeros((len(configs), len(configs)), coeff.dtype)
    np.add.at(P, (rows, np.arange(len(configs))[:, None]), coeff)
    return P


def _hopping(configs, bonds, signs):
    # brute-force H = -sum_<ij> sign_ij (c_i^dag c_j + h.c.) in the Fock basis,
    # with the Jordan-Wigner string over the modes between i and j
    index = {c.tobytes(): i for i, c in enumerate(configs)}
    H = np.zeros((len(configs), len(configs)))
    for col, s in enumerate(configs):
        occ = s > 0
        for (i, j), t in zip(bonds, signs):
            for a, b in ((i, j), (j, i)):
                if occ[b] and not occ[a]:
                    new = s.copy()
                    new[b], new[a] = -1, 1
                    string = np.sum(occ[min(a, b) + 1 : max(a, b)])
                    H[index[new.tobytes()], col] -= t * (-1) ** string
    return H


# --- __matmul__ Z2 inversion combination rules ---


def test_matmul_z2_inversion_rules():
    Square(4)
    # 0 (no Z2) composes with the other operand's Z2 value
    assert (Identity() @ Z2Inversion(1)).Z2_inversion == 1
    assert (Z2Inversion(-1) @ Identity()).Z2_inversion == -1
    # equal Z2 values are preserved; conflicting ones are rejected
    assert (Z2Inversion(1) @ Z2Inversion(1)).Z2_inversion == 1
    with pytest.raises(ValueError):
        Z2Inversion(1) @ Z2Inversion(-1)


# --- input validation ---


def test_invalid_generator_and_sector_raise():
    Square(4)
    with pytest.raises(ValueError):
        Symmetry(np.arange(8))  # permutation size != Nmodes
    with pytest.raises(ValueError):
        Symmetry.from_generator(np.arange(8))  # generator size != Nmodes
    with pytest.raises(ValueError):
        Symmetry(character=[1, 1])  # one group element
    with pytest.raises(ValueError, match="identity"):
        # a generator instead of all group elements
        Symmetry(np.roll(np.arange(16), 1))
    with pytest.raises(ValueError, match="identity"):
        Symmetry(np.arange(16), perm_conj=[True])  # the complex conjugation alone
    # A group has one identity: the elements are listed once, also when generated
    with pytest.raises(ValueError, match="one identity"):
        Symmetry([np.arange(16), np.arange(16)])
    with pytest.raises(ValueError, match="one identity"):
        # two steps along both vectors return to the same site
        Translation([[1, 1], [1, -1]])
    assert Translation([[1, 1], [2, 0]]).nsymm == 8  # the same sublattice
    with pytest.raises(ValueError, match="one identity"):
        TransND() @ Translation((1, 0))
    with pytest.raises(ValueError):
        # one sector for each generator
        Symmetry.from_generator(np.arange(16), sector=[0, 0])
    with pytest.raises(ValueError):
        Translation((1, 0), sector=4)  # the x translation only has sectors 0..3
    with pytest.raises(ValueError):
        # sector 1 has complex characters, not representable in the real default
        Translation((1, 0), sector=1)


def test_symmetrize_input_validation():
    Square(4, particle_type="spinless_fermion", Nparticles=2)
    symm = TransND()
    spins = jnp.asarray(_configs(16, 2)[0])
    psi = jnp.ones(symm.nsymm)
    with pytest.raises(RuntimeError):
        symm.symmetrize(psi)  # fermion signs need the configuration
    # batched inputs are a misuse: these functions act on a single configuration
    with pytest.raises(ValueError):
        symm.symmetrize(psi[None], spins)
    with pytest.raises(ValueError):
        symm.symmetrize(psi, spins[None])
    with pytest.raises(ValueError):
        symm.get_symm_spins(spins[None])


def test_symmetrize_real_psi_in_complex_sector(x64):
    # The projection of a real psi on a complex sector is complex: the characters
    # must not be cast to the real psi.dtype, which dropped the imaginary part. The
    # precision of psi is kept, float32 -> complex64 under complex128 characters.
    use_dtype(jnp.complex128)
    Grid([4, 2], particle_type="spinless_fermion", Nparticles=3)
    symm = TransND(sector=(1, 0))
    spins = jnp.asarray(_configs(8, 3)[5])
    psi = jnp.asarray(np.random.default_rng(0).standard_normal(8), jnp.float32)
    got = symm.symmetrize(psi, spins)
    assert got.dtype == jnp.complex64
    expected = symm.symmetrize(psi.astype(jnp.complex64), spins)
    assert abs(expected.imag) > 0.1 * abs(expected)
    assert np.isclose(got, expected, rtol=1e-6)
    # a real sector keeps a real psi real (no imaginary part to differentiate), also
    # at k = pi, whose characters are exactly real
    for sector in [(0, 0), (2, 1)]:
        out = TransND(sector=sector).symmetrize(psi, spins)
        assert out.dtype == jnp.float32
        assert np.isclose(
            out,
            TransND(sector=sector).symmetrize(psi.astype(jnp.complex64), spins),
            rtol=1e-6,
        )


# --- the two constructors ---


def test_from_generator_lists_all_group_elements():
    # The elements are g1^a g2^b for all powers a (slow index) and b, with the
    # characters exp[-2 pi i (a q1 / n1 + b q2 / n2)].
    use_dtype(jnp.complex64)
    Grid([4, 2])
    site = np.arange(8).reshape(4, 2)
    g1, g2 = np.roll(site, -1, axis=0).flatten(), np.roll(site, -1, axis=1).flatten()
    symm = Symmetry.from_generator([g1, g2], sector=[1, 1])
    a, b = np.divmod(np.arange(8), 2)
    perm = np.stack(
        [np.roll(site, (-i, -j), axis=(0, 1)).flatten() for i, j in zip(a, b)]
    )
    assert np.array_equal(np.asarray(symm._perm), perm)
    character = np.exp(-2j * np.pi * (a / 4 + b / 2))
    assert np.allclose(np.asarray(symm.character), character, atol=1e-6)
    assert np.all(np.asarray(symm._perm_sign) == 1)
    assert not np.any(symm.antiunitary)
    # a scalar sector is shared by the generators, which all generate the group
    # without their signs (regression: only the first one was used)
    assert Symmetry.from_generator([g1, g2]).nsymm == 8
    assert np.array_equal(
        np.asarray(Symmetry.from_generator([g1, g2], sector=1).character),
        np.asarray(symm.character),
    )

    # the same symmetry from its group elements
    direct = Symmetry(perm, character)
    spins = jnp.asarray(np.random.default_rng(0).choice([-1, 1], 8).astype(np.int8))
    psi = jnp.asarray(_random_psi(8), jnp.complex64)
    assert np.array_equal(direct.get_symm_spins(spins), symm.get_symm_spins(spins))
    assert np.isclose(direct.symmetrize(psi), symm.symmetrize(psi), atol=1e-6)
    # Z2 inversion and complex conjugation of both constructors
    symm = Symmetry.from_generator(g2, Z2_inversion=-1, generator_conj=True)
    direct = Symmetry([np.arange(8), g2], Z2_inversion=-1, perm_conj=[False, True])
    for s in (symm, direct):
        assert s.nsymm == 4 and s.Z2_inversion == -1
        assert np.array_equal(s.antiunitary, [False, True, False, True])
    assert np.array_equal(np.asarray(symm._perm), np.asarray(direct._perm))


def test_identity_in_any_row():
    # The dimension d of the representation in psi_symm = (d / |G|) sum_g chi_g
    # psi(T_g s) is the character of the identity, which needn't be the first row.
    Square(4)
    symm = C4v(repr="E")  # the identity and C2 with the characters 2 and -2
    reordered = Symmetry(symm._perm[::-1], symm.character[::-1])
    assert np.array_equal(np.asarray(reordered.character), [-2, 2])
    psi = jnp.asarray([0.3, -1.1])
    assert np.isclose(symm.symmetrize(psi), 2 * 0.3 + 2 * 1.1)
    assert np.isclose(reordered.symmetrize(psi[::-1]), 2 * 0.3 + 2 * 1.1)


def test_basis_needs_generators():
    # The generators and sectors of the basis are stored by `from_generator` and
    # kept by `@`. They are not found from the group elements alone.
    Grid([4, 2])
    site = np.arange(8).reshape(4, 2)
    g1, g2 = np.roll(site, -1, axis=0).flatten(), np.roll(site, -1, axis=1).flatten()
    ref = TransND((2, 1))
    symm = Symmetry.from_generator([g1, g2], sector=[2, 1])
    product = Symmetry.from_generator(g1, 2) @ Symmetry.from_generator(g2, 1)
    full = Symmetry()  # no generators are needed without permutations
    for s in (ref, symm, product, full):
        s.basis_make()
    assert 0 < ref.basis.Ns < full.basis.Ns == 2**8
    assert np.array_equal(symm.basis.states, ref.basis.states)
    assert np.array_equal(product.basis.states, ref.basis.states)

    # the group elements of one generator, and their products with the other one
    x, y = Symmetry.from_generator(g1, 2), Symmetry.from_generator(g2, 1)
    direct = Symmetry(x._perm, x.character)
    for s in (direct, direct @ y, y @ direct):
        with pytest.raises(NotImplementedError):
            s.basis


# --- get_symm_spins / symmetrize with Z2 inversion ---


def test_z2_inversion_spins_and_symmetrize():
    use_dtype(jnp.complex64)
    Square(4)
    symm = TransND((1, 2)) @ Z2Inversion(-1)
    assert symm.nsymm == 32
    rng = np.random.default_rng(0)
    spins = jnp.asarray(rng.choice([-1, 1], 16).astype(np.int8))
    out = np.asarray(symm.get_symm_spins(spins))
    # the translated images come first, followed by their spin-flipped copies
    assert np.array_equal(out[:16], np.asarray(spins)[np.asarray(symm._perm)])
    assert np.array_equal(out[16:], -out[:16])
    # psi_symm(s) = sum_g chi_g [psi(T_g s) - psi(-T_g s)] / 32, with chi_g (not
    # its conjugate) as in the docstring and eigenvalue -1 for the spin flip
    psi = rng.standard_normal(32) + 1j * rng.standard_normal(32)
    chi = np.asarray(symm.character)
    expected = (chi @ psi[:16] - chi @ psi[16:]) / 32
    got = symm.symmetrize(jnp.asarray(psi, dtype=jnp.complex64))
    assert np.isclose(got, expected, atol=1e-6)


# --- basis: unsupported sectors are rejected ---


def test_basis_rejects_apbc_perm_sign():
    # QuSpin can't represent the non-trivial perm_sign of fermions with anti-periodic
    # boundaries.
    Square(4, boundary=-1, particle_type="spinless_fermion", Nparticles=2)
    with pytest.raises(RuntimeError, match="permutation sign"):
        TransND().basis


def test_basis_rejects_highdim_character():
    # The 2D E irrep has |character| = 2, which QuSpin can't represent.
    Square(4)
    with pytest.raises(RuntimeError):
        C4v(repr="E").basis


# --- basis: QuSpin sector agrees with quantax's own symmetrization ---


def _spin_z2():
    Square(4, Nparticles=(8, 8))
    return TransND((2, 0)) @ Z2Inversion(-1), _configs(16, 8)


def _spinless():
    # a complex sector, whose dimension (8) differs from the trivial one (6)
    use_dtype(jnp.complex64)
    Square(4, particle_type="spinless_fermion", Nparticles=2)
    return TransND((1, 0)), _configs(16, 2)


def _spinful():
    # an int Nparticles makes the basis sum over all (Nup, Ndn) splits
    Grid([4, 2], particle_type="spinful_fermion", Nparticles=3, double_occ=False)
    configs = _configs(16, 3)
    double = np.any((configs[:, :8] > 0) & (configs[:, 8:] > 0), axis=1)
    return TransND((2, 1)) @ SpinInverse(-1), configs[~double]


@pytest.mark.parametrize("system", [_spin_z2, _spinless, _spinful])
def test_sector_dimension_matches_quspin(system):
    # The trace of quantax's projector onto the sector is the sector dimension,
    # which QuSpin computes independently. The Z2 / spin inversion eigenvalue and
    # the fermion reordering signs (a translation that swaps two fermions gives -1,
    # removing that orbit from some sectors) both change the count.
    symm, configs = system()
    coeff = _coefficients(symm, configs)
    gathered = np.asarray(jax.vmap(symm.get_symm_spins)(jnp.asarray(configs)))
    fixed = np.all(gathered == configs[:, None, :], axis=-1)
    trace = np.sum(coeff * fixed)
    symm.basis_make()
    assert np.isclose(trace, symm.basis.Ns, atol=1e-3)


def test_spin_basis_magnetized_sector():
    # For spins Nparticles = (Nup, Ndn). Spin flip maps Nup = 9 to Nup = 7 without
    # changing any sector dimension, so check the magnetization of the states.
    Square(4, Nparticles=(9, 7))
    symm = TransND((2, 0))
    symm.basis_make()
    states = ints_to_array(symm.basis.states)
    assert len(states) > 0
    assert np.all(np.sum(states > 0, axis=1) == 9)


# --- multi-generator APBC fermion signs (regression) ---


def test_multigen_apbc_perm_sign_matches_matmul():
    # Building the N-D translation group with `_get_perm` must give the same
    # perm_sign as composing 1-D translations with `@`. The old code re-scattered
    # the accumulated signs once per generator, so the two disagreed for fermions
    # with anti-periodic boundaries and >= 2 generators.
    Grid([4, 4], boundary=-1, particle_type="spinless_fermion", Nparticles=2)
    A = Translation(np.eye(2, dtype=int))  # via _get_perm
    B = Translation((1, 0)) @ Translation((0, 1))  # via __matmul__
    assert np.array_equal(np.asarray(A._perm), np.asarray(B._perm))
    assert np.allclose(np.asarray(A._character), np.asarray(B._character))
    assert np.array_equal(np.asarray(A._perm_sign), np.asarray(B._perm_sign))


@pytest.mark.parametrize("sector", [0, (2, 0)])
def test_translation_projector_apbc_fermion(sector):
    # 4x4 anti-periodic spinless fermions at even filling, where T^L = (-1)^N = 1,
    # so every momentum sector is a valid one. The projector must be idempotent
    # and Hermitian (the old multi-generator sign bug broke this), and commute with
    # the anti-periodic hopping, i.e. the signed translations are its symmetries.
    lattice = Grid([4, 4], boundary=-1, particle_type="spinless_fermion", Nparticles=2)
    configs = _configs(16, 2)
    P = _dense_projector(TransND(sector), configs)
    assert np.trace(P).real > 1  # non-empty sector, P = 0 would pass trivially
    assert np.max(np.abs(P @ P - P)) < 1e-5
    assert np.max(np.abs(P - P.conj().T)) < 1e-5
    H = _hopping(configs, *lattice.get_neighbor(1, return_sign=True))
    assert np.max(np.abs(P @ H - H @ P)) < 1e-5


# --- boundary signs of anti-periodic boundaries ---


def _fermions(extent, boundary, particle_type="spinless_fermion"):
    return lambda Nparticles: Grid(extent, boundary, particle_type, Nparticles)


def _order(g):
    # order of the permutation g
    k, p = 1, g
    while not np.array_equal(p, np.arange(g.size)):
        k, p = k + 1, p[g]
    return k


# name: (lattice, Nparticles, translation vectors, T^n of each translation of order n).
# A fermion translated around an axis with an anti-periodic boundary picks up -1.
_PHASE_CASES = {
    # T^L = (-1)^N: the sectors of an odd N were no projectors (regression)
    "apbc_odd": (_fermions([4], -1), 3, [[1]], [-1]),
    "apbc_even": (_fermions([4], -1), 2, [[1]], [1]),
    "apbc_odd_3_sites": (_fermions([3], -1), 1, [[1]], [-1]),
    "apbc_negative_vector": (_fermions([4], -1), 3, [[-1]], [-1]),
    "apbc_step_2": (_fermions([6], -1), 3, [[2]], [-1]),
    # only the total particle number is fixed
    "apbc_spinful_odd": (_fermions([3], -1, "spinful_fermion"), 3, [[1]], [-1]),
    "apbc_spinful_unequal": (
        _fermions([3], -1, "spinful_fermion"),
        (2, 1),
        [[1]],
        [-1],
    ),
    "apbc_2d": (_fermions([3, 3], -1), 3, [[1, 0], [0, 1]], [-1, -1]),
    "apbc_pbc_2d": (_fermions([3, 2], [-1, 1]), 3, [[1, 0], [0, 1]], [-1, 1]),
    # Tilted vectors: the signs of one translation are not invariant under the other
    # one, which the combined signs once assumed (regression). The vectors are
    # independent, unlike [2, 0] = 2 [1, 1].
    "apbc_tilted": (_fermions([4, 2], [-1, 1]), 3, [[2, 1], [1, 1]], [-1, -1]),
}


def _check_phase_projectors(case, atol, sectors=None):
    # The matrix P_q of `symmetrize` in the sector q of every translation must be the
    # projector (1/n) sum_m lambda^-m T^m onto the eigenvalue
    # lambda = exp[i (2 pi q + phi) / n] of the independent translation operator T,
    # where T^n = exp(i phi) with phi in (-pi, pi].
    make_lattice, Nparticles, vectors, closure = _PHASE_CASES[case]
    configs, H, translations = fock_reference(make_lattice, Nparticles, vectors)
    lattice = qtx.get_lattice()
    dim = len(configs)
    orders, phis = [], []
    for vector, T, c in zip(vectors, translations, closure):
        n = _order(translation_phases(lattice, vector)[0])
        assert np.allclose(np.linalg.matrix_power(T, n), c * np.eye(dim))
        orders.append(n)
        # rounding must not move c = -1 below the branch cut
        phis.append(np.pi if abs(c + 1) < 1e-9 else np.angle(c))

    complete = sectors is None
    if complete:
        sectors = list(itertools.product(*[range(n) for n in orders]))
    symms = [Translation(vectors, sector=list(q)) for q in sectors]
    projectors = symmetrize_matrices(symms, configs)
    for q, P in zip(sectors, projectors):
        ref = np.eye(dim)
        for T, n, phi, qi in zip(translations, orders, phis, q):
            lam = np.exp(1j * (2 * np.pi * qi + phi) / n)
            powers = [lam ** (-m) * np.linalg.matrix_power(T, m) for m in range(n)]
            ref = ref @ sum(powers) / n
        assert np.allclose(P, ref, atol=atol)
        assert np.allclose(P @ P, P, atol=atol)
        assert np.allclose(P, P.conj().T, atol=atol)
        assert np.allclose(P @ H, H @ P, atol=10 * atol)
    if complete:
        assert np.allclose(sum(projectors), np.eye(dim), atol=atol)
    return symms


@pytest.mark.parametrize("case", list(_PHASE_CASES))
def test_translation_projector_boundary_signs(x64, case):
    use_dtype(jnp.complex128)
    _check_phase_projectors(case, atol=1e-12)


def test_translation_projector_boundary_signs_single_precision():
    # the characters are stored in the default dtype, here complex64
    use_dtype(jnp.complex64)
    symms = _check_phase_projectors("apbc_odd", atol=1e-5)
    for symm in symms:
        assert symm._perm_sign.dtype == jnp.int8
        assert symm.character.dtype == jnp.complex64


def test_apbc_real_sector_in_real_dtype():
    # T^3 = -1 for one fermion on the anti-periodic 3-site chain, so the eigenvalues
    # of T are exp[i (2 q + 1) pi / 3]. Only q = 1 is real, with the characters
    # (-1)^m, and can be built in a real default dtype.
    symm = _check_phase_projectors("apbc_odd_3_sites", atol=1e-6, sectors=[(1,)])[0]
    assert symm.character.dtype == jnp.float32
    assert np.array_equal(np.asarray(symm.character), [1, -1, 1])
    assert symm._perm_sign.dtype == jnp.int8
    assert symm._real_character
    for sector in (0, 2):
        with pytest.raises(ValueError, match="complex characters"):
            Translation([1], sector=sector)


def test_apbc_odd_filling_needs_complex_dtype():
    # T^4 = -1: all eigenvalues exp[i (2 q + 1) pi / 4] of T are complex, so no
    # sector of the translation can be built in a real default dtype.
    Grid([4], -1, "spinless_fermion", 3)
    for sector in range(4):
        with pytest.raises(ValueError, match="set_default_dtype"):
            Translation([1], sector=sector)


def test_apbc_even_filling_keeps_characters():
    # T^4 = 1 for an even number of fermions: the characters are not shifted, and
    # the real sectors keep their exact real characters and integer signs.
    Grid([4], -1, "spinless_fermion", 2)
    for sector in (0, 2):
        symm = Translation([1], sector=sector)
        assert symm.character.dtype == jnp.float32
        expected = (-1.0) ** (sector // 2 * np.arange(4))
        assert np.array_equal(np.asarray(symm.character), expected)
        assert symm._perm_sign.dtype == jnp.int8
        assert symm._real_character
    use_dtype(jnp.complex64)
    for sector in range(4):
        chi = np.asarray(Translation([1], sector=sector).character)
        expected = np.exp(-2j * np.pi * sector * np.arange(4) / 4)
        assert np.allclose(chi, expected, atol=1e-6)


def test_matmul_applies_second_factor_first():
    # `A @ B` lists the products U_A U_B: the signs of B belong to the sites before A
    # moves them. A reflection moves the anti-periodic signs of a translation, so
    # the signs of both factors can't just be multiplied on the final sites, which
    # was only right for `Translation @ Flip` (regression). The sector is odd under
    # the reflection and has zero momentum, where it is not empty.
    configs, H, (T, F) = fock_reference(
        _fermions([4], -1), 2, [[1]], site_maps=[[3, 2, 1, 0]]
    )
    I = np.eye(len(configs))
    powers = [np.linalg.matrix_power(T, m) for m in range(4)]
    flip, trans = Flip(sector=1), Translation([1])
    products = {
        flip @ trans: [f @ t for f in (I, -F) for t in powers],
        trans @ flip: [t @ f for t in powers for f in (I, -F)],
    }
    projectors = symmetrize_matrices(list(products), configs)
    for P, elements in zip(projectors, products.values()):
        assert np.trace(P).real > 1
        assert np.allclose(P, sum(elements) / 8, atol=1e-6)
        assert np.allclose(P @ P, P, atol=1e-6)
        assert np.allclose(P @ H, H @ P, atol=1e-5)


@pytest.mark.parametrize("Nparticles", [2, 3])
def test_flip_about_site_apbc(Nparticles):
    # The reflection x -> -x about the site 0 moves all other sites across the
    # anti-periodic boundary (regression: without their signs, it doesn't commute with
    # the Hamiltonian). It is x -> 3 - x followed by the translation by one site, in
    # which only the site 0 crosses the boundary: the opposite sign for each fermion.
    configs, H, (T, F) = fock_reference(
        _fermions([4], -1), Nparticles, [[1]], site_maps=[[3, 2, 1, 0]]
    )
    U = (-1) ** Nparticles * T @ F
    sectors = [Flip(center=[0], sector=q) for q in (0, 1)]
    for P, eigval in zip(symmetrize_matrices(sectors, configs), (1, -1)):
        assert np.allclose(P, (np.eye(len(configs)) + eigval * U) / 2, atol=1e-6)
        assert np.allclose(P @ H, H @ P, atol=1e-5)


# --- anti-unitary symmetries: spin inversion followed by complex conjugation ---


def _project(symm, configs, psi):
    # psi_symm on all the configurations, for psi given on all of them. Unlike
    # `_dense_projector`, this doesn't assume a symmetrization linear in psi.
    index = {c.tobytes(): i for i, c in enumerate(configs)}
    gathered = np.asarray(jax.vmap(symm.get_symm_spins)(jnp.asarray(configs)))
    rows = np.array([[index[g.tobytes()] for g in gs] for gs in gathered])
    out = jax.vmap(symm.symmetrize)(jnp.asarray(psi)[rows], jnp.asarray(configs))
    return np.asarray(out)


def _random_psi(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


@pytest.mark.parametrize("eigval", [1, -1])
def test_spin_inverse_conj_projector_spin(eigval, x64):
    # A = (spin flip) K reverses S^z, but neither S^x nor S^y. It is the only
    # symmetry of a DM interaction along z: the spin flip and K both reverse S^y
    # alone. A field along x keeps A but breaks the time reversal and S^z.
    use_dtype(jnp.complex128)
    L = 4
    Grid([L])
    basis = Identity().basis
    basis.make()
    configs = np.asarray(ints_to_array(basis.states))
    index = {c.tobytes(): i for i, c in enumerate(configs)}
    flip = np.array([index[(-c).tobytes()] for c in configs])
    A = lambda v: v.conj()[flip]
    psi = _random_psi(len(configs))

    H = 0
    for i in range(L):
        j = (i + 1) % L
        H += S_x(i) @ S_x(j) + S_y(i) @ S_y(j) + 0.7 * S_z(i) @ S_z(j)
        # bond-dependent, as the uniform one vanishes at zero momentum
        H += 0.2 * (i + 1) * (S_x(i) @ S_y(j) - S_y(i) @ S_x(j)) + 0.3 * S_x(i)
    H = H.todense()
    assert np.allclose(A(H @ psi), H @ A(psi), atol=1e-12)

    conj, unitary = SpinInverse(eigval, conj=True), SpinInverse(eigval)
    P = lambda v: _project(conj, configs, v)
    assert np.allclose(P(psi), (psi + eigval * A(psi)) / 2, atol=1e-12)
    assert np.allclose(P(H @ psi), H @ P(psi), atol=1e-12)
    # the unitary spin flip is not a symmetry
    Pu = lambda v: _project(unitary, configs, v)
    assert np.abs(Pu(H @ psi) - H @ Pu(psi)).max() > 0.1

    # combined with translations, in both orders of the product
    roll = [[index[np.roll(c, k).tobytes()] for c in configs] for k in range(L)]
    expected = np.mean([(psi + eigval * A(psi))[r] for r in roll], axis=0) / 2
    trans = Translation([1])
    for symm in (trans @ conj, conj @ trans):
        assert symm.nsymm == 2 * L
        assert np.array_equal(symm.antiunitary, np.repeat([False, True], L))
        out = _project(symm, configs, psi)
        assert np.abs(out).max() > 0.1
        assert np.allclose(out, expected, atol=1e-12)
        # a projector onto the eigenstates of A
        assert np.allclose(_project(symm, configs, out), out, atol=1e-12)
        assert np.allclose(A(out), eigval * out, atol=1e-12)


@pytest.mark.parametrize("eigval", [1, -1])
def test_spin_inverse_conj_projector_fermion(eigval, x64):
    # A = (exchange of the spins) K on the full Fock space of a ring, with the
    # fermion signs of the exchange from the dense creation operators. Opposite
    # fluxes for the two spins are reversed by the exchange and by K, so that only
    # A is a symmetry.
    use_dtype(jnp.complex128)
    N = 3
    lattice = Grid([N], particle_type="spinful_fermion")
    swap = np.concatenate([np.arange(N, 2 * N), np.arange(N)])
    mode_maps = [translation_phases(lattice, [1]), (swap, np.ones(2 * N))]
    configs, (T, F) = _fock_operators(lattice, mode_maps)
    T, F = T.real, F.real
    A = lambda v: F @ v.conj()
    psi = _random_psi(len(configs))

    H = 0
    hop = np.exp(0.6j)
    for i in range(N):
        j = (i + 1) % N
        up = hop * create_u(j) @ annihilate_u(i)
        down = np.conj(hop) * create_d(j) @ annihilate_d(i)
        H += up + up.H + down + down.H + 1.3 * number_u(i) @ number_d(i)
    H = H.todense()
    assert np.allclose(H, H.conj().T, atol=1e-12)
    assert np.allclose(A(H @ psi), H @ A(psi), atol=1e-12)

    conj, unitary = SpinInverse(eigval, conj=True), SpinInverse(eigval)
    P = lambda v: _project(conj, configs, v)
    assert np.allclose(P(psi), (psi + eigval * A(psi)) / 2, atol=1e-12)
    assert np.allclose(P(H @ psi), H @ P(psi), atol=1e-12)
    Pu = lambda v: _project(unitary, configs, v)
    assert np.abs(Pu(H @ psi) - H @ Pu(psi)).max() > 0.1

    powers = [np.linalg.matrix_power(T, k) for k in range(N)]
    expected = np.mean([t @ (psi + eigval * A(psi)) for t in powers], axis=0) / 2
    trans = Translation([1])
    flags = {
        trans @ conj: np.tile([False, True], N),
        conj @ trans: np.repeat([False, True], N),
    }
    for symm, antiunitary in flags.items():
        assert np.array_equal(symm.antiunitary, antiunitary)
        out = _project(symm, configs, psi)
        assert np.abs(out).max() > 0.1
        assert np.allclose(out, expected, atol=1e-12)
        assert np.allclose(_project(symm, configs, out), out, atol=1e-12)
        assert np.allclose(A(out), eigval * out, atol=1e-12)
        assert np.allclose(_project(symm, configs, H @ out), H @ out, atol=1e-12)


def test_antiunitary_composition_rules():
    use_dtype(jnp.complex64)
    Square(4)
    conj, unitary = SpinInverse(conj=True), SpinInverse()
    # the anti-unitary Z2 inversion is kept by a product
    assert (conj @ Identity()).Z2_conj and (Identity() @ conj).Z2_conj
    assert (conj @ conj).Z2_conj
    assert not (unitary @ Identity()).Z2_conj
    # their product would be the complex conjugation alone
    with pytest.raises(ValueError):
        conj @ unitary
    with pytest.raises(ValueError):
        conj @ SpinInverse(-1, conj=True)
    # the complex conjugation maps the momentum k to -k
    with pytest.raises(ValueError, match="real characters"):
        Translation((1, 0), sector=1) @ conj
    assert (Translation((1, 0), sector=2) @ conj).nsymm == 8
    # (g K)^n = K for a generator g of odd order n, e.g. the identity
    with pytest.raises(ValueError, match="even order"):
        Symmetry.from_generator(np.arange(16), generator_conj=True)
    with pytest.raises(ValueError):
        Symmetry(Z2_conj=True)
    with pytest.raises(ValueError):
        Symmetry(perm_conj=[False, True])  # one group element


def test_basis_rejects_antiunitary_symmetries():
    # QuSpin has no anti-unitary symmetries: the basis is not available with an
    # anti-unitary generator or Z2 inversion, also in a product.
    use_dtype(jnp.complex64)
    Grid([4])
    trans = Translation([1])
    symms = [SpinInverse(conj=True), Flip(conj=True)]
    symms += [trans @ s for s in symms] + [s @ trans for s in symms]
    symms.append(symms[0] @ symms[1])
    for symm in symms:
        assert symm.antiunitary.any()
        with pytest.raises(NotImplementedError):
            symm.basis
    # the unitary symmetries have it
    unitary = trans @ SpinInverse()
    unitary.basis_make()
    assert 0 < unitary.basis.Ns < 2**4


def test_antiunitary_symmetrize_psi_types():
    use_dtype(jnp.complex64)
    Square(4)
    symm = SpinInverse(-1, conj=True)
    psi = jnp.asarray(_random_psi(2), jnp.complex64)
    expected = (psi[0] - psi[1].conj()) / 2
    assert np.isclose(symm.symmetrize(psi), expected, atol=1e-6)
    # in log space
    out = symm.symmetrize(LogArray.from_value(psi))
    assert isinstance(out, LogArray)
    assert np.isclose(out.value(), expected, atol=1e-6)
    # a real psi is its own complex conjugate and stays real
    out = symm.symmetrize(psi.real)
    assert out.dtype == jnp.float32
    assert np.isclose(out, (psi[0].real - psi[1].real) / 2, atol=1e-6)


# --- anti-unitary symmetries: transformations followed by complex conjugation ---


@pytest.mark.parametrize("eigval", [1, -1])
def test_flip_conj_projector_with_momentum(eigval, x64):
    # A ring threaded by a flux. Its complex hopping is reversed by the reflection R
    # and by K, so only A = R K is a symmetry. A maps the translation T to T^-1 and
    # an eigenvalue to its complex conjugate, so it keeps every momentum, while R
    # and K map the momentum q to -q.
    use_dtype(jnp.complex128)
    L = 4
    lattice = Grid([L], particle_type="spinless_fermion")
    shift, reflect = translation_phases(lattice, [1])[0], np.arange(L)[::-1]
    mode_maps = [(shift, np.ones(L)), (reflect, np.ones(L))]
    configs, (T, R) = _fock_operators(lattice, mode_maps)
    T, R = T.real, R.real
    A = lambda v: R @ v.conj()
    psi = _random_psi(len(configs))

    H = 0
    hop = np.exp(0.6j)
    for i in range(L):
        j = (i + 1) % L
        H += hop * create(j) @ annihilate(i) + np.conj(hop) * create(i) @ annihilate(j)
        H += 0.7 * number(i) @ number(j)
    H = H.todense()
    assert np.allclose(A(H @ psi), H @ A(psi), atol=1e-12)
    assert np.abs(R @ H - H @ R).max() > 0.1

    q = 1
    lam = np.exp(2j * np.pi * q / L)
    P_T = sum(lam**-m * np.linalg.matrix_power(T, m) for m in range(L)) / L
    expected = P_T @ (psi + eigval * A(psi)) / 2
    assert np.abs(expected).max() > 0.1

    flip_sector = 0 if eigval == 1 else 1
    flip, trans = Flip(sector=flip_sector, conj=True), Translation([1], sector=q)
    generated = Symmetry.from_generator(
        [reflect, shift], [flip_sector, q], generator_conj=[True, False]
    )
    assert np.array_equal(np.asarray(generated._perm), np.asarray((flip @ trans)._perm))
    for symm in (trans @ flip, flip @ trans, generated):
        assert symm.antiunitary.sum() == L
        out = _project(symm, configs, psi)
        assert np.allclose(out, expected, atol=1e-12)
        # a projector onto the eigenstates of T and A, commuting with H
        assert np.allclose(_project(symm, configs, out), out, atol=1e-12)
        assert np.allclose(T @ out, lam * out, atol=1e-12)
        assert np.allclose(A(out), eigval * out, atol=1e-12)
        assert np.allclose(_project(symm, configs, H @ out), H @ out, atol=1e-12)

    # T^2 K commutes with T, so it maps the momentum q to -q
    half = Symmetry.from_generator(shift[shift], generator_conj=True)
    for product in (lambda: half @ trans, lambda: trans @ half):
        with pytest.raises(ValueError, match="incompatible"):
            product()
    assert (half @ Translation([1], sector=2)).nsymm == 2 * L


@pytest.mark.parametrize("sector", [0, 2])
def test_rotation_conj_projector(sector, x64):
    # The powers of C4 K alternate between unitary and anti-unitary elements:
    # psi_symm(s) = (1/4) sum_k lam^k K^k psi(C4^k s) with the eigenvalue lam of C4 K.
    use_dtype(jnp.complex128)
    Grid([2, 2])
    configs = np.array(list(itertools.product([1, -1], repeat=4)), dtype=np.int8)
    index = {c.tobytes(): i for i, c in enumerate(configs)}
    symm, unitary = Rotation(np.pi / 2, sector=sector, conj=True), Rotation(np.pi / 2)
    perm = np.asarray(unitary._perm)
    assert np.array_equal(np.asarray(symm._perm), perm)
    assert np.array_equal(symm.antiunitary, [False, True, False, True])
    rows = [[index[c[p].tobytes()] for c in configs] for p in perm]

    lam = 1 if sector == 0 else -1
    psi = _random_psi(len(configs))
    terms = [(psi.conj() if k % 2 else psi)[rows[k]] for k in range(4)]
    expected = sum(lam**k * term for k, term in enumerate(terms)) / 4
    out = _project(symm, configs, psi)
    assert np.abs(out).max() > 0.1
    assert np.allclose(out, expected, atol=1e-12)
    assert np.allclose(_project(symm, configs, out), out, atol=1e-12)
    assert np.allclose(out.conj()[rows[1]], lam * out, atol=1e-12)


# --- anti-unitary symmetries of the Hamiltonians with complex couplings ---

_AXES = [[1, 0], [0, 1]]
# name: (system, Hamiltonian of the phases p of the hoppings by one site along the
# two axes)
_TWISTED = {
    "hubbard": (
        dict(particle_type="spinful_fermion", Nparticles=(1, 1)),
        lambda p: Hubbard(U=3.0, t=p, neighbor=_AXES),
    ),
    "tJ": (
        dict(particle_type="spinful_fermion", Nparticles=(1, 1), double_occ=False),
        lambda p: tJ(J=0.6 * p**2, J_neighbor=_AXES, t=p, t_neighbor=_AXES),
    ),
    "tV": (
        dict(particle_type="spinless_fermion", Nparticles=2),
        lambda p: tV(V=1.3, t=p, t_neighbor=_AXES),
    ),
    "hubbard_charge": (
        dict(particle_type="spinful_fermion", Nparticles=(1, 1)),
        lambda p: Hubbard(U=3.0, t=p, neighbor=_AXES, twist_charge=True),
    ),
}


@pytest.mark.parametrize("case", _TWISTED)
def test_antiunitary_symmetries_of_twisted_hamiltonians(case, x64):
    # Twists of both axes of a torus, given as phases of the couplings along the
    # directions, with the opposite twists for spin-down fermions. The inversion of
    # the lattice, the exchange of the spins and K all reverse the twists, so the
    # first two are only symmetries when followed by K. The exchange of the spins
    # keeps the twists of the charge, so it is then only a symmetry without K.
    use_dtype(jnp.complex128)
    system, model = _TWISTED[case]
    Grid([3, 3], **system)
    H = model(np.exp(1j * np.array([0.5, -0.3]))).todense()
    assert np.allclose(H, H.conj().T, atol=1e-12)
    basis = Identity().basis
    basis.make()
    configs = np.asarray(ints_to_array(basis.states))
    psi = _random_psi(len(configs))

    def commutator(symm):
        P = lambda v: _project(symm, configs, v)
        return np.abs(P(H @ psi) - H @ P(psi)).max()

    symms = {Flip([0, 1], conj=True): Flip([0, 1])}
    if case == "hubbard_charge":
        assert commutator(SpinInverse()) < 1e-12
        assert commutator(SpinInverse(conj=True)) > 0.1
    elif system["particle_type"] == "spinful_fermion":
        symms[SpinInverse(conj=True)] = SpinInverse()
    for antiunitary, unitary in symms.items():
        assert commutator(antiunitary) < 1e-12
        assert commutator(unitary) > 0.1
    # K reverses the twists of both axes, and the flip of one axis only its own
    assert commutator(Flip(0, conj=True)) > 0.1
