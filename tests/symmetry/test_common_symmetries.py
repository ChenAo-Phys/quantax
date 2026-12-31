import pytest
import numpy as np
import jax.numpy as jnp
from quantax.sites import Sites, Grid, Lattice, Square, Triangular
import quantax.symmetry as sym
from _dtype import use_dtype


def _site_map(lattice, f):
    # perm[i] = index of the site at cell coordinates f(x_i, y_i), modulo the extent
    xyz = lattice.xyz_from_index.copy()
    xyz[:, 1:] = np.stack(f(*xyz[:, 1:].T), axis=1) % lattice.shape[1:]
    return lattice.index_from_xyz[tuple(xyz.T)]


# --- Identity ---


def test_identity():
    Square(4)
    I = sym.Identity()
    assert I.nsymm == 1
    assert np.array_equal(np.asarray(I.character), [1.0])
    assert np.array_equal(np.asarray(I._perm), [np.arange(16)])
    # Identity is cached and returns the same instance
    assert sym.Identity() is I


# --- Z2Inversion ---


@pytest.mark.parametrize("eigval", [1, -1])
def test_z2inversion(eigval):
    Square(4)
    z = sym.Z2Inversion(eigval)
    assert z.Z2_inversion == eigval
    # Z2 inversion doubles the group size relative to the trivial group
    assert z.nsymm == 2
    # cached per eigenvalue
    assert sym.Z2Inversion(eigval) is z


@pytest.mark.parametrize("bad", [0, 2])
def test_z2inversion_invalid_raises(bad):
    Square(4)
    with pytest.raises(ValueError):
        sym.Z2Inversion(bad)


# --- SpinInverse ---


@pytest.mark.parametrize("eigval", [1, -1])
def test_spininverse_spin(eigval):
    # In a spin-1/2 system SpinInverse falls back to Z2Inversion.
    Square(4)
    s = sym.SpinInverse(eigval)
    assert s is sym.Z2Inversion(eigval)


@pytest.mark.parametrize("eigval", [1, -1])
def test_spininverse_spinful_fermion(eigval):
    # In a spinful fermion system SpinInverse exchanges up/down sites.
    Grid([4, 2], particle_type="spinful_fermion", Nparticles=(2, 2))
    s = sym.SpinInverse(eigval)
    assert s.Z2_inversion == 0
    # the generator swaps the two spin blocks of length Nsites
    N = s.Nsites
    expected = np.concatenate([np.arange(N, 2 * N), np.arange(N)])
    assert np.array_equal(np.asarray(s._perm), [np.arange(2 * N), expected])
    # the eigenvalue is the character of the swap
    assert np.array_equal(np.asarray(s.character), [1, eigval])


def test_spininverse_eigval0_raises():
    Square(4)
    with pytest.raises(ValueError):
        sym.SpinInverse(0)


def test_spininverse_spinless_raises():
    Square(4, particle_type="spinless_fermion", Nparticles=2)
    with pytest.raises(ValueError):
        sym.SpinInverse(1)


@pytest.mark.parametrize("eigval", [1, -1])
def test_spininverse_conj_spin(eigval):
    # The spin flip followed by the complex conjugation is the anti-unitary Z2
    # inversion: only the flipped half of the group elements is conjugated.
    use_dtype(jnp.complex64)
    Square(4)
    s = sym.SpinInverse(eigval, conj=True)
    assert s.Z2_inversion == eigval and s.Z2_conj
    assert s.nsymm == 2
    assert np.array_equal(s.antiunitary, [False, True])
    # cached, separately from the unitary spin flip
    assert sym.SpinInverse(eigval, conj=True) is s
    unitary = sym.SpinInverse(eigval)
    assert unitary is not s and not unitary.Z2_conj
    assert not unitary.antiunitary.any()


@pytest.mark.parametrize("eigval", [1, -1])
def test_spininverse_conj_spinful_fermion(eigval):
    # For fermions the exchange of the spin blocks is a generator, whose odd power
    # is conjugated.
    use_dtype(jnp.complex64)
    Grid([4, 2], particle_type="spinful_fermion", Nparticles=(2, 2))
    s = sym.SpinInverse(eigval, conj=True)
    assert s.Z2_inversion == 0 and not s.Z2_conj
    assert np.array_equal(s.antiunitary, [False, True])
    assert np.array_equal(np.asarray(s.character), [1, eigval])
    unitary = sym.SpinInverse(eigval)
    assert np.array_equal(np.asarray(s._perm), np.asarray(unitary._perm))
    assert not unitary.antiunitary.any()


@pytest.mark.parametrize("particle_type", ["spin", "spinful_fermion"])
def test_spininverse_conj_real_dtype(particle_type):
    # The default dtype doesn't fix the one of the wave function, e.g. a complex
    # network for a real Hamiltonian, so the complex conjugation is kept in a real
    # default dtype. It is trivial for a real wave function.
    lattice = Grid([4, 2], particle_type=particle_type)
    conj, unitary = sym.SpinInverse(conj=True), sym.SpinInverse()
    assert np.array_equal(conj.antiunitary, [False, True])
    assert not unitary.antiunitary.any()

    spins = np.ones(lattice.Nmodes, dtype=np.int8)
    spins[::3] = -1
    spins = jnp.asarray(spins)
    # psi(s) and psi of the inverted s
    psi = np.array([1 + 2j, 0.5 - 1j], dtype=np.complex64)
    expected = unitary.symmetrize(jnp.asarray([psi[0], psi[1].conj()]), spins)
    assert np.isclose(conj.symmetrize(jnp.asarray(psi), spins), expected)
    assert not np.isclose(unitary.symmetrize(jnp.asarray(psi), spins), expected)
    out = conj.symmetrize(jnp.asarray(psi.real), spins)
    assert out.dtype == jnp.float32
    assert np.isclose(out, unitary.symmetrize(jnp.asarray(psi.real), spins))


# --- Flip / Rotation / LinearTransform ---


def test_flip():
    lattice = Square(4)
    # the default center is the middle of the lattice: x -> 3 - x
    perm = np.asarray(sym.Flip()._perm)
    assert np.array_equal(perm[1], _site_map(lattice, lambda x, y: (3 - x, y)))
    # flipping y about the origin site instead: y -> -y
    perm = np.asarray(sym.Flip(axis=1, center=[0, 0])._perm)
    assert np.array_equal(perm[1], _site_map(lattice, lambda x, y: (x, -y)))


def test_rotation_square():
    lattice = Square(4)
    perm = np.asarray(sym.Rotation(np.pi / 2)._perm)
    assert perm.shape[0] == 4
    # perm[1][i] is the site that the 90-degree rotation about the lattice center
    # moves onto site i, and two rotations give the point inversion
    assert np.array_equal(perm[1], _site_map(lattice, lambda x, y: (y, 3 - x)))
    assert np.array_equal(perm[2], _site_map(lattice, lambda x, y: (3 - x, 3 - y)))


def test_lineartransform_spinful_acts_on_both_spins():
    lattice = Grid([4, 2], particle_type="spinful_fermion", Nparticles=(2, 2))
    g = _site_map(lattice, lambda x, y: (3 - x, y))
    perm = np.asarray(sym.Flip()._perm)
    assert np.array_equal(perm[1], np.concatenate([g, g + 8]))


def test_spatial_symmetries_conj():
    # A transformation followed by the complex conjugation K: the odd powers of the
    # generator are anti-unitary, with the permutations of the unitary symmetry.
    use_dtype(jnp.complex64)
    Square(4)
    flip = sym.Flip(sector=1, conj=True)
    assert np.array_equal(flip.antiunitary, [False, True])
    assert np.array_equal(np.asarray(flip.character), [1, -1])
    assert np.array_equal(np.asarray(flip._perm), np.asarray(sym.Flip()._perm))
    assert not sym.Flip().antiunitary.any()

    rot = sym.Rotation(np.pi / 2, sector=2, conj=True)
    assert np.array_equal(rot.antiunitary, [False, True, False, True])
    assert np.array_equal(np.asarray(rot.character), [1, -1, 1, -1])
    assert np.array_equal(
        np.asarray(rot._perm), np.asarray(sym.Rotation(np.pi / 2)._perm)
    )
    # an eigenstate of g K has the eigenvalue 1 of its square, so g K has 1 or -1
    for sector in (1, 3):
        with pytest.raises(ValueError, match="real character"):
            sym.Rotation(np.pi / 2, sector=sector, conj=True)

    # given characters keep the complex conjugation
    character = jnp.array([2, -2])
    lin = sym.LinearTransform(-np.eye(2), character=character, conj=True)
    assert np.array_equal(lin.antiunitary, [False, True])
    assert np.array_equal(np.asarray(lin.character), [2, -2])


def test_spatial_symmetries_conj_real_dtype():
    # the complex conjugation is kept in a real default dtype, as for `SpinInverse`
    Square(4)
    assert np.array_equal(sym.Flip(conj=True).antiunitary, [False, True])
    rot = sym.Rotation(np.pi / 2, conj=True)
    assert np.array_equal(rot.antiunitary, [False, True, False, True])


def test_rotation_conj_odd_order_raises():
    # (C3 K)^3 = K: the group of C3 K has 6 elements, with K alone
    use_dtype(jnp.complex64)
    Triangular(3)
    assert sym.Rotation(2 * np.pi / 3).nsymm == 3
    with pytest.raises(ValueError, match="even order"):
        sym.Rotation(2 * np.pi / 3, conj=True)
    assert sym.Rotation(np.pi / 3, conj=True).antiunitary.sum() == 3


def test_rotation_axis_out_of_bound_raises():
    Square(4)
    with pytest.raises(ValueError):
        sym.Rotation(np.pi / 2, axes=(0, 2))


def test_lineartransform_not_symmetry_raises():
    Square(4)
    with pytest.raises(ValueError):
        # scaling does not map the lattice onto itself
        sym.LinearTransform(np.array([[2.0, 0.0], [0.0, 1.0]]))


def _honeycomb(boundary, particle_type):
    basis_vectors = np.sqrt(3) * np.array([[np.sqrt(0.75), 0.5], [np.sqrt(0.75), -0.5]])
    offsets = [[0, 0], [1, 0]]
    return Lattice([3, 3], basis_vectors, offsets, boundary, particle_type)


@pytest.mark.parametrize("particle_type", ["spinless_fermion", "spinful_fermion"])
@pytest.mark.parametrize(
    "make_lattice, boundary, make_symm",
    [
        (lambda *a: Grid([4, 4], *a), -1, lambda c: sym.C4v(c, "B1")),
        (lambda *a: Grid([4, 4], *a), -1, lambda c: sym.C4v(c, "E")),
        (lambda *a: Grid([3, 4], *a), [-1, 1], lambda c: sym.Flip(0, c)),
        (lambda *a: Grid([3, 4], *a), [-1, 0], lambda c: sym.Flip(0, c)),
        (lambda *a: Triangular(3, *a), -1, lambda c: sym.Rotation(np.pi, center=c)),
        (lambda *a: Triangular(3, *a), [1, -1], lambda c: sym.Flip(1, c)),
        (_honeycomb, -1, lambda c: sym.Flip(1, c)),
    ],
    ids=["C4v", "C4v-E", "flip", "flip-open", "tri-C2", "tri-flip", "honeycomb-flip"],
)
def test_antiperiodic_boundary_signs(make_lattice, boundary, make_symm, particle_type):
    # A fermion moved across an anti-periodic boundary picks up a sign, as for the
    # translations. Every group element should then keep the hopping matrix with the
    # boundary signs, for any center: a transformation about a site moves other sites
    # across the boundary, unlike the one about the middle of a square lattice.
    lattice = make_lattice(boundary, particle_type)
    N = lattice.Nsites
    hopping = np.zeros((N, N))
    for (i, j), s in zip(*lattice.get_neighbor(1, return_sign=True)):
        hopping[i, j] += s
        hopping[j, i] += s
    nblocks = lattice.Nmodes // N
    hopping = np.kron(np.eye(nblocks), hopping)

    has_sign = []
    for center in (None, lattice.coord[2]):
        symm = make_symm(center)
        for perm, sign in zip(np.asarray(symm._perm), np.asarray(symm._perm_sign)):
            # c_i^dag -> sign[i] c_perm[i]^dag
            U = np.zeros_like(hopping)
            U[perm, np.arange(perm.size)] = sign
            assert np.array_equal(U @ hopping @ U.T, hopping)
        has_sign.append(bool(np.any(np.asarray(symm._perm_sign) == -1)))
    assert has_sign[1]


@pytest.mark.parametrize(
    "extent, triangular, boundary, make_symm",
    [
        ([4, 4], False, [-1, 1], lambda: sym.Rotation(np.pi / 2)),
        ([4, 4], False, [-1, 1], lambda: sym.C4v(repr="B1")),
        ([4, 4], False, [1, 0], lambda: sym.Rotation(np.pi / 2)),
        ([3, 3], True, [-1, -1], lambda: sym.Rotation(np.pi / 3, center=[0, 0])),
        ([3, 3], True, [-1, -1], lambda: sym.D6(center=[0, 0], repr="E1")),
        ([3, 3], True, [-1, 1], lambda: sym.Rotation(np.pi / 3, center=[0, 0])),
        # every site is mapped to a site, but the supercell is not mapped to itself
        ([3, 4], True, [1, 1], lambda: sym.Flip(center=[0, 0])),
    ],
    ids=["C4", "C4v", "C4-open", "C6", "D6-E1", "C6-mixed", "flip-3x4"],
)
def test_incompatible_boundary_raises(extent, triangular, boundary, make_symm):
    basis_vectors = [[1, 0], [0.5, np.sqrt(0.75)]] if triangular else np.eye(2)
    Lattice(extent, basis_vectors, None, boundary, "spinless_fermion")
    with pytest.raises(ValueError, match="boundary"):
        make_symm()


# --- C4v ---


@pytest.mark.parametrize(
    "repr_, character",
    [
        ("A1", [1, 1, 1, 1, 1, 1, 1, 1]),
        ("A2", [1, -1, 1, -1, 1, -1, 1, -1]),
        ("B1", [1, 1, -1, -1, 1, 1, -1, -1]),
        ("B2", [1, -1, -1, 1, 1, -1, -1, 1]),
    ],
)
def test_c4v_1d_reps(repr_, character):
    # elements ordered as R^k F^f with index 2k + f
    Square(4)
    s = sym.C4v(repr=repr_)
    assert len({tuple(p) for p in np.asarray(s._perm).tolist()}) == s.nsymm == 8
    assert np.allclose(np.asarray(s.character), character)


def test_c4v_e_rep():
    Square(4)
    s = sym.C4v(repr="E")
    # the 2D E irrep is realized on the C2 subgroup with doubled character
    assert s.nsymm == 2
    assert np.allclose(np.asarray(s.character), [2, -2])
    # symmetrize includes the irrep dimension d = 2: (d / |G|) sum_g chi_g psi_g
    psi = jnp.array([1.0, 0.25])
    assert np.isclose(s.symmetrize(psi), (2 / 2) * (2 * 1.0 - 2 * 0.25))


def test_c4v_invalid_repr_raises():
    Square(4)
    with pytest.raises(ValueError):
        sym.C4v(repr="X")


# --- D6 ---
# On an even triangular torus the mean coordinate is no C6 center, so pass a site.


@pytest.mark.parametrize(
    "repr_, character",
    [
        ("A1", [1] * 12),
        ("A2", [1, -1] * 6),
        ("B1", [1, 1, -1, -1] * 3),
        ("B2", [1, -1, -1, 1] * 3),
    ],
)
def test_d6_1d_reps(repr_, character):
    Triangular(4)
    s = sym.D6(center=[0, 0], repr=repr_)
    assert len({tuple(p) for p in np.asarray(s._perm).tolist()}) == s.nsymm == 12
    assert np.allclose(np.asarray(s.character), character)


@pytest.mark.parametrize(
    "repr_, character",
    [
        ("E1", [2, 1, -1, -2, -1, 1]),
        ("E2", [2, -1, -1, 2, -1, -1]),
    ],
)
def test_d6_e_reps(repr_, character):
    Triangular(4)
    s = sym.D6(center=[0, 0], repr=repr_)
    assert s.nsymm == 6
    assert np.allclose(np.asarray(s.character), character)


def test_d6_invalid_repr_raises():
    Triangular(4)
    with pytest.raises(ValueError):
        sym.D6(repr="X")


def test_d6_e_rep_uses_center():
    # Regression test: D6's E representations must thread `center` into Rotation.
    lattice = Triangular(4)
    origin = np.asarray(sym.D6(center=lattice.coord[0], repr="E1")._perm)
    center = lattice.coord[5]
    shifted = np.asarray(sym.D6(center=center, repr="E1")._perm)
    # a different center must change the generated permutations
    assert not np.array_equal(origin, shifted)
    # and must match a direct Rotation built with the same center and character
    character = jnp.array([2, 1, -1, -2, -1, 1], dtype=jnp.float32)
    direct = np.asarray(
        sym.Rotation(np.pi / 3, center=center, character=character)._perm
    )
    assert np.array_equal(shifted, direct)


# --- symmetries of sites without a lattice, and in a complex dtype ---


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_inversions_of_sites_without_lattice(dtype):
    # general sites have no boundary conditions
    use_dtype(dtype)
    Sites(4, particle_type="spinful_fermion", Nparticles=(2, 2))
    assert sym.Z2Inversion().nsymm == 2
    assert sym.SpinInverse().nsymm == 2


def test_real_boundary_symmetries_in_complex_dtype():
    # anti-periodic boundaries are real: nothing is rejected, whatever the dtype
    use_dtype(jnp.complex64)
    Grid([4, 4], -1, particle_type="spinful_fermion", Nparticles=(2, 2))
    assert sym.C4v().nsymm == 8
    assert sym.SpinInverse(-1).nsymm == 2
