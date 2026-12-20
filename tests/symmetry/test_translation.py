import pytest
import numpy as np
import jax.numpy as jnp
from quantax.sites import Grid, Square
from quantax.symmetry import Translation, TransND
from _dtype import use_dtype


def _translated_sites(lattice, vec):
    # index of the site at r_i + vec, which is what a translation generator stores
    xyz = lattice.xyz_from_index.copy()
    xyz[:, 1:] = (xyz[:, 1:] + np.asarray(vec)) % lattice.shape[1:]
    return lattice.index_from_xyz[tuple(xyz.T)]


# --- group elements and characters ---


def test_transnd_elements_and_characters():
    # Every element of the 4x4 translation group is a lattice translation by some
    # (a, b), with character exp[-2 pi i (a q1 + b q2) / L] in the sector (q1, q2).
    use_dtype(jnp.complex64)
    lattice = Square(4)
    q = np.array([1, 2])
    t = TransND(tuple(q))
    vecs = []
    for perm, chi in zip(np.asarray(t._perm), np.asarray(t.character)):
        vec = lattice.xyz_from_index[perm[0], 1:]  # where site (0, 0) is sent
        assert np.array_equal(perm, _translated_sites(lattice, vec))
        assert np.isclose(chi, np.exp(-2j * np.pi * (vec @ q) / 4), atol=1e-6)
        vecs.append(tuple(vec))
    assert len(set(vecs)) == t.nsymm == 16
    assert np.all(np.asarray(t._perm_sign) == 1)


def test_translation_incommensurate_raises():
    Square(4)
    with pytest.raises(ValueError):
        Translation((3, 0))  # 3 does not divide 4


def test_translation_open_boundary_raises():
    Square(4, boundary=0)
    with pytest.raises(ValueError):
        Translation((1, 0))


# --- negative translation vectors (regression) ---


def test_negative_translation_is_inverse():
    # A negative translation vector must not crash and should generate the same
    # cyclic group as its positive counterpart (it is the group inverse).
    Square(4)
    tp = Translation((1, 0))
    tn = Translation((-1, 0))
    assert tp.nsymm == tn.nsymm

    # the elements are the powers [1, g, g^2, ...] of the generator g
    gp = np.asarray(tp._perm[1])
    gn = np.asarray(tn._perm[1])
    # the two generators are inverse permutations of each other
    assert np.array_equal(gp[gn], np.arange(gp.size))
    # and they span the same set of group permutations
    sp = set(map(tuple, np.asarray(tp._perm).tolist()))
    sn = set(map(tuple, np.asarray(tn._perm).tolist()))
    assert sp == sn


@pytest.mark.parametrize(
    "extent, particle_type",
    [([4, 4], "spinless_fermion"), ([4, 2], "spinful_fermion")],
    ids=["spinless", "spinful"],
)
def test_negative_translation_apbc_sign(extent, particle_type):
    # Anti-periodic x boundary: the sites that wrap across it pick up a -1,
    # regardless of the translation direction; the periodic y boundary gives none.
    # Spinful fermions repeat the site map and the signs on the spin-down block.
    lattice = Grid(extent, boundary=[-1, 1], particle_type=particle_type)
    nblocks = lattice.Nmodes // lattice.Nsites
    x = np.tile(lattice.xyz_from_index[:, 1], nblocks)
    block = np.repeat(np.arange(nblocks), lattice.Nsites) * lattice.Nsites
    t = Translation((1, 0))
    expected = np.tile(_translated_sites(lattice, (1, 0)), nblocks) + block
    # the elements are the powers [1, g, g^2, ...] of the generator g, with the
    # sign of c_i^dag -> c_g(i)^dag stored on the site g(i)
    g = np.asarray(t._perm[1])
    assert np.array_equal(g, expected)
    # +1 moves the x = 3 column across the boundary, -1 moves the x = 0 column
    assert t._perm_sign.dtype == np.int8  # real boundaries keep integer signs
    assert np.array_equal(np.asarray(t._perm_sign[1])[g], np.where(x == 3, -1, 1))
    tn = Translation((-1, 0))
    sign = np.asarray(tn._perm_sign[1])[np.asarray(tn._perm[1])]
    assert np.array_equal(sign, np.where(x == 0, -1, 1))
    assert np.all(np.asarray(Translation((0, -1))._perm_sign) == 1)


def test_negative_translation_momentum_mirror():
    # T(1) in sector q projects onto the same momentum subspace as
    # T(-1) in sector (L - q), since T(-1) = T(1)^{-1}.
    use_dtype(jnp.complex64)
    Square(4)
    N = 16

    def projector(symm):
        P = np.zeros((N, N), complex)
        for g, c in zip(np.asarray(symm._perm), np.asarray(symm._character)):
            Pg = np.zeros((N, N), complex)
            Pg[np.arange(N), g] = 1
            P += np.conj(c) * Pg
        return P / symm.nsymm

    for q in range(4):
        Pp = projector(Translation((1, 0), sector=q))
        Pn = projector(Translation((-1, 0), sector=(4 - q) % 4))
        assert np.allclose(Pp, Pn, atol=1e-6)
