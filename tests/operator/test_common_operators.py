import itertools
import numpy as np
import jax.numpy as jnp
import pytest
import quantax as qtx
from quantax.sites import Sites, Chain, Grid
from quantax.operator import (
    Operator,
    Heisenberg,
    Ising,
    Hubbard,
    tJ,
    tV,
    create,
    create_u,
    create_d,
    annihilate,
    annihilate_u,
    annihilate_d,
    number,
    number_u,
    number_d,
)
from quantax.symmetry import Identity
from quantax.utils import ints_to_array
from _dtype import use_dtype
from _op_helpers import dense, translation

PT = qtx.PARTICLE_TYPE

# generic twist angles, spread as phases over the bonds along the directions
_THETA = 0.7
_THETA2 = -1.9


def _basis_configs() -> np.ndarray:
    """The ±1 configurations of the basis states, in QuSpin basis order."""
    symm = Identity()
    symm.basis_make()
    return ints_to_array(symm.basis.states)


# --- explicit Pauli reference for the spin path ---

_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
_I2 = np.eye(2, dtype=complex)


def _embed(op: np.ndarray, i: int, L: int) -> np.ndarray:
    """Place a single-site 2x2 operator at site ``i`` of an ``L``-site chain."""
    mats = [op if k == i else _I2 for k in range(L)]
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _pair(op: np.ndarray, i: int, j: int, L: int) -> np.ndarray:
    return _embed(op, i, L) @ _embed(op, j, L)


# --- particle-type guards ---


@pytest.mark.parametrize(
    "build, particle_type",
    [
        (lambda: Heisenberg(), PT.spinful_fermion),
        (lambda: Ising(), PT.spinful_fermion),
        (lambda: Hubbard(U=1.0), PT.spin),
        (lambda: tJ(J=1.0), PT.spin),
        (lambda: tV(V=1.0), PT.spin),
    ],
)
def test_wrong_particle_type_raises(build, particle_type):
    Chain(4, boundary=1, particle_type=particle_type)
    with pytest.raises(ValueError):
        build()


# --- length-mismatch guards between couplings and neighbors ---


@pytest.mark.parametrize(
    "build, particle_type",
    [
        (lambda: Heisenberg(J=[1.0, 0.5], neighbor=1), PT.spin),
        (lambda: Hubbard(U=1.0, t=[1.0, 0.5], neighbor=1), PT.spinful_fermion),
        (lambda: tJ(J=[1.0, 0.5], J_neighbor=1), PT.spinful_fermion),
        (lambda: tJ(J=1.0, t=[1.0, 0.5], t_neighbor=1), PT.spinful_fermion),
        (lambda: tV(V=[1.0, 0.5], V_neighbor=1), PT.spinless_fermion),
        (lambda: tV(V=1.0, t=[1.0, 0.5], t_neighbor=1), PT.spinless_fermion),
        # a sequence of ints is neighbor shells, one coupling for each of them
        (lambda: Heisenberg(J=1.0, neighbor=[1, 2]), PT.spin),
        (lambda: Hubbard(U=1.0, t=1.0, neighbor=[1, 2]), PT.spinful_fermion),
        # directions, one lattice vector per coupling
        (lambda: Hubbard(U=1.0, t=[1.0, 0.5], neighbor=[[1]]), PT.spinful_fermion),
        (lambda: tV(V=1.0, t=[1.0], t_neighbor=[[1], [2]]), PT.spinless_fermion),
    ],
)
def test_length_mismatch_raises(build, particle_type):
    Chain(4, boundary=1, particle_type=particle_type)
    with pytest.raises(ValueError, match="should have the same length"):
        build()


# --- neighbor shells and directions ---

_HOPPING_MODELS = [
    (lambda t, n: Hubbard(U=1.0, t=t, neighbor=n), PT.spinful_fermion),
    (lambda t, n: tJ(J=1.0, t=t, t_neighbor=n), PT.spinful_fermion),
    (lambda t, n: tV(V=1.0, t=t, t_neighbor=n), PT.spinless_fermion),
]
_MODEL_IDS = ["Hubbard", "tJ", "tV"]


@pytest.mark.parametrize(
    "neighbor, message",
    [
        # neighbor shells start from 1
        ([0, 1], "start from 1"),
        # not integers, or not shells nor lattice vectors
        (1.0, "given by integers"),
        ([1.5, 2], "given by integers"),
        ("1", "given by integers"),
        ([[1], [1, 1]], "given by integers"),
        ([[[1]], [[2]]], "given by integers"),
        # a lattice vector of the wrong length
        ([[1, 0], [0, 1]], "one integer for each of the 3 axes"),
        # a direction which brings each site back to itself
        ([[1, 0, 0], [0, 0, 0]], "joins each site with itself"),
        ([[1, 0, 0], [0, 4, 0]], "joins each site with itself"),
    ],
)
def test_invalid_neighbor_raises(neighbor, message):
    Grid([3, 4, 2], [1, 1, 0], PT.spinless_fermion)
    with pytest.raises(ValueError, match=message):
        tV(V=0.0, t=[1.0, 0.5], t_neighbor=neighbor)


@pytest.mark.parametrize("build, particle_type", _HOPPING_MODELS, ids=_MODEL_IDS)
def test_complex_coupling_needs_directions(build, particle_type):
    # The bonds of a neighbor shell have no direction to tell a complex t from its
    # conjugate, unlike the bonds along a lattice vector
    use_dtype(jnp.complex64)
    Chain(5, boundary=1, particle_type=particle_type)
    with pytest.raises(ValueError, match="'t' needs the directions of its bonds"):
        build([1.0, 0.5j], [1, 2])
    with pytest.raises(ValueError, match="needs the directions"):
        build(0.5j, 1)
    # a sequence of ints is neighbor shells, also for a single t
    with pytest.raises(ValueError, match="needs the directions"):
        build(0.5j, [1])
    H = dense(build([1.0, 0.5j], [[1], [2]]))
    assert np.allclose(H, H.conj().T)
    # a single complex t on a single direction or shared by several ones
    assert np.allclose(dense(build(0.5j, [[1]])), dense(build([0.5j], [[1]])))
    assert np.allclose(
        dense(build(0.5j, [[1], [2]])), dense(build([0.5j] * 2, [[1], [2]]))
    )
    # a real t of complex type is fine on a neighbor shell
    assert np.allclose(
        dense(build([1.0 + 0j, 0.5], [1, 2])), dense(build([1.0, 0.5], [1, 2]))
    )


@pytest.mark.parametrize(
    "build, particle_type",
    [
        (lambda: Heisenberg(J=0.5j, neighbor=[[1]]), PT.spin),
        (lambda: tV(V=0.5j, V_neighbor=[[1]]), PT.spinless_fermion),
    ],
    ids=["Heisenberg", "tV"],
)
def test_other_couplings_are_real(build, particle_type):
    # only the hoppings and the exchange of the t-J model take complex values
    use_dtype(jnp.complex64)
    Chain(5, boundary=1, particle_type=particle_type)
    with pytest.raises(ValueError, match="should be real"):
        build()


@pytest.mark.parametrize("build, particle_type", _HOPPING_MODELS, ids=_MODEL_IDS)
def test_real_t_of_complex_type_in_real_dtype(build, particle_type):
    # no imaginary part, so the real default dtype is enough, also on directions
    Chain(4, boundary=-1, particle_type=particle_type)
    H = dense(build(0.7, 1))
    assert H.dtype == np.float32
    assert np.array_equal(dense(build(0.7 + 0j, 1)), H)
    assert dense(build(0.7, [[1]])).dtype == np.float32
    with pytest.raises(ValueError, match="set_default_dtype"):
        build(0.7j, [[1]]).todense()


@pytest.mark.parametrize("build, particle_type", _HOPPING_MODELS, ids=_MODEL_IDS)
def test_directions_need_a_lattice(build, particle_type):
    use_dtype(jnp.complex64)
    Sites(4, particle_type, coord=np.arange(4.0)[:, None])
    assert build(1.0, 1).op_list and build(1.0, [1]).op_list
    with pytest.raises(RuntimeError, match="Lattice"):
        build(1.0, [[1]])


@pytest.mark.parametrize(
    "extent, boundary",
    [([5], 1), ([5], -1), ([3, 4], [1, -1]), ([3, 4], [0, 1]), ([4, 3], 0)],
    ids=["ring", "ring_apbc", "torus_apbc", "cylinder", "open"],
)
def test_real_directions_match_neighbor_shells(extent, boundary):
    # The directions along the axes are the nearest neighbors, and the ones along the
    # diagonals of a grid, or two sites along a ring of 5, the next-nearest ones.
    # Bonds across an open boundary are left out, and those across an anti-periodic
    # one change sign, as for the neighbor shells.
    Nparticles = 2 if len(extent) == 1 else 3
    grid = Grid(extent, boundary, PT.spinless_fermion, Nparticles=Nparticles)
    if grid.ndim == 1:
        directions = [[[1]], [[2]]]
    else:
        directions = [[[1, 0], [0, 1]], [[1, 1], [1, -1]]]
    t, V = [0.8, 0.3], [1.5, 0.4]
    t_dir = [tn for tn, d in zip(t, directions) for _ in d]
    V_dir = [Vn for Vn, d in zip(V, directions) for _ in d]
    directions = sum(directions, [])
    H = dense(tV(V=V, V_neighbor=[1, 2], t=t, t_neighbor=[1, 2]))
    H_dir = dense(tV(V=V_dir, V_neighbor=directions, t=t_dir, t_neighbor=directions))
    assert np.abs(H).max() > 1
    assert np.allclose(H_dir, H)


def test_real_directions_match_neighbor_shells_of_spins():
    # also with the Marshall sign on the nearest-neighbor bonds
    Grid([4, 2], [1, 0])
    for msr in [False, True]:
        H = dense(Heisenberg(J=[1.0, 0.5], neighbor=[1, 2], msr=msr))
        directions = [[1, 0], [0, 1], [1, 1], [1, -1]]
        H_dir = dense(Heisenberg(J=[1.0, 1.0, 0.5, 0.5], neighbor=directions, msr=msr))
        assert np.allclose(H_dir, H)


def test_direction_halfway_around_joins_pairs_twice(new_system):
    # Two sites along a ring of 4 are joined in both directions, once from each site,
    # but only once as a neighbor shell
    Chain(4, 1, PT.spinless_fermion)
    H = dense(tV(V=0.0, t=1.0, t_neighbor=2))
    assert np.abs(H).max() > 0
    assert np.allclose(dense(tV(V=0.0, t=1.0, t_neighbor=[[2]])), 2 * H)
    # across an anti-periodic boundary the two cancel for a real t
    new_system()
    Chain(4, -1, PT.spinless_fermion)
    assert np.allclose(dense(tV(V=0.0, t=1.0, t_neighbor=[[2]])), 0)


# --- spin models against the explicit Pauli construction ---

_NN = [(0, 1), (1, 2), (2, 3), (3, 0)]  # periodic 4-site chain
_NNN = [(0, 2), (1, 3)]


@pytest.mark.parametrize("msr", [False, True])
def test_heisenberg_matches_explicit_paulis(msr):
    L = 4
    Chain(L, boundary=1)
    H = Heisenberg(J=[1.0, 0.5], neighbor=[1, 2], msr=msr)

    # MSR flips the sign of the transverse (xx+yy) part on nearest-neighbor bonds,
    # leaving the zz part and the further bonds untouched.
    def bond(i, j, sign=1):
        xy = _pair(_SX, i, j, L) + _pair(_SY, i, j, L)
        return sign * xy + _pair(_SZ, i, j, L)

    ref = sum(bond(i, j, -1 if msr else 1) for i, j in _NN)
    ref += 0.5 * sum(bond(i, j) for i, j in _NNN)
    assert np.allclose(dense(H), ref, atol=1e-5)


def test_ising_matches_explicit_paulis():
    L = 4
    Chain(L, boundary=1)
    H = Ising(h=0.7, J=1.3)
    ref = -1.3 * sum(_pair(_SZ, i, j, L) for i, j in _NN)
    ref -= 0.7 * sum(_embed(_SX, i, L) for i in range(L))
    assert np.allclose(dense(H), ref, atol=1e-5)


# --- fermionic models against free fermions and their interactions ---


def _ring_couplings(t: list, L: int, twist: float | None) -> tuple[list, list]:
    """
    The amplitudes ``t[d - 1]`` of the hoppings over distance d on a ring of L sites,
    with their neighbors: the neighbor shells without a twist, and with a twist the
    directions d, which carry the phase exp(i twist d / L) of the twist spread over
    the bonds. A complex default dtype is set for the twist.
    """
    if not twist:
        return list(t), list(range(1, len(t) + 1))
    use_dtype(jnp.complex64)
    amplitudes = [td * np.exp(1j * twist * d / L) for d, td in enumerate(t, 1)]
    return amplitudes, [[d] for d in range(1, len(t) + 1)]


def _ring_levels(L: int, boundary: int, t: list, twist: float = 0.0) -> np.ndarray:
    """
    Single-particle energies eps(k) = -2 sum_d t_d cos(d k) for hopping ``t[d - 1]``
    of c^†_i c_{i+d} over distance ``d`` on an ``L``-site ring, and its conjugate for
    the reversed hopping. A fermion taken around the ring picks up exp(i theta), with
    theta the twist, plus pi for APBC, which shifts the momenta to
    k = (2 pi m + theta) / L.
    """
    theta = twist + np.pi * (boundary == -1)
    k = (2 * np.pi * np.arange(L) + theta) / L
    # a complex t_d = |t_d| exp(i phi) shifts cos(d k) to cos(d k + phi)
    return -2 * sum(np.real(td * np.exp(1j * d * k)) for d, td in enumerate(t, 1))


def _ring_hopping(L: int, boundary: int, t: list, twist: float = 0.0) -> np.ndarray:
    """
    Single-particle matrix <i|H|j> of the same hopping. The twist is spread over the
    bonds, exp(i twist d / L) on c^†_i c_{i+d}, and the hoppings across an
    anti-periodic boundary change sign.
    """
    hop = np.zeros((L, L), dtype=complex)
    for d, td in enumerate(t, start=1):
        for i in range(L):
            j, sign = (i + d) % L, (boundary if i + d >= L else 1)
            hop[i, j] = -td * sign * np.exp(1j * twist * d / L)
            hop[j, i] = np.conj(hop[i, j])
    return hop


def _assert_free_fermion_sectors(H: np.ndarray, levels: list[np.ndarray]):
    """
    Each sector of the particle numbers of each spin has the sums of the occupied
    single-particle energies as its spectrum, where ``levels[i]`` are the
    single-particle energies of the spin i.
    """
    s = _basis_configs() > 0
    n = np.sum(s.reshape(s.shape[0], len(levels), -1), axis=2)  # (states, spins)
    for numbers in np.unique(n, axis=0):
        sector = np.flatnonzero(np.all(n == numbers, axis=1))
        energies = [
            [sum(c) for c in itertools.combinations(eps, N)]
            for eps, N in zip(levels, numbers)
        ]
        spectrum = np.sort([sum(e) for e in itertools.product(*energies)])
        eigs = np.linalg.eigvalsh(H[np.ix_(sector, sector)])
        assert np.allclose(eigs, spectrum, atol=1e-5)


def _assert_single_particle_hopping(H: np.ndarray, hop: np.ndarray):
    """
    The single-particle sector of a Hamiltonian is the hopping matrix ``hop`` for a
    spinless or spin-up fermion, and its conjugate for a spin-down fermion. A single
    particle has no Jordan-Wigner sign, so this fixes the boundary signs and the
    direction of complex amplitudes.
    """
    L = hop.shape[0]
    s = _basis_configs() > 0
    single = np.flatnonzero(np.sum(s, axis=1) == 1)
    mode = np.argmax(s[single], axis=1)
    site, spin = mode % L, mode // L
    hops = np.stack([hop, hop.conj()])[spin[:, None], site[:, None], site[None, :]]
    ref = np.where(spin[:, None] == spin[None, :], hops, 0)
    assert np.allclose(H[np.ix_(single, single)], ref, atol=1e-5)


# t-t' hopping on the 5-site ring: it is not bipartite, so the spectrum of a sector
# also fixes the signs of t and t', and the bonds across the boundary hop over the
# middle modes, probing Jordan-Wigner signs.
_T = [0.8, 0.3]
# (boundary, twist): PBC and APBC, plain and with a twist on the directions
_RINGS = [(1, None), (-1, None), (1, _THETA), (-1, _THETA)]
_RING_IDS = ["pbc", "apbc", "pbc_twist", "apbc_twist"]


@pytest.mark.parametrize("boundary, twist", _RINGS, ids=_RING_IDS)
def test_hubbard_free_spectrum_and_onsite_interaction(boundary, twist):
    L = 5
    # two fermions of each spin give Jordan-Wigner signs in both spin sectors, in a
    # basis small enough for cheap dense matrices
    Chain(L, boundary, PT.spinful_fermion, Nparticles=(2, 2))
    t, neighbor = _ring_couplings(_T, L, twist)
    H0 = dense(Hubbard(U=0.0, t=t, neighbor=neighbor))
    assert np.allclose(H0, H0.conj().T)
    # spin-down fermions have the opposite twist
    theta = twist or 0.0
    levels = [
        _ring_levels(L, boundary, _T, theta),
        _ring_levels(L, boundary, _T, -theta),
    ]
    _assert_free_fermion_sectors(H0, levels)

    # U counts the doubly occupied sites (spin-down modes after the spin-up ones)
    s = _basis_configs() > 0
    ndouble = np.sum(s[:, :L] & s[:, L:], axis=1)
    HU = dense(Hubbard(U=3.0, t=t, neighbor=neighbor)) - H0
    assert np.allclose(HU, np.diag(3.0 * ndouble), atol=1e-5)


@pytest.mark.parametrize("boundary, twist", _RINGS, ids=_RING_IDS)
def test_tV_free_spectrum_and_neighbor_interaction(boundary, twist):
    L = 5
    Chain(L, boundary, PT.spinless_fermion)
    t, neighbor = _ring_couplings(_T, L, twist)
    H0 = dense(tV(V=0.0, t=t, t_neighbor=neighbor))
    assert np.allclose(H0, H0.conj().T)
    _assert_free_fermion_sectors(H0, [_ring_levels(L, boundary, _T, twist or 0.0)])
    # the direction of the twist, to which the spectrum is blind
    _assert_single_particle_hopping(H0, _ring_hopping(L, boundary, _T, twist or 0.0))

    # V_d couples the occupations at distance d, without boundary signs
    s = _basis_configs() > 0
    V = [1.5, 0.4]
    pairs = [np.sum(s & np.roll(s, -d, axis=1), axis=1) for d in (1, 2)]
    HV = dense(tV(V=V, V_neighbor=[1, 2], t=t, t_neighbor=neighbor)) - H0
    assert np.allclose(HV, np.diag(V[0] * pairs[0] + V[1] * pairs[1]), atol=1e-5)


def _spin_exchange(i: int, j: int, L: int) -> np.ndarray:
    return sum(_pair(P, i, j, L) for P in (_SX, _SY, _SZ)) / 4


def test_tJ_exchange_and_hopping():
    L = 5
    Chain(L, boundary=-1, particle_type=PT.spinful_fermion, double_occ=False)
    J = [0.4, 0.1]
    H = dense(tJ(J=J, J_neighbor=[1, 2], t=_T, t_neighbor=[1, 2]))
    assert np.allclose(H, H.conj().T)
    s = _basis_configs() > 0
    n = np.sum(s, axis=1)

    # at half filling no hopping is allowed, leaving the J1-J2 ring of spins with
    # sum_d J_d sum_i (S_i S_{i+d} - 1/4). Its spectrum is basis independent, and
    # the ring is not bipartite, so it fixes the sign of the exchange.
    half = np.flatnonzero(n == L)
    ref = sum(
        Jd * (_spin_exchange(i, (i + d) % L, L) - np.eye(2**L) / 4)
        for d, Jd in enumerate(J, start=1)
        for i in range(L)
    )
    eigs = np.linalg.eigvalsh(H[np.ix_(half, half)])
    assert np.allclose(eigs, np.linalg.eigvalsh(ref), atol=1e-5)

    # a single particle hops by -t_d over distance d, with -1 across the
    # anti-periodic boundary
    hopping = H[np.ix_(n == 1, n == 1)]
    assert np.allclose(hopping, hopping.conj().T)
    _assert_single_particle_hopping(H, _ring_hopping(L, -1, _T))


# --- complex hopping amplitudes on directions ---

# The spectrum is the same for t and t^*, see `_ring_levels` under k -> -k, so the
# direction of a complex amplitude is fixed by the single-particle sector.
_T_CPL = [0.8 * np.exp(0.4j), 0.3 * np.exp(-1.1j)]
_RING_DIRECTIONS = [[1], [2]]


@pytest.mark.parametrize("boundary", [1, -1])
def test_tV_complex_hopping(boundary):
    L = 5
    use_dtype(jnp.complex64)
    Chain(L, boundary, PT.spinless_fermion)
    H = dense(tV(V=0.0, t=_T_CPL, t_neighbor=_RING_DIRECTIONS))
    assert np.allclose(H, H.conj().T)
    _assert_free_fermion_sectors(H, [_ring_levels(L, boundary, _T_CPL)])
    # t_d on c^†_i c_{i+d}, times the boundary sign
    _assert_single_particle_hopping(H, _ring_hopping(L, boundary, _T_CPL))


@pytest.mark.parametrize("boundary", [1, -1])
def test_hubbard_complex_hopping(boundary):
    L = 5
    use_dtype(jnp.complex64)
    Chain(L, boundary, PT.spinful_fermion, Nparticles=(2, 1))
    H = dense(Hubbard(U=0.0, t=_T_CPL, neighbor=_RING_DIRECTIONS))
    assert np.allclose(H, H.conj().T)
    # spin-down fermions hop with the conjugate amplitudes
    levels_dn = _ring_levels(L, boundary, np.conj(_T_CPL))
    _assert_free_fermion_sectors(H, [_ring_levels(L, boundary, _T_CPL), levels_dn])


@pytest.mark.parametrize("boundary", [1, -1])
def test_spinful_complex_hopping_of_single_particles(boundary):
    L, t = 4, _T_CPL[0]
    use_dtype(jnp.complex64)
    Chain(L, boundary, PT.spinful_fermion)
    # the hopping matrix of spin-down fermions is the conjugate one
    hop = _ring_hopping(L, boundary, [t])
    for H in [Hubbard(U=3.0, t=t, neighbor=[[1]]), tJ(J=0.4, t=t, t_neighbor=[[1]])]:
        H = dense(H)
        assert np.allclose(H, H.conj().T)
        _assert_single_particle_hopping(H, hop)


# --- complex exchange of the t-J model ---

_tJ_chain = lambda b: Chain(
    5, b, PT.spinful_fermion, Nparticles=(2, 1), double_occ=False
)


def test_complex_exchange_terms(x64):
    # J = |J| exp(i alpha) on the bond (i, i + 1): J / 2 on the spin flip
    # S^+_i S^-_{i+1}, its conjugate on S^-_i S^+_{i+1}, and |J| on the diagonal part
    use_dtype(jnp.complex128)
    _tJ_chain(1)
    J = 0.6 * np.exp(0.9j)
    H = tJ(J=J, J_neighbor=[[1]], t=0.0)
    ref = Operator([])
    for i in range(5):
        j = (i + 1) % 5
        sp_sm = create_u(i) @ annihilate_d(i) @ create_d(j) @ annihilate_u(j)
        ref += J / 2 * sp_sm + np.conj(J) / 2 * sp_sm.H
        ref += -abs(J) / 2 * (number_u(i) @ number_d(j) + number_d(i) @ number_u(j))
    assert np.allclose(dense(H), dense(ref), rtol=0, atol=1e-12)
    assert np.allclose(dense(H), dense(H).conj().T, rtol=0, atol=1e-12)
    # a real exchange is linear in J, also for a ferromagnetic one
    exchange = dense(tJ(J=0.6, t=0.0))
    assert np.allclose(dense(tJ(J=-0.6, t=0.0)), -exchange, rtol=0, atol=1e-12)
    assert np.allclose(dense(tJ(J=-0.6 + 0j, t=0.0)), -exchange, rtol=0, atol=1e-12)


def test_complex_exchange_needs_directions():
    # as a complex hopping, see test_complex_coupling_needs_directions
    use_dtype(jnp.complex64)
    Chain(5, boundary=1, particle_type=PT.spinful_fermion)
    with pytest.raises(ValueError, match="'J' needs the directions of its bonds"):
        tJ(J=[1.0, 0.5j], J_neighbor=[1, 2])
    H = dense(tJ(J=[1.0j, 0.5], J_neighbor=_RING_DIRECTIONS))
    assert np.allclose(H, H.conj().T)


def test_real_exchange_of_complex_type_in_real_dtype():
    Chain(4, boundary=-1, particle_type=PT.spinful_fermion)
    H = dense(tJ(J=0.7 + 0j))
    assert H.dtype == np.float32
    assert np.array_equal(H, dense(tJ(J=0.7)))
    with pytest.raises(ValueError, match="set_default_dtype"):
        tJ(J=0.7j, J_neighbor=[[1]]).todense()


# --- twisted boundary conditions as phases of the couplings on directions ---

# A fermion taken around an axis of L cells picks up exp(i theta). The lattice stays
# periodic and the twist is spread over the bonds: a hopping t c^†_r c_{r + v} gets
# exp(i phi.v) with phi = theta / L per axis. Spin-down fermions have the opposite
# twist, and a spin flip S^+_r S^-_{r + v}, which moves a spin-up against a spin-down
# fermion, gets exp(2 i phi.v). With c_r = exp(i phi.r) d_r this is the gauge
# transformation G = exp[i sum_r phi.r (n_{r,up} - n_{r,dn})] of the fermions d_r
# with the boundary condition d_{r + L} = exp(i theta) d_r. With twist_charge both
# spins have the same twist, so G has n_{r,up} + n_{r,dn} and the spin flips no phase.


def _twist_gauge(phi: np.ndarray, twist_charge: bool = False) -> np.ndarray:
    """
    The diagonal of G = exp[i sum_r phi.r (n_{r,up} -+ n_{r,dn})] in the basis, with
    the plus sign for ``twist_charge``.
    """
    lattice = qtx.get_lattice()
    s = _basis_configs() > 0
    x = lattice.xyz_from_index[:, 1:] @ phi
    if s.shape[1] == 2 * lattice.Nsites:
        x = np.concatenate([x, x if twist_charge else -x])
    return np.exp(1j * (s @ x))


# name: (chain of a boundary, model of the phase p of a hopping by one site, which
# multiplies the couplings on the directions of the bonds)
_TWIST_CASES = {
    "tV": (
        lambda b: Chain(5, b, PT.spinless_fermion),
        lambda p: tV(
            V=[1.5, 0.4],
            V_neighbor=[1, 2],
            t=[0.8 * p, 0.3 * p**2],
            t_neighbor=_RING_DIRECTIONS,
        ),
    ),
    "hubbard": (
        lambda b: Chain(5, b, PT.spinful_fermion, Nparticles=(2, 1)),
        lambda p: Hubbard(U=3.0, t=[0.8 * p, 0.3 * p**2], neighbor=_RING_DIRECTIONS),
    ),
    # without particle conservation
    "hubbard_fock_space": (
        lambda b: Chain(4, b, PT.spinful_fermion),
        lambda p: Hubbard(U=4.0, t=p, neighbor=[[1]]),
    ),
    # the spin flips of the exchange have twice the phase of the hoppings
    "tJ": (
        _tJ_chain,
        lambda p: tJ(
            J=[0.6 * p**2, 0.2 * p**4],
            J_neighbor=_RING_DIRECTIONS,
            t=[0.8 * p, 0.3 * p**2],
            t_neighbor=_RING_DIRECTIONS,
        ),
    ),
    "hubbard_charge": (
        lambda b: Chain(5, b, PT.spinful_fermion, Nparticles=(2, 1)),
        lambda p: Hubbard(
            U=3.0,
            t=[0.8 * p, 0.3 * p**2],
            neighbor=_RING_DIRECTIONS,
            twist_charge=True,
        ),
    ),
    # the spin flips of the exchange have no phase
    "tJ_charge": (
        _tJ_chain,
        lambda p: tJ(
            J=[0.6, 0.2],
            J_neighbor=_RING_DIRECTIONS,
            t=[0.8 * p, 0.3 * p**2],
            t_neighbor=_RING_DIRECTIONS,
            twist_charge=True,
        ),
    ),
}
_CHARGE_CASES = ("hubbard_charge", "tJ_charge")


@pytest.mark.parametrize("case", _TWIST_CASES)
def test_antiperiodic_boundary_is_the_twist_pi(x64, new_system, case):
    # exact diagonalization of both: the same spectrum, and the same matrix after
    # the gauge transformation
    make_lattice, model = _TWIST_CASES[case]
    use_dtype(jnp.complex128)
    L = make_lattice(-1).Nsites
    H_apbc = dense(model(1.0))
    gauge = _twist_gauge(np.array([np.pi / L]), case in _CHARGE_CASES)

    new_system()
    use_dtype(jnp.complex128)
    make_lattice(1)
    H_twist = dense(model(np.exp(1j * np.pi / L)))
    spectrum = np.linalg.eigvalsh(H_apbc)
    assert spectrum[-1] - spectrum[0] > 1
    assert np.allclose(np.linalg.eigvalsh(H_twist), spectrum, rtol=0, atol=1e-12)
    assert not np.allclose(H_twist, H_apbc, atol=1e-3)
    H_twist = gauge[:, None] * H_twist * gauge.conj()[None, :]
    assert np.allclose(H_twist, H_apbc, rtol=0, atol=1e-12)


@pytest.mark.parametrize("case", _TWIST_CASES)
@pytest.mark.parametrize("boundary", [1, -1])
def test_twist_2pi_is_a_gauge_transformation(x64, case, boundary):
    # A full turn of the twist leaves the boundary condition unchanged, so it is the
    # gauge transformation G of the untwisted Hamiltonian. Its direction fixes the
    # one of the twist, the opposite twist of the spin-down fermions, and the double
    # twist of the spin flips, or the same twist of both spins with twist_charge.
    use_dtype(jnp.complex128)
    make_lattice, model = _TWIST_CASES[case]
    L = make_lattice(boundary).Nsites
    H = dense(model(1.0))
    H_twist = dense(model(np.exp(2j * np.pi / L)))
    assert not np.allclose(H_twist, H, atol=1e-3)
    gauge = _twist_gauge(np.array([2 * np.pi / L]), case in _CHARGE_CASES)
    assert np.allclose(gauge[:, None] * H_twist * gauge.conj()[None, :], H, atol=1e-12)
    # the opposite twist needs the inverse transformation
    H_twist = dense(model(np.exp(-2j * np.pi / L)))
    assert not np.allclose(
        gauge[:, None] * H_twist * gauge.conj()[None, :], H, atol=1e-3
    )
    assert np.allclose(gauge.conj()[:, None] * H_twist * gauge[None, :], H, atol=1e-12)


def test_twists_of_two_axes_with_second_neighbors(x64):
    # one fermion on a 4x5 torus with a twist per axis, spread over the bonds along
    # the axes and both diagonals: the bands of the hoppings t and t', with
    # k = (2 pi m + theta) / L
    use_dtype(jnp.complex128)
    Grid([4, 5], 1, PT.spinless_fermion, Nparticles=1)
    t, tp = 1.0, 0.4
    px, py = np.exp(1j * _THETA / 4), np.exp(1j * _THETA2 / 5)
    amplitudes = [t * px, t * py, tp * px * py, tp * px / py]
    directions = [[1, 0], [0, 1], [1, 1], [1, -1]]
    H = dense(tV(V=0.0, t=amplitudes, t_neighbor=directions))
    assert np.allclose(H, H.conj().T, rtol=0, atol=1e-12)
    kx = (2 * np.pi * np.arange(4) + _THETA) / 4
    ky = (2 * np.pi * np.arange(5) + _THETA2) / 5
    kx, ky = np.meshgrid(kx, ky, indexing="ij")
    bands = -2 * t * (np.cos(kx) + np.cos(ky))
    bands += -2 * tp * (np.cos(kx + ky) + np.cos(kx - ky))
    assert np.allclose(np.linalg.eigvalsh(H), np.sort(bands.ravel()), atol=1e-12)
    # a twist of one axis only: the hoppings along the other axis are real
    H = dense(tV(V=0.0, t=[1.0, py], t_neighbor=[[1, 0], [0, 1]]))
    bands = -2 * (np.cos(2 * np.pi * np.arange(4) / 4)[:, None] + np.cos(ky[:1]))
    assert np.allclose(np.linalg.eigvalsh(H), np.sort(bands.ravel()), atol=1e-12)


# --- translation invariance of the complex couplings ---

# extent and boundary of the grids
_GRIDS = {"pbc": ([3, 3], [1, 1]), "apbc_pbc": ([3, 3], [-1, 1])}


def _assert_translation_invariant(H: np.ndarray):
    """
    The Hamiltonian in the full Fock basis commutes with the translations along all
    axes. They are unitary, and moving all particles once around an axis gives the
    boundary sign for each particle.
    """
    lattice = qtx.get_lattice()
    s = _basis_configs() > 0
    nparticles = np.sum(s, axis=1)
    for axis, (L, b) in enumerate(zip(lattice.shape[1:], lattice.boundary)):
        T = translation(axis)
        Tdag = T.conj().T
        assert np.allclose(T @ Tdag, np.eye(T.shape[0]), rtol=0, atol=1e-12)
        TL = np.linalg.matrix_power(T, L)
        assert np.allclose(TL, np.diag(float(b) ** nparticles), rtol=0, atol=1e-12)
        assert np.allclose(T @ H @ Tdag, H, rtol=0, atol=1e-12)


@pytest.mark.parametrize("twist", [None, [_THETA, _THETA2]], ids=["plain", "twist"])
@pytest.mark.parametrize("grid", _GRIDS)
def test_tV_is_translation_invariant(x64, grid, twist):
    # the bonds along a direction keep it under translations, also across the
    # boundaries, with the complex amplitudes and the phases of a twist
    use_dtype(jnp.complex128)
    extent, boundary = _GRIDS[grid]
    Grid(extent, boundary, PT.spinless_fermion)
    px, py = np.exp(1j * np.asarray(twist or [0.0, 0.0]) / 3)
    t1, t2 = _T_CPL
    amplitudes = [t1 * px, t1 * py, t2 * px * py, t2 * px / py]
    directions = [[1, 0], [0, 1], [1, 1], [1, -1]]
    H = tV(V=[1.5, 0.4], V_neighbor=[1, 2], t=amplitudes, t_neighbor=directions)
    H = dense(H)
    assert np.allclose(H, H.conj().T, rtol=0, atol=1e-12)
    _assert_translation_invariant(H)


@pytest.mark.parametrize("twist", [None, _THETA], ids=["plain", "twist"])
@pytest.mark.parametrize("boundary", [1, -1])
def test_hubbard_is_translation_invariant(x64, boundary, twist):
    use_dtype(jnp.complex128)
    Chain(4, boundary=boundary, particle_type=PT.spinful_fermion)
    p = np.exp(1j * (twist or 0.0) / 4)
    H = dense(Hubbard(U=3.0, t=_T_CPL[0] * p, neighbor=[[1]]))
    assert np.allclose(H, H.conj().T, rtol=0, atol=1e-12)
    _assert_translation_invariant(H)


@pytest.mark.parametrize("twist", [None, _THETA], ids=["plain", "twist"])
@pytest.mark.parametrize("boundary", [1, -1])
def test_tJ_is_translation_invariant(x64, boundary, twist):
    use_dtype(jnp.complex128)
    Chain(5, boundary=boundary, particle_type=PT.spinful_fermion, double_occ=False)
    p = np.exp(1j * (twist or 0.0) / 5)
    J = [0.4 * np.exp(0.3j) * p**2, 0.1 * np.exp(-1.2j) * p**4]
    t = [_T_CPL[0] * p, _T_CPL[1] * p**2]
    H = tJ(J=J, J_neighbor=_RING_DIRECTIONS, t=t, t_neighbor=_RING_DIRECTIONS)
    H = dense(H)
    assert np.allclose(H, H.conj().T, rtol=0, atol=1e-12)
    _assert_translation_invariant(H)
