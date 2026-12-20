"""
Dense references of small fermion systems for the symmetry tests.

The many-body translations are built from the dense creation operators of
``Operator.todense`` on the full Fock space, independently of `quantax.symmetry`:
they need neither its fermion signs, nor site operators wrapped around a boundary,
nor the fermion ordering convention of QuSpin.
"""

import numpy as np
import scipy.sparse as sp
import jax
import jax.numpy as jnp
import quantax as qtx
import quantax.symmetry.common_symmetries as common_symmetries
from quantax.global_defs import PARTICLE_TYPE
from quantax.sites import Sites
from quantax.symmetry import Identity
from quantax.operator import (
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
from quantax.utils import ints_to_array


def hamiltonian(lattice):
    """
    Nearest-neighbor hopping with the boundary signs of ``lattice.sign``, plus a
    nearest-neighbor (spinless) or on-site (spinful) interaction. The operators take
    flat site indices, which never involve a boundary sign.
    """
    bonds, signs = lattice.get_neighbor(1, return_sign=True)
    H = 0
    if lattice.particle_type == PARTICLE_TYPE.spinful_fermion:
        for (i, j), s in zip(bonds.tolist(), signs.tolist()):
            H -= s * (create_u(i) @ annihilate_u(j) + create_u(j) @ annihilate_u(i))
            H -= s * (create_d(i) @ annihilate_d(j) + create_d(j) @ annihilate_d(i))
        for i in range(lattice.Nsites):
            H += 1.3 * (number_u(i) @ number_d(i))
    else:
        for (i, j), s in zip(bonds.tolist(), signs.tolist()):
            H -= s * (create(i) @ annihilate(j) + create(j) @ annihilate(i))
            H += 0.7 * (number(i) @ number(j))
    return H


def translation_phases(lattice, vector):
    """
    The translation ``T c^dag_m T^-1 = phi_m c^dag_g(m)`` by ``vector`` of all modes:
    the mode ``g(m)`` on the translated site, and the sign ``phi_m``. A fermion picks
    up the sign ``b`` whenever it crosses a boundary ``b``, as ``c^dag_{r+L} = b
    c^dag_r``.
    """
    N = lattice.Nsites
    extent = lattice.shape[1:]
    g = np.zeros(N, dtype=np.int64)
    phi = np.ones(N)
    for m, xyz in enumerate(lattice.xyz_from_index):
        cell = xyz[1:] + np.asarray(vector)
        for x, L, b in zip(cell, extent, lattice.boundary):
            phi[m] *= float(b) ** abs(x // L)  # number of boundary crossings
        g[m] = lattice.index_from_xyz[(xyz[0], *(cell % extent))]
    if lattice.particle_type == PARTICLE_TYPE.spinful_fermion:
        g = np.concatenate([g, g + N])
        phi = np.concatenate([phi, phi])
    return g, phi


def _fock_operators(lattice, mode_maps):
    """
    The operators ``U c^dag_m U^-1 = phi_m c^dag_g(m)`` with ``U |0> = |0>`` on the full
    Fock space, for every ``(g, phi)`` of ``mode_maps``, and the configurations of
    its basis states. A basis state with the occupied modes ``m_1 < ... < m_k`` is
    ``eps c^dag_m1 ... c^dag_mk |0>``, where ``eps = +-1`` is read off from the dense
    creation operators, so ``U`` maps it to
    ``eps phi_m1 ... phi_mk c^dag_g(m1) ... c^dag_g(mk) |0>``.
    """
    N = lattice.Nsites
    if lattice.particle_type == PARTICLE_TYPE.spinful_fermion:
        ops = [create_u(i) for i in range(N)] + [create_d(i) for i in range(N)]
    else:
        ops = [create(i) for i in range(N)]
    Cdag = [sp.csr_matrix(op.todense()) for op in ops]
    basis = Identity().basis
    basis.make()
    configs = ints_to_array(basis.states)
    dim = configs.shape[0]
    assert dim == 2**lattice.Nmodes
    vacuum = np.zeros(dim)
    vacuum[np.flatnonzero(np.all(configs < 0, axis=1))[0]] = 1

    def create_all(modes):
        v = vacuum
        for m in modes[::-1]:
            v = Cdag[m] @ v
        return v

    occupied = [np.flatnonzero(s > 0) for s in configs]
    eps = np.zeros(dim)
    for a, modes in enumerate(occupied):
        v = create_all(modes)
        eps[a] = v[a].real
        assert abs(eps[a]) == 1 and np.count_nonzero(v) == 1

    operators = []
    for g, phi in mode_maps:
        U = np.zeros((dim, dim), dtype=np.complex128)
        for a, modes in enumerate(occupied):
            U[:, a] = eps[a] * np.prod(phi[modes]) * create_all(g[modes])
        assert np.allclose(U @ U.conj().T, np.eye(dim))
        operators.append(U)
    return configs, operators


def fock_reference(make_lattice, Nparticles, vectors, site_maps=()):
    """
    The configurations, the dense Hamiltonian and the dense symmetry operators of a
    fermion system in the sector of ``Nparticles``: the translations by ``vectors``,
    followed by the operators moving the fermions on every site ``i`` to
    ``site_map[i]`` without a phase, e.g. reflections.

    ``make_lattice(Nparticles)`` defines the lattice. It is first called with None:
    the creation operators need the full Fock space, where the Hamiltonian must
    commute with the symmetry operators. Then the lattice is defined again with
    ``Nparticles``, as the symmetries need the particle numbers.
    """
    lattice = make_lattice(None)
    N = lattice.Nsites
    H = np.asarray(hamiltonian(lattice).todense(), dtype=np.complex128)
    mode_maps = [translation_phases(lattice, vector) for vector in vectors]
    for g in site_maps:
        g = np.asarray(g)
        if lattice.particle_type == PARTICLE_TYPE.spinful_fermion:
            g = np.concatenate([g, g + N])
        mode_maps.append((g, np.ones(g.size)))
    configs, operators = _fock_operators(lattice, mode_maps)
    for U in operators:
        assert np.allclose(U @ H @ U.conj().T, H, atol=1e-6)

    Sites._SITES = None
    common_symmetries._Identity = None
    make_lattice(Nparticles)

    occ = configs > 0
    if isinstance(Nparticles, tuple):
        nup, ndn = occ[:, :N].sum(axis=1), occ[:, N:].sum(axis=1)
        sector = np.flatnonzero((nup == Nparticles[0]) & (ndn == Nparticles[1]))
    else:
        sector = np.flatnonzero(occ.sum(axis=1) == Nparticles)
    block = np.ix_(sector, sector)
    return configs[sector], H[block], [U[block] for U in operators]


def symmetrize_matrices(symms, configs):
    """
    The matrices ``P`` of ``psi_symm = P psi`` for `Symmetry.symmetrize` of every
    symmetry on the given configurations: ``P[s, s'] = sum_g coeff_g(s) [T_g s == s']``.
    The symmetrization is linear in ``psi``, so the unit vectors read off the
    coefficients. All symmetries are traced in one jit.
    """
    dtype = qtx.get_default_dtype()

    @jax.jit
    def evaluate(configs):
        out = []
        for symm in symms:
            eye = jnp.eye(symm.nsymm, dtype=dtype)
            fn = jax.vmap(symm.symmetrize, in_axes=(0, None))
            coeff = jax.vmap(lambda s: fn(eye, s))(configs)
            out.append((coeff, jax.vmap(symm.get_symm_spins)(configs)))
        return out

    index = {c.tobytes(): i for i, c in enumerate(configs)}
    rows = np.arange(len(configs))[:, None]
    matrices = []
    for coeff, gathered in evaluate(jnp.asarray(configs)):
        cols = [[index[g.tobytes()] for g in gs] for gs in np.asarray(gathered)]
        P = np.zeros((len(configs), len(configs)), dtype=np.complex128)
        np.add.at(P, (rows, np.array(cols)), np.asarray(coeff))
        matrices.append(P)
    return matrices
