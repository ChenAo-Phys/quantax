"""Helpers shared by the operator tests."""

import numpy as np
import quantax as qtx
from quantax.operator import create, create_u, create_d


def dense(op) -> np.ndarray:
    """Dense matrix of an operator as a plain numpy array."""
    return np.asarray(op.todense())


def translation(axis: int = 0) -> np.ndarray:
    r"""
    Dense matrix of the translation T of a fermionic lattice by one cell along an
    axis, in the full Fock basis. It is defined by T|0> = |0> and
    T c^†_m T^-1 = phi_m c^†_{g(m)}, where g moves a site by one cell and phi_m is the
    boundary phase of a creation operator moved across the boundary b of the axis:
    b^* for spinless and spin-up fermions, b for spin-down fermions.

    It doesn't rely on `quantax.symmetry` or on site operators outside the lattice
    range, only on the dense matrices of the creation operators c^†_m of the sites.
    A basis state with the occupied modes m_1 < ... < m_k is
    |s> = eps c^†_{m_1} ... c^†_{m_k} |0> with eps = ±1 read off from these matrices,
    hence T|s> = eps (phi_{m_1} c^†_{g(m_1)}) ... (phi_{m_k} c^†_{g(m_k)}) |0>,
    whatever the fermion ordering convention of the basis.
    """
    lattice = qtx.get_lattice()
    b = lattice.boundary[axis]
    L = lattice.shape[1 + axis]
    xyz = lattice.xyz_from_index.copy()
    xyz[:, 1 + axis] += 1
    ncrossings = xyz[:, 1 + axis] // L  # 1 in the last cell along the axis
    xyz[:, 1 + axis] %= L
    target = lattice.index_from_xyz[tuple(xyz.T)]

    if lattice.particle_type == qtx.PARTICLE_TYPE.spinless_fermion:
        species = [(create, np.conj(b))]
    else:
        species = [(create_u, np.conj(b)), (create_d, b)]
    creators, moved = [], []
    for create_op, phase in species:
        C = [dense(create_op(i)) for i in range(lattice.Nsites)]
        creators += C
        moved += [phase**n * C[g] for n, g in zip(ncrossings, target)]

    # the row s of c^†_m is non-zero iff the mode m is occupied in the basis state s
    occupied = [np.any(C != 0, axis=1) for C in creators]
    (vacuum,) = np.flatnonzero(~np.any(occupied, axis=0))
    # The column s starts from the vacuum and takes the creation operators of the
    # modes occupied in s, m_k first: `state` the original ones, giving eps |s>, and
    # `image` the translated ones.
    state = np.zeros(creators[0].shape, dtype=np.complex128)
    state[vacuum] = 1
    image = state.copy()
    for occ, C, TC in zip(occupied[::-1], creators[::-1], moved[::-1]):
        state = np.where(occ, C @ state, state)
        image = np.where(occ, TC @ image, image)
    eps = np.diag(state)
    assert np.allclose(state, np.diag(eps)) and np.allclose(np.abs(eps), 1)
    return image * eps
