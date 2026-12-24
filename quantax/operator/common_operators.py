from __future__ import annotations
from typing import Sequence
from numpy.typing import NDArray
import numpy as np
from .site_operator import (
    Operator,
    sigma_x,
    sigma_p,
    sigma_m,
    sigma_z,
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
from ..global_defs import PARTICLE_TYPE, get_sites, get_lattice

# Neighbor shells (int) or directions (lattice vectors) of the bonds of each coupling
_Neighbor = int | Sequence[int] | Sequence[Sequence[int]] | NDArray[np.integer]


def _coupling(value: complex) -> float | complex:
    """A coupling as a float, or as a complex number if it has an imaginary part."""
    value = complex(value)
    return value.real if value.imag == 0 else value


def _direction_bonds(
    direction: NDArray[np.int64], name: str
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """
    The bonds (i, j) from each site i to the site j of the same sublattice displaced
    by ``direction`` cells, with the boundary signs of the bonds. The bonds crossing
    an open boundary are left out.
    """
    lattice = get_lattice()
    if direction.shape != (lattice.ndim,):
        raise ValueError(
            f"A direction in '{name}' should have one integer for each of the "
            f"{lattice.ndim} axes, got {direction.tolist()}."
        )
    extent = np.asarray(lattice.shape[1:])
    xyz = lattice.xyz_from_index
    target = xyz[:, 1:] + direction
    wraps = target // extent
    i = np.flatnonzero(np.all((wraps == 0) | (lattice.boundary != 0), axis=1))
    j = lattice.index_from_xyz[(xyz[i, 0], *(target[i] % extent).T)]
    if np.any(i == j):
        raise ValueError(
            f"The direction {direction.tolist()} in '{name}' joins each site with "
            "itself."
        )
    sign = np.prod(lattice.boundary ** np.abs(wraps[i]), axis=1)
    return np.stack([i, j], axis=1), sign


def _neighbor_bonds(
    coupling: complex | Sequence[complex],
    neighbor: _Neighbor,
    names: tuple[str, str],
    need_sign: bool = False,
    allow_complex: bool = True,
) -> list[tuple[float | complex, NDArray[np.int64], NDArray[np.int64]]]:
    """
    Each coupling with its bonds (i, j) and their boundary signs, which are only
    computed with ``need_sign`` and are 1 otherwise.

    The dimension of ``neighbor`` tells neighbor shells from directions: an int or
    a sequence of ints are neighbor shells, with one coupling for each of them, and
    a sequence of sequences of ints are directions, see `_direction_bonds`. A single
    coupling is shared by all the given directions. A neighbor shell has the bonds
    of `~quantax.sites.Sites.get_neighbor`, which have no direction, so its coupling
    must be real. A coupling of directions can be complex if ``allow_complex``.
    """
    coupling_name, neighbor_name = names
    coupling_array = np.asarray(coupling)
    is_single = coupling_array.ndim == 0
    couplings = [_coupling(c) for c in coupling_array.reshape(-1).tolist()]
    try:
        array = np.asarray(neighbor)
    except ValueError:  # a ragged sequence
        array = np.asarray(None)
    if array.dtype.kind not in "iu" or array.ndim > 2:
        raise ValueError(
            f"'{neighbor_name}' should be neighbor shells given by integers, or "
            f"directions given by lattice vectors of integers, got {neighbor}."
        )
    is_shell = array.ndim < 2
    groups = array.reshape(-1) if is_shell else array
    if is_single and not is_shell:
        couplings = couplings * len(groups)
    if len(couplings) != len(groups):
        raise ValueError(
            f"'{coupling_name}' and '{neighbor_name}' should have the same length."
        )
    if any(isinstance(c, complex) for c in couplings):
        if not allow_complex:
            raise ValueError(f"'{coupling_name}' should be real.")
        if is_shell:
            raise ValueError(
                f"A complex '{coupling_name}' needs the directions of its bonds: give "
                f"'{neighbor_name}' as lattice vectors, e.g. [[1, 0], [0, 1]] for the "
                "two axes of a square lattice, instead of neighbor shells."
            )

    if is_shell:
        shells = [int(n) for n in groups]
        if any(n < 1 for n in shells):
            raise ValueError(
                f"The neighbor shells in '{neighbor_name}' start from 1, got {shells}."
            )
        sites = get_sites()
        if need_sign:
            bonds, signs = sites.get_neighbor(shells, return_sign=True)
        else:
            bonds = sites.get_neighbor(shells)
            signs = [np.ones(len(b), dtype=np.int64) for b in bonds]
    else:
        pairs = [_direction_bonds(d, neighbor_name) for d in groups]
        bonds = [b for b, _ in pairs]
        signs = [s for _, s in pairs]
    return list(zip(couplings, bonds, signs))


def Heisenberg(
    J: float | Sequence[float] = 1.0,
    neighbor: _Neighbor = 1,
    msr: bool = False,
) -> Operator:
    r"""
    Heisenberg Hamiltonian
    :math:`H = \sum_n J_n \sum_{\left< ij \right>_n} \boldsymbol{\sigma}_i \cdot \boldsymbol{\sigma}_j`

    :param J:
        The real coupling of each kind of bonds in ``neighbor``.

    :param neighbor:
        The bonds of each coupling, neighbor shells or directions, as the
        ``neighbor`` of `Hubbard`.

    :param msr:
        Whether to apply the Marshall sign rule, which flips the sign of the
        transverse part on the nearest-neighbor bonds.
    """
    sites = get_sites()
    if sites.particle_type != PARTICLE_TYPE.spin:
        raise ValueError("The Heisenberg model is only implemented in the spin system.")

    couplings = _neighbor_bonds(J, neighbor, ("J", "neighbor"), allow_complex=False)
    nn_dist = np.inf
    if msr:
        nn = sites.get_neighbor(1)
        nn_dist = sites.dist[nn[0, 0], nn[0, 1]] if len(nn) > 0 else np.inf

    def hij(i: int, j: int, sign: int) -> Operator:
        hx = 2 * sign * (sigma_p(i) @ sigma_m(j) + sigma_m(i) @ sigma_p(j))
        hz = sigma_z(i) @ sigma_z(j)
        return hx + hz

    terms: list[Operator] = []
    for Jn, bonds, _ in couplings:
        for i, j in bonds.tolist():
            is_nn = msr and abs(sites.dist[i, j] - nn_dist) < 1e-6 * nn_dist
            terms.append(Jn * hij(i, j, -1 if is_nn else 1))
    return sum(terms, Operator([]))


def Ising(h: float = 0.0, J: float = 1.0) -> Operator:
    r"""
    Transverse-field Ising Hamiltonian
    :math:`H = -J \sum_{\left< ij \right>} \sigma^z_i \sigma^z_j - h \sum_i \sigma^x_i`
    """
    sites = get_sites()
    if sites.particle_type != PARTICLE_TYPE.spin:
        raise ValueError("The Ising model is only implemented in the spin system.")

    neighbors = sites.get_neighbor()
    terms = [-h * sigma_x(i) for i in range(sites.Nmodes)]
    terms += [-J * (sigma_z(i) @ sigma_z(j)) for i, j in neighbors]
    return sum(terms, Operator([]))


def _hoppings(
    t: complex | Sequence[complex], neighbor: _Neighbor, name: str
) -> list[tuple[int, int, float | complex]]:
    """
    The bonds (i, j) of the hoppings with the amplitude of c_i^† c_j of spinless or
    spin-up fermions, t times the boundary sign of the bond. The reversed hopping has
    the conjugate amplitude.
    """
    hoppings = []
    for tn, bonds, signs in _neighbor_bonds(t, neighbor, ("t", name), need_sign=True):
        for (i, j), s in zip(bonds.tolist(), signs.tolist()):
            hoppings.append((i, j, tn * s))
    return hoppings


def _hop(i: int, j: int, t: float | complex, twist_charge: bool) -> Operator:
    """
    Hopping of spinful fermions on the bond (i, j) with the amplitude ``t``, which is
    conjugated for spin-down fermions unless ``twist_charge``.
    """
    t_conj = t.conjugate()
    t_dn, t_dn_conj = (t, t_conj) if twist_charge else (t_conj, t)
    hop_up = t * create_u(i) @ annihilate_u(j) + t_conj * create_u(j) @ annihilate_u(i)
    hop_dn = t_dn * create_d(i) @ annihilate_d(j)
    hop_dn += t_dn_conj * create_d(j) @ annihilate_d(i)
    return hop_up + hop_dn


def Hubbard(
    U: float,
    t: complex | Sequence[complex] = 1.0,
    neighbor: _Neighbor = 1,
    twist_charge: bool = False,
) -> Operator:
    r"""
    Hubbard Hamiltonian
    :math:`H = -\sum_n \sum_{\left< ij \right>_n} (t_n c_{i↑}^† c_{j↑} + t_n^* c_{i↓}^† c_{j↓} + \mathrm{h.c.}) + U \sum_i n_{i↑} n_{i↓}`

    :param U:
        The on-site interaction.

    :param t:
        The hopping amplitude of each kind of bonds in ``neighbor``. A complex
        :math:`t_n` needs bonds given by directions. It is the amplitude of
        :math:`c_{i↑}^† c_{j↑}` on the bond from the site i to the site j, and
        spin-down fermions hop with its conjugate, or with the same amplitude if
        ``twist_charge``. The hoppings across anti-periodic boundaries also carry the
        sign of the boundary.

    :param neighbor:
        The bonds of each hopping amplitude, given as neighbor shells or as
        directions.

        - An int ``n``, or a sequence of ints with one amplitude for each of them,
          is the n'th-nearest neighbors of `~quantax.sites.Sites.get_neighbor`.
          These bonds have no direction, so their amplitudes must be real.
        - A sequence of lattice vectors ``d`` of integers, e.g. ``[[1, 0]]`` for a
          single one, is the bonds from each site i to the site j of the same
          sublattice ``d`` cells away, in units of the basis vectors. They need a
          `~quantax.sites.Lattice` and allow complex amplitudes. A single amplitude
          is shared by all the given directions. The bonds across an open boundary
          are left out, and a direction halfway around a periodic axis joins each
          pair of sites twice, once from each site.

        For example, ``t=[t * np.exp(1j * phi_x), t * np.exp(1j * phi_y)]`` with
        ``neighbor=[[1, 0], [0, 1]]`` puts the phases of a uniform vector potential
        on the nearest-neighbor bonds of a square lattice, which are the twisted
        boundary conditions with the twist :math:`L_x \phi_x` around the x axis.
        This needs a complex default data type.

    :param twist_charge:
        Whether the phases of complex amplitudes twist the charge instead of the
        spin, default to False. It has no effect on real amplitudes.

        - False: spin-down fermions hop with :math:`t_n^*`, so the two spins have
          opposite twists.
        - True: spin-down fermions hop with :math:`t_n`, i.e. :math:`t_n^*` is
          replaced by :math:`t_n` in the Hamiltonian above, so the two spins have
          the same twist.
    """
    sites = get_sites()
    if sites.particle_type != PARTICLE_TYPE.spinful_fermion:
        raise ValueError(
            "The Hubbard model is only implemented in the spinful fermion system."
        )

    hoppings = _hoppings(t, neighbor, "neighbor")
    terms = [-_hop(i, j, amplitude, twist_charge) for i, j, amplitude in hoppings]
    terms += [U * (number_u(i) @ number_d(i)) for i in range(sites.Nsites)]
    return sum(terms, Operator([]))


def tJ(
    J: complex | Sequence[complex],
    J_neighbor: _Neighbor = 1,
    t: complex | Sequence[complex] = 1.0,
    t_neighbor: _Neighbor = 1,
    twist_charge: bool = False,
) -> Operator:
    r"""
    t-J Hamiltonian
    :math:`H = -\sum_n \sum_{\left< ij \right>_n} (t_n c_{i↑}^† c_{j↑} + t_n^* c_{i↓}^† c_{j↓} + \mathrm{h.c.}) + \sum_m J_m \sum_{\left< ij \right>_m} (\mathbf{S}_i \cdot \mathbf{S}_j - \frac{1}{4} n_i n_j)`

    :param J:
        The exchange of each kind of bonds in ``J_neighbor``. A complex :math:`J_m`
        needs bonds given by directions. It is the amplitude of the spin flips
        :math:`\frac{1}{2} S^+_i S^-_j` on the bond from the site i to the site j,
        its conjugate the one of :math:`\frac{1}{2} S^-_i S^+_j`, and its modulus
        the coupling of :math:`S^z_i S^z_j - \frac{1}{4} n_i n_j`, as for the
        exchange :math:`J \propto t^2` of two fermions hopping with a complex
        :math:`t`. A real :math:`J_m` multiplies all of them, with its sign. A spin
        flip moves a spin-up against a spin-down fermion, so with the phase
        :math:`e^{i \phi}` of the hopping on a bond, e.g. of a twist, the exchange
        on the bond has the phase :math:`e^{2 i \phi}`. With ``twist_charge`` the
        phases of the two fermions cancel, and the exchange stays real.

    :param J_neighbor:
        The bonds of each exchange, neighbor shells or directions, as the
        ``neighbor`` of `Hubbard`.

    :param t:
        The hopping amplitude of each kind of bonds in ``t_neighbor``, as the ``t``
        of `Hubbard`.

    :param t_neighbor:
        The bonds of each hopping amplitude, neighbor shells or directions, as the
        ``neighbor`` of `Hubbard`.

    :param twist_charge:
        Whether the phases of complex hopping amplitudes twist the charge instead of
        the spin, default to False, as the ``twist_charge`` of `Hubbard`. It only
        changes the hoppings, and ``J`` is always used as given.
    """
    sites = get_sites()
    if sites.particle_type != PARTICLE_TYPE.spinful_fermion:
        raise ValueError(
            "The t-J model is only implemented in the spinful fermion system."
        )

    hoppings = _hoppings(t, t_neighbor, "t_neighbor")
    terms = [-_hop(i, j, amplitude, twist_charge) for i, j, amplitude in hoppings]

    for Jn, bonds, _ in _neighbor_bonds(J, J_neighbor, ("J", "J_neighbor")):
        # a complex exchange is the amplitude of the spin flips, and its modulus the
        # coupling of the diagonal part
        Jz = abs(Jn) if isinstance(Jn, complex) else Jn
        for i, j in bonds.tolist():
            sp_sm = create_u(i) @ annihilate_d(i) @ create_d(j) @ annihilate_u(j)
            sm_sp = create_d(i) @ annihilate_u(i) @ create_u(j) @ annihilate_d(j)
            terms.append(Jn / 2 * sp_sm)
            terms.append(Jn.conjugate() / 2 * sm_sp)
            terms.append(
                -Jz / 2 * (number_u(i) @ number_d(j) + number_d(i) @ number_u(j))
            )

    return sum(terms, Operator([]))


def tV(
    V: float | Sequence[float],
    V_neighbor: _Neighbor = 1,
    t: complex | Sequence[complex] = 1.0,
    t_neighbor: _Neighbor = 1,
) -> Operator:
    r"""
    t-V Hamiltonian
    :math:`H = -\sum_n \sum_{\left< ij \right>_n} (t_n c_{i}^† c_{j} + t_n^* c_{j}^† c_{i}) + \sum_m V_m \sum_{\left< ij \right>_m} n_{i} n_{j}`

    :param V:
        The real interaction of each kind of bonds in ``V_neighbor``.

    :param V_neighbor:
        The bonds of each interaction, neighbor shells or directions, as the
        ``neighbor`` of `Hubbard`.

    :param t:
        The hopping amplitude of each kind of bonds in ``t_neighbor``. A complex
        :math:`t_n` needs bonds given by directions. It is the amplitude of
        :math:`c_i^† c_j` on the bond from the site i to the site j. The hoppings
        across anti-periodic boundaries also carry the sign of the boundary.

    :param t_neighbor:
        The bonds of each hopping amplitude, neighbor shells or directions, as the
        ``neighbor`` of `Hubbard`.
    """
    sites = get_sites()
    if sites.particle_type != PARTICLE_TYPE.spinless_fermion:
        raise ValueError(
            "The t-V model is only implemented in the spinless fermion system."
        )

    terms: list[Operator] = []
    for i, j, amplitude in _hoppings(t, t_neighbor, "t_neighbor"):
        hop = amplitude * create(i) @ annihilate(j)
        hop += amplitude.conjugate() * create(j) @ annihilate(i)
        terms.append(-hop)

    for Vn, bonds, _ in _neighbor_bonds(
        V, V_neighbor, ("V", "V_neighbor"), allow_complex=False
    ):
        for i, j in bonds.tolist():
            terms.append(Vn * (number(i) @ number(j)))

    return sum(terms, Operator([]))
