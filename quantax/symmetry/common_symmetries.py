from typing import Sequence
from numpy.typing import NDArray
import numpy as np
import jax
import jax.numpy as jnp
from .symmetry import Symmetry
from ..global_defs import PARTICLE_TYPE, get_sites, get_lattice, get_default_dtype

_Identity = None
_Z2Inverse = dict()


def Identity() -> Symmetry:
    """Identity (no symmetry)."""
    global _Identity
    if _Identity is None:
        _Identity = Symmetry()
    return _Identity


def _z2_inversion(eigval: int, conj: bool) -> Symmetry:
    """The memoized Z2 inversion, followed by the complex conjugation with ``conj``."""
    global _Z2Inverse
    key = (eigval, conj)
    if key not in _Z2Inverse:
        _Z2Inverse[key] = Symmetry(Z2_inversion=eigval, Z2_conj=conj)
    return _Z2Inverse[key]


def Z2Inversion(eigval: int = 1) -> Symmetry:
    r"""
    The Z2 inversion symmetry. This represents the spin flip in spin-1/2 systems,
    and the flip of the occupations of all modes in fermionic systems, without a
    fermion sign.

    .. note::
        For fermions, this is the particle-hole transformation
        :math:`c_j^\dagger \to \pm (-1)^j c_j` with the parity of the mode index
        :math:`j`. It leaves a hopping between two sublattices invariant only if this
        parity gives the sublattices, e.g. in a chain, but not in a square lattice of
        even width.

    :param eigval:
        An integer specifying the symmetry sector. The meaning of each number is

        - 1: Eigenvalue 1 after Z2 inversion
        - 0: No Z2 inversion symmetry
        - -1: Eigenvalue -1 after Z2 inversion
    """
    if eigval not in (1, -1):
        raise ValueError("'eigval' of Z2Inversion should be 1 or -1.")
    return _z2_inversion(eigval, False)


def SpinInverse(eigval: int = 1, conj: bool = False) -> Symmetry:
    r"""
    Spin inverse symmetry for both spin-1/2 and spinful fermion systems.
    In spin systems it flips all spins.
    In spinful fermion systems it exchanges particles between spin-up and spin-down sites.

    :param eigval:
        An integer specifying the symmetry sector. The meaning of each number is

        - 1: Eigenvalue 1 after spin inversion
        - -1: Eigenvalue -1 after spin inversion

    :param conj:
        Whether the spin inversion is followed by the complex conjugation of the
        wave function in the computational basis, default to False. This is the
        anti-unitary symmetry

        .. math::

            \psi(s) \to \mathrm{sign}(s) \, \psi^*(\bar s),

        where :math:`\bar s` is the spin-inverted configuration and
        :math:`\mathrm{sign}(s)` is the sign of reordering the fermions.
        It reverses :math:`S^z` and the momenta, but neither :math:`S^x` nor
        :math:`S^y`, and its square is 1 for any number of particles: it is the
        time reversal followed by a spin rotation of :math:`\pi` around the z axis.
        It is therefore equivalent to the time reversal for Hamiltonians conserving
        :math:`S^z`, and unlike the time reversal it is also a symmetry in a
        magnetic field in the x-y plane.

        The eigenvalue of an anti-unitary symmetry is not a quantum number, as a
        state of eigenvalue -1 is :math:`i` times a state of eigenvalue 1. The
        symmetrized wave function is not holomorphic in the parameters, the
        `~quantax.symmetry.Symmetry.basis` is not available with the symmetry, and it
        can only be combined with real sectors of other symmetries. The complex
        conjugation is trivial for a real wave function, which is symmetrized as by
        the unitary spin inversion.
    """
    if eigval not in (1, -1):
        raise ValueError("'eigval' of SpinInverse should be 1 or -1.")

    sites = get_sites()

    if not sites.is_spinful:
        raise ValueError("The `SpinInverse` is only defined for spinful systems.")

    if sites.is_fermion:
        sector = 0 if eigval == 1 else 1
        N = sites.Nsites
        generator = np.concatenate([np.arange(N, 2 * N), np.arange(N)])
        return Symmetry.from_generator(generator, sector, generator_conj=conj)
    else:
        return _z2_inversion(eigval, conj)


def _standardize_coord(coord: NDArray) -> NDArray:
    lattice = get_lattice()
    basis = lattice.basis_vectors.T
    new_xyz = np.linalg.solve(basis, coord.T).T  # dimension: ni
    is_periodic = lattice.boundary != 0
    shifted_xyz = new_xyz[:, is_periodic]
    extent = np.asarray(lattice.shape)[1:][is_periodic]
    shifted_xyz %= extent
    shifted_xyz[np.isclose(shifted_xyz, extent)] = 0.0
    new_xyz[:, is_periodic] = shifted_xyz
    coord = np.einsum("ij,nj->ni", lattice.basis_vectors, new_xyz)
    return coord


def LinearTransform(
    matrix: NDArray,
    center: Sequence[float] | None = None,
    sector: int = 0,
    character: jax.Array | None = None,
    conj: bool = False,
) -> Symmetry:
    r"""
    The symmetry generated by a linear transformation to the lattice.

    :param matrix:
        A 2D array for the linear transformation matrix.

    :param center:
        The center of the linear transformation.

    :param sector:
        The symmetry sector.

    :param character:
        The character of the symmetry group elements.
        This is useful when the symmetry sector doesn't have a 1D group representation.

    :param conj:
        Whether the transformation is followed by the complex conjugation :math:`K`
        of the wave function in the computational basis, default to False. This
        gives an anti-unitary symmetry, see the ``conj`` of
        `~quantax.symmetry.SpinInverse`. :math:`K` reverses the momenta and the
        phases of complex couplings, so its product with a transformation that also
        reverses them can remain a symmetry, e.g. an inversion of a lattice with
        twisted boundary conditions.

        The transformation should have an even periodicity :math:`n`, and
        ``sector`` is 0 or :math:`n / 2`. The symmetry can be combined with a
        complex sector of the symmetries that the transformation maps to their
        complex conjugates, e.g. any momentum for an inversion. The complex
        conjugation is trivial for a real wave function.

    .. warning::
        The users are responsible to ensure that the linear transformation generates
        a symmetry group.
    """
    lattice = get_lattice()
    if center is None:
        _center: NDArray[np.float64] = np.mean(lattice.coord, axis=0)
    else:
        _center = np.asarray(center)

    coord = _standardize_coord(lattice.coord)
    new_coord = np.einsum("ij,nj->ni", matrix, lattice.coord - _center) + _center
    new_coord = _standardize_coord(new_coord)
    match_mat = np.all(np.isclose(coord[:, None, :], new_coord[None, :, :]), axis=-1)

    if not np.all(np.sum(match_mat, axis=1) == 1):
        raise ValueError("The transformation does not map the lattice to itself.")

    generator = np.argmax(match_mat, axis=1)
    if lattice.particle_type == PARTICLE_TYPE.spinful_fermion:
        generator = np.concatenate([generator, generator + lattice.Nsites])
    symm = Symmetry.from_generator(generator, sector, generator_conj=conj)
    if character is not None:
        symm = Symmetry(symm._perm, character, perm_conj=symm._perm_conj)
    return symm


def Flip(
    axis: int | Sequence[int] = 0,
    center: Sequence[float] | None = None,
    sector: int = 0,
    conj: bool = False,
) -> Symmetry:
    """
    Flip the lattice in a spatial dimension.

    :param axis:
        The axis to flip the lattice

    :param center:
        The center of the flip.

    :param sector:
        The symmetry sector

    :param conj:
        Whether the flip is followed by the complex conjugation of the wave
        function, see `~quantax.symmetry.LinearTransform`. Default to False.
    """
    matrix = np.ones(get_lattice().ndim)
    matrix[np.asarray(axis)] = -1
    matrix = np.diag(matrix)
    return LinearTransform(matrix, center, sector, conj=conj)


def Rotation(
    angle: float,
    axes: Sequence[int] = (0, 1),
    center: Sequence[float] | None = None,
    sector: int = 0,
    character: jax.Array | None = None,
    conj: bool = False,
) -> Symmetry:
    """
    Rotation symmetry.

    :param angle:
        Rotation angle

    :param axes:
        Two rotated axes

    :param center:
        The center of rotation.

    :param sector:
        The symmetry sector.

    :param character:
        The eigenvalue (character) of the symmetry group elements.
        This is useful when the symmetry sector doesn't have a 1D group representation.

    :param conj:
        Whether the rotation is followed by the complex conjugation of the wave
        function, see `~quantax.symmetry.LinearTransform`. Default to False.
    """
    ndim = get_lattice().ndim
    if max(axes) >= ndim:
        raise ValueError(
            f"The rotated axis {max(axes)} is out-of-bound for a {ndim}-D system"
        )
    cos_theta = np.cos(angle)
    sin_theta = np.sin(angle)
    matrix = np.eye(ndim)
    x, y = axes
    matrix[x, x] = cos_theta
    matrix[x, y] = -sin_theta
    matrix[y, x] = sin_theta
    matrix[y, y] = cos_theta
    return LinearTransform(matrix, center, sector, character, conj)


def C4v(center: Sequence[float] | None = None, repr: str = "A1") -> Symmetry:
    """
    `C4v <http://symmetry.jacobs-university.de/cgi-bin/group.cgi?group=404&option=4>`_
    symmetry group.

    :param center:
        The center of the symmetry operation.

    :param repr:
        The representation of the group, chosen among 'A1', 'A2', 'B1', 'B2' or 'E'.
    """
    if repr == "A1":
        rot = Rotation(angle=np.pi / 2, center=center, sector=0)
        flip = Flip(center=center, sector=0)
        return rot @ flip
    if repr == "A2":
        rot = Rotation(angle=np.pi / 2, center=center, sector=0)
        flip = Flip(center=center, sector=1)
        return rot @ flip
    if repr == "B1":
        rot = Rotation(angle=np.pi / 2, center=center, sector=2)
        flip = Flip(center=center, sector=0)
        return rot @ flip
    if repr == "B2":
        rot = Rotation(angle=np.pi / 2, center=center, sector=2)
        flip = Flip(center=center, sector=1)
        return rot @ flip
    if repr == "E":
        character = jnp.array([2, -2], get_default_dtype())
        return Rotation(angle=np.pi, center=center, character=character)
    raise ValueError(
        "'repr' should be one of the following: 'A1', 'A2', 'B1', 'B2' or 'E'"
    )


def D6(center: Sequence[float] | None = None, repr: str = "A1") -> Symmetry:
    """
    `D6 <http://symmetry.jacobs-university.de/cgi-bin/group.cgi?group=306&option=4>`_
    symmetry group.

    :param center:
        The center of the symmetry operation.

    :param repr:
        The representation of the group, chosen among 'A1', 'A2', 'B1', 'B2', 'E1' or 'E2'.
    """
    if repr == "A1":
        rot = Rotation(angle=np.pi / 3, center=center, sector=0)
        flip = Flip(center=center, sector=0)
        return rot @ flip
    if repr == "A2":
        rot = Rotation(angle=np.pi / 3, center=center, sector=0)
        flip = Flip(center=center, sector=1)
        return rot @ flip
    if repr == "B1":
        rot = Rotation(angle=np.pi / 3, center=center, sector=3)
        flip = Flip(center=center, sector=0)
        return rot @ flip
    if repr == "B2":
        rot = Rotation(angle=np.pi / 3, center=center, sector=3)
        flip = Flip(center=center, sector=1)
        return rot @ flip
    if repr == "E1":
        character = jnp.array([2, 1, -1, -2, -1, 1], get_default_dtype())
        return Rotation(angle=np.pi / 3, center=center, character=character)
    if repr == "E2":
        character = jnp.array([2, -1, -1, 2, -1, -1], get_default_dtype())
        return Rotation(angle=np.pi / 3, center=center, character=character)
    raise ValueError(
        "'repr' should be one of the following: 'A1', 'A2', 'B1', 'B2', 'E1' or 'E2'"
    )
