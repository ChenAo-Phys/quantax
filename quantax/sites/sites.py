from __future__ import annotations
from typing import TYPE_CHECKING, Literal, overload
from collections.abc import Sequence
from warnings import warn
from numpy.typing import ArrayLike, NDArray
import numpy as np
import jax
from ..global_defs import PARTICLE_TYPE

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _parse_particle_type(particle_type: PARTICLE_TYPE | str) -> PARTICLE_TYPE:
    """Converts the name or value of a particle type to its `PARTICLE_TYPE` member."""
    try:
        if isinstance(particle_type, str):
            return PARTICLE_TYPE[particle_type.lower().replace(" ", "_")]
        return PARTICLE_TYPE(particle_type)
    except (KeyError, ValueError):
        raise ValueError(f"Unknown particle type: {particle_type}") from None


class Sites:
    """
    A collection of multiple spins or fermions that make up the quantum system.
    """

    _SITES = None

    def __init__(
        self,
        Nsites: int,
        particle_type: PARTICLE_TYPE | str = PARTICLE_TYPE.spin,
        Nparticles: int | tuple[int, int] | None = None,
        double_occ: bool | None = None,
        coord: NDArray | None = None,
    ):
        """
        :param Nsites:
            The number of sites in the system.

        :param particle_type:
            The particle type of the system: spin, spinful fermion, or spinless
            fermion. Specify it with a `~quantax.PARTICLE_TYPE` member, or equivalently
            its name as a string (e.g. ``"spinful_fermion"``).

        :param Nparticles:
            The number of particles in the system.
            If unspecified, the particle number is non-conserved, except spin systems
            which default to ``Nsites`` (i.e. no magnetization conservation, since the
            total spin count is always ``Nsites``).
            If specified, use an int for the total particle number, or a tuple
            ``(n_up, n_dn)`` for the number of spin-up and spin-down particles. For spin
            systems the total is always ``Nsites``, so a magnetization sector must be
            fixed with a tuple ``(n_up, n_dn)`` summing to ``Nsites`` rather than an int.

        :param double_occ:
            Whether double occupancy is allowed. Default to True for spinful fermions and
            False otherwise.

        :param coord:
            The coordinates of sites, which doesn't have to be specified if
            the spatial information is not used.
        """
        if Sites._SITES is not None and jax.process_index() == 0:
            warn(
                "Quantax treats the `Sites` as a global constant."
                "Defining multiple `Sites` might lead to unexpected behaviors."
            )

        self._Nsites = Nsites

        particle_type = _parse_particle_type(particle_type)
        self._particle_type = particle_type

        if Nparticles is None:
            if particle_type == PARTICLE_TYPE.spin:
                Nparticles = Nsites
        elif isinstance(Nparticles, int):
            if Nparticles != Nsites and particle_type == PARTICLE_TYPE.spin:
                raise ValueError(
                    "Specify spin conservation with an integer is ambiguous. "
                    "Please use a tuple (Nup, Ndown)."
                )
        else:
            if len(Nparticles) != 2:
                raise ValueError(
                    "The number of particles should be specified by a tuple (Nup, Ndown) "
                    "if spin-up and spin-down particle numbers are conserved."
                )
            if particle_type == PARTICLE_TYPE.spinless_fermion:
                raise ValueError(
                    "The spinless fermion doesn't allow setting particle number by a tuple"
                )
            if particle_type == PARTICLE_TYPE.spin and sum(Nparticles) != Nsites:
                raise ValueError(
                    "The total number of spin-up and spin-down particles should be "
                    "equal to the number of sites in spin systems."
                )
            Nparticles = (Nparticles[0], Nparticles[1])
        self._Nparticles = Nparticles

        if double_occ is None:
            self._double_occ = particle_type == PARTICLE_TYPE.spinful_fermion
        else:
            if double_occ and particle_type != PARTICLE_TYPE.spinful_fermion:
                raise ValueError("Double occupancy is only for spinful fermions.")
            self._double_occ = double_occ

        if coord is not None:
            self._coord = np.asarray(coord, dtype=np.float64)
        else:
            self._coord = None
        self._dist = None
        self._sign = None
        self._neighbors = []

        Sites._SITES = self

    @property
    def Nsites(self) -> int:
        """The number of sites"""
        return self._Nsites

    @property
    def Nmodes(self) -> int:
        """
        The length of a configuration array, i.e. the number of local degrees of
        freedom stored per sample. This is ``Nsites`` for spins or spinless fermions
        and ``2 * Nsites`` for spinful fermions (one entry per spin-up and spin-down
        mode).
        """
        N = self._Nsites
        return 2 * N if self._particle_type == PARTICLE_TYPE.spinful_fermion else N

    @property
    def Nfmodes(self) -> int:
        """
        The number of fermionic modes, which should be ``Nsites`` for spinless fermions
        and ``2 * Nsites`` for spin and spinful fermions. This is used when a system is
        mapped to a fermionic representation (e.g. mean-field or backflow states), where
        a spin maps to two fermionic modes (spin-up and spin-down) per site.
        """
        N = self._Nsites
        return 2 * N if self.is_spinful else N

    @property
    def Nparticles(self) -> int | tuple[int, int] | None:
        """
        The number of particles.

        - `None`: No particle conservation.

        - `int`: Conservation of total particle number.

        - ``Tuple[int, int]``: Conservation of spin-up and spin-down particle numbers.
        """
        return self._Nparticles

    @property
    def Ntotal(self) -> int | None:
        """The total number of particles."""
        if self.Nparticles is None:
            return None
        elif isinstance(self.Nparticles, int):
            return self.Nparticles
        else:
            return sum(self.Nparticles)

    @property
    def ndim(self) -> int:
        """The number of spatial dimensions, e.g., 2 for square lattice and 3 for cubic."""
        if self._coord is None:
            raise RuntimeError(
                "The number of dimension is unknown because the coordinates are "
                "unavailable."
            )
        return self._coord.shape[1]

    @property
    def particle_type(self) -> PARTICLE_TYPE:
        """The type of particle in the system. See `~quantax.PARTICLE_TYPE`."""
        return self._particle_type

    @property
    def double_occ(self) -> bool:
        """Whether the system allows double occupancy."""
        return self._double_occ

    @property
    def is_fermion(self) -> bool:
        """Whether the system is made of fermions."""
        return self._particle_type in (
            PARTICLE_TYPE.spinful_fermion,
            PARTICLE_TYPE.spinless_fermion,
        )

    @property
    def is_spinful(self) -> bool:
        """Whether the system is spinful."""
        return self._particle_type in (
            PARTICLE_TYPE.spin,
            PARTICLE_TYPE.spinful_fermion,
        )

    @property
    def coord(self) -> NDArray[np.float64]:
        """Real space coordinates of all sites."""
        if self._coord is None:
            raise RuntimeError("The coordinates are unavailable.")
        return self._coord

    @property
    def dist(self) -> NDArray[np.float64]:
        """
        Matrix of the real space distance between all site pairs.

        .. tip:: ``dist[2, 3]`` is the distance between site 2 and 3.
        """
        if self._dist is None:
            self._dist, self._sign = self._get_dist_sign()
        return self._dist

    @property
    def sign(self) -> NDArray[np.int64]:
        """
        Matrix of the sign between all site pairs. For example, in a fermionic system
        with anti-periodic boundary conditions, the sign of bonds crossing the
        boundary is -1, while other bonds have sign +1. The sign is 0 if the shortest
        periodic images of a bond cross the boundaries with opposite signs that cancel,
        e.g. for a bond spanning half of an anti-periodic axis of even length.

        .. tip:: ``sign[2, 3]`` is the sign of the bond connecting site 2 and 3.
        """
        if self._sign is None:
            self._dist, self._sign = self._get_dist_sign()
        return self._sign

    def _get_dist_sign(self) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Computes distance between sites"""
        coord1 = self.coord[None, :, :]
        coord2 = self.coord[:, None, :]
        dist = np.linalg.norm(coord1 - coord2, axis=2)
        sign = np.ones_like(dist, dtype=np.int64)
        return dist, sign

    @overload
    def get_neighbor(
        self, n_neighbor: int = ..., return_sign: Literal[False] = ...
    ) -> NDArray[np.int64]: ...

    @overload
    def get_neighbor(
        self, n_neighbor: int, return_sign: Literal[True]
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]: ...

    @overload
    def get_neighbor(
        self, n_neighbor: Sequence[int], return_sign: Literal[False] = ...
    ) -> list[NDArray[np.int64]]: ...

    @overload
    def get_neighbor(
        self, n_neighbor: Sequence[int], return_sign: Literal[True]
    ) -> tuple[list[NDArray[np.int64]], list[NDArray[np.int64]]]: ...

    def get_neighbor(
        self, n_neighbor: int | Sequence[int] = 1, return_sign: bool = False
    ) -> (
        NDArray[np.int64]
        | tuple[NDArray[np.int64], NDArray[np.int64]]
        | list[NDArray[np.int64]]
        | tuple[list[NDArray[np.int64]], list[NDArray[np.int64]]]
    ):
        """
        Gets n'th-nearest neighbor site pairs.

        :param n_neighbor:
            The n'th-nearest neighbor to obtain. The nearest neighbor is given by 1.
            If it's a sequence, then multiple neighbors will be returned in the same order.

        :param return_sign:
            Whether this function should also return the sign of neighbor bonds.
            The sign is non-trivial only for fermionic systems with anti-periodic
            boundary conditions. A ValueError is raised if a requested bond has no
            well-defined sign, see `~quantax.sites.Sites.sign`.

        :return:
            neighbor
                If ``n_neighbor`` is int, then a 2D numpy array with each row a pair of
                neighbor site indices.
                If ``n_neighbor`` is sequence, then a list with each item a 2D
                numpy array corresponding to ``n_neighbor`` items.
                If the requested n'th-nearest neighbor doesn't exist in the system,
                the corresponding array is empty.

            sign
                The sign of neighbor bonds. Only provided if ``return_sign`` is True.
        """
        max_neighbor = n_neighbor if isinstance(n_neighbor, int) else max(n_neighbor)
        if len(self._neighbors) < max_neighbor:
            self._compute_neighbor(max_neighbor)
        if isinstance(n_neighbor, int):
            neighbor = self._neighbors[n_neighbor - 1]
            if return_sign:
                return neighbor, self._neighbor_sign(neighbor, n_neighbor)
            else:
                return neighbor
        else:
            neighbor = [self._neighbors[n - 1] for n in n_neighbor]
            if return_sign:
                sign = [
                    self._neighbor_sign(nb, n) for nb, n in zip(neighbor, n_neighbor)
                ]
                return neighbor, sign
            else:
                return neighbor

    def _neighbor_sign(self, neighbor: NDArray[np.int64], n: int) -> NDArray[np.int64]:
        sign = self.sign[neighbor[:, 0], neighbor[:, 1]]
        if np.any(sign == 0):
            raise ValueError(
                f"The bonds of neighbor shell n_neighbor={n} have no well-defined "
                "sign: their shortest periodic images cross the anti-periodic boundary "
                "with opposite signs, which cancel. Use a larger system or another "
                "boundary condition."
            )
        return sign

    def _compute_neighbor(self, max_neighbor: int = 1) -> None:
        """
        Calculates all n'th-nearest neighbor with n < max_neighbor.
        Non-existing neighbors are stored as empty arrays.
        """
        tol = 1e-6
        if len(self._neighbors) > 0:
            min_neighbor = len(self._neighbors) + 1
            if len(self._neighbors[-1]) > 0:
                sitei, sitej = self._neighbors[-1][0]
                min_dist = self.dist[sitei, sitej] * (1 + tol)
            else:
                min_dist = np.inf  # distances exhausted, further shells are empty
        else:
            self._neighbors = []
            min_dist = tol
            min_neighbor = 1
        for _ in range(min_neighbor, max_neighbor + 1):
            larger_dist = self.dist[self.dist > min_dist]
            if larger_dist.size == 0:
                self._neighbors.append(np.zeros((0, 2), dtype=np.int64))
                continue
            min_dist = np.min(larger_dist)
            neighbors = np.argwhere(np.abs((self.dist - min_dist) / min_dist) < tol)
            neighbors = neighbors[neighbors[:, 0] < neighbors[:, 1]]  # i < j
            self._neighbors.append(neighbors)
            min_dist *= 1 + tol

    def plot(
        self,
        figsize: ArrayLike = (10, 10),
        markersize: int | float | None = None,
        color: str | tuple[str, ...] = "C0",
        show_index: bool = True,
        index_fontsize: int | float | None = None,
        neighbor_bonds: int | Sequence[int] = 1,
    ) -> Figure:
        """
        Plot the sites and neighbor bonds in the real space.

        :param figsize: Figure size.
        :param markersize: Size of markers that represent the sites.
        :param color: Color of sites in the figure.
        :param show_index: Whether to show index number at each site.
        :param index_fontsize: Fontsize if the index number is shown.
        :param neighbor_bonds: The n'th-nearest neighbor bonds to show.
            Set this value to 0 to hide all bonds.

        :return:
            A matplotlib figure containing the geometrical plot of sites.
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D

        if self.ndim > 3:
            raise NotImplementedError("'Sites' can only plot for dimension <= 3.")

        fig = plt.figure(figsize=figsize)
        axes = fig.add_subplot() if self.ndim < 3 else Axes3D(fig)
        axes.set_aspect("equal")
        figsize = fig.get_size_inches()

        def coord_for_print(coord: NDArray[np.float64]) -> NDArray[np.float64]:
            if self.ndim == 1:
                y_dim1 = np.zeros_like(coord)
                coord = np.concatenate([coord, y_dim1], axis=-1)
            return coord.transpose()

        # scatter
        if markersize is None:
            s = float(figsize[0]) * float(figsize[1]) * 0.8
            if self.ndim == 3:
                s /= 4
        else:
            s = markersize
        axes.scatter(
            *coord_for_print(self.coord),
            s=s,  # pyright: ignore[reportArgumentType]
            c=color,
            alpha=1,
            zorder=2,
        )

        # neighbor bonds
        # neighbors connected through boundary conditions are not shown
        neighbors = self.get_neighbor(neighbor_bonds)
        if isinstance(neighbors, np.ndarray):
            neighbors_list = [neighbors]
        else:
            neighbors_list = neighbors
        for i, neighbor in enumerate(neighbors_list):
            bond_color = f"C{5 + i}"
            for pair_site in neighbor:
                coord = self.coord[pair_site]
                # judge whether connected through boundaries
                dist_boundary = self.dist[pair_site[0], pair_site[1]]
                dist_no_boundary = np.linalg.norm(coord[0] - coord[1])
                if np.abs(dist_no_boundary - dist_boundary) / dist_boundary < 1e-6:
                    axes.plot(*coord_for_print(coord), c=bond_color, zorder=0)

        # index
        if show_index:
            if index_fontsize is None:
                index_fontsize = float(2 * np.sqrt(figsize[0] * figsize[1]))
                if self.ndim == 3:
                    index_fontsize /= 2
            for index, coord in enumerate(self.coord):
                axes.text(
                    *coord_for_print(coord),
                    index,  # pyright: ignore[reportCallIssue]
                    fontsize=index_fontsize,
                    zorder=1,
                )

        return fig
