from __future__ import annotations
import math
from typing import NamedTuple, Any, Literal, Sequence, overload
import numpy as np
from numpy.typing import NDArray
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.typing import DTypeLike
import lrux
import fermix
from ..global_defs import (
    get_sites,
    get_lattice,
    get_subkeys,
    get_default_dtype,
    PARTICLE_TYPE,
)
from ..sites import Lattice
from ..nn import (
    RefModel,
    fermion_idx,
    changed_inds,
    permute_sign,
    ordering_sign,
)
from ..utils import array_set, LogArray


def _standardize_sublattice(sublattice: Sequence[int] | None) -> tuple[int, ...] | None:
    """
    The sublattice sizes along each axis as a tuple, e.g. (2, 2) for a 2x2 sublattice.
    A size should divide the extent of the lattice along its axis, and be the full
    extent along an axis with an open boundary, which has no translations.
    """
    if sublattice is None:
        return None
    lattice = get_lattice()
    if not isinstance(sublattice, Sequence) or len(sublattice) != lattice.ndim:
        raise ValueError(
            "`sublattice` should be a sequence of the sublattice sizes along each "
            f"axis, e.g. {(2,) * lattice.ndim}, got {sublattice}."
        )
    sublattice = tuple(int(n) for n in sublattice)
    for n, extent, boundary in zip(sublattice, lattice.shape[1:], lattice.boundary):
        if n <= 0 or extent % n != 0:
            raise ValueError(
                f"The sublattice {sublattice} should divide the lattice shape "
                f"{lattice.shape[1:]}."
            )
        if boundary == 0 and n != extent:
            raise ValueError(
                f"The sublattice {sublattice} should span the full extent of the "
                "lattice along the axes with open boundaries."
            )
    return sublattice


def _init_std(n: int) -> float:
    r"""
    The standard deviation :math:`\sqrt{e / n}` of the random default entries, which
    makes the determinant or Pfaffian of ``n`` particles of order 1. For independent
    entries of variance :math:`\sigma^2`, Stirling's formula gives
    :math:`E[\det^2] = n!\, \sigma^{2n} \approx \sqrt{2 \pi n}\, (n \sigma^2 / e)^n`
    for an ``n x n`` matrix, and
    :math:`E[\mathrm{pf}^2] = (n-1)!!\, \sigma^n \approx \sqrt{2}\, (n \sigma^2 / e)^{n/2}`
    for an antisymmetric one.
    """
    return math.sqrt(math.e / max(n, 1))


class MF_Internal(NamedTuple):
    idx: jax.Array | tuple[jax.Array, jax.Array]
    inv: jax.Array | tuple[jax.Array, jax.Array] | lrux.DetCarrier | lrux.PfCarrier
    psi: LogArray


def _check_dtype(
    x: jax.Array | None,
    dtype: DTypeLike | None,
    out_dtype: DTypeLike | None,
) -> tuple[DTypeLike, DTypeLike, bool, bool]:
    if dtype is None:
        dtype = get_default_dtype() if x is None else x.dtype
    if out_dtype is None:
        out_dtype = dtype
    is_dtype_cpl = jnp.issubdtype(dtype, jnp.complexfloating)
    is_comp_cpl = jnp.issubdtype(out_dtype, jnp.complexfloating)
    holomorphic = is_dtype_cpl and is_comp_cpl
    real_to_cpl = is_comp_cpl and not is_dtype_cpl
    return dtype, out_dtype, holomorphic, real_to_cpl


def _to_comp_mat(x: jax.Array, out_dtype: DTypeLike) -> jax.Array:
    is_dtype_cpl = jnp.issubdtype(x.dtype, jnp.complexfloating)
    is_comp_cpl = jnp.issubdtype(out_dtype, jnp.complexfloating)
    if is_comp_cpl and not is_dtype_cpl:
        x = jax.lax.complex(x[0], x[1])
    return x.astype(out_dtype)


def _occupied_positions(idx: jax.Array, values: jax.Array) -> jax.Array:
    """
    The position of each value in ``idx``, or the out-of-range fill ``idx.size``
    for values not in ``idx``. ``idx`` is not necessarily sorted after in-place
    low-rank updates, so positions are matched value by value to keep them
    aligned with the update entries.
    """
    eq = values[:, None] == idx[None, :]
    found = jnp.any(eq, axis=1)
    return jnp.where(found, jnp.argmax(eq, axis=1), idx.size)


def _ordering_sign_ratio(s: jax.Array, s_old: jax.Array) -> jax.Array | int:
    """
    The change of `~quantax.nn.ordering_sign` in a local update. It is always 1 for
    fermions, as hops keep the particle number.
    """
    if get_sites().is_fermion:
        return 1
    return ordering_sign(s) * ordering_sign(s_old)


def _spin_changed_inds(
    s: jax.Array, s_old: jax.Array, update_mode: dict[str, Any]
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    The sites of the annihilated and of the created spin-up fermions, followed by
    those of the spin-down fermions, for the models that update the two spin sectors
    separately. The update modes are ``("nflips",)`` for spin systems and
    ``("nflips_up", "nflips_dn")`` for spinful fermions. They are upper bounds of the
    numbers of flips, and the unused hop slots hold the out-of-range fill ``Nsites``.
    """
    sites = get_sites()
    if sites.particle_type == PARTICLE_TYPE.spinful_fermion:
        nhops_up = update_mode["nflips_up"] // 2
        nhops_dn = update_mode["nflips_dn"] // 2
    else:
        # A spin flip moves a fermion between the two sectors of the same site,
        # so nflips spin flips give nflips/2 hops in each sector.
        nhops_up = nhops_dn = update_mode["nflips"] // 2

    idx_ann, idx_cre = changed_inds(s, s_old, nhops_up + nhops_dn)

    # Partition the changed modes into sectors by value, not by position:
    # the update modes are upper bounds, so unused slots carry the fill
    # ``2 * Nsites`` and the sector boundary is not at a fixed position.
    # Out-of-sector entries map to the out-of-range fill ``Nsites``, making
    # them no-ops downstream. Up entries sort first, so they stay ascending
    # without a sort; down entries need one to push the fills to the back.
    N = sites.Nsites
    idx_ann_up = jnp.where(idx_ann < N, idx_ann, N)[:nhops_up]
    idx_cre_up = jnp.where(idx_cre < N, idx_cre, N)[:nhops_up]
    idx_ann_dn = jnp.sort(jnp.where(idx_ann >= N, idx_ann - N, N))[:nhops_dn]
    idx_cre_dn = jnp.sort(jnp.where(idx_cre >= N, idx_cre - N, N))[:nhops_dn]
    return idx_ann_up, idx_cre_up, idx_ann_dn, idx_cre_dn


def _get_num_seeds(
    sublattice: tuple[int, ...] | None, *Nparticles: int
) -> tuple[int, ...]:
    r"""
    The number of seed orbitals of each determinant in a product of determinants of
    ``Nparticles`` fermions. With a sublattice, the ``Ncells`` translations by a
    multiple of the sublattice sizes generate ``Ncells`` orbitals from each seed. They
    permute the orbitals, so the product is an eigenstate of them with the eigenvalue
    :math:`\pm 1` given by the sign of the permutation. The eigenvalue -1 is rejected.
    """
    if sublattice is None:
        return Nparticles

    lattice = get_lattice()
    extent = np.asarray(lattice.shape[1:]) // np.asarray(sublattice)
    ncells = int(extent.prod())
    for N in Nparticles:
        if N % ncells != 0:
            raise ValueError(
                f"The sublattice {sublattice} has {ncells} cells, which should divide "
                f"the number of fermions in each determinant, got {N}."
            )

    # The orbitals form cycles of the length n along each axis, with the boundary sign
    # b picked up once per cycle. For spins, the sign of the permutation of the partons
    # cancels the one of reordering them, as there is one parton per site.
    if lattice.is_fermion:
        for axis, (n, b) in enumerate(zip(extent.tolist(), lattice.boundary.tolist())):
            ncycles = sum(Nparticles) // n
            if n > 1 and (b * (-1) ** (n - 1)) ** ncycles == -1:
                raise ValueError(
                    f"The determinants of {sum(Nparticles)} fermions with the "
                    f"sublattice {sublattice} change the sign under the translation by "
                    f"{sublattice[axis]} sites along the axis {axis}, instead of being "
                    "invariant. Use another sublattice, or the opposite one of the "
                    "periodic and anti-periodic boundaries along this axis."
                )
    return tuple(N // ncells for N in Nparticles)


def _get_orbital_translations(
    sublattice: tuple[int, ...], nspins: int = 1
) -> tuple[NDArray[np.int32], NDArray[np.int8]]:
    """
    The arrays ``index`` and ``sign`` of shape (M, Ncells), such that the translation
    of an orbital ``w`` by the ``R``-th multiple of the sublattice sizes is
    ``sign[:, R] * w[index[:, R]]``, for ``M = nspins * Nsites`` modes ordered as
    ``nspins`` copies of the sites. The sign is -1 for the sites reached across an
    anti-periodic boundary.
    """
    lattice = get_lattice()
    shape = np.asarray(lattice.shape[1:])
    sub = np.asarray(sublattice)
    extent = shape // sub
    R = np.stack(np.unravel_index(np.arange(extent.prod()), extent), axis=1) * sub

    xyz = lattice.xyz_from_index
    source = xyz[:, None, 1:] - R[None, :, :]
    sign = np.prod(np.where(source < 0, lattice.boundary, 1), axis=-1)
    source = np.moveaxis(source % shape, -1, 0)
    index = lattice.index_from_xyz[(xyz[:, :1], *source)]

    index = np.concatenate([index + spin * lattice.Nsites for spin in range(nspins)])
    sign = np.tile(sign, (nspins, 1))
    return index.astype(np.int32), sign.astype(np.int8)


def _translate_orbitals(
    w: jax.Array, sublattice: tuple[int, ...] | None, nspins: int = 1
) -> jax.Array:
    """
    The orbital matrix of shape (M, Ncells * nseeds) whose columns are all translations
    of the seed orbitals ``w`` of shape (M, nseeds) by a multiple of the sublattice
    sizes. Without a sublattice the seeds are the orbitals.
    """
    if sublattice is None:
        return w
    index, sign = _get_orbital_translations(sublattice, nspins)
    U = w[index] * jnp.asarray(sign, dtype=w.dtype)[:, :, None]
    return U.reshape(w.shape[0], index.shape[1] * w.shape[1])


class GeneralDet(RefModel):
    r"""
    General determinant wavefunction :math:`\psi(n) = \mathrm{det}(n \star U)`.
    """

    U: jax.Array
    sublattice: tuple[int, ...] | None
    dtype: DTypeLike
    out_dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        U: jax.Array | None = None,
        sublattice: Sequence[int] | None = None,
        dtype: DTypeLike | None = None,
        out_dtype: DTypeLike | None = None,
    ):
        """
        Initialize the GeneralDet model.

        :param U:
            The orbital matrix of shape (Nfmodes, Ntotal), or the seed orbitals of
            shape (Nfmodes, Ntotal / Ncell) with a sublattice. If None, its entries are
            drawn from a normal distribution with the standard deviation
            :math:`\\sqrt{e / N_\\mathrm{total}}`, so that the determinant is of order 1.

        :param sublattice:
            The sublattice sizes along each axis, e.g. ``(2, 2)`` for a 2x2
            sublattice. The state is invariant under the translations by a multiple
            of these sizes: the occupied orbitals are the translated copies of the
            seed orbitals ``U``, up to the boundary signs of an anti-periodic
            lattice. The number of sublattice cells ``Ncell`` should divide
            :math:`N_\\mathrm{total}`, so every momentum of these translations is
            occupied by the same number of orbitals, as in a band insulator.
            ``None`` leaves every matrix entry free.

            The eigenvalue 1 of these translations is fixed for any ``U``, so the state
            is orthogonal to the ones with other eigenvalues. For example, the ground
            state of the Heisenberg chain (``msr=False``) has the eigenvalue
            :math:`(-1)^{N_\\mathrm{sites}/2}` under the translation by one site, which
            excludes odd sublattice sizes for 6 sites.

        :param dtype:
            The data type for orbital parameters.

        :param out_dtype:
            The data type for computations and outputs. When dtype is real and out_dtype is complex,
            U stores the real and imaginary parts using real numbers.
        """
        sites = get_sites()
        if sites.Ntotal is None:
            raise ValueError("Determinant should have a fixed amount of particles.")

        self.dtype, self.out_dtype, self.holomorphic, real_to_cpl = _check_dtype(
            U, dtype, out_dtype
        )

        self.sublattice = _standardize_sublattice(sublattice)
        (nseeds,) = _get_num_seeds(self.sublattice, sites.Ntotal)
        shape = (sites.Nfmodes, nseeds)
        if U is None:
            U = jr.normal(get_subkeys(), shape, self.out_dtype) * _init_std(
                sites.Ntotal
            )
        elif U.shape != shape:
            raise ValueError(f"Expected U to have shape {shape}, but got {U.shape}")

        if real_to_cpl:
            U = jnp.stack([jnp.real(U), jnp.imag(U)], axis=0)
        self.U = U.astype(self.dtype)

    @property
    def U_full(self) -> jax.Array:
        """
        Returns the full orbital matrix U.
        """
        U = _to_comp_mat(self.U, self.out_dtype)
        nspins = 2 if get_sites().is_spinful else 1
        return _translate_orbitals(U, self.sublattice, nspins)

    def __call__(self, s: jax.Array) -> LogArray:
        """
        Evaluate the wavefunction on given input configurations.
        """
        idx = fermion_idx(s)
        sign, logabs = fermix.slogdet(self.U_full[idx, :])
        return LogArray(sign, logabs) * ordering_sign(s)

    def init_internal(self, s: jax.Array) -> tuple[LogArray, MF_Internal]:
        """
        Return wavefunction and internal values for given input configurations.
        See `~quantax.nn.RefModel` for details.
        """
        idx = fermion_idx(s)
        orbs = self.U_full[idx, :]
        inv = jnp.linalg.inv(orbs)
        sign, logabs = fermix.slogdet(orbs)
        psi = LogArray(sign, logabs) * ordering_sign(s)
        return psi, MF_Internal(idx, inv, psi)

    @property
    def required_update_modes(self) -> tuple[str, ...]:
        """
        The required update modes for accelerated ref_forward pass.
        """
        return ("nflips",)

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: Literal[False] = False,
    ) -> LogArray: ...

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: Literal[True],
    ) -> tuple[LogArray, MF_Internal]: ...

    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: bool = False,
    ) -> LogArray | tuple[LogArray, MF_Internal]:
        """
        Accelerated forward pass through local updates and internal quantities.
        See `~quantax.nn.RefModel` for details.
        """
        if not isinstance(internal.idx, jax.Array):
            raise ValueError
        if not isinstance(internal.inv, jax.Array):
            raise ValueError

        nflips = update_mode["nflips"]
        nhops = nflips // 2 if get_sites().is_fermion else nflips
        idx_annihilate, idx_create = changed_inds(s, s_old, nhops)
        idx = internal.idx
        sign = permute_sign(idx, idx_annihilate, idx_create)
        sign *= _ordering_sign_ratio(s, s_old)
        U_full = self.U_full
        row_update = U_full[idx_create] - U_full[idx_annihilate]
        row_update_idx = _occupied_positions(idx, idx_annihilate)

        if return_update:
            idx = idx.at[row_update_idx].set(idx_create)
            ratio, inv = lrux.det_lru(internal.inv, row_update.T, row_update_idx, True)
            psi = internal.psi * (ratio * sign)
            internal = MF_Internal(idx, inv, psi)
            return psi, internal
        else:
            ratio = lrux.det_lru(internal.inv, row_update.T, row_update_idx, False)
            psi = internal.psi * (ratio * sign)
            return psi


class _SpinDet(RefModel):
    r"""
    The product of a determinant of the spin-up fermions and one of the spin-down
    fermions, :math:`\psi(n) = \mathrm{det}(n_\uparrow \star U_\uparrow)
    \mathrm{det}(n_\downarrow \star U_\downarrow)`. The subclasses hold the
    parameters and give the orbitals of the two spins as ``_spin_orbitals``.
    """

    @property
    def _spin_orbitals(self) -> tuple[jax.Array, jax.Array]:
        """The orbital matrices of the spin-up and spin-down fermions."""
        raise NotImplementedError

    def __call__(self, s: jax.Array) -> LogArray:
        """
        Evaluate the wavefunction on given input configurations.
        """
        idx_up, idx_dn = fermion_idx(s, separate_spins=True)
        Uup, Udn = self._spin_orbitals
        sign_up, logabs_up = fermix.slogdet(Uup[idx_up, :])
        sign_dn, logabs_dn = fermix.slogdet(Udn[idx_dn, :])
        psi = LogArray(sign_up, logabs_up) * LogArray(sign_dn, logabs_dn)
        return psi * ordering_sign(s)

    def init_internal(self, s: jax.Array) -> tuple[LogArray, MF_Internal]:
        """
        Return wavefunction and internal values for given input configurations.
        See `~quantax.nn.RefModel` for details.
        """
        idx_up, idx_dn = fermion_idx(s, separate_spins=True)
        Uup, Udn = self._spin_orbitals
        orbs_up = Uup[idx_up, :]
        orbs_dn = Udn[idx_dn, :]
        inv = (jnp.linalg.inv(orbs_up), jnp.linalg.inv(orbs_dn))
        sign_up, logabs_up = fermix.slogdet(orbs_up)
        sign_dn, logabs_dn = fermix.slogdet(orbs_dn)
        psi = LogArray(sign_up, logabs_up) * LogArray(sign_dn, logabs_dn)
        psi = psi * ordering_sign(s)
        return psi, MF_Internal((idx_up, idx_dn), inv, psi)

    @property
    def required_update_modes(self) -> tuple[str, ...]:
        """
        The required update modes for accelerated ref_forward pass.
        ``("nflips",)`` for spin systems, and ``("nflips_up", "nflips_dn")`` for
        spinful fermions, where the numbers of flipped spin-up and spin-down modes
        are needed separately to update the two determinants.
        """
        if get_sites().particle_type == PARTICLE_TYPE.spinful_fermion:
            return ("nflips_up", "nflips_dn")
        return ("nflips",)

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: Literal[False] = False,
    ) -> LogArray: ...

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: Literal[True],
    ) -> tuple[LogArray, MF_Internal]: ...

    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: bool = False,
    ) -> LogArray | tuple[LogArray, MF_Internal]:
        """
        Accelerated forward pass through local updates and internal quantities.
        See `~quantax.nn.RefModel` for details.

        The hoppings of each spin are row updates of its determinant, as in
        `~quantax.model.GeneralDet`. The update modes are treated as upper bounds of
        the number of flips, and unused hop slots are no-ops.
        """
        if not isinstance(internal.idx, tuple):
            raise ValueError
        if not isinstance(internal.inv, tuple):
            raise ValueError

        idx_ann_up, idx_cre_up, idx_ann_dn, idx_cre_dn = _spin_changed_inds(
            s, s_old, update_mode
        )
        psi = internal.psi * _ordering_sign_ratio(s, s_old)
        idx_new, inv_new = [], []
        for U, idx, inv, idx_ann, idx_cre in zip(
            self._spin_orbitals,
            internal.idx,
            internal.inv,
            (idx_ann_up, idx_ann_dn),
            (idx_cre_up, idx_cre_dn),
        ):
            sign = permute_sign(idx, idx_ann, idx_cre)
            row_update = U[idx_cre] - U[idx_ann]
            row_update_idx = _occupied_positions(idx, idx_ann)
            if return_update:
                idx = idx.at[row_update_idx].set(idx_cre)
                ratio, inv = lrux.det_lru(inv, row_update.T, row_update_idx, True)
            else:
                ratio = lrux.det_lru(inv, row_update.T, row_update_idx, False)
            psi = psi * (ratio * sign)
            idx_new.append(idx)
            inv_new.append(inv)

        if return_update:
            internal = MF_Internal(
                (idx_new[0], idx_new[1]), (inv_new[0], inv_new[1]), psi
            )
            return psi, internal
        else:
            return psi


class RestrictedDet(_SpinDet):
    r"""
    Restricted determinant wavefunction
    :math:`\psi(n) = \mathrm{det}(n_\uparrow \star U) \mathrm{det}(n_\downarrow \star U)`.
    Only works for spinful systems with equal number of spin-up and spin-down particles.
    """

    U: jax.Array
    sublattice: tuple[int, ...] | None
    dtype: DTypeLike
    out_dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        U: jax.Array | None = None,
        sublattice: Sequence[int] | None = None,
        dtype: DTypeLike | None = None,
        out_dtype: DTypeLike | None = None,
    ):
        """
        Initialize the RestrictedDet model.

        :param U:
            The orbital matrix of shape (Nsites, Nup), or the seed orbitals of shape
            (Nsites, Nup / Ncell) with a sublattice. If None, its entries are
            drawn from a normal distribution with the standard deviation
            :math:`\\sqrt{e / N_\\uparrow}`, so that the determinants are of order 1.

        :param sublattice:
            The sublattice sizes along each axis, e.g. ``(2, 2)`` for a 2x2
            sublattice. The state is invariant under the translations by a multiple
            of these sizes: the occupied orbitals are the translated copies of the
            seed orbitals ``U``, up to the boundary signs of an anti-periodic
            lattice. The number of sublattice cells ``Ncell`` should divide
            :math:`N_\\uparrow`, so every momentum of these translations is
            occupied by the same number of orbitals, as in a band insulator.
            ``None`` leaves every matrix entry free.

        :param dtype:
            The data type for orbital parameters.

        :param out_dtype:
            The data type for computations and outputs. When dtype is real and out_dtype is complex,
            U stores the real and imaginary parts using real numbers.
        """
        sites = get_sites()
        if not sites.is_spinful:
            raise ValueError("RestrictedDet only works for spinful systems.")

        Nparticles = sites.Nparticles
        if (not isinstance(Nparticles, tuple)) or Nparticles[0] != Nparticles[1]:
            raise ValueError(
                "RestrictedDet only works for equal number of spin-up and spin-down "
                f"particles. Got Nparticles={Nparticles}."
            )
        Nup = Nparticles[0]

        self.dtype, self.out_dtype, self.holomorphic, real_to_cpl = _check_dtype(
            U, dtype, out_dtype
        )

        self.sublattice = _standardize_sublattice(sublattice)
        nseeds, _ = _get_num_seeds(self.sublattice, Nup, Nup)
        shape = (sites.Nsites, nseeds)
        if U is None:
            U = jr.normal(get_subkeys(), shape, self.out_dtype) * _init_std(Nup)
        elif U.shape != shape:
            raise ValueError(f"Expected U to have shape {shape}, but got {U.shape}")

        if real_to_cpl:
            U = jnp.stack([jnp.real(U), jnp.imag(U)], axis=0)
        self.U = U.astype(self.dtype)

    @property
    def U_full(self) -> jax.Array:
        """
        Returns the full orbital matrix U.
        """
        U = _to_comp_mat(self.U, self.out_dtype)
        return _translate_orbitals(U, self.sublattice)

    @property
    def _spin_orbitals(self) -> tuple[jax.Array, jax.Array]:
        U = self.U_full
        return U, U


class UnrestrictedDet(_SpinDet):
    r"""
    Unrestricted determinant wavefunction
    :math:`\psi(n) = \mathrm{det}(n_\uparrow \star U_\uparrow)
    \mathrm{det}(n_\downarrow \star U_\downarrow)`.
    Only works for spinful systems with specified number of spin-up and spin-down particles
    """

    U: tuple[jax.Array, jax.Array]
    sublattice: tuple[int, ...] | None
    dtype: DTypeLike
    out_dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        U: tuple[jax.Array, jax.Array] | None = None,
        sublattice: Sequence[int] | None = None,
        dtype: DTypeLike | None = None,
        out_dtype: DTypeLike | None = None,
    ):
        """
        Initialize the UnrestrictedDet model.

        :param U:
            A tuple ``(Uup, Udn)`` of the spin-up and spin-down orbital matrices, of
            shapes (Nsites, Nup) and (Nsites, Ndown), or the seed orbitals of shapes
            (Nsites, Nup / Ncell) and (Nsites, Ndown / Ncell) with a sublattice. If
            None, their entries are drawn from normal distributions with the standard
            deviations :math:`\\sqrt{e / N_\\uparrow}` and
            :math:`\\sqrt{e / N_\\downarrow}`, so that the determinants are of order 1.

        :param sublattice:
            The sublattice sizes along each axis, e.g. ``(2, 2)`` for a 2x2
            sublattice. The state is invariant under the translations by a multiple
            of these sizes: the occupied orbitals are the translated copies of the
            seed orbitals ``U``, up to the boundary signs of an anti-periodic
            lattice. The number of sublattice cells ``Ncell`` should divide
            both :math:`N_\\uparrow` and :math:`N_\\downarrow`, so every momentum
            of these translations is occupied by the same number of orbitals, as in a
            band insulator. ``None`` leaves every matrix entry free.

        :param dtype:
            The data type for orbital parameters. By default the one of ``Uup``.

        :param out_dtype:
            The data type for computations and outputs. When dtype is real and out_dtype is complex,
            U stores the real and imaginary parts using real numbers.
        """
        sites = get_sites()
        if not sites.is_spinful:
            raise ValueError("UnrestrictedDet only works for spinful systems.")

        if not isinstance(sites.Nparticles, tuple):
            raise ValueError(
                "UnrestrictedDet requires specified spin-up and spin-down particle numbers."
            )
        Nup, Ndn = sites.Nparticles

        self.dtype, self.out_dtype, self.holomorphic, real_to_cpl = _check_dtype(
            None if U is None else U[0], dtype, out_dtype
        )

        self.sublattice = _standardize_sublattice(sublattice)
        nseeds_up, nseeds_dn = _get_num_seeds(self.sublattice, Nup, Ndn)
        shape_up = (sites.Nsites, nseeds_up)
        shape_dn = (sites.Nsites, nseeds_dn)
        if U is None:
            Uup = jr.normal(get_subkeys(), shape_up, self.out_dtype) * _init_std(Nup)
            Udn = jr.normal(get_subkeys(), shape_dn, self.out_dtype) * _init_std(Ndn)
        else:
            Uup, Udn = U
            if Uup.shape != shape_up:
                raise ValueError(f"Expected Uup shape {shape_up}, but got {Uup.shape}")
            if Udn.shape != shape_dn:
                raise ValueError(f"Expected Udn shape {shape_dn}, but got {Udn.shape}")

        if real_to_cpl:
            Uup = jnp.stack([jnp.real(Uup), jnp.imag(Uup)], axis=0)
            Udn = jnp.stack([jnp.real(Udn), jnp.imag(Udn)], axis=0)
        Uup = Uup.astype(self.dtype)
        Udn = Udn.astype(self.dtype)
        self.U = (Uup, Udn)

    @property
    def U_full(self) -> tuple[jax.Array, jax.Array]:
        """
        Returns the full orbital matrices ``(Uup, Udn)``.
        """
        Uup = _to_comp_mat(self.U[0], self.out_dtype)
        Udn = _to_comp_mat(self.U[1], self.out_dtype)
        Uup = _translate_orbitals(Uup, self.sublattice)
        Udn = _translate_orbitals(Udn, self.sublattice)
        return Uup, Udn

    @property
    def _spin_orbitals(self) -> tuple[jax.Array, jax.Array]:
        return self.U_full


def _get_pair_indices(
    sublattice: tuple[int, ...] | None, nspins: int = 1
) -> NDArray[np.int32]:
    """
    The index of the parameter of each pair of modes, of shape (M, M) for
    ``M = nspins * Nsites`` modes ordered as ``nspins`` copies of the sites. Without
    a sublattice every pair has its own parameter. With a sublattice, the pairs
    related by a translation by a multiple of the sublattice sizes along each axis
    share one: a site is labelled by its position in its sublattice cell, including
    the site in the unit cell and the spin, and a pair by the labels of its two sites
    and the displacement between their sublattice cells.
    """
    M = nspins * get_sites().Nsites
    if sublattice is None:
        return np.arange(M * M, dtype=np.int32).reshape(M, M)

    lattice = get_lattice()
    sub = np.asarray(sublattice)
    cell, position = np.divmod(lattice.xyz_from_index[:, 1:], sub)
    label = np.ravel_multi_index(tuple(position.T), sublattice)
    label += lattice.xyz_from_index[:, 0] * sub.prod()
    nlabels = lattice.shape[0] * sub.prod()
    label = np.concatenate([label + spin * nlabels for spin in range(nspins)])
    cell = np.tile(cell, (nspins, 1))

    diff = (cell[:, None] - cell[None, :]) % (np.asarray(lattice.shape[1:]) // sub)
    label1 = np.repeat(label[:, None, None], M, axis=1)
    label2 = np.repeat(label[None, :, None], M, axis=0)
    pair = np.concatenate([label1, label2, diff], axis=-1)
    _, index = np.unique(pair.reshape(M * M, -1), return_inverse=True, axis=0)
    return index.astype(np.int32).reshape(M, M)


def _get_boundary_sign(
    sublattice: tuple[int, ...] | None,
) -> NDArray[np.int8] | None:
    """
    Boundary signs ``B[i, j] = prod_a b_a ** (x_i^a < x_j^a)`` of all pairs of
    fermionic modes, with the boundary condition ``b_a`` and the cell coordinates
    ``x^a`` of the axis ``a``. A translation maps the pairing c_i^† c_j^† to the one
    of the translated sites times the boundary signs of both operators, so a pairing
    matrix shared over a sublattice is ``B[i, j]`` times a function of the
    displacement. None if all signs are 1, or without a sublattice.
    """
    sites = get_sites()
    if sublattice is None or not isinstance(sites, Lattice):
        return None
    if not np.any(sites.boundary == -1):
        return None
    sign = np.ones((sites.Nsites, sites.Nsites), dtype=np.int8)
    for x, b in zip(sites.xyz_from_index[:, 1:].T, sites.boundary):
        if b == -1:
            sign[x[:, None] < x[None, :]] *= -1
    return sign


def _apply_sign(F: jax.Array, sign: NDArray[np.int8] | None) -> jax.Array:
    """Multiplies a pairing matrix by its boundary signs, which are their own inverse."""
    if sign is None:
        return F
    return F * jnp.asarray(sign, dtype=F.dtype)


def _fold_pairing(F: jax.Array, index: NDArray) -> jax.Array:
    """
    The parameters of a full pairing matrix shared over a sublattice: the entry of
    the last pair of each parameter. A scatter sets the same values on CPU, but the
    order of repeated indices is undefined on GPU.
    """
    index = index.ravel()
    _, last = np.unique(index[::-1], return_index=True)
    return F.reshape(-1)[index.size - 1 - last]


class GeneralPf(RefModel):
    r"""
    General Pfaffian wavefunction :math:`\psi(n) = \mathrm{pf}(n \star F \star n)`.
    """

    F: jax.Array
    sublattice: tuple[int, ...] | None
    dtype: DTypeLike
    out_dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        F: jax.Array | None = None,
        sublattice: Sequence[int] | None = None,
        dtype: DTypeLike | None = None,
        out_dtype: DTypeLike | None = None,
    ):
        """
        Initialize the GeneralPf model.

        :param F:
            The antisymmetric matrix of shape (Nfmodes, Nfmodes). If None, it is a
            random antisymmetric matrix with normally distributed entries of the
            standard deviation :math:`\\sqrt{e / n}`, so that the Pfaffian is of
            order 1, where :math:`n` is the number of particles, or half the number
            of fermionic modes if it isn't fixed.

        :param sublattice:
            The sublattice sizes along each axis, e.g. ``(2, 2)`` for a 2x2
            sublattice. The state is invariant under the translations by a multiple
            of these sizes: the parameters are shared between the translated pairs
            of modes, up to the boundary signs of an anti-periodic lattice. ``None``
            leaves every matrix entry free.

            For spins, the state is not invariant but changes the sign under the
            translation by the sublattice size along an axis, if the number :math:`n`
            of sublattice cells along this axis is even and
            :math:`N_\\mathrm{sites} / n` is odd, because the translation permutes the
            partons. This eigenvalue is fixed for any ``F``, so the state is orthogonal
            to the ones with other eigenvalues. For example, the ground state of the
            Heisenberg chain (``msr=False``) has the eigenvalue
            :math:`(-1)^{N_\\mathrm{sites}/2}` under the translation by one site, which
            excludes odd sublattice sizes for 4 and 8 sites. An even sublattice size
            always gives the eigenvalue 1.

        :param dtype:
            The data type for orbital parameters.

        :param out_dtype:
            The data type for computations and outputs. When dtype is real and out_dtype is complex,
            F stores the real and imaginary parts using real numbers.
        """
        sites = get_sites()
        self.dtype, self.out_dtype, self.holomorphic, real_to_cpl = _check_dtype(
            F, dtype, out_dtype
        )

        shape = (sites.Nfmodes, sites.Nfmodes)
        if F is None:
            F = jr.normal(get_subkeys(), shape, self.out_dtype)
            n = sites.Nfmodes // 2 if sites.Ntotal is None else sites.Ntotal
            F = (F - F.T) / math.sqrt(2) * _init_std(n)
        elif F.shape != shape:
            raise ValueError(f"Expected F to have shape {shape}, but got {F.shape}")

        self.sublattice = _standardize_sublattice(sublattice)
        nspins = 2 if get_sites().is_spinful else 1
        index = _get_pair_indices(self.sublattice, nspins)
        F = _apply_sign(F, self._boundary_sign())
        F_flatten = _fold_pairing(F, index)

        if real_to_cpl:
            F_flatten = jnp.stack([jnp.real(F_flatten), jnp.imag(F_flatten)], axis=0)
        self.F = F_flatten.astype(self.dtype)

    @property
    def F_full(self) -> jax.Array:
        """
        Returns the full antisymmetric matrix F.
        """
        F = _to_comp_mat(self.F, self.out_dtype)
        nspins = 2 if get_sites().is_spinful else 1
        index = _get_pair_indices(self.sublattice, nspins)
        # before the antisymmetrization, as the boundary signs aren't symmetric
        F_full = _apply_sign(F[index], self._boundary_sign())
        return (F_full - F_full.T) / 2

    def _boundary_sign(self) -> NDArray[np.int8] | None:
        """Boundary signs of all pairs of modes, the same for all pairs of spins."""
        sign = _get_boundary_sign(self.sublattice)
        if sign is not None and get_sites().is_spinful:
            sign = np.tile(sign, (2, 2))
        return sign

    def __call__(self, x: jax.Array) -> LogArray:
        """
        Evaluates the wavefunction at a given configuration.
        """
        idx = fermion_idx(x)
        sign, logabs = fermix.slogpf(self.F_full[idx, :][:, idx])
        return LogArray(sign, logabs) * ordering_sign(x)

    def init_internal(self, s: jax.Array) -> tuple[LogArray, MF_Internal]:
        """
        Return wavefunction and internal values for given input configurations.
        See `~quantax.nn.RefModel` for details.
        """
        idx = fermion_idx(s)
        orbs = self.F_full[idx, :][:, idx]
        inv = jnp.linalg.inv(orbs)
        inv = (inv - inv.T) / 2  # Ensure antisymmetry
        sign, logabs = fermix.slogpf(orbs)
        psi = LogArray(sign, logabs) * ordering_sign(s)
        return psi, MF_Internal(idx, inv, psi)

    @property
    def required_update_modes(self) -> tuple[str, ...]:
        """
        The required update modes for accelerated ref_forward pass.
        """
        return ("nflips",)

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: Literal[False] = False,
    ) -> LogArray: ...

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: Literal[True],
    ) -> tuple[LogArray, MF_Internal]: ...

    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: bool = False,
    ) -> LogArray | tuple[LogArray, MF_Internal]:
        """
        Accelerated forward pass through local updates and internal quantities.
        See `~quantax.nn.RefModel` for details.
        """
        if not isinstance(internal.idx, jax.Array):
            raise ValueError
        if not isinstance(internal.inv, jax.Array):
            raise ValueError

        nflips = update_mode["nflips"]
        nhops = nflips // 2 if get_sites().is_fermion else nflips
        idx_annihilate, idx_create = changed_inds(s, s_old, nhops)
        idx = internal.idx
        sign = permute_sign(idx, idx_annihilate, idx_create)
        sign *= _ordering_sign_ratio(s, s_old)
        row_update_idx = _occupied_positions(idx, idx_annihilate)

        F = self.F_full
        row_update = F[idx_create][:, idx] - F[idx_annihilate][:, idx]
        overlap = F[idx_create][:, idx_create] - F[idx_annihilate][:, idx_annihilate]
        row_update = array_set(row_update.T, row_update_idx, jnp.triu(overlap).T)
        u = (row_update, row_update_idx)

        if return_update:
            idx = idx.at[row_update_idx].set(idx_create)
            ratio, inv = lrux.pf_lru(internal.inv, u, True)
            psi = internal.psi * (ratio * sign)
            internal = MF_Internal(idx, inv, psi)
            return psi, internal
        else:
            ratio = lrux.pf_lru(internal.inv, u, False)
            psi = internal.psi * (ratio * sign)
            return psi


class BCS(RefModel):
    r"""
    BCS wavefunction projected to a fixed particle number
    :math:`\psi(n) = \mathrm{det}(n_\uparrow \star F \star n_\downarrow)`,
    which pairs every spin-up fermion with a spin-down fermion.
    Only works for spinful systems with equal number of spin-up and spin-down particles.
    """

    F: jax.Array
    sublattice: tuple[int, ...] | None
    dtype: DTypeLike
    out_dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        F: jax.Array | None = None,
        sublattice: Sequence[int] | None = None,
        dtype: DTypeLike | None = None,
        out_dtype: DTypeLike | None = None,
    ):
        """
        Initialize the BCS model.

        :param F:
            The pairing matrix of shape (Nsites, Nsites). If None, its entries are
            drawn from a normal distribution with the standard deviation
            :math:`\\sqrt{e / N_\\uparrow}`, so that the determinant is of order 1.

        :param sublattice:
            The sublattice sizes along each axis, e.g. ``(2, 2)`` for a 2x2
            sublattice. The state is invariant under the translations by a multiple
            of these sizes: the parameters are shared between the translated pairs
            of sites, up to the boundary signs of an anti-periodic lattice. ``None``
            leaves every matrix entry free.

            For spins, the state is not invariant but changes the sign under the
            translation by the sublattice size along an axis, if the number :math:`n`
            of sublattice cells along this axis is even and
            :math:`N_\\mathrm{sites} / n` is odd, because the translation permutes the
            partons. This eigenvalue is fixed for any ``F``, so the state is orthogonal
            to the ones with other eigenvalues. For example, the ground state of the
            Heisenberg chain (``msr=False``) has the eigenvalue
            :math:`(-1)^{N_\\mathrm{sites}/2}` under the translation by one site, which
            excludes odd sublattice sizes for 4 and 8 sites. An even sublattice size
            always gives the eigenvalue 1.

        :param dtype:
            The data type for orbital parameters.

        :param out_dtype:
            The data type for computations and outputs. When dtype is real and out_dtype is complex,
            F stores the real and imaginary parts using real numbers.
        """
        sites = get_sites()
        Nparticles = sites.Nparticles
        if not (isinstance(Nparticles, tuple) and Nparticles[0] == Nparticles[1]):
            raise ValueError(
                "BCS only works for spinful systems with equal numbers of"
                " spin-up and spin-down particles."
            )

        self.dtype, self.out_dtype, self.holomorphic, real_to_cpl = _check_dtype(
            F, dtype, out_dtype
        )

        shape = (sites.Nsites, sites.Nsites)
        if F is None:
            F = jr.normal(get_subkeys(), shape, self.out_dtype) * _init_std(
                Nparticles[0]
            )
        elif F.shape != shape:
            raise ValueError(f"Expected F to have shape {shape}, but got {F.shape}")

        self.sublattice = _standardize_sublattice(sublattice)
        index = _get_pair_indices(self.sublattice)
        F = _apply_sign(F, _get_boundary_sign(self.sublattice))
        F_flatten = _fold_pairing(F, index)

        if real_to_cpl:
            F_flatten = jnp.stack([jnp.real(F_flatten), jnp.imag(F_flatten)], axis=0)
        self.F = F_flatten.astype(self.dtype)

    @property
    def F_full(self) -> jax.Array:
        """
        Return the full pairing matrix.
        """
        F = _to_comp_mat(self.F, self.out_dtype)
        index = _get_pair_indices(self.sublattice)
        return _apply_sign(F[index], _get_boundary_sign(self.sublattice))

    def __call__(self, s: jax.Array) -> LogArray:
        idx_up, idx_dn = fermion_idx(s, separate_spins=True)
        if idx_up.size != idx_dn.size:
            sign = jnp.array(0.0, dtype=self.out_dtype)
            logabs = jnp.array(-jnp.inf, dtype=self.out_dtype)
        else:
            F_full = self.F_full[idx_up, :][:, idx_dn]
            sign, logabs = fermix.slogdet(F_full)
            n = F_full.shape[0]
            sign *= (-1) ** (n * (n - 1) // 2)
        return LogArray(sign, logabs) * ordering_sign(s)

    def init_internal(self, s: jax.Array) -> tuple[LogArray, MF_Internal]:
        """
        Return wavefunction and internal values for given input configurations.
        See `~quantax.nn.RefModel` for details.
        """
        idx_up, idx_dn = fermion_idx(s, separate_spins=True)
        F_full = self.F_full[idx_up, :][:, idx_dn]
        inv = jnp.linalg.inv(F_full)
        sign, logabs = fermix.slogdet(F_full)
        n = F_full.shape[0]
        sign *= (-1) ** (n * (n - 1) // 2)
        psi = LogArray(sign, logabs) * ordering_sign(s)
        return psi, MF_Internal((idx_up, idx_dn), inv, psi)

    @property
    def required_update_modes(self) -> tuple[str, ...]:
        """
        The required update modes for accelerated ref_forward pass.
        ``("nflips",)`` for spin systems, and ``("nflips_up", "nflips_dn")`` for
        spinful fermions, where the numbers of flipped spin-up and spin-down modes
        are needed separately to determine the row and column updates.
        """
        if get_sites().particle_type == PARTICLE_TYPE.spinful_fermion:
            return ("nflips_up", "nflips_dn")
        return ("nflips",)

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: Literal[False] = False,
    ) -> LogArray: ...

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: Literal[True],
    ) -> tuple[LogArray, MF_Internal]: ...

    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: bool = False,
    ) -> LogArray | tuple[LogArray, MF_Internal]:
        """
        Accelerated forward pass through local updates and internal quantities.
        See `~quantax.nn.RefModel` for details.

        The determinant :math:`\\mathrm{det}(n_\\uparrow \\star F \\star n_\\downarrow)`
        gets row updates from spin-up hoppings and column updates from spin-down
        hoppings. The update modes are treated as upper bounds of the number of
        flips, and unused hop slots are no-ops.
        """
        if not isinstance(internal.idx, tuple):
            raise ValueError
        if not isinstance(internal.inv, jax.Array):
            raise ValueError

        idx_ann_up, idx_cre_up, idx_ann_dn, idx_cre_dn = _spin_changed_inds(
            s, s_old, update_mode
        )

        idx_up, idx_dn = internal.idx
        sign_up = permute_sign(idx_up, idx_ann_up, idx_cre_up)
        sign_dn = permute_sign(idx_dn, idx_ann_dn, idx_cre_dn)
        sign = sign_up * sign_dn * _ordering_sign_ratio(s, s_old)
        F = self.F_full

        row_update_idx = _occupied_positions(idx_up, idx_ann_up)
        col_update_idx = _occupied_positions(idx_dn, idx_ann_dn)

        row_update = F[idx_cre_up][:, idx_dn] - F[idx_ann_up][:, idx_dn]
        idx_up = idx_up.at[row_update_idx].set(idx_cre_up)
        idx_dn = idx_dn.at[col_update_idx].set(idx_cre_dn)
        col_update = F[idx_up][:, idx_cre_dn] - F[idx_up][:, idx_ann_dn]

        # See https://chenao-phys.github.io/lrux/lrux.det_lru.html#lrux.det_lru
        u = (row_update.T, col_update_idx)
        v = (col_update, row_update_idx)

        if return_update:
            ratio, inv = lrux.det_lru(internal.inv, u, v, True)
            psi = internal.psi * (ratio * sign)
            internal = MF_Internal((idx_up, idx_dn), inv, psi)
            return psi, internal
        else:
            ratio = lrux.det_lru(internal.inv, u, v, False)
            psi = internal.psi * (ratio * sign)
            return psi
