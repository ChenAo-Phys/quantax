from __future__ import annotations
from typing import NamedTuple, Any, Literal, overload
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
    get_subkeys,
    get_default_dtype,
    PARTICLE_TYPE,
)
from ..sites import Lattice
from ..symmetry import Translation
from ..nn import RefModel, fermion_idx, changed_inds, permute_sign, fermion_inverse_sign
from ..utils import array_set, LogArray


def _standardize_sublattice(
    sublattice: Translation | tuple[int, ...] | None,
) -> Translation | None:
    if isinstance(sublattice, Translation):
        return sublattice
    elif isinstance(sublattice, tuple):
        vectors = np.diag(sublattice)
        return Translation(vectors)
    elif sublattice is None:
        return None
    else:
        raise ValueError("Invalid sublattice type.")


def _get_boundary_sign(sublattice: Translation | None) -> NDArray[np.int8] | None:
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


class MF_Internal(NamedTuple):
    idx: jax.Array | tuple[jax.Array, jax.Array]
    inv: jax.Array | lrux.DetCarrier | lrux.PfCarrier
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


def _init_spinless_orbs(out_dtype: DTypeLike) -> jax.Array:
    sites = get_sites()
    if isinstance(sites, Lattice):
        is_comp_cpl = jnp.issubdtype(out_dtype, jnp.complexfloating)
        use_real = not is_comp_cpl
        orbitals = sites.orbitals(use_real)
        orbitals = jnp.asarray(orbitals, dtype=out_dtype)
        return orbitals
    else:
        shape = (sites.Nsites, sites.Nsites)
        orbitals = jr.normal(get_subkeys(), shape, out_dtype)
        return orbitals


def _init_det_orbs(out_dtype: DTypeLike) -> jax.Array:
    """
    Fermi-sea orbital matrix U of shape (Nfmodes, Ntotal). For spinful systems the
    orbitals are block-diagonal in spin, with the spin-up and spin-down columns
    filled from the lowest-energy spinless orbitals.
    """
    sites = get_sites()
    if not sites.is_spinful:
        return _init_spinless_orbs(out_dtype)[:, : sites.Ntotal]

    Nparticles = sites.Nparticles
    if Nparticles is None:
        raise ValueError("Determinant should have a fixed amount of particles.")
    if isinstance(Nparticles, int):
        Nhalf = Nparticles // 2
        Nup, Ndn = Nhalf, Nparticles - Nhalf
    else:
        Nup, Ndn = Nparticles

    U = _init_spinless_orbs(out_dtype)
    Uup = U[:, :Nup]
    Udn = U[:, :Ndn]
    zeros_up = jnp.zeros((Uup.shape[0], Udn.shape[1]), dtype=U.dtype)
    zeros_dn = jnp.zeros((Udn.shape[0], Uup.shape[1]), dtype=U.dtype)
    return jnp.block([[Uup, zeros_up], [zeros_dn, Udn]])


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


def _inverse_sign_ratio(s: jax.Array, s_old: jax.Array) -> jax.Array | int:
    """
    The change of `~quantax.nn.fermion_inverse_sign` in a local update. Fermion hops
    keep the particle number, but spin flips change the number of up spins it counts.
    """
    if get_sites().is_fermion:
        return 1
    return fermion_inverse_sign(s) * fermion_inverse_sign(s_old)


class GeneralDet(RefModel):
    r"""
    General determinant wavefunction :math:`\psi(n) = \mathrm{det}(n \star U)`.
    """

    U: jax.Array
    dtype: DTypeLike
    out_dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        U: jax.Array | None = None,
        dtype: DTypeLike | None = None,
        out_dtype: DTypeLike | None = None,
    ):
        """
        Initialize the GeneralDet model.

        :param U:
            The orbital matrix. If None, it will be initialized as a Fermi sea.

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

        if U is None:
            U = _init_det_orbs(self.out_dtype)
            U += jr.normal(get_subkeys(), U.shape, U.dtype) * jnp.std(U) * 0.1
        else:
            shape = (sites.Nfmodes, sites.Ntotal)
            if U.shape != shape:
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
        return U

    def __call__(self, s: jax.Array) -> LogArray:
        """
        Evaluate the wavefunction on given input configurations.
        """
        idx = fermion_idx(s)
        sign, logabs = fermix.slogdet(self.U_full[idx, :])
        return LogArray(sign, logabs) * fermion_inverse_sign(s)

    def init_internal(self, s: jax.Array) -> tuple[LogArray, MF_Internal]:
        """
        Return wavefunction and internal values for given input configurations.
        See `~quantax.nn.RefModel` for details.
        """
        idx = fermion_idx(s)
        orbs = self.U_full[idx, :]
        inv = jnp.linalg.inv(orbs)
        sign, logabs = fermix.slogdet(orbs)
        psi = LogArray(sign, logabs) * fermion_inverse_sign(s)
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
        sign *= _inverse_sign_ratio(s, s_old)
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


def _init_paired_orbs(out_dtype: DTypeLike, f: jax.Array | None = None) -> jax.Array:
    U1 = _init_spinless_orbs(out_dtype)
    if jnp.issubdtype(out_dtype, jnp.complexfloating):
        U2 = U1.conj()
    else:
        U2 = U1

    if f is None:
        f = jnp.ones(U1.shape[1], dtype=out_dtype)
    return jnp.einsum("ia,a,ja->ij", U1, f, U2)


def _init_pf_orbs(out_dtype: DTypeLike) -> jax.Array:
    """
    Paired Fermi-sea antisymmetric matrix F of shape (Nfmodes, Nfmodes). For spinful
    systems F is built from paired orbitals in the spin block-antisymmetric form plus
    small symmetry-breaking noise; for spinless systems it is a random antisymmetric
    matrix.
    """
    sites = get_sites()
    M = sites.Nfmodes
    if sites.is_spinful:
        F = _init_paired_orbs(out_dtype)
        zeros = jnp.zeros_like(F)
        F = jnp.block([[zeros, F], [-F.T, zeros]])
        F += jr.normal(get_subkeys(), F.shape, F.dtype) * jnp.std(F) * 0.1
    else:
        F = jr.normal(get_subkeys(), (M, M), out_dtype)
    return (F - F.T) / 2


def _get_pfaffian_indices(sublattice: Translation | None) -> NDArray[np.int32]:
    sites = get_sites()
    M = sites.Nfmodes

    if sublattice is None:
        index = np.arange(M * M, dtype=np.int32).reshape(M, M)
    else:
        sub_coord = sublattice.get_sublattice_coord()
        if sites.is_spinful:
            sub_dn = sub_coord.copy()
            sub_dn[:, 0] += np.max(sub_coord[:, 0]) + 1
            sub_coord = np.concatenate([sub_coord, sub_dn], axis=0)
        sub_shape = np.max(sub_coord, axis=0) + 1

        diff = (sub_coord[:, None, 1:] - sub_coord[None, :, 1:]) % sub_shape[1:]
        c1 = np.repeat(sub_coord[:, None, :1], M, axis=1)
        c2 = np.repeat(sub_coord[None, :, :1], M, axis=0)
        diff = np.concatenate([c1, c2, diff], axis=-1)
        _, index = np.unique(diff.reshape(M * M, -1), return_inverse=True, axis=0)
        index = index.astype(np.int32).reshape(M, M)

    return index


class GeneralPf(RefModel):
    r"""
    General Pfaffian wavefunction :math:`\psi(n) = \mathrm{pf}(n \star F \star n)`.
    """

    F: jax.Array
    sublattice: Translation | None
    dtype: DTypeLike
    out_dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        F: jax.Array | None = None,
        sublattice: Translation | tuple[int, ...] | None = None,
        dtype: DTypeLike | None = None,
        out_dtype: DTypeLike | None = None,
    ):
        """
        Initialize the GeneralPf model.

        :param F:
            The antisymmetric matrix. If None, it will be initialized as paired Fermi sea orbitals.

        :param sublattice:
            The translations under which the state is invariant, given as a
            `~quantax.symmetry.Translation` or a tuple of sublattice sizes along
            each axis. The parameters are shared between the translated pairs of
            modes, up to the boundary signs of an anti-periodic lattice. ``None``
            leaves every matrix entry free.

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
            F = _init_pf_orbs(self.out_dtype)
        else:
            if F.shape != shape:
                raise ValueError(f"Expected F to have shape {shape}, but got {F.shape}")

        self.sublattice = _standardize_sublattice(sublattice)
        index = _get_pfaffian_indices(self.sublattice)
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
        index = _get_pfaffian_indices(self.sublattice)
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
        return LogArray(sign, logabs) * fermion_inverse_sign(x)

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
        psi = LogArray(sign, logabs) * fermion_inverse_sign(s)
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
        sign *= _inverse_sign_ratio(s, s_old)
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


def _get_singlet_indices(sublattice: Translation | None) -> NDArray[np.int32]:
    sites = get_sites()
    N = sites.Nfmodes // 2

    if sublattice is None:
        index = np.arange(N * N, dtype=np.int32).reshape(N, N)
    else:
        sub_coord = sublattice.get_sublattice_coord()
        sub_shape = np.max(sub_coord, axis=0) + 1

        diff = (sub_coord[:, None, 1:] - sub_coord[None, :, 1:]) % sub_shape[1:]
        c1 = np.repeat(sub_coord[:, None, :1], N, axis=1)
        c2 = np.repeat(sub_coord[None, :, :1], N, axis=0)
        diff = np.concatenate([c1, c2, diff], axis=-1)
        _, index = np.unique(diff.reshape(N * N, -1), return_inverse=True, axis=0)
        index = index.astype(np.int32).reshape(N, N)

    return index


class SingletPair(RefModel):
    r"""
    Singlet paired wavefunction
    :math:`\psi(n) = \mathrm{det}(n_\uparrow \star F \star n_\downarrow)`.
    Only works for spinful systems with equal number of spin-up and spin-down particles.
    """

    F: jax.Array
    sublattice: Translation | None
    dtype: DTypeLike
    out_dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        F: jax.Array | None = None,
        sublattice: Translation | tuple[int, ...] | None = None,
        dtype: DTypeLike | None = None,
        out_dtype: DTypeLike | None = None,
    ):
        """
        Initialize the SingletPair model.

        :param F:
            The pairing matrix. If None, it will be initialized as paired Fermi sea orbitals.

        :param sublattice:
            The translations under which the state is invariant, given as a
            `~quantax.symmetry.Translation` or a tuple of sublattice sizes along
            each axis. The parameters are shared between the translated pairs of
            sites, up to the boundary signs of an anti-periodic lattice. ``None``
            leaves every matrix entry free.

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
                "SingletPair only works for spinful systems with equal numbers of"
                " spin-up and spin-down particles."
            )

        self.dtype, self.out_dtype, self.holomorphic, real_to_cpl = _check_dtype(
            F, dtype, out_dtype
        )

        shape = (sites.Nsites, sites.Nsites)
        if F is None:
            F = _init_paired_orbs(self.out_dtype)
            F += jr.normal(get_subkeys(), F.shape, F.dtype) * jnp.std(F) * 0.1
        else:
            if F.shape != shape:
                raise ValueError(f"Expected F to have shape {shape}, but got {F.shape}")

        self.sublattice = _standardize_sublattice(sublattice)
        index = _get_singlet_indices(self.sublattice)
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
        index = _get_singlet_indices(self.sublattice)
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
        return LogArray(sign, logabs) * fermion_inverse_sign(s)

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
        psi = LogArray(sign, logabs) * fermion_inverse_sign(s)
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
        sites = get_sites()
        if not isinstance(internal.idx, tuple):
            raise ValueError
        if not isinstance(internal.inv, jax.Array):
            raise ValueError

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

        idx_up, idx_dn = internal.idx
        sign_up = permute_sign(idx_up, idx_ann_up, idx_cre_up)
        sign_dn = permute_sign(idx_dn, idx_ann_dn, idx_cre_dn)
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
            psi = internal.psi * (ratio * sign_up * sign_dn)
            internal = MF_Internal((idx_up, idx_dn), inv, psi)
            return psi, internal
        else:
            ratio = lrux.det_lru(internal.inv, u, v, False)
            psi = internal.psi * (ratio * sign_up * sign_dn)
            return psi
