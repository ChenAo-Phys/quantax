from __future__ import annotations
from typing import Any, Callable, Literal, Sequence, overload
import numpy as np
from numpy.typing import NDArray
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.typing import DTypeLike
import equinox as eqx
from ..nn import RefModel, exp_by_log
from ..symmetry import Translation, TransND
from ..symmetry.symmetry import _permutation_sign
from ..global_defs import get_lattice, get_sites, get_subkeys, PARTICLE_TYPE
from ..utils import PsiArray, LogArray
from .fermion_mf import (
    MF_Internal,
    GeneralPf,
    BCS,
    _standardize_sublattice,
    _get_pair_indices,
)


def _get_jastrow_index(sublattice: tuple[int, ...] | None) -> NDArray[np.int32]:
    """
    Map every entry of the ``Nmodes x Nmodes`` coupling matrix to a parameter index.
    Entries related by a translation by a multiple of the sublattice sizes share the
    same index, so that the reconstructed matrix is invariant under these
    translations. Without a sublattice every entry is an independent parameter.

    For spinful fermions the spin-up and spin-down modes are given distinct channels, so
    intra-spin and inter-spin couplings are parametrized separately.
    """
    spinful = get_sites().particle_type == PARTICLE_TYPE.spinful_fermion
    return _get_pair_indices(sublattice, 2 if spinful else 1)


class Jastrow(eqx.Module):
    r"""
    Traditional two-body Jastrow factor with a symmetric matrix :math:`W` of variational
    parameters. The natural variable depends on the system:

    - Spin systems use the spin-spin form
      :math:`\psi(s) = \exp\!\big(\frac{1}{2}\sum_{ij} W_{ij}\, s_i s_j\big)`,
      where :math:`s_i = \pm 1` is the configuration on mode :math:`i`.

    - Fermion systems use the density-density form
      :math:`\psi(n) = \exp\!\big(\frac{1}{2}\sum_{ij} W_{ij}\, n_i n_j\big)`,
      where :math:`n_i \in \{0, 1\}` is the occupation. The diagonal :math:`W_{ii} n_i`
      acts as a one-body term, and for spinful fermions the spin-up and spin-down modes
      are coupled separately, so the on-site up-down coupling :math:`W_{i\uparrow, i\downarrow}
      n_{i\uparrow} n_{i\downarrow}` realizes a Gutzwiller-type factor.

    With a real ``dtype`` the factor is real and positive, so it is usually combined with
    a reference state that provides the sign structure, e.g. through
    `~quantax.model.GeneralJastrowMF`.
    """

    W: jax.Array
    sublattice: tuple[int, ...] | None
    dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        sublattice: Sequence[int] | None = None,
        dtype: DTypeLike = jnp.float32,
    ):
        r"""
        :param sublattice:
            The sublattice sizes along each axis, e.g. ``(2, 2)`` for a 2x2
            sublattice. The coupling matrix :math:`W` is invariant under the
            translations by a multiple of these sizes, so one site along each axis
            gives a translation invariant factor. ``None`` leaves every matrix
            entry free.

        :param dtype:
            The data type of the parameters. A complex ``dtype`` gives a holomorphic
            complex Jastrow factor.
        """
        sites = get_sites()
        self.dtype = dtype
        self.holomorphic = jnp.issubdtype(dtype, jnp.complexfloating)
        self.sublattice = _standardize_sublattice(sublattice)

        index = _get_jastrow_index(self.sublattice)
        nparams = int(np.max(index)) + 1
        # Small init so the factor starts close to 1 and barely perturbs a reference.
        self.W = jr.normal(get_subkeys(), (nparams,), dtype) / sites.Nmodes

    @property
    def W_full(self) -> jax.Array:
        """The full symmetric ``Nmodes x Nmodes`` coupling matrix."""
        W = self.W[_get_jastrow_index(self.sublattice)]
        return (W + W.T) / 2

    def __call__(self, s: jax.Array) -> LogArray:
        r"""
        Evaluate the Jastrow factor on a given configuration. Spin systems use the
        :math:`\pm 1` configuration directly, while fermion systems use the :math:`0/1`
        occupations.
        """
        if get_sites().is_fermion:
            x = jnp.where(s > 0, 1, 0).astype(self.dtype)
        else:
            x = s.astype(self.dtype)
        x = (x @ self.W_full @ x) / 2
        return exp_by_log(x)


def _sublattice_symm(
    sublattice: tuple[int, ...], subsector: int | Sequence[int]
) -> Translation:
    """
    The translations of the whole lattice, of which the ones within one sublattice
    cell are summed. The subsector ``q`` of an axis with the sublattice size ``s`` and
    the length ``L`` is the sector ``q L / s`` of the translations of the lattice.
    """
    lattice = get_lattice()
    if np.any(lattice.boundary == 0):
        raise ValueError(
            "The sublattice symmetrization needs periodic or anti-periodic "
            "boundaries along all axes."
        )
    size = np.asarray(sublattice)
    q = np.broadcast_to(np.asarray(subsector, dtype=np.int64), size.shape)
    if np.any((q < 0) | (q >= size)):
        raise ValueError(
            f"The subsector {subsector} should be non-negative and smaller than the "
            f"sublattice sizes {sublattice}."
        )
    sector = q * (np.asarray(lattice.shape[1:]) // size)
    return TransND(tuple(int(x) for x in sector))


def _check_paired_spins(sublattice: tuple[int, ...]) -> None:
    """
    Reject the paired states of spins which change the sign under a translation by the
    sublattice size. The pairing is invariant, but the translation along an axis with n
    sublattice cells permutes the N partons in N/n cycles of the length n.
    """
    lattice = get_lattice()
    N = lattice.Nsites
    for axis, (L, size) in enumerate(zip(lattice.shape[1:], sublattice)):
        n = L // size
        if n % 2 == 0 and (N // n) % 2 == 1:
            raise ValueError(
                f"The paired state of {N} spins with the sublattice {sublattice} "
                f"changes the sign under the translation by {size} sites along the axis "
                f"{axis}, instead of being invariant as needed by `use_sublattice=True`. "
                f"Use a `fermion_mf` with the sublattice size {2 * size} along this axis."
            )


class GeneralJastrowMF(RefModel):
    r"""
    A fermionic mean-field state multiplied by a generalized (neural-network) Jastrow
    factor. By default, the wavefunction is the product
    :math:`\psi(n) = J(n)\, \psi_\mathrm{mf}(n)` of the output :math:`J(n)` of an
    arbitrary network ``net`` and the mean-field state :math:`\psi_\mathrm{mf}`.

    With ``use_sublattice=True``, the mean-field state is invariant under the
    translations by a multiple of its sublattice sizes, and the product is
    symmetrized over the translations :math:`T_r` by the displacements :math:`r`
    within one sublattice cell,

    .. math::

        \psi(n) = \frac{1}{N_\mathrm{sub}} \sum_r \chi_r\, J_r(n)\,
        \psi_\mathrm{mf}(T_r n),

    where :math:`N_\mathrm{sub}` is the product of the sublattice sizes,
    :math:`\chi_r` are the characters of the subsector, :math:`J_r(n)` is the
    network output associated with :math:`T_r`, and the fermion sign of the
    translation is included in :math:`\psi_\mathrm{mf}(T_r n)`. A
    translation-covariant factor :math:`J_r(n) = J_0(T_r n)` with :math:`J_0`
    invariant under the translations by the sublattice sizes makes :math:`\psi` the
    momentum projection of :math:`J_0 \psi_\mathrm{mf}`.
    """

    net: Callable[[jax.Array], PsiArray]
    fermion_mf: RefModel
    holomorphic: bool
    _symm: Translation | None

    def __init__(
        self,
        net: Callable[[jax.Array], PsiArray],
        fermion_mf: RefModel,
        use_sublattice: bool = False,
        subsector: int | Sequence[int] = 0,
    ):
        r"""
        :param net:
            The network producing the Jastrow factor. By default, its output is
            one value :math:`J(n)`. With ``use_sublattice=True``, its output is the
            :math:`N_\mathrm{sub}` values :math:`J_r(n)`, ordered as the
            displacements :math:`r` in a C-order array of the sublattice shape,
            e.g. an output of the shape ``sublattice``. The
            channel mean of `~quantax.model.ResConv` built with
            ``trans_symm=Identity()``, averaged over the cells related by the
            translations by the sublattice sizes, is such an output.

        :param fermion_mf:
            The mean-field state :math:`\psi_\mathrm{mf}(n)`, e.g. a fermionic
            mean-field wavefunction. With ``use_sublattice=True`` it should have a
            ``sublattice``, e.g. `~quantax.model.GeneralPf`, `~quantax.model.BCS`,
            and `~quantax.model.GeneralDet`.

        :param use_sublattice:
            Whether to symmetrize the product over the translations within one
            sublattice cell of ``fermion_mf``, default to False. A sublattice of the
            whole lattice sums over all translations. This needs periodic or
            anti-periodic boundaries along all axes, and a mean-field state invariant
            under the translations by the sublattice sizes. The `~quantax.model.GeneralPf`
            and `~quantax.model.BCS` of spins which change the sign instead, see their
            ``sublattice``, are rejected.

        :param subsector:
            The sector :math:`q` of the translations within one sublattice cell
            along each axis, default to 0. Similar to the ``sector`` of
            `~quantax.symmetry.Translation`, the subsector :math:`q` of an axis
            with the sublattice size :math:`s` has the momentum
            :math:`k = 2 \pi q / s`. Complex characters require a complex default
            data type.
        """
        self.net = net
        self.fermion_mf = fermion_mf
        if use_sublattice:
            sublattice = getattr(fermion_mf, "sublattice", None)
            if sublattice is None:
                raise ValueError(
                    "`use_sublattice=True` needs a `fermion_mf` with a sublattice, "
                    f"e.g. `GeneralPf(sublattice={get_lattice().shape[1:]})` for the "
                    "translations of the whole lattice."
                )
            self._symm = _sublattice_symm(sublattice, subsector)
            if not get_sites().is_fermion and isinstance(fermion_mf, (GeneralPf, BCS)):
                _check_paired_spins(sublattice)
        else:
            if np.any(np.asarray(subsector) != 0):
                raise ValueError("`subsector` needs `use_sublattice=True`.")
            self._symm = None
        net_holomorphic = getattr(net, "holomorphic", False)
        mf_holomorphic = getattr(fermion_mf, "holomorphic", False)
        self.holomorphic = net_holomorphic and mf_holomorphic

    @property
    def sublattice(self) -> tuple[int, ...] | None:
        """The sublattice of ``fermion_mf``, None if it has none."""
        return getattr(self.fermion_mf, "sublattice", None)

    def _sub_terms(self, x: jax.Array) -> jax.Array:
        """The entries of the translations within one sublattice cell."""
        sublattice = self.sublattice
        assert sublattice is not None
        x = x.reshape(*get_lattice().shape[1:], *x.shape[1:])
        x = x[tuple(slice(n) for n in sublattice)]
        return x.reshape(-1, *x.shape[len(sublattice) :])

    def __call__(self, s: jax.Array) -> PsiArray:
        """
        Evaluate the wavefunction on a given configuration.
        """
        x_net = self.net(s)
        x_mf = jax.vmap(self.fermion_mf)(self.get_sublattice_spins(s))
        return self.sub_symmetrize(x_net, x_mf, s)

    def get_sublattice_spins(self, s: jax.Array) -> jax.Array:
        """
        Return the configurations :math:`T_r s` translated within one sublattice
        cell, or ``s[None]`` without the sublattice.
        """
        if self._symm is None:
            return s[None]
        return s[self._sub_terms(self._symm._perm)]

    def sub_symmetrize(self, x_net: PsiArray, x_mf: PsiArray, s: jax.Array) -> PsiArray:
        """
        Combine the network output ``x_net`` with the mean-field amplitudes ``x_mf``
        of the configurations given by `get_sublattice_spins` into the wavefunction.
        """
        nterms = x_mf.shape[0]
        if x_net.size != nterms:
            raise ValueError(
                f"Expected the network output of size {nterms}, got the shape "
                f"{x_net.shape}."
            )
        if self._symm is None:
            return x_mf[0] * x_net.reshape(())

        eigval = self._sub_terms(self._symm.character) / nterms
        if self._symm.is_fermion:
            perm = self._sub_terms(self._symm._perm)
            perm_sign = self._sub_terms(self._symm._perm_sign)
            eigval *= _permutation_sign(s, perm, perm_sign)

        x = x_mf * x_net.reshape(-1)
        # as in `Symmetry.symmetrize`, a complex sector must not be cast to a real dtype
        if self._symm._real_character:
            eigval = eigval.real.astype(x.dtype)
        else:
            eigval = eigval.astype(jnp.promote_types(x.dtype, jnp.complex64))
        return (x * eigval).sum()

    def init_internal(self, s: jax.Array) -> tuple[PsiArray, MF_Internal]:
        """
        Return wavefunction and internal values for given input configurations.
        See `~quantax.nn.RefModel` for details.
        """
        x_net = self.net(s)
        s_symm = self.get_sublattice_spins(s)
        x_mf, internal = jax.vmap(self.fermion_mf.init_internal)(s_symm)
        return self.sub_symmetrize(x_net, x_mf, s), internal

    @property
    def required_update_modes(self) -> tuple[str, ...]:
        """
        The required update modes for accelerated ref_forward pass.
        """
        return self.fermion_mf.required_update_modes

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: Literal[False] = False,
    ) -> PsiArray: ...

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: Literal[True],
    ) -> tuple[PsiArray, MF_Internal]: ...

    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: MF_Internal,
        return_update: bool = False,
    ) -> PsiArray | tuple[PsiArray, MF_Internal]:
        """
        Accelerated forward pass through local updates and internal quantities.
        The mean-field states are updated through their own ``ref_forward`` while the
        network factor is recomputed from scratch. See `~quantax.nn.RefModel` for
        details.
        """
        x_net = self.net(s)
        s_symm = self.get_sublattice_spins(s)
        s_old = self.get_sublattice_spins(s_old)
        fn_vmap = eqx.filter_vmap(
            self.fermion_mf.ref_forward, in_axes=(0, 0, None, 0, None)
        )
        if return_update:
            x_mf, internal = fn_vmap(s_symm, s_old, update_mode, internal, True)
            return self.sub_symmetrize(x_net, x_mf, s), internal
        else:
            x_mf = fn_vmap(s_symm, s_old, update_mode, internal, False)
            return self.sub_symmetrize(x_net, x_mf, s)
