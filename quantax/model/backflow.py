from typing import Callable
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
import equinox as eqx
import fermix
from ..global_defs import get_sites
from ..nn import fermion_idx, fermion_inverse_sign
from ..utils import LogArray


def _spinful_nparticles(name: str, equal: bool) -> None:
    sites = get_sites()
    Nparticles = sites.Nparticles
    if not (sites.is_spinful and isinstance(Nparticles, tuple)):
        raise ValueError(
            f"{name} only works for spinful systems with specified numbers of spin-up "
            "and spin-down particles."
        )
    if equal and Nparticles[0] != Nparticles[1]:
        raise ValueError(
            f"{name} only works for equal numbers of spin-up and spin-down particles. "
            f"Got Nparticles={Nparticles}."
        )


class GeneralDetBackflow(eqx.Module):
    r"""
    General determinant backflow :math:`\psi(n) = \mathrm{det}(n \star U(n))`, where
    the orbitals :math:`U(n)` of shape (Nfmodes, Ntotal) are the output of a neural
    network and :math:`\star` slices the rows of the occupied modes.
    """

    net: Callable[[jax.Array], jax.Array]
    dtype: DTypeLike | None

    def __init__(
        self,
        net: Callable[[jax.Array], jax.Array],
        dtype: DTypeLike | None = None,
    ):
        """
        Initialize the GeneralDetBackflow model.

        :param net:
            The backflow network, whose output is :math:`U(n)` of shape
            (Nfmodes, Ntotal).

        :param dtype:
            The data type to which the network output is cast. ``None`` keeps the
            data type of the network output.
        """
        if get_sites().Ntotal is None:
            raise ValueError("Determinant should have a fixed amount of particles.")
        self.net = net
        self.dtype = dtype

    def __call__(self, s: jax.Array) -> LogArray:
        sites = get_sites()
        idx = fermion_idx(s)
        U = jnp.asarray(self.net(s))
        shape = (sites.Nfmodes, len(idx))
        if U.shape != shape:
            raise ValueError(
                f"Expected the network output of shape {shape}, got {U.shape}."
            )
        if self.dtype is not None:
            U = U.astype(self.dtype)
        sign, logabs = fermix.slogdet(U[idx, :])
        return LogArray(sign, logabs) * fermion_inverse_sign(s)


class RestrictedDetBackflow(eqx.Module):
    r"""
    Restricted determinant backflow
    :math:`\psi(n) = \mathrm{det}(n_\uparrow \star U(n)) \mathrm{det}(n_\downarrow \star U(n))`,
    where the orbitals :math:`U(n)` of shape (Nsites, Nup) are the output of a neural
    network. Only works for spinful systems with equal numbers of spin-up and
    spin-down particles.
    """

    net: Callable[[jax.Array], jax.Array]
    dtype: DTypeLike | None

    def __init__(
        self,
        net: Callable[[jax.Array], jax.Array],
        dtype: DTypeLike | None = None,
    ):
        """
        Initialize the RestrictedDetBackflow model.

        :param net:
            The backflow network, whose output is :math:`U(n)` of shape
            (Nsites, Nup).

        :param dtype:
            The data type to which the network output is cast. ``None`` keeps the
            data type of the network output.
        """
        _spinful_nparticles("RestrictedDetBackflow", equal=True)
        self.net = net
        self.dtype = dtype

    def __call__(self, s: jax.Array) -> LogArray:
        idx_up, idx_dn = fermion_idx(s, separate_spins=True)
        U = jnp.asarray(self.net(s))
        shape = (get_sites().Nsites, idx_up.size)
        if U.shape != shape:
            raise ValueError(
                f"Expected the network output of shape {shape}, got {U.shape}."
            )
        if self.dtype is not None:
            U = U.astype(self.dtype)
        sign_up, logabs_up = fermix.slogdet(U[idx_up, :])
        sign_dn, logabs_dn = fermix.slogdet(U[idx_dn, :])
        psi = LogArray(sign_up, logabs_up) * LogArray(sign_dn, logabs_dn)
        return psi * fermion_inverse_sign(s)


class UnrestrictedDetBackflow(eqx.Module):
    r"""
    Unrestricted determinant backflow
    :math:`\psi(n) = \mathrm{det}(n_\uparrow \star U_\uparrow(n))
    \mathrm{det}(n_\downarrow \star U_\downarrow(n))`,
    where the orbitals :math:`U_\uparrow(n)` and :math:`U_\downarrow(n)` of shapes
    (Nsites, Nup) and (Nsites, Ndown) are the two outputs of a neural network.
    Only works for spinful systems with specified numbers of spin-up and spin-down
    particles.
    """

    net: Callable[[jax.Array], tuple[jax.Array, jax.Array]]
    dtype: DTypeLike | None

    def __init__(
        self,
        net: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
        dtype: DTypeLike | None = None,
    ):
        """
        Initialize the UnrestrictedDetBackflow model.

        :param net:
            The backflow network, whose output is the tuple
            :math:`(U_\\uparrow(n), U_\\downarrow(n))` of shapes (Nsites, Nup) and
            (Nsites, Ndown).

        :param dtype:
            The data type to which the network outputs are cast. ``None`` keeps the
            data type of the network outputs.
        """
        _spinful_nparticles("UnrestrictedDetBackflow", equal=False)
        self.net = net
        self.dtype = dtype

    def __call__(self, s: jax.Array) -> LogArray:
        N = get_sites().Nsites
        idx_up, idx_dn = fermion_idx(s, separate_spins=True)
        Uup, Udn = (jnp.asarray(U) for U in self.net(s))
        shape_up = (N, idx_up.size)
        shape_dn = (N, idx_dn.size)
        if Uup.shape != shape_up:
            raise ValueError(
                f"Expected the network output of shape {shape_up}, got {Uup.shape}."
            )
        if Udn.shape != shape_dn:
            raise ValueError(
                f"Expected the network output of shape {shape_dn}, got {Udn.shape}."
            )
        if self.dtype is not None:
            Uup = Uup.astype(self.dtype)
            Udn = Udn.astype(self.dtype)
        sign_up, logabs_up = fermix.slogdet(Uup[idx_up, :])
        sign_dn, logabs_dn = fermix.slogdet(Udn[idx_dn, :])
        psi = LogArray(sign_up, logabs_up) * LogArray(sign_dn, logabs_dn)
        return psi * fermion_inverse_sign(s)


class GeneralPfBackflow(eqx.Module):
    r"""
    General Pfaffian backflow :math:`\psi(n) = \mathrm{pf}(n \star F(n) \star n)`,
    where the antisymmetric matrix :math:`F(n)` of shape (Nfmodes, Nfmodes) is the
    antisymmetric part of the output of a neural network and :math:`\star` slices the
    rows and columns of the occupied modes.
    """

    net: Callable[[jax.Array], jax.Array]
    dtype: DTypeLike | None

    def __init__(
        self,
        net: Callable[[jax.Array], jax.Array],
        dtype: DTypeLike | None = None,
    ):
        """
        Initialize the GeneralPfBackflow model.

        :param net:
            The backflow network, whose output is a matrix :math:`G(n)` of shape
            (Nfmodes, Nfmodes), and :math:`F(n) = (G(n) - G(n)^T) / 2`.

        :param dtype:
            The data type to which the network output is cast. ``None`` keeps the
            data type of the network output.
        """
        if get_sites().Ntotal is None:
            raise ValueError("Pfaffian should have a fixed amount of particles.")
        self.net = net
        self.dtype = dtype

    def __call__(self, s: jax.Array) -> LogArray:
        M = get_sites().Nfmodes
        idx = fermion_idx(s)
        G = jnp.asarray(self.net(s))
        if G.shape != (M, M):
            raise ValueError(
                f"Expected the network output of shape {(M, M)}, got {G.shape}."
            )
        if self.dtype is not None:
            G = G.astype(self.dtype)
        G = G[idx, :][:, idx]
        sign, logabs = fermix.slogpf((G - G.T) / 2)
        return LogArray(sign, logabs) * fermion_inverse_sign(s)


class BCS_Backflow(eqx.Module):
    r"""
    BCS backflow
    :math:`\psi(n) = \mathrm{det}(n_\uparrow \star F(n) \star n_\downarrow)`, where the
    pairing matrix :math:`F(n)` of shape (Nsites, Nsites) is the output of a neural
    network, and :math:`\star` slices the rows of the occupied spin-up sites and the
    columns of the occupied spin-down sites. Only works for spinful systems with equal
    numbers of spin-up and spin-down particles.
    """

    net: Callable[[jax.Array], jax.Array]
    dtype: DTypeLike | None

    def __init__(
        self,
        net: Callable[[jax.Array], jax.Array],
        dtype: DTypeLike | None = None,
    ):
        """
        Initialize the BCS_Backflow model.

        :param net:
            The backflow network, whose output is :math:`F(n)` of shape
            (Nsites, Nsites).

        :param dtype:
            The data type to which the network output is cast. ``None`` keeps the
            data type of the network output.
        """
        _spinful_nparticles("BCS_Backflow", equal=True)
        self.net = net
        self.dtype = dtype

    def __call__(self, s: jax.Array) -> LogArray:
        N = get_sites().Nsites
        idx_up, idx_dn = fermion_idx(s, separate_spins=True)
        F = jnp.asarray(self.net(s))
        if F.shape != (N, N):
            raise ValueError(
                f"Expected the network output of shape {(N, N)}, got {F.shape}."
            )
        if self.dtype is not None:
            F = F.astype(self.dtype)
        F = F[idx_up, :][:, idx_dn]
        sign, logabs = fermix.slogdet(F)
        n = F.shape[0]
        sign *= (-1) ** (n * (n - 1) // 2)
        return LogArray(sign, logabs) * fermion_inverse_sign(s)
