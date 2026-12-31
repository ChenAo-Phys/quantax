from typing import Optional
from functools import partial
from jax.typing import ArrayLike
from warnings import warn
import jax
import jax.numpy as jnp

from ..state import State, Variational, DenseState, VS_TYPE
from ..sampler import Samples
from ..operator import Operator
from ..symmetry import Symmetry
from ..utils import array_extend, to_distributed_array, where, isfinite
from ..global_defs import get_default_dtype


@jax.jit
def _interleave(z: jax.Array) -> jax.Array:
    # The real and imaginary parts of each entry of z in adjacent entries of its last
    # axis. The two parts of a sample are on the same device.
    return jnp.stack([z.real, z.imag], axis=-1).reshape(*z.shape[:-1], -1)


def _to_rows(Ebar: jax.Array, vs_type: VS_TYPE) -> jax.Array:
    # an entry for each row of the Jacobian of a state of this type, see VS_TYPE
    if vs_type == VS_TYPE.real_or_holomorphic:
        return Ebar
    return _interleave(Ebar)


@partial(jax.jit, static_argnums=3)
def _Eloc_to_Ebar(
    Eloc: jax.Array, r: ArrayLike | None, clip: float | None, vs_type: VS_TYPE
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    # Ebar of `EnergyGrad.get_Ebar` from the local energies, with the energy, its
    # variance and the number of excluded samples. None is the trivial reweighting
    # factor r = 1.
    r = 1 if r is None else r
    valid = jnp.isfinite(Eloc) & jnp.isfinite(r)
    n_invalid = Eloc.size - jnp.count_nonzero(valid)

    real_dtype = jnp.finfo(Eloc.dtype).dtype
    weight = jnp.where(valid, r, 0).astype(real_dtype)
    norm = jnp.mean(weight)
    Emean = jnp.mean(jnp.where(valid, Eloc, 0) * weight) / norm
    # invalid samples are pinned at Emean so they pass the clip with d = 0
    Eloc = jnp.where(valid, Eloc, Emean)
    Evar = jnp.abs(Eloc - Emean) ** 2
    VarE = (jnp.mean(Evar * weight) / norm).real

    if clip is not None:
        sigma = jnp.sqrt(VarE)
        d = Eloc - Emean
        if jnp.iscomplexobj(Eloc):
            d_real = jnp.clip(d.real, -clip * sigma, clip * sigma)
            d_imag = jnp.clip(d.imag, -clip * sigma, clip * sigma)
            d = d_real + 1j * d_imag
        else:
            d = jnp.clip(d, -clip * sigma, clip * sigma)
        Eloc = Emean + d

    Eloc -= jnp.mean(Eloc)
    Eloc *= jnp.sqrt(weight / Eloc.size)
    return _to_rows(Eloc, vs_type), Emean.real, VarE, n_invalid


class EnergyGrad:
    r"""
    Energy gradient source defining :math:`\bar \epsilon` from the local energies
    of a Hamiltonian, used for ground-state search and time evolution.
    """

    def __init__(self, hamiltonian: Operator, clip: Optional[float] = None):
        r"""
        :param hamiltonian:
            The Hamiltonian for the evolution.

        :param clip:
            Clipping the local energies to :math:`\bar E \pm c \sigma` to avoid
            divergence, default to None, which disables clipping. The real and imaginary
            parts are clipped independently, with :math:`\sigma = \sqrt{\mathrm{VarE}}`.
            The reported `~quantax.optimizer.EnergyGrad.energy` and
            `~quantax.optimizer.EnergyGrad.VarE` are not clipped.

            Clipping is a biased operation. It may stabilize ground-state search, but
            it's not suitable for real-time evolution.
        """
        self._hamiltonian = hamiltonian
        self._energy = None
        self._VarE = None
        self._clip = clip

    @property
    def hamiltonian(self) -> Operator:
        """The Hamiltonian for the evolution."""
        return self._hamiltonian

    @property
    def energy(self) -> ArrayLike | None:
        """Energy of the current step."""
        return self._energy

    @property
    def VarE(self) -> ArrayLike | None:
        r"""Energy variance :math:`\left< (H - E)^2 \right>` of the current step."""
        return self._VarE

    def get_Ebar(self, state: Variational, samples: Samples | jax.Array) -> jax.Array:
        r"""
        Compute :math:`\bar \epsilon` for given samples. The local energy is
        :math:`E_{loc, s} = \sum_{s'} \frac{\psi_{s'}}{\psi_s} \left< s|H|s' \right>`,
        and :math:`\bar \epsilon` is defined as
        :math:`\bar \epsilon = \frac{1}{\sqrt{N_s}} (E_{loc, s} - \left<E_{loc, s}\right>)`.
        For non-holomorphic and real-to-complex states it is real, with the real and
        imaginary parts of each sample in adjacent entries like the rows of the
        Jacobian, see `~quantax.state.VS_TYPE`.

        Samples with non-finite local energy are excluded with a warning.
        """
        if not isinstance(samples, Samples):
            samples = Samples(to_distributed_array(samples))

        Eloc = self._hamiltonian.Oloc(state, samples).astype(get_default_dtype())
        # the reweighting factor is updated in place by Oloc
        Ebar, self._energy, self._VarE, n_invalid = _Eloc_to_Ebar(
            Eloc, samples.r, self._clip, state.vs_type
        )
        if n_invalid > 0 and jax.process_index() == 0:
            warn(f"{n_invalid} sample(s) with non-finite local energy excluded.")
        return Ebar

    def get_Ebar_dense(
        self, state: Variational, psi: jax.Array, symm: Symmetry, Ns: int
    ) -> jax.Array:
        r"""
        Compute :math:`\bar \epsilon = (H - E) \psi` for the normalized wave
        function ``psi`` of ``state`` given in the full Hilbert space of ``symm``,
        whose first ``Ns`` entries are the physical amplitudes. The real and imaginary
        parts are arranged as in `~quantax.optimizer.EnergyGrad.get_Ebar`.
        """
        dense = DenseState(psi[:Ns], symm)
        H_psi = self._hamiltonian @ dense
        energy = dense @ H_psi
        self._energy = jnp.asarray(energy.real)
        Ebar = H_psi - dense * energy
        Ebar = jnp.asarray(Ebar.psi)
        return _to_rows(array_extend(Ebar, psi.size), state.vs_type)


class OverlapGrad:
    r"""
    Overlap gradient source defining :math:`\bar \epsilon` from the amplitude
    ratios with a target state, used for supervised wave function optimization.
    """

    def __init__(self, target_state: State, clip: Optional[float] = None):
        r"""
        :param target_state:
            The target state to be approximated.

        :param clip:
            The clipping value of the centered amplitude ratios, default to no
            clipping.
        """
        self._target_state = target_state
        self._clip = clip
        self._target_psi = None

    @property
    def target_state(self) -> State:
        """The target state to be approximated."""
        return self._target_state

    def get_Ebar(self, state: Variational, samples: Samples | jax.Array) -> jax.Array:
        r"""
        Compute :math:`\bar \epsilon` from the normalized amplitude ratios
        :math:`\phi_s / \psi_s` for given samples. For non-holomorphic and
        real-to-complex states it is real, with the real and imaginary parts of each
        sample in adjacent entries like the rows of the Jacobian, see
        `~quantax.state.VS_TYPE`.

        Samples with non-finite amplitude ratio are excluded with a warning.
        """
        if not isinstance(samples, Samples):
            samples = Samples(to_distributed_array(samples))

        if samples.psi is None:
            samples.psi = state(samples.spins)
        samples.update_r()
        psi = samples.psi
        r = 1 if samples.r is None else samples.r

        phi = self._target_state(samples.spins)
        ratio = phi / psi
        valid = isfinite(ratio) & jnp.isfinite(r)
        n_invalid = valid.size - jnp.count_nonzero(valid)
        if n_invalid > 0 and jax.process_index() == 0:
            warn(f"{n_invalid} sample(s) with non-finite amplitude ratio excluded.")

        real_dtype = jnp.finfo(get_default_dtype()).dtype
        weight = jnp.where(valid, r, 0).astype(real_dtype)
        norm = jnp.mean(weight)
        ratio = where(valid, ratio, 0)
        ratio_mean = (ratio * weight).mean() / norm
        ratio = jnp.asarray(ratio / ratio_mean) - 1
        ratio = jnp.where(valid, ratio, 0)
        if self._clip is not None:
            if jnp.iscomplexobj(ratio):
                ratio_real = jnp.clip(ratio.real, -self._clip, self._clip)
                ratio_imag = jnp.clip(ratio.imag, -self._clip, self._clip)
                ratio = ratio_real + 1j * ratio_imag
            else:
                ratio = jnp.clip(ratio, -self._clip, self._clip)
        Ebar = -ratio * jnp.sqrt(weight / samples.nsamples)
        return _to_rows(Ebar, state.vs_type)

    def get_Ebar_dense(
        self,
        state: Variational,
        psi: jax.Array,
        symm: Symmetry,
        Ns: int | None = None,
    ) -> jax.Array:
        r"""
        Compute :math:`\bar \epsilon = \psi - \phi / \left<\psi|\phi\right>` for
        the normalized wave function ``psi`` of ``state`` given in the full Hilbert
        space of ``symm``, whose first ``Ns`` entries are the physical amplitudes. The
        real and imaginary parts are arranged as in
        `~quantax.optimizer.OverlapGrad.get_Ebar`.
        """
        if self._target_psi is None:
            self._target_psi = jnp.asarray(self._target_state.todense(symm).psi)
        if Ns is None:
            Ns = psi.size

        target_psi = self._target_psi
        Ebar = psi[:Ns] - target_psi / jnp.vdot(psi[:Ns], target_psi)
        return _to_rows(array_extend(Ebar, psi.size), state.vs_type)
