from typing import Callable, BinaryIO
from jax.typing import ArrayLike
from pathlib import Path
from functools import partial
from warnings import warn
import jax
import jax.numpy as jnp

from .qngd import StochasticQNGD, ExactQNGD
from .updater import PlainUpdater, SpringUpdater, MarchUpdater, AdamUpdater
from .gradient import EnergyGrad
from .solver import Solver, pinvh_solve
from ..state import Variational, VS_TYPE
from ..operator import Operator
from ..sampler import Samples
from ..symmetry import Symmetry
from ..utils import (
    chunk_map,
    gram,
    matmul,
    double_precision,
    precision_context,
    to_distributed_array,
)
from ..utils.linalg import _gram_blocks, _merge_gram


class SR(StochasticQNGD):
    r"""
    Stochastic reconfiguration (SR). By default, this optimizer automatically chooses between
    `SR <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.80.4558>`_ and
    `MinSR <https://www.nature.com/articles/s41567-024-02566-1>`_
    based on the number of samples and parameters.
    """

    def __init__(
        self,
        state: Variational,
        hamiltonian: Operator,
        imag_time: bool = True,
        solver: Solver | Callable[..., jax.Array] | None = None,
        file: str | Path | BinaryIO | None = None,
        clip: float | None = None,
    ):
        r"""
        :param state:
            Variational state to be optimized.

        :param hamiltonian:
            The Hamiltonian for the evolution.

        :param imag_time:
            Whether to use imaginary-time evolution.

        :param solver:
            The numerical solver for the matrix inverse, a `~quantax.optimizer.Solver`
            or a function of A and b, default to `~quantax.optimizer.auto_shift_eig`.

        :param file:
            The file with stored buffers of the optimizer.

        :param clip:
            Local-energy clipping passed to `~quantax.optimizer.EnergyGrad`,
            default to None, which disables clipping. Keep it disabled for real-time
            evolution (``imag_time=False``), where clipping biases the dynamics.
        """
        grad = EnergyGrad(hamiltonian, clip)
        updater = PlainUpdater(solver)
        StochasticQNGD.__init__(self, state, grad, imag_time, updater, file)


class SPRING(StochasticQNGD):
    r"""
    `SPRING optimizer <https://doi.org/10.1016/j.jcp.2024.113351>`_.
    This is a variant of SR with momentum.

    The momentum makes large steps possible, so it is recommended to constrain
    the norm of the applied update in the training loop (see the note in
    `~quantax.optimizer.MARCH`).
    """

    def __init__(
        self,
        state: Variational,
        hamiltonian: Operator,
        imag_time: bool = True,
        solver: Solver | Callable[..., jax.Array] | None = None,
        file: str | Path | BinaryIO | None = None,
        mu: float = 0.9,
        clip: float | None = None,
    ):
        r"""
        Initialize the SPRING optimizer.

        :param state:
            Variational state to be optimized.

        :param hamiltonian:
            The Hamiltonian for the evolution.

        :param imag_time:
            Whether to use imaginary-time evolution.

        :param solver:
            The numerical solver for the matrix inverse, a `~quantax.optimizer.Solver`
            or a function of A and b, default to `~quantax.optimizer.auto_shift_eig`.

        :param file:
            The file with stored buffers of the optimizer.

        :param mu:
            The momentum factor.

        :param clip:
            Local-energy clipping passed to `~quantax.optimizer.EnergyGrad`,
            default to None, which disables clipping.
        """
        grad = EnergyGrad(hamiltonian, clip)
        updater = SpringUpdater(solver, mu)
        StochasticQNGD.__init__(self, state, grad, imag_time, updater, file)


class MARCH(StochasticQNGD):
    """
    `MARCH optimizer <https://arxiv.org/abs/2507.02644>`_.
    This is a variant of SR with first and second order momentum (like Adam).

    The recommended usage follows the original paper: unit learning rate with a
    norm constraint on the applied update as the step-size control, e.g.

    .. code-block:: python

        step = optimizer.get_step(samples)
        c = C0 / (1 + max(t - t0, 0) / T)  # constraint schedule
        state.update(step * min(1, c / jnp.linalg.norm(step)))

    The constraint should be of order 1 (the paper uses ``C0=0.1``; values up to
    ~1 are typically stable, while unconstrained momentum steps can diverge).
    """

    def __init__(
        self,
        state: Variational,
        hamiltonian: Operator,
        imag_time: bool = True,
        solver: Solver | Callable[..., jax.Array] | None = None,
        file: str | Path | BinaryIO | None = None,
        mu: float = 0.95,
        beta: float = 0.995,
        clip: float | None = None,
    ):
        r"""
        Initialize the MARCH optimizer.

        :param state:
            Variational state to be optimized.

        :param hamiltonian:
            The Hamiltonian for the evolution.

        :param imag_time:
            Whether to use imaginary-time evolution.

        :param solver:
            The numerical solver for the matrix inverse, a `~quantax.optimizer.Solver`
            or a function of A and b, default to `~quantax.optimizer.auto_shift_eig`.

        :param file:
            The file with stored buffers of the optimizer.

        :param mu:
            The first order momentum factor.

        :param beta:
            The second order momentum factor.

        :param clip:
            Local-energy clipping passed to `~quantax.optimizer.EnergyGrad`,
            default to None, which disables clipping. The MARCH paper uses 5.0.
        """
        grad = EnergyGrad(hamiltonian, clip)
        updater = MarchUpdater(solver, mu, beta)
        StochasticQNGD.__init__(self, state, grad, imag_time, updater, file)


class AdamSR(StochasticQNGD):
    """
    AdamSR optimizer.
    This is a variant of SR with first and second order momentum (like Adam).
    The time cost is roughly twice of SR.

    For converged energies, decay the learning rate in the training loop, e.g.
    ``lr / (1 + max(t - t0, 0) / t0)``. Constraining the norm of the applied
    update (see `~quantax.optimizer.MARCH`) helps at the beginning of the training.
    """

    def __init__(
        self,
        state: Variational,
        hamiltonian: Operator,
        imag_time: bool = True,
        solver: Solver | Callable[..., jax.Array] | None = None,
        file: str | Path | BinaryIO | None = None,
        mu: float = 0.95,
        beta: float = 0.995,
        clip: float | None = None,
    ):
        r"""
        Initialize the AdamSR optimizer.

        :param state:
            Variational state to be optimized.

        :param hamiltonian:
            The Hamiltonian for the evolution.

        :param imag_time:
            Whether to use imaginary-time evolution.

        :param solver:
            The numerical solver for the matrix inverse, a `~quantax.optimizer.Solver`
            or a function of A and b, default to `~quantax.optimizer.auto_shift_eig`.

        :param file:
            The file with stored buffers of the optimizer.

        :param mu:
            The first order momentum factor.

        :param beta:
            The second order momentum factor.

        :param clip:
            Local-energy clipping passed to `~quantax.optimizer.EnergyGrad`,
            default to None, which disables clipping.
        """
        grad = EnergyGrad(hamiltonian, clip)
        updater = AdamUpdater(solver, mu, beta)
        StochasticQNGD.__init__(self, state, grad, imag_time, updater, file)


class ER(ExactQNGD):
    r"""
    Exact reconfiguration, performed by a full summation in the whole Hilbert space.
    This is only available in small systems.
    """

    def __init__(
        self,
        state: Variational,
        hamiltonian: Operator,
        imag_time: bool = True,
        solver: Solver | Callable[..., jax.Array] | None = None,
        symm: Symmetry | None = None,
    ):
        r"""
        :param state:
            Variational state to be optimized.

        :param hamiltonian:
            The Hamiltonian for the evolution.

        :param imag_time:
            Whether to use imaginary-time evolution, default to True.

        :param solver:
            The numerical solver for the matrix inverse, a `~quantax.optimizer.Solver`
            or a function of A and b, default to `~quantax.optimizer.auto_shift_eig`.

        :param symm:
            Symmetry used to construct the Hilbert space, default to be the symmetry
            of the variational state.
        """
        grad = EnergyGrad(hamiltonian)
        ExactQNGD.__init__(self, state, grad, imag_time, PlainUpdater(solver), symm)


class TimeEvol(SR):
    r"""
    Time evolution optimizer, equivalent to real-time `~quantax.optimizer.SR`.
    This optimizer assumes the number of samples is more than the number of parameters,
    and is more memory-efficient than `~quantax.optimizer.SR` when this is the case.

    The samples must be drawn from :math:`|\psi|^2`, i.e. by a sampler with the default
    ``reweight=2``.
    """

    def __init__(
        self,
        state: Variational,
        hamiltonian: Operator,
        solver: Solver | Callable[..., jax.Array] | None = None,
    ):
        """
        :param state:
            Variational state to be evolved.

        :param hamiltonian:
            Hamiltonian operator for time evolution.

        :param solver:
            The numerical solver for :math:`Sx = F`, default to
            `~quantax.optimizer.pinvh_solve`. It receives :math:`S` and :math:`F` in
            double precision.
        """

        if solver is None:
            solver = pinvh_solve()
        # clip=None: local-energy clipping is a biased operation that would
        # introduce a systematic error in the real-time dynamics
        super().__init__(state, hamiltonian, imag_time=False, solver=solver, clip=None)
        self._max_parallel = state._backward_chunk
        self._energy = None
        self._VarE = None

    @property
    def energy(self) -> ArrayLike | None:
        """Energy of the current step."""
        return self._energy

    @property
    def VarE(self) -> ArrayLike | None:
        r"""Energy variance :math:`\left< (H - E)^2 \right>` of the current step."""
        return self._VarE

    def _check_reweight(self, samples: Samples) -> None:
        """
        Raise if the samples are reweighted, i.e. unless every r is close to 1, or
        exactly 0.
        """
        r = samples.r
        if r is None:
            return
        # The tolerance is far above the numerical noise of r, e.g. from a
        # low-precision forward pass of the sampler reweighted towards the direct
        # forward pass, and far below the spread of r from a sampler with
        # reweight != 2. r is 0 for samples whose |psi|^2 / prob is not finite.
        is_close = jnp.isclose(r, 1.0, rtol=0.1, atol=0.0) | (r == 0)
        if not jnp.all(is_close):
            raise ValueError("TimeEvol is only for non-reweighted samples")

    def _get_unweighted_Ebar(self, samples: Samples) -> jax.Array:
        """
        The right-hand side i Ebar of real-time evolution, in the rows of the Jacobian,
        from the samples with r = 1. The energy and its variance are stored.
        """
        # Ebar is computed from a view of the samples without prob and r. psi filled in
        # place by Oloc is passed back to the samples for the reweighting check.
        unweighted = Samples(
            samples.spins, psi=samples.psi, state_internal=samples.state_internal
        )
        Ebar = self.get_Ebar(unweighted)
        if samples.psi is None:
            samples.psi = unweighted.psi
        if samples.psi is None and samples.prob is not None:
            # not filled by a diagonal operator, but required by r
            samples.psi = self._state(samples.spins)
        samples.update_r()
        self._check_reweight(samples)
        self._energy = getattr(self._grad, "energy", None)
        self._VarE = getattr(self._grad, "VarE", None)
        return self._prepare_Ebar(Ebar)

    def _get_SF_direct(self, samples: Samples) -> tuple[jax.Array, jax.Array]:
        Ebar = self._get_unweighted_Ebar(samples)
        Obar = self.get_Obar(samples.spins)  # with r = 1 like Ebar
        # S and F in double precision, from the Jacobian in its own dtype
        dtype = double_precision(Obar.dtype)
        with precision_context(jnp.float64):
            Smat = gram(Obar, dtype=dtype)
            Fvec = matmul(Obar, Ebar, adjoint=True, dtype=dtype)
        return Smat, Fvec

    def _get_SF_indirect(self, samples: Samples) -> tuple[jax.Array, jax.Array]:
        ndevices = jax.device_count()
        # The real Jacobian with the real and imaginary parts of each sample in two
        # rows gives the real parts of S and F only, see VS_TYPE.
        real_rows = self.vs_type != VS_TYPE.real_or_holomorphic
        rows = 2 if real_rows else 1
        # the entries of the rows of each sample
        Ebar = self._get_unweighted_Ebar(samples).reshape(-1, rows)

        x64 = jax.config.jax_enable_x64

        def partial_sums(spins, e):
            # The sums of S, F and the Jacobian over a chunk of every device, in
            # double precision unlike the Jacobian, which isn't held for all samples.
            with jax.enable_x64(x64):  # the model in the setting of the user
                Omat = self._state.jacobian(spins)
            nparams = Omat.shape[1]
            dtype = double_precision(Omat.dtype)
            Omat = Omat.reshape(ndevices, -1, rows, nparams)
            # NaNs are zeroed and their samples counted as in `get_Obar`
            n_nan = jnp.count_nonzero(jnp.any(jnp.isnan(Omat), axis=(2, 3)))
            Omat = jnp.where(jnp.isnan(Omat), 0, Omat)
            # in double precision, as S below needs the mean of the rows it sums
            Osum = jnp.sum(Omat, axis=1, dtype=dtype)
            Omat = Omat.reshape(ndevices, -1, nparams)
            # S and F of every device, from its matrix and its column of e. Half of S,
            # merged in the end, whose products convert the matrix themselves.
            Smat = _gram_blocks(Omat, False, dtype)
            Omat = Omat.astype(dtype)
            e = e.reshape(ndevices, -1, 1)
            Fvec = matmul(Omat, e, adjoint=True)[..., 0]
            return Smat, Fvec, Osum, n_nan

        # Summed over the chunks in double precision. The last chunk is shorter if
        # the samples of a device aren't a multiple of the chunk size.
        with precision_context(jnp.float64):
            fn = chunk_map(partial_sums, out_axes=None, chunk_size=self._max_parallel)
            Smat, Fvec, Osum, n_nan = fn(samples.spins, Ebar)
            if n_nan > 0 and jax.process_index() == 0:
                warn(f"{n_nan} sample(s) with NaN detected in the Jacobian matrix.")
            nsamples = samples.nsamples
            Omean = jnp.sum(Osum, axis=0) / nsamples
            # The Jacobian of F is centered with the sum of Ebar, which doesn't vanish
            # in its own precision. Without this term F leaves the range of S.
            Esum = jnp.sum(Ebar, axis=0, dtype=Omean.dtype)
            Fvec = jnp.sum(Fvec, axis=0) - matmul(Omean, Esum, adjoint=True)
            Fvec = Fvec / nsamples**0.5  # Ebar is normalized like Obar
            # minus S of the rows of the mean, see VS_TYPE
            center = lambda S, Sm: jnp.sum(S, axis=0) / nsamples - Sm
            Smat = jax.tree.map(center, Smat, _gram_blocks(Omean, False, Omean.dtype))
            Smat = _merge_gram(Smat)
        self._Omean = Omean
        return Smat, Fvec

    def get_SF(self, samples: Samples) -> tuple[jax.Array, jax.Array]:
        r"""
        Compute :math:`S = \bar O^\dagger \bar O` and
        :math:`F = i \bar O^\dagger \bar \epsilon` with the given samples, in double
        precision also if x64 is disabled in JAX. Unless the state is real or
        holomorphic, only their real parts are returned, which form the equation of the
        real parameters, see `~quantax.state.VS_TYPE`.
        """
        m = self._max_parallel
        if m is None or samples.nsamples <= m * jax.device_count():
            return self._get_SF_direct(samples)
        else:
            return self._get_SF_indirect(samples)

    @partial(jax.jit, static_argnums=0)
    def solve_SF(self, Smat: jax.Array, Fvec: jax.Array) -> jax.Array:
        r"""
        Solve the time evolution equation :math:`S \dot\theta = F` for the
        parameter update, given the matrix :math:`S` and vector :math:`F` from
        `~quantax.optimizer.TimeEvol.get_SF`.
        """
        # the solvers of quantax enter the precision of their dtype themselves
        with precision_context(jnp.float64):
            step = self.solver(Smat, Fvec)
        return self._params_step(step)

    def get_step(self, samples: Samples | jax.Array) -> jax.Array:
        if not isinstance(samples, Samples):
            samples = Samples(to_distributed_array(samples))

        Smat, Fvec = self.get_SF(samples)
        step = self.solve_SF(Smat, Fvec)
        return step
