from typing import BinaryIO
from jax.typing import ArrayLike
from pathlib import Path
from functools import partial
from warnings import warn
import jax
import jax.numpy as jnp
import equinox as eqx

from .solver import Solver, SOLVER_TYPE
from .updater import Updater, PlainUpdater
from .gradient import EnergyGrad, OverlapGrad
from ..state import Variational, VS_TYPE
from ..sampler import Samples
from ..operator import Operator
from ..symmetry import Symmetry
from ..utils import (
    ints_to_array,
    to_replicated_numpy,
    to_replicated_array,
    filter_tree_map,
    array_extend,
    to_distributed_array,
    to_columns,
)
from ..global_defs import get_default_dtype, get_real_dtype, is_default_cpl


class QNGD:
    r"""
    Base class of quantum natural gradient descent. It solves the linear equation
    :math:`\bar O \dot \theta = \bar \epsilon`, in which :math:`\bar O` is the
    centered Jacobian matrix and :math:`\bar \epsilon` is defined by the
    gradient source ``grad``. The behavior is composed from three pluggable
    parts: the gradient source (e.g. `~quantax.optimizer.EnergyGrad`), the
    ``updater`` strategy (e.g. `~quantax.optimizer.SpringUpdater`), and the
    numerical solver held by the updater.
    """

    def __init__(
        self,
        state: Variational,
        grad: EnergyGrad | OverlapGrad,
        imag_time: bool = True,
        updater: Updater | None = None,
        file: str | Path | BinaryIO | None = None,
    ):
        r"""
        :param state:
            Variational state to be optimized.

        :param grad:
            The gradient source defining :math:`\bar \epsilon`, e.g.
            `~quantax.optimizer.EnergyGrad` or `~quantax.optimizer.OverlapGrad`.

        :param imag_time:
            Whether to use imaginary-time evolution.

        :param updater:
            The update strategy applied around the equation solve, which holds the
            solver, default to `~quantax.optimizer.PlainUpdater` with
            `~quantax.optimizer.auto_shift_eig`.

        :param file:
            The file with stored buffers of the optimizer.
        """
        self._state = state
        self._grad = grad
        self._imag_time = imag_time
        if updater is None:
            updater = PlainUpdater()
        self._updater = updater

        # the steps of the real equation of these states are real, see `Updater`
        nparams = state.nparams
        dtype = jnp.dtype(get_default_dtype())
        if state.vs_type == VS_TYPE.non_holomorphic:
            nparams *= 2
        if state.vs_type != VS_TYPE.real_or_holomorphic:
            dtype = jnp.finfo(dtype).dtype
        self._ncols = nparams  # the columns of Obar without appended zero columns
        self._buffers = updater.init(nparams, dtype)
        if file is not None:
            self._buffers = eqx.tree_deserialise_leaves(file, self._buffers)
        self._buffers = filter_tree_map(to_replicated_array, self._buffers)

    @property
    def state(self) -> Variational:
        """Variational state to be optimized."""
        return self._state

    @property
    def holomorphic(self) -> bool:
        """Whether the state is holomorphic."""
        return self._state._holomorphic

    @property
    def vs_type(self) -> VS_TYPE:
        """The vs_type of the state, see `~quantax.state.VS_TYPE`."""
        return self._state.vs_type

    @property
    def imag_time(self) -> bool:
        """Whether to use imaginary-time evolution."""
        return self._imag_time

    @property
    def updater(self) -> Updater:
        """The update strategy applied around the equation solve."""
        return self._updater

    @property
    def solver(self) -> Solver:
        """The numerical solver of the equation, held by the updater."""
        return self._updater.solver

    @property
    def hamiltonian(self) -> Operator | None:
        """
        The Hamiltonian for the evolution, ``None`` when the gradient source
        doesn't define it.
        """
        return getattr(self._grad, "hamiltonian", None)

    @property
    def energy(self) -> ArrayLike | None:
        """
        Energy of the current step, ``None`` when the gradient source doesn't
        define it.
        """
        return getattr(self._grad, "energy", None)

    @property
    def VarE(self) -> ArrayLike | None:
        r"""
        Energy variance :math:`\left< (H - E)^2 \right>` of the current step,
        ``None`` when the gradient source doesn't define it.
        """
        return getattr(self._grad, "VarE", None)

    def _pad_nparams(self, nsamples: int) -> int:
        """
        The number of zero columns appended to the Jacobian of `nsamples` samples or
        basis states, for the solvers that need a multiple of the device count, and for
        the iterative ones, which are faster with a multiple of 1024 per device.
        """
        rows = 1 if self.vs_type == VS_TYPE.real_or_holomorphic else 2
        is_minnorm = self.solver.solver_type == SOLVER_TYPE.minnorm
        is_auto = self.solver.solver_type == SOLVER_TYPE.auto
        if is_minnorm or (is_auto and rows * nsamples < self._ncols):
            return -self._ncols % jax.device_count()
        if self.solver.solver_type == SOLVER_TYPE.iterative:
            # A product of matrices that sums over more than 2^15 columns is up to 4x
            # slower on a GPU if their number is no multiple of 1024. The block solvers
            # distribute vectors of as many entries, with a multiple of 1024 on every
            # device. At most 3 % of columns are appended.
            for multiple in (1024 * jax.device_count(), 1024):
                if self._ncols > 32 * multiple:
                    return -self._ncols % multiple
        return 0

    @partial(jax.jit, static_argnums=0)
    def _prepare_Ebar(self, Ebar: jax.Array) -> jax.Array:
        """
        The right-hand side of the equation from Ebar, multiplied by i for real-time
        evolution.
        """
        if self._imag_time:
            return Ebar
        if self.vs_type == VS_TYPE.real_or_holomorphic:
            return Ebar * 1j
        # the real and imaginary parts (a, b) of each sample become (-b, a)
        Ebar = Ebar.reshape(-1, 2)
        return jnp.stack([-Ebar[:, 1], Ebar[:, 0]], axis=1).reshape(-1)

    def _transform_Obar_Ebar(
        self, Obar: jax.Array, Ebar: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """
        Obar and Ebar as the solver needs them, with Obar distributed over its columns
        for the solvers forming A A^†. The rows of both may be permuted alike, and the
        inputs are donated.
        """
        nrows, ncols = Obar.shape
        is_minnorm = self.solver.solver_type == SOLVER_TYPE.minnorm
        is_auto = self.solver.solver_type == SOLVER_TYPE.auto
        if is_minnorm or (is_auto and nrows < ncols):
            # Ebar is replicated, so that permuting its rows needs no communication. It
            # could also make XLA bring Obar back to its rows in the products
            # Ebar - Obar @ x of the updaters, if it were distributed over its rows.
            Obar, Ebar = to_columns(Obar, to_replicated_array(Ebar))
        return Obar, Ebar

    @partial(jax.jit, static_argnums=0)
    def _params_step(self, step: jax.Array) -> jax.Array:
        """
        The step of the parameters from the solution of the equation: real for real
        parameters and complex for complex ones, in the default precision of quantax.
        """
        step = step[: self._ncols]  # without the zero columns appended to Obar
        if self.vs_type == VS_TYPE.real_or_holomorphic:
            return step.astype(get_default_dtype())
        # cast before the other operations, which would truncate a double-precision
        # step with a warning if x64 is disabled
        step = step.astype(get_real_dtype())
        if self.vs_type == VS_TYPE.non_holomorphic:
            # the real and imaginary parts of the parameters to the complex step
            step = jax.lax.complex(*step.reshape(2, -1))
        return step

    def solve(self, Obar: jax.Array, Ebar: jax.Array) -> jax.Array:
        r"""
        Generate the optimization step for given :math:`\bar O` and
        :math:`\bar \epsilon`, which must not be used after the call. For real-time
        evolution, :math:`\bar \epsilon` is multiplied by :math:`i`. Every call also
        advances the buffers of the optimizer, e.g. the momentum.

        Unless the state is real or holomorphic, :math:`\bar O` and
        :math:`\bar \epsilon` are real with the real and imaginary parts of each sample
        in adjacent rows, see `~quantax.state.VS_TYPE`.

        If the solver forms :math:`\bar O \bar O^†`, see
        `~quantax.optimizer.SOLVER_TYPE`, the number of columns must be a multiple of
        the device count, as in the :math:`\bar O` of
        `~quantax.optimizer.StochasticQNGD.get_Obar`.
        """
        Ebar = self._prepare_Ebar(Ebar)
        Obar, Ebar = self._transform_Obar_Ebar(Obar, Ebar)
        step, self._buffers = self._updater.update(Obar, Ebar, self._buffers)
        return self._params_step(step)

    def save(self, file: str | Path | BinaryIO) -> None:
        r"""
        Save the optimizer buffers to a file.
        """
        buffers = filter_tree_map(to_replicated_numpy, self._buffers)
        if jax.process_index() == 0:
            eqx.tree_serialise_leaves(file, buffers)


@partial(jax.jit, donate_argnums=0, static_argnums=2)
def _Omat_to_Obar(
    Omat: jax.Array, reweight: jax.Array | None, rows: int
) -> tuple[jax.Array, jax.Array]:
    # Center Omat in place, with `rows` adjacent rows for each sample, and multiply each
    # sample by sqrt(reweight / nsamples), where None is the trivial reweight 1. NaNs are
    # zeroed, and the number of samples with NaN is returned so the caller can warn
    # cheaply (scalar host transfer).
    nsamples = Omat.shape[0] // rows
    is_nan = jnp.isnan(Omat)
    zeroed = jnp.where(is_nan, 0.0, Omat)
    # the mean of each row of a sample
    Omean = jnp.mean(zeroed.reshape(-1, rows, zeroed.shape[1]), axis=0)
    # On a single device, XLA may otherwise fuse the mean with the centering, which then
    # can't run in place and doubles the peak memory.
    Omean = jax.lax.optimization_barrier(Omean)

    # the same rows as Omat, not materialized
    Omean = jnp.tile(Omean, (nsamples, 1))
    r = 1 if reweight is None else jnp.repeat(reweight, rows)[:, None]
    factor = jnp.sqrt(r / nsamples)
    is_nan = is_nan.reshape(-1, rows, is_nan.shape[1])
    n_nan = jnp.count_nonzero(jnp.any(is_nan, axis=(1, 2)))
    return (zeroed - Omean) * factor, n_nan


class StochasticQNGD(QNGD):
    r"""
    Stochastic quantum natural gradient descent.

    The key function of the class is `~quantax.optimizer.StochasticQNGD.get_step`, which provides
    the update of parameters by solving the quantum natural gradient descent equation
    :math:`\bar O \dot \theta = \bar \epsilon`,
    in which :math:`\bar O = \frac{1}{\sqrt{N_s}}(\frac{1}{\psi} \frac{\partial \psi}{\partial \theta} - \left< \frac{1}{\psi} \frac{\partial \psi}{\partial \theta} \right>)`
    and :math:`\bar \epsilon` is estimated on the samples by the gradient source.
    """

    def get_Obar(self, samples: Samples | jax.Array) -> jax.Array:
        r"""
        Calculate
        :math:`\bar O = \frac{1}{\sqrt{N_s}}(\frac{1}{\psi} \frac{\partial \psi}{\partial \theta} - \left< \frac{1}{\psi} \frac{\partial \psi}{\partial \theta} \right>)`
        for given samples. For non-holomorphic and real-to-complex states it is real,
        with the real and imaginary parts of each sample in adjacent rows, see
        `~quantax.state.VS_TYPE`.

        Zero columns may be appended for the solver, which
        `~quantax.optimizer.QNGD.solve` drops from the step.
        """
        if not isinstance(samples, Samples):
            samples = Samples(to_distributed_array(samples))

        pad_nparams = self._pad_nparams(samples.nsamples)
        Omat = self._state.jacobian(samples.spins, pad_nparams=pad_nparams)

        if samples.psi is None and samples.prob is not None:
            # psi is usually filled in by `get_Ebar`, but it's required by the
            # reweighting factor anyway
            samples.psi = self._state(samples.spins)
            samples.update_r()
        # the real and imaginary parts of a sample in two rows, see VS_TYPE
        rows = 1 if self.vs_type == VS_TYPE.real_or_holomorphic else 2
        Obar, n_nan = _Omat_to_Obar(Omat, samples.r, rows)
        if n_nan > 0 and jax.process_index() == 0:
            warn(f"{n_nan} sample(s) with NaN detected in the Jacobian matrix.")
        return Obar

    def get_Ebar(self, samples: Samples | jax.Array) -> jax.Array:
        r"""
        Compute :math:`\bar \epsilon` of the gradient source for given samples. For
        non-holomorphic and real-to-complex states it is real, with the real and
        imaginary parts of each sample in adjacent entries like the rows of
        :math:`\bar O`.
        """
        return self._grad.get_Ebar(self._state, samples)

    def get_step(self, samples: Samples | jax.Array) -> jax.Array:
        r"""
        Obtain the optimization step by solving the equation :math:`\bar O \dot \theta = \bar \epsilon`
        for given samples.
        """
        Ebar = self.get_Ebar(samples)
        Obar = self.get_Obar(samples)
        return self.solve(Obar, Ebar)


class ExactQNGD(QNGD):
    r"""
    Exact quantum natural gradient descent, performed by a full summation in the
    whole Hilbert space.

    The key function of the class is `~quantax.optimizer.ExactQNGD.get_step`, which provides
    the update of parameters by solving the quantum natural gradient descent equation
    :math:`\bar O \dot \theta = \bar \epsilon`.
    """

    def __init__(
        self,
        state: Variational,
        grad: EnergyGrad | OverlapGrad,
        imag_time: bool = True,
        updater: Updater | None = None,
        symm: Symmetry | None = None,
    ):
        r"""
        :param state:
            Variational state to be optimized.

        :param grad:
            The gradient source defining :math:`\bar \epsilon`, e.g.
            `~quantax.optimizer.EnergyGrad` or `~quantax.optimizer.OverlapGrad`.

        :param imag_time:
            Whether to use imaginary-time evolution, default to True.

        :param updater:
            The update strategy applied around the equation solve, which holds the
            solver, default to `~quantax.optimizer.PlainUpdater` with
            `~quantax.optimizer.auto_shift_eig`.

        :param symm:
            Symmetry used to construct the Hilbert space, default to be the symmetry
            of the variational state.
        """
        QNGD.__init__(self, state, grad, imag_time, updater)

        self._Omean = None

        self._symm = state.symm if symm is None else symm
        self._symm.basis_make()
        basis = self._symm.basis
        self._Ns = basis.Ns
        spins = jnp.asarray(ints_to_array(basis.states))
        ndevices = jax.device_count()
        self._spins = to_distributed_array(array_extend(spins, ndevices))
        symm_norm = jnp.asarray(basis.get_amp(basis.states))
        if not is_default_cpl():
            symm_norm = symm_norm.real
        self._symm_norm = to_distributed_array(array_extend(symm_norm, ndevices))

    def get_Ebar(self, psi: jax.Array) -> jax.Array:
        r"""
        Compute :math:`\bar \epsilon` of the gradient source in the full Hilbert
        space, with the real and imaginary parts arranged as in
        `~quantax.optimizer.StochasticQNGD.get_Ebar`.
        """
        return self._grad.get_Ebar_dense(self._state, psi, self._symm, self._Ns)

    def get_Obar(self, psi: jax.Array) -> jax.Array:
        r"""
        Compute :math:`\bar O` in the full Hilbert space, with the rows and columns
        arranged as in `~quantax.optimizer.StochasticQNGD.get_Obar`.
        """
        # psi of each basis state as a matrix acting on the rows of the state: a number,
        # or the real 2x2 matrix of the complex number on the real and imaginary rows
        if self.vs_type == VS_TYPE.real_or_holomorphic:
            psi_mat = psi[:, None, None]
        else:
            psi_mat = jnp.stack([psi.real, -psi.imag, psi.imag, psi.real], axis=1)
            psi_mat = psi_mat.reshape(-1, 2, 2)

        # full precision for these small products also on GPUs
        einsum = partial(jnp.einsum, precision="highest")
        pad_nparams = self._pad_nparams(self._spins.shape[0])
        Omat = self._state.jacobian(self._spins, pad_nparams=pad_nparams)
        nrows, ncols = Omat.shape
        Omat = Omat.reshape(*psi_mat.shape[:2], ncols)
        Omat = einsum("sij,sjk->sik", psi_mat, Omat)
        Omat = jnp.where(jnp.isfinite(Omat), Omat, 0)
        self._Omean = einsum("sji,sjk->ik", psi_mat.conj(), Omat)
        Obar = Omat - einsum("sij,jk->sik", psi_mat, self._Omean)
        return Obar.reshape(nrows, ncols)

    def get_step(self) -> jax.Array:
        r"""
        Obtain the optimization step by solving the equation :math:`\bar O \dot \theta = \bar \epsilon`.
        """
        psi = jnp.asarray(self._state(self._spins) / self._symm_norm)
        psi = to_replicated_array(psi)
        psi = psi.at[self._Ns :].set(0)
        psi /= jnp.linalg.norm(psi)
        Ebar = self.get_Ebar(psi)
        Obar = self.get_Obar(psi)
        return self.solve(Obar, Ebar)
