from typing import Callable, Any
from functools import partial
import jax
import jax.numpy as jnp
import equinox as eqx
from jax.typing import DTypeLike

from .solver import Solver, auto_shift_eig, _FunctionSolver
from ..utils import get_replicated_sharding, matmul, to_replicated_array
from ..global_defs import get_default_dtype


def _zeros(shape: Any, dtype: DTypeLike) -> jax.Array:
    return jnp.zeros(shape, dtype=dtype, device=get_replicated_sharding())


class Updater:
    r"""
    Base class of update strategies for `~quantax.optimizer.QNGD` optimizers. It
    holds the ``solver`` of the equation :math:`\bar O \dot \theta = \bar \epsilon`
    and defines how an optimization step is generated around its solution,
    including the persistent buffers it carries (momentum, initial guesses, ...). A
    concrete updater implements two methods:

    - `~quantax.optimizer.Updater.init` returns the buffers as a dict of arrays;
    - `~quantax.optimizer.Updater.update` returns ``(step, buffers)``.

    The entries of the steps and the buffers are the columns of :math:`\bar O`, see
    `~quantax.state.VS_TYPE`: the parameters of the state, or for non-holomorphic states
    their real and then their imaginary parts, i.e. ``2 * nparams`` real numbers.

    :math:`\bar O` may have more columns than the buffers have entries: zero columns
    appended for the solver, see `~quantax.optimizer.StochasticQNGD.get_Obar`. The step
    may keep their entries, which the optimizer drops. If the solver forms
    :math:`\bar O \bar O^†`, the rows of :math:`\bar O` and :math:`\bar \epsilon` may be
    permuted alike.
    """

    def __init__(self, solver: Solver | Callable[..., jax.Array] | None = None):
        """
        :param solver:
            The numerical solver of the equation, a `~quantax.optimizer.Solver` or a
            function with two arguments A and b and one output x as the solution of
            :math:`A x = b`, default to `~quantax.optimizer.auto_shift_eig`.
        """
        if solver is None:
            solver = auto_shift_eig()
        elif not isinstance(solver, Solver):
            if not callable(solver):
                raise TypeError(f"`solver` must be a Solver or callable, got {solver}.")
            solver = _FunctionSolver(solver)
        self.solver = solver

    def init(
        self, nparams: int, dtype: DTypeLike | None = None
    ) -> dict[str, jax.Array]:
        r"""
        Initialize the persistent buffers for steps of ``nparams`` entries of
        ``dtype``, default to the default dtype of quantax.
        """
        raise NotImplementedError

    def update(
        self,
        Obar: jax.Array,
        Ebar: jax.Array,
        buffers: dict[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """
        Generate the optimization step and the new buffers, given the current
        ``buffers``. The inputs must not be used after the call.
        """
        raise NotImplementedError


class PlainUpdater(Updater):
    r"""
    The plain update :math:`\dot\theta = \mathrm{solve}(\bar O, \bar\epsilon)`.
    """

    def init(
        self, nparams: int, dtype: DTypeLike | None = None
    ) -> dict[str, jax.Array]:
        return {}

    @partial(eqx.filter_jit, donate="all-except-first")
    def update(
        self,
        Obar: jax.Array,
        Ebar: jax.Array,
        buffers: dict[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        step = to_replicated_array(self.solver(Obar, Ebar))
        return step, buffers


class SpringUpdater(Updater):
    """
    The `SPRING <https://doi.org/10.1016/j.jcp.2024.113351>`_ update, a variant
    of SR with momentum stored in the ``phi`` buffer.

    If the step contains non-finite values, it is still returned, but the buffer is left
    unchanged.
    """

    def __init__(
        self,
        solver: Solver | Callable[..., jax.Array] | None = None,
        mu: float = 0.9,
    ):
        r"""
        :param solver:
            The numerical solver of the equation, a `~quantax.optimizer.Solver` or a
            function of A and b, default to `~quantax.optimizer.auto_shift_eig`.

        :param mu:
            The momentum factor.
        """
        super().__init__(solver)
        self.mu = mu

    def init(
        self, nparams: int, dtype: DTypeLike | None = None
    ) -> dict[str, jax.Array]:
        dtype = get_default_dtype() if dtype is None else dtype
        return {"phi": _zeros(nparams, dtype)}

    @partial(eqx.filter_jit, donate="all-except-first")
    def update(
        self,
        Obar: jax.Array,
        Ebar: jax.Array,
        buffers: dict[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        phi = buffers["phi"]
        npad = Obar.shape[1] - phi.size  # zero columns
        Ebar = Ebar - self.mu * matmul(Obar, jnp.pad(phi, (0, npad)))
        step = to_replicated_array(self.solver(Obar, Ebar))
        step = step[: phi.size].astype(phi.dtype)
        step = step + self.mu * phi
        finite = jnp.all(jnp.isfinite(step))
        buffers["phi"] = jnp.where(finite, step, phi)
        return step, buffers


class MarchUpdater(Updater):
    """
    The `MARCH <https://arxiv.org/abs/2507.02644>`_ update, a variant of SR with
    first and second order momentum stored in the ``phi`` and ``v`` buffers.

    If the step contains non-finite values, it is still returned, but the buffers are
    left unchanged.
    """

    def __init__(
        self,
        solver: Solver | Callable[..., jax.Array] | None = None,
        mu: float = 0.95,
        beta: float = 0.995,
    ):
        r"""
        :param solver:
            The numerical solver of the equation, a `~quantax.optimizer.Solver` or a
            function of A and b, default to `~quantax.optimizer.auto_shift_eig`.

        :param mu:
            The first order momentum factor.

        :param beta:
            The second order momentum factor.
        """
        super().__init__(solver)
        self.mu = mu
        self.beta = beta

    def init(
        self, nparams: int, dtype: DTypeLike | None = None
    ) -> dict[str, jax.Array]:
        dtype = get_default_dtype() if dtype is None else dtype
        real_dtype = jnp.finfo(dtype).dtype
        return {
            "phi": _zeros(nparams, dtype),
            "v": jnp.ones(nparams, dtype=real_dtype, device=get_replicated_sharding()),
        }

    def update(
        self,
        Obar: jax.Array,
        Ebar: jax.Array,
        buffers: dict[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        # Not compiled as a whole: Obar / V can only reuse the buffer of Obar as an
        # output of a compiled function that receives the donated Obar.
        Obar, Ebar, V, buffers = self._precondition(Obar, Ebar, buffers)
        step = self.solver(Obar, Ebar)
        return self._finish(step, V, buffers)

    @partial(eqx.filter_jit, donate="all-except-first")
    def _precondition(
        self, Obar: jax.Array, Ebar: jax.Array, buffers: dict[str, jax.Array]
    ) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        # Replicated like the buffers. Otherwise, XLA can distribute V like the columns
        # of the Obar it divides, and with it the step and the buffers of `_finish`.
        V = to_replicated_array(buffers["v"] ** 0.25 + 1e-8)
        npad = Obar.shape[1] - V.size  # zero columns
        Obar = Obar / jnp.pad(V, (0, npad), constant_values=1)
        # Ebar - mu (Obar @ phi), from the preconditioned matrix only, so that the
        # division can run in place
        Ebar = Ebar - self.mu * matmul(Obar, jnp.pad(V * buffers["phi"], (0, npad)))
        return Obar, Ebar, V, buffers

    @partial(eqx.filter_jit, donate="all-except-first")
    def _finish(
        self, step: jax.Array, V: jax.Array, buffers: dict[str, jax.Array]
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        phi = buffers["phi"]
        v = buffers["v"]
        step = to_replicated_array(step)[: phi.size].astype(phi.dtype)
        step = step / V + self.mu * phi
        v_new = self.beta * v + jnp.abs(step - phi) ** 2
        finite = jnp.all(jnp.isfinite(step)) & jnp.all(jnp.isfinite(v_new))
        buffers["phi"] = jnp.where(finite, step, phi)
        buffers["v"] = jnp.where(finite, v_new, v)
        return step, buffers


class AdamUpdater(Updater):
    """
    The `AdamSR <https://arxiv.org/abs/2610.30321>`_ update, a variant of SR with first
    and second order momentum (like Adam) stored in the ``m``, ``v`` and ``t`` buffers.
    The time cost is roughly twice of the plain update.

    If the new momentum contains non-finite values, the step is still returned, but the
    buffers are left unchanged.
    """

    def __init__(
        self,
        solver: Solver | Callable[..., jax.Array] | None = None,
        mu: float = 0.95,
        beta: float = 0.995,
    ):
        r"""
        :param solver:
            The numerical solver of the equation, a `~quantax.optimizer.Solver` or a
            function of A and b, default to `~quantax.optimizer.auto_shift_eig`.

        :param mu:
            The first order momentum factor.

        :param beta:
            The second order momentum factor.
        """
        super().__init__(solver)
        self.mu = mu
        self.beta = beta

    def init(
        self, nparams: int, dtype: DTypeLike | None = None
    ) -> dict[str, jax.Array]:
        dtype = get_default_dtype() if dtype is None else dtype
        real_dtype = jnp.finfo(dtype).dtype
        return {
            "m": _zeros(nparams, dtype),
            "v": _zeros(nparams, real_dtype),
            "t": _zeros((), jnp.int32),
        }

    def update(
        self,
        Obar: jax.Array,
        Ebar: jax.Array,
        buffers: dict[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        # Not compiled as a whole: Obar / V can only reuse the buffer of Obar as an
        # output of a compiled function that receives the donated Obar.
        g = self.solver(Obar, Ebar)
        Obar, Ebar, V, mhat, buffers = self._precondition(g, Obar, Ebar, buffers)
        step = self.solver(Obar, Ebar)
        step = self._finish(step, V, mhat)
        return step, buffers

    @partial(eqx.filter_jit, donate="all-except-first")
    def _precondition(
        self,
        g: jax.Array,
        Obar: jax.Array,
        Ebar: jax.Array,
        buffers: dict[str, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        nparams = buffers["m"].shape[0]
        g = to_replicated_array(g)[:nparams]  # without padding
        g = g.astype(buffers["m"].dtype)
        m_new = self.mu * buffers["m"] + (1 - self.mu) * g
        v_new = self.beta * buffers["v"] + (1 - self.beta) * jnp.abs(g) ** 2
        finite = jnp.all(jnp.isfinite(m_new)) & jnp.all(jnp.isfinite(v_new))
        t = buffers["t"] + finite.astype(buffers["t"].dtype)
        m = jnp.where(finite, m_new, buffers["m"])
        v = jnp.where(finite, v_new, buffers["v"])
        buffers["t"] = t
        buffers["m"] = m
        buffers["v"] = v

        # t = 0 can only occur when every update so far was rejected; the
        # buffers are still zero there, so skip the 0/0 bias correction.
        mhat = jnp.where(t == 0, m, m / (1 - self.mu**t).astype(m.dtype))
        vhat = jnp.where(t == 0, v, v / (1 - self.beta**t).astype(v.dtype))
        # Replicated like the buffers. Otherwise, XLA can distribute them like the
        # columns of the Obar they act on, and with them the step and the buffers.
        mhat = to_replicated_array(mhat)
        V = to_replicated_array(vhat**0.25 + 1e-8)

        # neutral for the padded zero columns, in the dtype of Obar
        npad = Obar.shape[1] - nparams
        Vpad = jnp.pad(V, (0, npad), constant_values=1)
        Vpad = Vpad.astype(jnp.finfo(Obar.dtype).dtype)
        Obar = Obar / Vpad
        # Also in the dtype of Obar, which buffers in a higher precision would
        # otherwise promote as a whole, and in its full precision: the default of a
        # single-precision product on GPUs is TF32.
        mpad = (Vpad * jnp.pad(mhat, (0, npad))).astype(Obar.dtype)
        shifted = Ebar - matmul(Obar, mpad)
        return Obar, shifted.astype(Ebar.dtype), V, mhat, buffers

    @eqx.filter_jit
    def _finish(self, step: jax.Array, V: jax.Array, mhat: jax.Array) -> jax.Array:
        step = to_replicated_array(step)[: mhat.shape[0]] / V + mhat
        return step.astype(mhat.dtype)
