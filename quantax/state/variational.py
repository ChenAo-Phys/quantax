from __future__ import annotations
from typing import Any, BinaryIO, Callable, Literal, overload
from numpy.typing import NDArray
from jaxtyping import PyTree
from pathlib import Path

from warnings import warn
from functools import partial
from enum import Enum
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from jax.sharding import Mesh
import jax.flatten_util as jfu
import equinox as eqx

from .state import State
from ..symmetry import Symmetry
from ..nn import RefModel
from ..utils import (
    shmap,
    chunk_map,
    jit_chunk_vmap,
    make_mesh,
    to_distributed_array,
    to_replicated_array,
    filter_tree_map,
    array_extend,
    tree_fully_flatten,
    tree_split_cpl,
    tree_combine_cpl,
    apply_updates,
    LogArray,
    PsiArray,
    is_low_precision,
)
from ..global_defs import get_default_dtype, is_default_cpl


class VS_TYPE(Enum):
    r"""
    The enums to distinguish different variational states according to their dtypes.

    0: real_or_holomorphic
        Real parameters -> real outputs

        or holomorphic complex -> complex

    1: non_holomorphic
        Non-holomorphic complex parameters -> complex outputs. The Jacobian of a
        sample is the real matrix of two rows

        .. math::

            \begin{pmatrix} ∇_{θ_r} ψ_r & ∇_{θ_i} ψ_r \\
            ∇_{θ_r} ψ_i & ∇_{θ_i} ψ_i \end{pmatrix}

    2: real_to_complex
        Real parameters -> complex outputs. The Jacobian of a sample is the real
        matrix of two rows

        .. math::

            \begin{pmatrix} ∇_θ ψ_r \\ ∇_θ ψ_i \end{pmatrix}

    Here :math:`ψ_r` and :math:`ψ_i` stand for the real and imaginary parts of
    :math:`\log ψ`. The rows of the samples follow each other, so the real and
    imaginary parts of a sample are adjacent rows, and the SR equation is a real
    one. Check the table below for the size and data type of gradient matrices with
    :math:`N_s` samples and :math:`N_p` parameters.

    .. list-table::
        :widths: 25 25 20 20
        :header-rows: 1

        *   - VS_TYPE
            - :math:`O` matrix as Jacobian
            - :math:`S` matrix in SR
            - :math:`T` matrix in MinSR
        *   - 0: real
            - :math:`N_s \times N_p` real
            - :math:`N_p \times N_p` real
            - :math:`N_s \times N_s` real
        *   - 0: holomorphic
            - :math:`N_s \times N_p` complex
            - :math:`N_p \times N_p` complex
            - :math:`N_s \times N_s` complex
        *   - 1: non_holomorphic
            - :math:`2N_s \times 2N_p` real
            - :math:`2N_p \times 2N_p` real
            - :math:`2N_s \times 2N_s` real
        *   - 2: real_to_complex
            - :math:`2N_s \times N_p` real
            - :math:`N_p \times N_p` real
            - :math:`2N_s \times 2N_s` real
    """

    real_or_holomorphic = 0
    non_holomorphic = 1
    real_to_complex = 2


class Variational(State):
    """
    Variational state.
    This is a wrapper of a jittable variational ansatz. The variational model should be
    given as an `equinox.Module <https://docs.kidger.site/equinox/api/module/module/#equinox.Module>`__.
    For details of Equinox, see this `documentation <https://docs.kidger.site/equinox/all-of-equinox/>`_.

    .. warning::
        There are many intermediate values stored in the class, so most functions like
        ``__call__`` in this class are non-jittable.

    .. warning::
        Many quantities are only computed once in the initialization.
        Please don't change the private attributes unless an update function is provided.
        One can define a new state if some changes are necessary.
    """

    def __init__(
        self,
        model: Callable[[jax.Array], PsiArray],
        param_file: str | Path | BinaryIO | None = None,
        symm: Symmetry | None = None,
        max_parallel: int | tuple[int, int] | tuple[int, int, int] | None = 8192,
        use_ref: bool = True,
    ):
        r"""
        :param model:
            Variational model. Should be an
            `equinox.Module <https://docs.kidger.site/equinox/api/module/module/#equinox.Module>`__.

        :param param_file:
            File for loading parameters which is saved by
            `~quantax.state.Variational.save` or
            `equinox.tree_serialise_leaves <https://docs.kidger.site/equinox/api/serialisation/#equinox.tree_serialise_leaves>`__,
            default to not loading parameters.

        :param symm: Symmetry of the network, default to `~quantax.symmetry.Identity`.
            Denoting the network output as :math:`f(s)`
            and symmetry elements as :math:`T_i` with characters :math:`\omega_i`,
            the wave function is given by
            :math:`\psi(s) = \sum_i \omega_i \, f(T_i s) / n_{symm}`

        :param max_parallel:
            The maximum chunk size allowed per device, default to 8192.
            Specifying a limited value is important for avoiding memory overflow.
            For many hamiltonians, this also helps to improve the efficiency
            by keeping a constant amount of forward pass and avoiding re-jitting.
            With ``symm``, each configuration in the chunk is evaluated
            ``symm.nsymm`` times, so a smaller value might be necessary.

            .. note::

                In low precision like TF32, the wave function may depend on the batch
                size, which might violate strict variationality.

            The allowed input formats are:

            - None:
                No chunk size.

            - int:
                The same chunk size for all forward and backward passes (default).

            - Tuple[int, int]:
                (forward chunk, backward chunk)

            - Tuple[int, int, int]:
                (forward chunk, backward chunk, ref chunk)
                Ref chunk is the chunk size used in `init_internal` and `ref_forward`.
                If ref chunk is not specified by this format,
                it defaults to the forward chunk size.

        :param use_ref:
            Whether `ref_forward` will be used when the model is a
            `~quantax.nn.RefModel`. When the model is not a `~quantax.nn.RefModel`, this
            argument has no effect. Default to ``True``.
        """
        super().__init__(symm)
        if param_file is not None:
            model = eqx.tree_deserialise_leaves(param_file, model)
        self._use_ref = use_ref and isinstance(model, RefModel) and model.use_ref
        self._init_model_info(model)

        if max_parallel is None or isinstance(max_parallel, int):
            self._forward_chunk = max_parallel
            self._backward_chunk = max_parallel
            self._ref_chunk = max_parallel
        elif len(max_parallel) == 2:
            self._forward_chunk, self._backward_chunk = max_parallel
            self._ref_chunk = self._forward_chunk
        else:
            self._forward_chunk, self._backward_chunk, self._ref_chunk = max_parallel

        if is_low_precision(self.dtype):
            if self._forward_chunk is None and jax.process_index() == 0:
                warn(
                    "The `forward_chunk` is None and low precision is used, so the "
                    "wave function is evaluated in batches of varying sizes, which "
                    "may give different results for the same configuration. "
                    "The state might violate strict variationality."
                )
            is_chunk_diff = self._forward_chunk != self._ref_chunk
            if self.use_ref and is_chunk_diff and jax.process_index() == 0:
                warn(
                    "The `forward_chunk` and `ref_chunk` doesn't match and low precision "
                    "is used. The state might violate strict variationality."
                )

        self._init_forward()
        self._init_backward()

    @property
    def use_ref(self) -> bool:
        """Whether to use reference implementation for updates"""
        return self._use_ref

    @property
    def model(self) -> Callable[[jax.Array], PsiArray]:
        """The variational model used in the variational state."""
        return self._model

    @property
    def holomorphic(self) -> bool:
        """Whether the variational state is holomorphic."""
        return self._holomorphic

    @property
    def forward_chunk(self) -> int | None:
        """The maximum chunk size of forward pass allowed per device."""
        return self._forward_chunk

    @property
    def backward_chunk(self) -> int | None:
        """The maximum chunk size of backward pass allowed per device."""
        return self._backward_chunk

    @property
    def ref_chunk(self) -> int | None:
        """
        The maximum chunk size of `~quantax.state.Variational.ref_forward`
        allowed per device.
        """
        return self._ref_chunk

    @property
    def nparams(self) -> int:
        """Number of total parameters in the variational state."""
        return self._nparams

    @property
    def dtype(self) -> DTypeLike:
        """The parameter data type of the variational state."""
        return self._dtype

    @property
    def vs_type(self) -> VS_TYPE:
        """The type of variational state."""
        return self._vs_type

    def _init_model_info(self, model: Callable[[jax.Array], PsiArray]) -> None:
        self._model = filter_tree_map(to_replicated_array, model)
        # An anti-unitary symmetry conjugates the wave function, which is then not
        # holomorphic in the parameters.
        holomorphic = getattr(model, "holomorphic", False)
        self._holomorphic = holomorphic and not self.symm.antiunitary.any()

        params, _ = eqx.partition(self._model, eqx.is_inexact_array)
        leaves = jax.tree.leaves(params)
        is_cpl = [jnp.issubdtype(arr.dtype, jnp.complexfloating) for arr in leaves]
        if len(is_cpl) > 0 and any(arr_is_cpl != is_cpl[0] for arr_is_cpl in is_cpl):
            raise ValueError("All parameter arrays must be all complex or all real.")
        params, self._unravel_fn = jfu.ravel_pytree(params)
        self._nparams = params.size
        self._dtype = params.dtype

        is_params_cpl = jnp.issubdtype(self._dtype, jnp.complexfloating)
        is_outputs_cpl = is_default_cpl()
        if (not is_params_cpl) and (not is_outputs_cpl):
            self._vs_type = VS_TYPE.real_or_holomorphic
        elif is_params_cpl and is_outputs_cpl and self._holomorphic:
            self._vs_type = VS_TYPE.real_or_holomorphic
        elif is_params_cpl and is_outputs_cpl:
            self._vs_type = VS_TYPE.non_holomorphic
        elif (not is_params_cpl) and is_outputs_cpl:
            self._vs_type = VS_TYPE.real_to_complex
        else:
            raise RuntimeError(
                f"The parameter dtype is {params.dtype}, while the computation dtype in"
                f"quantax is {get_default_dtype()}. This combination is not supported."
            )

    def _check_ref(self, update_mode: dict[str, Any] | None = None) -> None:
        if not self.use_ref:
            raise RuntimeError(
                "The current Variational state doesn't allow reference forward pass."
            )

        if update_mode is not None:
            if not all(mode in update_mode for mode in self.required_update_modes):
                raise ValueError(
                    "The given update_mode does not contain all required modes for"
                    " the model."
                )

    # `mesh` of the two functions below is only given by the precompile skill, see
    # .agents/skills/precompile/scripts/precompile.py
    def _init_forward(self, mesh: Mesh | None = None) -> None:
        if mesh is None:
            mesh = make_mesh()

        def batch_forward(
            model: Callable[[jax.Array], PsiArray], s: jax.Array
        ) -> PsiArray:
            s_symm = self.symm.get_symm_spins(s)
            psi = jax.vmap(model)(s_symm)
            psi = self.symm.symmetrize(psi, s)
            return psi.astype(get_default_dtype())

        vmap_forward = eqx.filter_vmap(batch_forward, in_axes=(None, 0))

        # shmap: GSPMD can't partition opaque custom-calls (Pallas kernels), so it
        # all-gathers their operands and reruns the full global batch on every
        # device. shard_map states the partition explicitly instead.
        self._batch_forward = shmap(
            vmap_forward, in_axes=(None, 0), out_axes=0, mesh=mesh
        )
        # `__call__` path, which pads a batch shorter than the chunk unlike sampling.
        # pad_last_chunk keeps the forward batch size a multiple of forward_chunk, so
        # matmuls are always lowered in the same way to avoid TF32 error and re-jit.
        self._direct_forward = chunk_map(
            self._batch_forward,
            in_axes=(None, 0),
            chunk_size=self.forward_chunk,
            pad_last_chunk=True,
            mesh=mesh,
        )
        # Sampling path (`fast_forward`, used by the Metropolis samplers). No
        # pad_last_chunk on purpose: when device_batch < chunk_size, chunk_map calls f
        # on the real batch without padding, so a forward_chunk larger than the
        # per-device sample count is free here.
        self._fulljit_forward = jit_chunk_vmap(
            batch_forward, in_axes=(None, 0), chunk_size=self.forward_chunk, mesh=mesh
        )

        def init_internal(model, s):
            self._check_ref()
            s_symm = self.symm.get_symm_spins(s)
            psi, internal = jax.vmap(model.init_internal)(s_symm)
            psi = self.symm.symmetrize(psi, s)
            return psi.astype(get_default_dtype()), internal

        self._init_internal = jit_chunk_vmap(
            init_internal, in_axes=(None, 0), chunk_size=self.ref_chunk, mesh=mesh
        )

        def ref_forward(model, s, s_old, update_mode, internal, return_update):
            self._check_ref(update_mode)
            s_symm = self.symm.get_symm_spins(s)
            s_old_symm = self.symm.get_symm_spins(s_old)
            forward = eqx.filter_vmap(model.ref_forward, in_axes=(0, 0, None, 0, None))
            out = forward(s_symm, s_old_symm, update_mode, internal, return_update)
            if return_update:
                psi, internal = out
                psi = self.symm.symmetrize(psi, s)
                return psi.astype(get_default_dtype()), internal
            else:
                psi = out
                psi = self.symm.symmetrize(psi, s)
                return psi.astype(get_default_dtype())

        self._ref_forward = jit_chunk_vmap(
            ref_forward,
            in_axes=(None, 0, 0, None, 0, None),
            chunk_size=self.ref_chunk,
            mesh=mesh,
        )

        def segment_ref_forward(model, s, s_old, update_mode, idx_segment, internal):
            self._check_ref(update_mode)
            s_symm = self.symm.get_symm_spins(s)
            # s_old and internal are the shards of this device in shmap, so the global
            # indices are converted to the ones in the shard
            idx_segment = idx_segment % s_old.shape[0]
            s_old = s_old[idx_segment]
            s_old_symm = self.symm.get_symm_spins(s_old)
            internal = filter_tree_map(lambda x: x[idx_segment], internal)

            forward = partial(model.ref_forward, return_update=False)
            forward = eqx.filter_vmap(forward, in_axes=(0, 0, None, 0))
            psi = forward(s_symm, s_old_symm, update_mode, internal)
            psi = self.symm.symmetrize(psi, s)
            return psi.astype(get_default_dtype())

        in_axes = (None, 0, None, None, 0, None)
        vmap_segment_ref_forward = eqx.filter_vmap(segment_ref_forward, in_axes=in_axes)
        # s_old and internal are not vmapped but still sharded, otherwise the internal
        # of all devices is replicated on every device
        shard_axes = (None, 0, 0, None, 0, 0)
        self._batch_segment_ref_forward = shmap(
            vmap_segment_ref_forward, in_axes=shard_axes, out_axes=0, mesh=mesh
        )
        # padded like the `__call__` path, so that a direct call with any number of
        # configurations doesn't re-jit for the same `s_old` and `internal`
        self._segment_ref_forward = chunk_map(
            self._batch_segment_ref_forward,
            in_axes=in_axes,
            chunk_size=self.forward_chunk,
            pad_last_chunk=True,
            mesh=mesh,
        )

    def __call__(self, s: NDArray | jax.Array) -> PsiArray:
        r"""
        Evaluate the wavefunction :math:`\psi(s) = \left<s|\psi\right>`.

        :param s:
            Spin/fermion configurations s with entries :math:`\pm 1`.

        .. warning::

            This function is not jittable.

        .. note::

            The returned value is :math:`\psi(s)` instead of :math:`\log\psi(s)`.
        """
        s = s.reshape(-1, self.Nmodes)
        nsamples = s.shape[0]
        ndevices = jax.device_count()
        s = array_extend(jnp.asarray(s), ndevices)
        s = to_distributed_array(s)

        psi = self._direct_forward(self.model, s)
        psi = psi[:nsamples]
        return psi

    def fast_forward(self, s: jax.Array) -> PsiArray:
        r"""
        Evaluate the wavefunction :math:`\psi(s) = \left<s|\psi\right>`.
        This function assumes s to be in good shape and sharding for speedup.

        :param s: Spin/fermion configurations s with entries :math:`\pm 1`
        """
        return self._fulljit_forward(self.model, s)

    def init_internal(self, s: jax.Array) -> tuple[PsiArray, PyTree]:
        """
        Return the wavefunction and initial internal values for the given input s.
        """
        return self._init_internal(self.model, s)

    @property
    def required_update_modes(self) -> tuple[str, ...]:
        """
        The required update modes for accelerated ref_forward pass.
        """
        if isinstance(self.model, RefModel):
            return self.model.required_update_modes
        else:
            raise AttributeError

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: PyTree,
        return_update: Literal[False] = False,
    ) -> PsiArray: ...

    @overload
    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: PyTree,
        return_update: Literal[True],
    ) -> tuple[PsiArray, PyTree]: ...

    def ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        internal: PyTree,
        return_update: bool = False,
    ) -> PsiArray | tuple[PsiArray, PyTree]:
        r"""
        Compute the forward pass given reference internal state of the model.

        :param s:
            Input states s with entries :math:`\pm 1`.

        :param s_old:
            The old states before the updates, with entries :math:`\pm 1`.

        :param update_mode:
            The update modes required by the model.

        :param internal:
            The internal state of the model, which is initialized by
            `~quantax.state.Variational.init_internal`.

        :param return_update:
            Whether to return the updated internal state along with the wave function.

        :return:
            The output wave function :math:`\psi(s)`, or a tuple of the wave function
            and the updated internal state of the model if ``return_update`` is True.
        """
        return self._ref_forward(
            self.model, s, s_old, update_mode, internal, return_update
        )

    def segment_ref_forward(
        self,
        s: jax.Array,
        s_old: jax.Array,
        update_mode: dict[str, Any],
        idx_segment: jax.Array,
        internal: PyTree,
    ) -> PsiArray:
        r"""
        Compute the forward pass with segments given reference internal state of the
        model. This method is usually used in the computation of local energy.

        :param s:
            Input states s with entries :math:`\pm 1`.

        :param s_old:
            The old states before the updates, with entries :math:`\pm 1`.

        :param update_mode:
            The update modes required by the model.

        :param idx_segment:
            The indices of the reference of each input state in the whole batch of
            ``s_old`` and ``internal``. The reference must be stored on the same device
            as the input state, which is not checked.

        :param internal:
            The internal state of the model, which is initialized by
            `~quantax.state.Variational.init_internal`.

        :return:
            The output wave function :math:`\psi(s)`.
        """
        return self._segment_ref_forward(
            self.model, s, s_old, update_mode, idx_segment, internal
        )

    def _init_backward(self, mesh: Mesh | None = None) -> None:
        """Generate functions for computing 1/ψ dψ/dθ."""

        def grad_fn(model: eqx.Module, s: jax.Array, pad_nparams: int) -> jax.Array:
            s_symm = self.symm.get_symm_spins(s)

            def log_psi(model: Callable[[jax.Array], PsiArray]) -> jax.Array:
                psi = jax.vmap(model)(s_symm)
                psi = self.symm.symmetrize(psi, s)
                # A surrogate for log(psi) whose gradient is (1/psi) dpsi/dtheta,
                # while the value itself stays O(1) and never overflows. The
                # ``sign / stop_gradient(sign)`` term contributes the phase
                # gradient and the ``logabs`` term the magnitude.
                if isinstance(psi, LogArray):
                    return psi.sign / jax.lax.stop_gradient(psi.sign) + psi.logabs
                psi = jnp.asarray(psi)
                return psi / jax.lax.stop_gradient(psi)

            params, static = eqx.partition(model, eqx.is_inexact_array)
            out_fn = lambda params: log_psi(eqx.combine(params, static))

            if self.vs_type == VS_TYPE.real_or_holomorphic:
                grad = jax.grad(out_fn, holomorphic=self.holomorphic)(params)
                J = tree_fully_flatten(grad).astype(get_default_dtype())
                return jnp.pad(J, (0, pad_nparams))

            # the real and imaginary parts of the Jacobian, see VS_TYPE
            if self.vs_type == VS_TYPE.real_to_complex:
                grad_real = jax.grad(lambda p: out_fn(p).real)(params)
                grad_imag = jax.grad(lambda p: out_fn(p).imag)(params)
                Jr = tree_fully_flatten(grad_real)
                Ji = tree_fully_flatten(grad_imag)
            else:  # non_holomorphic: derivatives w.r.t. Re(theta), then Im(theta)
                params_real, params_imag = tree_split_cpl(params)
                out_ri = lambda pr, pi: out_fn(tree_combine_cpl(pr, pi))
                grad_real = jax.grad(lambda pr, pi: out_ri(pr, pi).real, argnums=(0, 1))
                grad_imag = jax.grad(lambda pr, pi: out_ri(pr, pi).imag, argnums=(0, 1))
                dr = grad_real(params_real, params_imag)
                di = grad_imag(params_real, params_imag)
                Jr = jnp.concatenate([tree_fully_flatten(d) for d in dr])
                Ji = jnp.concatenate([tree_fully_flatten(d) for d in di])

            real_dtype = jnp.finfo(get_default_dtype()).dtype
            J = jnp.stack([Jr, Ji]).astype(real_dtype)
            return jnp.pad(J, ((0, 0), (0, pad_nparams)))

        # The zero columns of `pad_nparams` are generated with the gradient of each sample,
        # which unlike padding the whole matrix doesn't need a second one in memory.
        #
        # shard_map in jit_chunk_vmap keeps each device's per-sample conv weight-gradient
        # local. With several symmetry images per sample, XLA cannot partition this
        # grouped conv and all-gathers the batch, so the Jacobian would scale with nodes.
        grad_chunked = jit_chunk_vmap(
            grad_fn, in_axes=(None, 0, None), chunk_size=self.backward_chunk, mesh=mesh
        )

        def jacobian_fn(model: PyTree, s: jax.Array, pad_nparams: int = 0) -> jax.Array:
            J = grad_chunked(model, s, pad_nparams)
            return J.reshape(-1, J.shape[-1])

        self._grad_vmap = eqx.filter_jit(jacobian_fn)

    def jacobian(self, s: jax.Array, *, pad_nparams: int = 0) -> jax.Array:
        r"""
        Compute the jacobian matrix
        :math:`\frac{1}{\psi} \frac{\partial \psi}{\partial \theta}`. See
        `~quantax.state.VS_TYPE` for the definition of jacobian for different kinds of
        networks.

        :param s:
            The input spin/fermion configurations with entries :math:`\pm 1`.

        :param pad_nparams:
            The number of zero columns appended to the jacobian matrix, default to 0.

        :return:
            A 2D jacobian matrix with the first dimension for different inputs and
            the second dimension for different parameters. The order of parameters are
            the same as `~quantax.state.Variational.get_params_flatten`, with the
            derivatives w.r.t. the real parts of the parameters before the ones w.r.t.
            the imaginary parts for non-holomorphic states. For non-holomorphic and
            real-to-complex states, the matrix is real with twice as many rows as
            inputs: rows ``2 i`` and ``2 i + 1`` are the real and imaginary parts of
            the Jacobian of input ``i``.
        """
        return self._grad_vmap(self.model, s, pad_nparams)

    def partition(self, model: PyTree = None) -> tuple[PyTree, PyTree]:
        """
        Split the variational model into two pytrees, one containing all parameters
        and the other containing all other elements, similar to
        `partition <https://docs.kidger.site/equinox/api/manipulation/#equinox.partition>`_
        in Equinox.

        :param model:
            The model to be split, default to be the variational model in the
            variational state.
        """
        if model is None:
            model = self._model
        return eqx.partition(model, eqx.is_inexact_array)

    def combine(self, params: PyTree, others: PyTree) -> PyTree:
        """
        Combine two pytrees, one containing all parameters and the other containing all
        other elements, into one variational model. This is similar to
        `combine <https://docs.kidger.site/equinox/api/manipulation/#equinox.combine>`_
        in Equinox.

        :param params:
            The pytree containing only parameters.

        :param others:
            The pytree containing other elements.
        """
        return eqx.combine(params, others)

    def get_params_flatten(self) -> jax.Array:
        """
        Obtain a flattened 1D array of all parameters.
        """
        params, others = self.partition()
        return tree_fully_flatten(params)

    def get_params_unflatten(self, params: jax.Array) -> PyTree:
        """
        Obtain the parameters pytree from a flattened 1D array of all parameters.
        """
        params = to_replicated_array(params)
        return filter_tree_map(to_replicated_array, self._unravel_fn(params))

    @eqx.filter_jit
    def _update_model(self, model: PyTree, step: jax.Array) -> tuple[PyTree, jax.Array]:
        # The model after the update, and whether the step is finite. ``model`` is an
        # argument, so that new parameters don't trigger a recompilation.
        finite = jnp.all(jnp.isfinite(step))
        if not jnp.issubdtype(self.dtype, jnp.complexfloating):
            step = step.real

        step = -step.astype(self.dtype)
        step = self.get_params_unflatten(step)
        return apply_updates(model, step), finite

    def update(self, step: jax.Array) -> None:
        r"""
        Update the variational parameters of the state as
        :math:`\theta' = \theta - \delta\theta`.

        :param step:
            The update step :math:`\delta\theta`.

        .. note::

            The update direction is :math:`-\delta\theta` instead of :math:`\delta\theta`.
        """
        model, finite = self._update_model(self._model, step)
        if not finite:
            if jax.process_index() == 0:
                warn("Got invalid update step. The update is interrupted.")
            return
        self._model = model

    def save(self, file: str | Path | BinaryIO) -> None:
        """
        Save the variational model in the given file. This file can be used to load
        when initializing `~quantax.state.Variational`.
        """
        if jax.process_index() == 0:
            eqx.tree_serialise_leaves(file, self._model)

    def to_netket_model(self) -> eqx.Module:
        r"""
        Convert the state to an
        `equinox.Module <https://docs.kidger.site/equinox/api/module/module/#equinox.Module>`__
        compatible with `NetKet <https://www.netket.org/>`_, which can be passed to
        ``nk.vqs.MCState`` to measure observables.

        The module takes spin configurations with entries :math:`\pm 1` (NetKet's
        convention for
        `netket.hilbert.Spin <https://netket.readthedocs.io/en/latest/api/_generated/hilbert/netket.hilbert.Spin.html>`__)
        and returns the complex :math:`\log\psi`.

        .. warning::

            Training the generated state in NetKet is probably unstable, but the state
            can be reliably used to measure observables.
        """
        symm = self.symm

        def to_logpsi(psi: PsiArray) -> jax.Array:
            if isinstance(psi, LogArray):
                part, scale = psi.sign, psi.logabs
            else:
                part, scale = jnp.asarray(psi), 0.0
            cdtype = jnp.result_type(part.dtype, jnp.complex64)
            return jnp.log(part.astype(cdtype)) + scale

        def single_forward(
            model: Callable[[jax.Array], PsiArray], s: jax.Array
        ) -> jax.Array:
            s_symm = symm.get_symm_spins(s)
            psi = jax.vmap(model)(s_symm)
            psi = symm.symmetrize(psi, s)
            return to_logpsi(psi)

        class NetketModel(eqx.Module):
            model: eqx.Module
            forward: Callable = eqx.field(static=True)

            def __call__(self, x: jax.Array, *, key=None) -> jax.Array:
                x = jnp.asarray(x).reshape(-1, x.shape[-1])
                return jax.vmap(self.forward, in_axes=(None, 0))(self.model, x)

        return NetketModel(self._model, single_forward)
