from collections.abc import Callable
from functools import partial, wraps
from typing import Any
import numpy as np
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import PyTree
import equinox as eqx
from .array import array_extend
from .tree import filter_tree_map
from .sharding import make_mesh, get_distributed_P

# the most chunks sliced or joined in one jitted call, see `chunk_map`
_MAX_CHUNKS = 32


class _AsyncJit:
    """
    `equinox.filter_jit` that returns before the result is ready, like `jax.jit`. The
    outputs must be arrays.
    Equinox waits for the result of every call, which takes longer than a cheap forward
    pass on a GPU, once for every chunk of `chunk_map`.
    """

    def __init__(self, fn: Callable):
        def fn_leaves(arrays: tuple, static: tuple, treedef: Any) -> Any:
            leaves = [x if y is None else y[1] for x, y in zip(arrays, static)]
            return fn(*jax.tree.unflatten(treedef, leaves))

        # names the entry of the compilation cache, also under an outer `filter_jit`
        fn_leaves.__name__ = self.__name__ = fn.__name__
        self.__qualname__ = fn.__qualname__
        self._jitted = jax.jit(fn_leaves, static_argnums=(1, 2))

    @staticmethod
    def _split(args: tuple) -> tuple[tuple, tuple, Any]:
        # the traced and the static leaves, with None in the place of the others
        leaves, treedef = jax.tree.flatten(args)
        traced = [
            eqx.is_array(x) or isinstance(x, jax.ShapeDtypeStruct) for x in leaves
        ]
        arrays = tuple(x if t else None for x, t in zip(leaves, traced))
        # with the types, as 1, 1.0, and True are equal but give different programs
        static = tuple(None if t else (type(x), x) for x, t in zip(leaves, traced))
        return arrays, static, treedef

    def __call__(self, *args: Any) -> Any:
        return self._jitted(*self._split(args))

    def lower(self, *args: Any) -> jax.stages.Lowered:
        # arrays can be given as `jax.ShapeDtypeStruct`
        return self._jitted.lower(*self._split(args))


def _get_device_batch(args: tuple, in_axes: tuple, ndevices: int) -> int:
    sizes = set()
    for axis, arg in zip(in_axes, args):
        if axis is not None:
            arrays = jax.tree.leaves(eqx.filter(arg, eqx.is_array))
            sizes.update(x.shape[axis] for x in arrays)

    if len(sizes) > 1:
        raise ValueError(f"The arguments have different batch sizes {sorted(sizes)}.")
    return sizes.pop() // ndevices


def _split_devices(x: jax.Array, axis: int, ndevices: int) -> jax.Array:
    # The batch axis as an axis of the devices followed by the batch of each device.
    # The batches of the devices are contiguous along the batch axis.
    return x.reshape(*x.shape[:axis], ndevices, -1, *x.shape[axis + 1 :])


def _merge_devices(x: jax.Array, axis: int) -> jax.Array:
    # the inverse of `_split_devices`
    return x.reshape(*x.shape[:axis], -1, *x.shape[axis + 2 :])


def _leaf_axes(axes: tuple | int, tree: PyTree) -> PyTree:
    # the batch axis of every leaf of the outputs, from the one of the tree or the
    # ones of its entries
    if isinstance(axes, tuple) and type(tree) is not tuple:
        (axes,) = axes  # the axis of a single output
    return jax.tree.broadcast(axes, tree)


def _split_args(args: tuple, in_axes: tuple, ndevices: int, batch: int) -> tuple:
    # The arrays of the batched arguments, each with an axis of the devices in front
    # of its batch axis, which is padded with zeros to `batch` entries per device.
    # The static leaves and the unbatched arguments are None. f gets them from the
    # arguments themselves, as the arrays of an unbatched argument would be copied
    # if a jitted function returned them.
    def fn_split(x: jax.Array, axis: int) -> jax.Array:
        x = _split_devices(x, axis, ndevices)
        return array_extend(x, batch, axis + 1)

    dynamic_args = []
    for axis, arg in zip(in_axes, args):
        if axis is None:
            dynamic_args.append(None)
        else:
            dynamic = eqx.filter(arg, eqx.is_array)
            dynamic = jax.tree.map(lambda x: fn_split(x, axis), dynamic)
            dynamic_args.append(dynamic)

    return tuple(dynamic_args)


def _take_chunk(args: tuple, in_axes: tuple, start: ArrayLike, size: int) -> tuple:
    # the entries [start, start + size) of every device in the arrays of `_split_args`,
    # merged back into one batch axis
    def take(x: jax.Array, axis: int) -> jax.Array:
        x = jax.lax.dynamic_slice_in_dim(x, start, size, axis + 1)
        return _merge_devices(x, axis)

    return jax.tree.map(take, args, jax.tree.broadcast(in_axes, args))


def _put_chunk(
    outputs: PyTree, chunk: PyTree, axes: PyTree, start: ArrayLike
) -> PyTree:
    # the outputs of a chunk written in place to the entries of every device from
    # start on
    def put(out, x, axis):
        x = _split_devices(x, axis, out.shape[axis])
        return jax.lax.dynamic_update_slice_in_dim(out, x, start, axis + 1)

    return filter_tree_map(put, outputs, chunk, axes)


@partial(jax.jit, static_argnums=(1, 2, 3, 4))
def _take_chunks(
    args: tuple, in_axes: tuple, ndevices: int, batch: int, chunk_size: int
) -> list:
    # `_take_chunk` of all the chunks in one call, the last one shorter if
    # `chunk_size` doesn't divide `batch`
    dynamic_args = _split_args(args, in_axes, ndevices, batch)
    return [
        _take_chunk(dynamic_args, in_axes, start, min(chunk_size, batch - start))
        for start in range(0, batch, chunk_size)
    ]


@eqx.filter_jit
def _merge_chunks(
    outputs: list, out_axes: tuple | int, ndevices: int, batch: int
) -> PyTree:
    # The outputs of all the chunks of `_take_chunks` in one call: the entries of
    # every device are joined along its batch axis and lose the zero padding beyond
    # `batch`. They are written one after another into zeros: for a concatenation, the
    # GPU compiler tunes on buffers of the size of the operands. `eqx.filter_jit` waits
    # for the result, so that at most `_MAX_CHUNKS` chunks are queued on the devices.
    def merge(x: jax.Array, axis: int, *rest: jax.Array) -> jax.Array:
        chunks = [_split_devices(x, axis, ndevices) for x in (x, *rest)]
        shape = list(chunks[0].shape)
        shape[axis + 1] = batch
        out = jnp.zeros(shape, chunks[0].dtype)
        start = 0
        for chunk in chunks:
            size = min(chunk.shape[axis + 1], batch - start)
            chunk = jax.lax.slice_in_dim(chunk, 0, size, axis=axis + 1)
            out = jax.lax.dynamic_update_slice_in_dim(out, chunk, start, axis + 1)
            start += size
        return _merge_devices(out, axis)

    out_leaf_axes = _leaf_axes(out_axes, outputs[0])
    return filter_tree_map(merge, outputs[0], out_leaf_axes, *outputs[1:])


@partial(jax.jit, static_argnums=(1, 2, 4))
def _take_group(
    args: tuple, in_axes: tuple, ndevices: int, start: ArrayLike, size: int
) -> tuple:
    # `_take_chunk` of a group of chunks
    batch = _get_device_batch(args, in_axes, ndevices)
    dynamic_args = _split_args(args, in_axes, ndevices, batch)
    return _take_chunk(dynamic_args, in_axes, start, size)


@partial(eqx.filter_jit, donate="all-except-first")
def _put_group(
    group: PyTree,
    outputs: PyTree,
    out_axes: tuple | int,
    ndevices: int,
    start: ArrayLike,
    batch: int,
) -> PyTree:
    # The outputs of a group of chunks written in place into the ones of the whole
    # batch, which are created as zeros for the first group.
    out_leaf_axes = _leaf_axes(out_axes, group)
    if outputs is None:
        zeros = lambda x, axis: jnp.zeros(
            (*x.shape[:axis], ndevices, batch, *x.shape[axis + 1 :]), x.dtype
        )
        outputs = filter_tree_map(zeros, group, out_leaf_axes)
    else:
        split = lambda x, axis: _split_devices(x, axis, ndevices)
        outputs = filter_tree_map(split, outputs, out_leaf_axes)
    outputs = _put_chunk(outputs, group, out_leaf_axes, start)
    return filter_tree_map(_merge_devices, outputs, out_leaf_axes)


def _axes_to_specs(
    axes: tuple[int | None, ...] | int | None, mesh: jax.sharding.Mesh
) -> jax.P | tuple[jax.P, ...]:
    if axes is None:
        return jax.P()  # replicated (no sharded axis)
    elif isinstance(axes, int):
        return get_distributed_P(axes, mesh)
    else:
        return tuple(jax.P() if a is None else get_distributed_P(a, mesh) for a in axes)


def _no_batch(in_axes: tuple | int | None) -> bool:
    axes = in_axes if isinstance(in_axes, tuple) else (in_axes,)
    return all(axis is None for axis in axes)


def shmap(
    f: Callable,
    in_axes: tuple | int | None,
    out_axes: tuple | int | None,
    mesh: jax.sharding.Mesh | None = None,
) -> Callable:
    """
    f -> jit(shard_map(f)), sharded along the first dimension

    :param f:
        The function to be converted. The arguments of f will be sharded. Their leaves
        that are not arrays must be hashable, and the outputs must be arrays.

    :param in_axes:
        The sharded axes of f input arguments.

    :param out_axes:
        The sharded axes of f outputs. ``None`` means that ``f`` returns sums over its
        batch, which are added up over the devices, so ``f`` must not reduce over the
        devices itself. The outputs are not added if all ``in_axes`` are ``None``. A
        ``None`` in a tuple marks an output that is the same on all devices.

    :param mesh:
        The device mesh to shard over, default to `~quantax.utils.make_mesh`.
    """

    if mesh is None:
        mesh = make_mesh()
    in_specs = _axes_to_specs(in_axes, mesh)
    out_specs = _axes_to_specs(out_axes, mesh)
    add_devices = out_axes is None and not _no_batch(in_axes)

    @wraps(f)
    def sharded_f(*args):
        # shard_map accepts only array leaves; close over eqx static (non-array)
        # leaves (dtypes, callables, hyperparams) instead of passing them through.
        dynamic, static = eqx.partition(args, eqx.is_array)

        def body(arrays):
            outputs = f(*eqx.combine(arrays, static))
            if add_devices:
                psum = lambda x: jax.lax.psum(x, mesh.axis_names)
                outputs = jax.tree.map(psum, outputs)
            return outputs

        fn = jax.shard_map(
            body, mesh=mesh, in_specs=(in_specs,), out_specs=out_specs, check_vma=False
        )
        return fn(dynamic)

    # without jit, shard_map runs f op by op
    return _AsyncJit(sharded_f)


def _chunk_map_eager(
    f: Callable,
    in_axes: tuple | int | None,
    out_axes: tuple | int | None,
    chunk_size: int,
    pad_last_chunk: bool,
    mesh: jax.sharding.Mesh,
) -> Callable:
    # `chunk_map` without shard_batch: f gets the chunks of all devices one by one in
    # a Python loop. It is the only operation launched per chunk, apart from the
    # additions of sums: the chunks are sliced in one jitted call and their outputs
    # are joined in another.
    def chunked_f(*args):
        _in_axes = in_axes if isinstance(in_axes, tuple) else (in_axes,) * len(args)

        batch = _get_device_batch(args, _in_axes, mesh.size)
        no_chunk = batch == chunk_size or (batch < chunk_size and not pad_last_chunk)
        if batch == 0 or no_chunk:
            return f(*args)

        # only the arrays to slice, as the static values would recompile the calls
        batched_args = tuple(
            None if a is None else eqx.filter(x, eqx.is_array)
            for a, x in zip(_in_axes, args)
        )
        outputs = None
        # The chunks are handled in groups, so that the jitted calls compile in a time
        # that doesn't grow with the number of chunks, and only the slices of one
        # group are held.
        group_size = _MAX_CHUNKS * chunk_size
        for start in range(0, batch, group_size):
            size = min(group_size, batch - start)
            start = np.asarray(start, np.int32)  # traced
            if size < batch:
                grouped_args = _take_group(
                    batched_args, _in_axes, mesh.size, start, size
                )
            else:
                grouped_args = batched_args
            # the entries of a device with the zero padding to full chunks
            size_pad = -(-size // chunk_size) * chunk_size if pad_last_chunk else size
            chunked_args = _take_chunks(
                grouped_args, _in_axes, mesh.size, size_pad, chunk_size
            )
            del grouped_args  # not held while f runs

            # with the static leaves and the unbatched arguments
            chunked_outputs = (f(*eqx.combine(chunk, args)) for chunk in chunked_args)
            del chunked_args  # freed once f has run on all chunks

            if out_axes is None:
                for chunk_outputs in chunked_outputs:
                    if outputs is None:
                        outputs = chunk_outputs
                    else:
                        outputs = filter_tree_map(jnp.add, outputs, chunk_outputs)
            else:
                grouped_outputs = _merge_chunks(
                    list(chunked_outputs), out_axes, mesh.size, size
                )
                if size < batch:
                    grouped_outputs = _put_group(
                        grouped_outputs, outputs, out_axes, mesh.size, start, batch
                    )
                outputs = grouped_outputs
        return outputs

    return chunked_f


def _chunk_map_shard(
    f: Callable,
    in_axes: tuple | int | None,
    out_axes: tuple | int | None,
    chunk_size: int,
    pad_last_chunk: bool,
    mesh: jax.sharding.Mesh,
) -> Callable:
    # `chunk_map` with shard_batch: f gets the chunks of one device in a loop in the
    # graph, inside shard_map.
    def chunked_f(*args):
        _in_axes = in_axes if isinstance(in_axes, tuple) else (in_axes,) * len(args)

        batch = _get_device_batch(args, _in_axes, mesh.size)
        if batch == chunk_size or (batch < chunk_size and not pad_last_chunk):
            return shmap(f, _in_axes, out_axes, mesh)(*args)

        # the batch of a device with the zero padding to full chunks
        batch_pad = -(-batch // chunk_size) * chunk_size if pad_last_chunk else batch

        def fn_loop(*args):
            # 1. Every batched array is padded with zeros to `batch_pad` entries.
            dynamic_args = _split_args(args, _in_axes, 1, batch_pad)

            # 2. f runs chunk by chunk. Its outputs are written in place into the ones
            # of the whole batch, or added to the sums.
            def fn_chunk(start, size):
                chunk_args = _take_chunk(dynamic_args, _in_axes, start, size)
                # with the static leaves and the unbatched arguments
                return f(*eqx.combine(chunk_args, args))

            # The outputs start from zeros of the shapes of a chunk, which take one
            # more trace of f.
            shapes = jax.eval_shape(lambda: fn_chunk(0, chunk_size))
            outputs = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)
            if out_axes is not None:
                # extended with zeros to the whole batch
                out_leaf_axes = _leaf_axes(out_axes, outputs)
                extend = lambda x, axis: array_extend(
                    _split_devices(x, axis, 1), batch_pad, axis + 1
                )
                outputs = filter_tree_map(extend, outputs, out_leaf_axes)
            else:
                out_leaf_axes = None

            def fn_write(outputs, start, size):
                # f on this chunk follows the previous chunks in the graph, so that
                # their workspaces don't add up
                start = jnp.asarray(start)
                outputs, start = jax.lax.optimization_barrier((outputs, start))
                chunk_outputs = fn_chunk(start, size)
                if out_axes is None:
                    return filter_tree_map(jnp.add, outputs, chunk_outputs)
                return _put_chunk(outputs, chunk_outputs, out_leaf_axes, start)

            # the full chunks in a loop, then a shorter last chunk
            nfull, tail = divmod(batch_pad, chunk_size)
            body = lambda i, outputs: fn_write(outputs, i * chunk_size, chunk_size)
            outputs = jax.lax.fori_loop(0, nfull, body, outputs)
            if tail > 0:
                outputs = fn_write(outputs, nfull * chunk_size, tail)

            # 3. The outputs lose the zero padding.
            if out_axes is not None:
                # The reshape stays behind the write of a shorter last chunk, which
                # the CPU backend otherwise doesn't do in place.
                outputs = jax.lax.optimization_barrier(outputs)
                if pad_last_chunk:
                    cut = lambda x, axis: jax.lax.slice_in_dim(
                        x, 0, batch, axis=axis + 1
                    )
                    outputs = filter_tree_map(cut, outputs, out_leaf_axes)
                outputs = filter_tree_map(_merge_devices, outputs, out_leaf_axes)
            return outputs

        return shmap(fn_loop, _in_axes, out_axes, mesh)(*args)

    return chunked_f


def chunk_map(
    f: Callable,
    in_axes: tuple | int | None = 0,
    out_axes: tuple | int | None = 0,
    chunk_size: int | None = None,
    shard_batch: bool = False,
    pad_last_chunk: bool = False,
    mesh: jax.sharding.Mesh | None = None,
) -> Callable:
    """
    Convert a vmapped function to a function with chunked batches. The batch on each
    device is split into chunks of the chunk size, on which ``f`` is called one after
    another.

    :param f:
        The function to be converted. The arguments of f are assumed to be sharded.

    :param in_axes:
        The vmapped axes of f which are to be chunked.

    :param out_axes:
        The vmapped axes of outputs. ``None`` means that ``f`` returns sums over its
        batch, which are added up to the ones of the whole batch.

    :param chunk_size:
        The chunk size on each device, default to no chunks.

    :param shard_batch:
        Whether to run ``f`` inside `jax.shard_map`, so that each device only processes
        its own part of the batch. ``f`` must then be jittable and can't call another
        `chunk_map`- or `jit_chunk_vmap`-wrapped function or `shmap`. Use it in
        particular for functions that JAX can't partition along the batch, e.g. Pallas
        kernels. Default to False, in which case ``f`` is called with the chunks of all
        devices as global arrays and needn't be jittable.

    :param pad_last_chunk:
        Whether to pad the last chunk with 0 to the chunk size, so that ``f`` is always
        called with the same batch size and compiled only once. The padded outputs are
        dropped, but with ``out_axes=None`` the zeros must not contribute to the sums.
        Default to False, in which case the last chunk is shorter.

    :param mesh:
        The device mesh, default to `~quantax.utils.make_mesh`.
    """
    if mesh is None:
        mesh = make_mesh()
    # fast return if chunk is not necessary
    if _no_batch(in_axes) or chunk_size is None:
        return shmap(f, in_axes, out_axes, mesh) if shard_batch else f

    any_none = isinstance(out_axes, tuple) and any(axis is None for axis in out_axes)
    if any_none:
        raise NotImplementedError(
            "`chunk_map` with `None` in a tuple of `out_axes` not implemented"
        )

    if shard_batch:
        fn = _chunk_map_shard(f, in_axes, out_axes, chunk_size, pad_last_chunk, mesh)
        # without jit, every call would compile a new `shmap`
        return _AsyncJit(fn)
    return _chunk_map_eager(f, in_axes, out_axes, chunk_size, pad_last_chunk, mesh)


def jit_chunk_vmap(
    f: Callable,
    in_axes: int | tuple | None = 0,
    out_axes: int | tuple | None = 0,
    chunk_size: int | None = None,
    mesh: jax.sharding.Mesh | None = None,
) -> Callable:
    """
    f -> jit(chunk_map(vmap(f), shard_batch=True))

    The batches must be divisible by the number of devices, and ``f`` can't call another
    function built on `jax.shard_map`, see `chunk_map`.

    :param f:
        The function to be converted. The arguments of f will be sharded.

    :param in_axes:
        The mapped axes of f input arguments, an int or None for each argument.

    :param out_axes:
        The mapped axes of f outputs, an int for each output.

    :param chunk_size:
        The chunk size on each device. If None, no chunking will be applied.

    :param mesh:
        The device mesh, default to `~quantax.utils.make_mesh`.
    """
    unbatched = isinstance(out_axes, tuple) and any(axis is None for axis in out_axes)
    if out_axes is None or (unbatched and chunk_size is not None):
        # the unbatched outputs of vmap, not the sums over the chunks of chunk_map, as
        # which chunk_map with shard_batch takes a bare None also without chunks
        raise NotImplementedError(
            "`jit_chunk_vmap` with `None` in `out_axes` not implemented"
        )
    f = eqx.filter_vmap(f, in_axes=in_axes, out_axes=out_axes)
    f = chunk_map(f, in_axes, out_axes, chunk_size, shard_batch=True, mesh=mesh)
    f = eqx.filter_jit(f)
    return f
