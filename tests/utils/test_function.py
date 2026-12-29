import pytest
import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
from quantax.utils import LogArray, chunk_map, jit_chunk_vmap, to_distributed_array
from quantax.utils import function, shmap

NDEV = jax.device_count()


def _f(params, x):
    # per-sample function with an unbatched first argument holding a non-array leaf
    # (like the static fields of a model) and a pytree output with a LogArray leaf
    y = params["scale"] * jnp.sum(x ** params["power"])
    return {"y": y, "psi": LogArray.from_value(x[0])}, jnp.max(x)


PARAMS = {"scale": jnp.asarray(3.0), "power": 2}


def _batch(n):
    # mixed signs, no zeros
    x = np.arange(2 * n, dtype=np.float32).reshape(n, 2) - n + 0.5
    return to_distributed_array(x)


def _assert_matches_f(out, x):
    # numpy reference of the vmapped _f, which would compile op by op if run eagerly
    x = np.asarray(x)
    out, out_max = out
    np.testing.assert_allclose(out["y"], 3 * np.sum(x**2, axis=1), rtol=1e-6)
    assert isinstance(out["psi"], LogArray)
    np.testing.assert_array_equal(out["psi"].sign, np.sign(x[:, 0]))
    np.testing.assert_allclose(out["psi"].logabs, np.log(np.abs(x[:, 0])), rtol=1e-6)
    np.testing.assert_array_equal(out_max, np.max(x, axis=1))


# out_axes per output (a tuple) or shared by all outputs (an int)
@pytest.mark.parametrize("out_axes", [(0, 0), 0])
def test_jit_chunk_vmap_matches_vmap(out_axes):
    # 5 samples per device in chunks of 2, 2 and 1, whose outputs are written into
    # the ones of the device in the sample order
    x = _batch(5 * NDEV)
    g = jit_chunk_vmap(_f, (None, 0), out_axes, chunk_size=2)
    _assert_matches_f(g(PARAMS, x), x)


def test_chunk_map_single_output():
    # a single (non-tuple) output, as in the Variational forward pass, comes back
    # as is and not wrapped in a tuple, with an int out_axes for both the loop of
    # shard_batch and the Python loop, and with a 1-tuple for the Python loop (the
    # out_specs of shard_map must match the structure of the output)
    f = lambda x: jnp.sum(x, axis=1)
    x = _batch(5 * NDEV)
    for shard_batch, out_axes in [(True, 0), (False, 0), (False, (0,))]:
        g = chunk_map(f, 0, out_axes, chunk_size=2, shard_batch=shard_batch)
        out = eqx.filter_eval_shape(g, x)  # traces without compiling
        assert isinstance(out, jax.ShapeDtypeStruct), (shard_batch, out_axes)
        assert out.shape == (5 * NDEV,), (shard_batch, out_axes)


@pytest.mark.parametrize("shard_batch", [False, True])
def test_chunk_map_batch_axes(shard_batch):
    # batches along axis 1 of the argument and axis 1 or 0 of the outputs: 5 samples
    # per device in chunks of 2, with a shorter or a padded last chunk
    f = jax.jit(lambda x: (2 * x, jnp.sum(x, axis=0)))
    x = np.arange(3 * 5 * NDEV, dtype=np.float32).reshape(3, 5 * NDEV)
    for pad_last_chunk in [False, True]:
        kwargs = dict(shard_batch=shard_batch, pad_last_chunk=pad_last_chunk)
        g = eqx.filter_jit(chunk_map(f, 1, (1, 0), chunk_size=2, **kwargs))
        double, total = g(jnp.asarray(x))
        np.testing.assert_array_equal(double, 2 * x)
        np.testing.assert_array_equal(total, np.sum(x, axis=0))


def test_chunk_map_loop():
    # chunk_map without shard_batch, as used in sampling and local energies: f is called
    # chunk by chunk with at most chunk_size samples per device at a time
    batch_sizes = []
    shardings = []
    vf = jax.jit(jax.vmap(_f, in_axes=(None, 0)))

    def f(params, x):
        batch_sizes.append(x.shape[0])
        shardings.append(x.sharding)
        return vf(params, x)

    # 5 samples per device in chunks of 2: the last chunk is shorter, unless
    # pad_last_chunk pads it to a full chunk; the padded outputs are cut off
    x = _batch(5 * NDEV)
    for pad_last_chunk, sizes in [(False, [2, 2, 1]), (True, [2, 2, 2])]:
        batch_sizes.clear()
        g = chunk_map(f, (None, 0), chunk_size=2, pad_last_chunk=pad_last_chunk)
        _assert_matches_f(g(PARAMS, x), x)
        assert batch_sizes == [size * NDEV for size in sizes]
    # the chunks, slices of a jit output, have the sharding of the input as spelled,
    # which enters the compilation-cache key of a jitted f
    assert all(s == x.sharding for s in shardings)

    # a batch smaller than the chunk is passed through unchanged or padded alike
    x = to_distributed_array(np.asarray(x)[:NDEV])
    for pad_last_chunk, size in [(True, 2 * NDEV), (False, NDEV)]:
        batch_sizes.clear()
        g = chunk_map(f, (None, 0), chunk_size=2, pad_last_chunk=pad_last_chunk)
        _assert_matches_f(g(PARAMS, x), x)
        assert batch_sizes == [size]


def test_chunk_map_shard_batch_traces_local_shards():
    # shard_batch runs f inside shard_map, so f sees the per-device batch instead of
    # the global one, both for chunked batches and for the unchunked fast paths; it
    # loops over the chunks in the graph, so f is traced for the output shapes and
    # once for the loop, while the Python loop without shard_batch calls f for every
    # chunk
    shapes = []

    def f(params, x):
        shapes.append(x.shape[0])
        return jax.vmap(_f, in_axes=(None, 0))(params, x)

    x = _batch(4 * NDEV)
    for chunk_size, local, nchunks in [(2, 2, 2), (4, 4, 1), (None, 4, 1)]:
        traces = [local] * (1 if local == 4 else 2)
        for shard_batch, sizes in [(True, traces), (False, [local * NDEV] * nchunks)]:
            shapes.clear()
            g = chunk_map(f, (None, 0), chunk_size=chunk_size, shard_batch=shard_batch)
            eqx.filter_eval_shape(g, PARAMS, x)  # traces f without compiling
            assert shapes == sizes, (chunk_size, shard_batch)

    # A shorter last chunk follows the loop, unless pad_last_chunk pads it, which
    # also pads a batch smaller than the chunk.
    for chunk_size, pad_last_chunk, sizes in [
        (3, False, [3, 3, 1]),
        (3, True, [3, 3]),
        (8, False, [4]),
        (8, True, [8, 8]),
    ]:
        shapes.clear()
        kwargs = dict(chunk_size=chunk_size, pad_last_chunk=pad_last_chunk)
        g = eqx.filter_jit(chunk_map(f, (None, 0), shard_batch=True, **kwargs))
        _assert_matches_f(g(PARAMS, x), x)
        assert shapes == sizes, (chunk_size, pad_last_chunk)

    # in_axes=None replicates the inputs, so every device sees the whole batch, and the
    # same outputs of all devices aren't added
    shapes.clear()
    out = eqx.filter_jit(chunk_map(f, None, None, shard_batch=True))(PARAMS, x)
    _assert_matches_f(out, x)
    assert shapes == [4 * NDEV]

    # the unchunked shard_map gives the vmapped result (the chunked one is checked
    # in test_jit_chunk_vmap_matches_vmap)
    out = eqx.filter_jit(chunk_map(f, (None, 0), shard_batch=True))(PARAMS, x)
    _assert_matches_f(out, x)


def test_shmap_is_jitted():
    # without an outer jit, f is traced once and not run op by op in every call; its
    # name is the one of the program, by which the precompile skill finds the entries
    ntraces = 0

    def f(params, x):
        nonlocal ntraces
        ntraces += 1
        return params["scale"] * x ** params["power"]

    x = _batch(2 * NDEV)
    g = shmap(f, (None, 0), 0)
    for _ in range(2):
        np.testing.assert_allclose(g(PARAMS, x), 3 * np.asarray(x) ** 2, rtol=1e-6)
    assert ntraces == 1
    for fn in (g, eqx.filter_jit(g)):
        assert "@jit_f " in fn.lower(PARAMS, x).as_text()


@pytest.mark.parametrize("chunk_size", [1, 2])
def test_chunk_map_shard_batch_is_jitted(chunk_size):
    # like shmap, also if the batch is chunked
    ntraces = 0

    def f(x):
        nonlocal ntraces
        ntraces += 1
        return 2 * x

    x = _batch(2 * NDEV)
    g = chunk_map(f, chunk_size=chunk_size, shard_batch=True)
    np.testing.assert_array_equal(g(x), 2 * np.asarray(x))
    expected = ntraces
    g(x)
    assert ntraces == expected


def test_shmap_static_leaf_types():
    # equal static leaves of different types don't share a compiled program
    x = to_distributed_array(np.arange(NDEV, dtype=np.int32))
    g = shmap(lambda scale, x: scale * x, (None, 0), 0)
    assert g(2, x).dtype == jnp.int32
    assert g(2.0, x).dtype == jnp.float32


def test_shmap_sum_over_devices():
    # out_axes=None adds the sums of the devices, but not the outputs of replicated
    # inputs, which are the same on all devices
    x = _batch(2 * NDEV)
    f = lambda scale, x: {"sum": scale * jnp.sum(x**2)}
    ref = 3 * np.sum(np.asarray(x) ** 2)
    for in_axes in [(None, 0), (None, None), None]:
        out = jax.jit(shmap(f, in_axes, None))(jnp.asarray(3.0), x)
        np.testing.assert_allclose(out["sum"], ref, rtol=1e-6, err_msg=str(in_axes))


def test_chunk_map_fast_return_and_validation():
    f = lambda x: x
    # nothing to chunk: the original function is returned
    assert chunk_map(f, in_axes=None, chunk_size=2) is f
    assert chunk_map(f, in_axes=(None, None), chunk_size=2) is f
    assert chunk_map(f, chunk_size=None) is f
    # unbatched outputs mixed with batched ones can't be chunked
    with pytest.raises(NotImplementedError, match="None` in a tuple"):
        chunk_map(f, out_axes=(0, None), chunk_size=2)
    # the unbatched outputs of vmap would be summed over the chunks, and a bare None
    # also without chunks
    for out_axes, chunk_size in [(None, 2), ((0, None), 2), (None, None)]:
        with pytest.raises(NotImplementedError, match="jit_chunk_vmap"):
            jit_chunk_vmap(f, out_axes=out_axes, chunk_size=chunk_size)
    # batches of different sizes would be padded or cut
    for shard_batch in (False, True):
        add = chunk_map(jnp.add, chunk_size=2, shard_batch=shard_batch)
        with pytest.raises(ValueError, match="different batch sizes"):
            add(jnp.ones(4 * NDEV), jnp.ones(8 * NDEV))


def _sum_f(params, x, mask):
    # a sum over the batch with the zero padding of pad_last_chunk masked out, and a
    # pytree output with an unbatched argument holding a non-array leaf
    y = params["scale"] * jnp.sum(x ** params["power"], axis=1)
    return {"sum": jnp.sum(jnp.where(mask, y, 0))}, jnp.sum(mask)


def test_chunk_map_sum_over_chunks():
    # out_axes=None sums the outputs of the chunks, as f does on the whole batch: 5
    # samples per device in chunks of 2, 2 and 1, and chunks of 5 and 8 passed
    # through unchanged; with shard_batch, the sums of the devices are added
    n = 5 * NDEV
    x = _batch(n)
    mask = to_distributed_array(np.ones(n, bool))
    ref = 3 * np.sum(np.asarray(x) ** 2)
    for shard_batch in [False, True]:
        for chunk_size in [2, 5, 8, None]:
            kwargs = dict(chunk_size=chunk_size, shard_batch=shard_batch)
            g = eqx.filter_jit(chunk_map(_sum_f, (None, 0, 0), None, **kwargs))
            out, count = g(PARAMS, x, mask)
            np.testing.assert_allclose(out["sum"], ref, rtol=1e-6)
            assert int(count) == n, (shard_batch, chunk_size)

    # the non-array leaves of the outputs aren't summed
    f = lambda x: {"sum": jnp.sum(x), "order": 2, "name": "S"}
    for chunk_size in [2, None]:
        out = chunk_map(f, out_axes=None, chunk_size=chunk_size)(x)
        np.testing.assert_allclose(out["sum"], np.sum(np.asarray(x)), rtol=1e-6)
        assert out["order"] == 2 and out["name"] == "S"

    # f is called chunk by chunk, and pad_last_chunk pads the last chunk or a smaller
    # batch with zeros, which the mask keeps out of the sum
    batch_sizes = []
    shardings = []

    def f(params, x, mask):
        batch_sizes.append(x.shape[0])
        shardings.extend([x.sharding, mask.sharding])
        return _sum_f(params, x, mask)

    for chunk_size, pad_last_chunk, sizes in [
        (2, False, [2, 2, 1]),
        (2, True, [2] * 3),
        (8, True, [8]),
    ]:
        batch_sizes.clear()
        kwargs = dict(chunk_size=chunk_size, pad_last_chunk=pad_last_chunk)
        out, count = chunk_map(f, (None, 0, 0), None, **kwargs)(PARAMS, x, mask)
        np.testing.assert_allclose(out["sum"], ref, rtol=1e-6)
        assert int(count) == n
        assert batch_sizes == [size * NDEV for size in sizes]
    assert all(s == x.sharding for s in shardings)


def test_chunk_map_groups_of_chunks(monkeypatch):
    # Without shard_batch, more than `_MAX_CHUNKS` chunks are sliced and joined in
    # groups. With 2 chunks per group here, the 6 chunks of 11 samples per device take
    # 3 groups with a shorter last one, and f gets the same chunks in the same order
    # as without groups.
    monkeypatch.setattr(function, "_MAX_CHUNKS", 2)
    take_chunks = function._take_chunks
    slices = []  # (batch per device, chunk size, chunks) of every group

    def spy(args, in_axes, ndevices, batch, chunk_size):
        chunks = take_chunks(args, in_axes, ndevices, batch, chunk_size)
        slices.append((batch, chunk_size, len(chunks)))
        return chunks

    monkeypatch.setattr(function, "_take_chunks", spy)
    batch_sizes = []
    vf = jax.jit(jax.vmap(_f, in_axes=(None, 0)))
    sum_f = eqx.filter_jit(_sum_f)

    def f(params, x):
        batch_sizes.append(x.shape[0])
        return vf(params, x)

    n = 11 * NDEV
    x = _batch(n)
    mask = to_distributed_array(np.ones(n, bool))
    for pad_last_chunk, last in [(False, 1), (True, 2)]:
        batch_sizes.clear()
        slices.clear()
        kwargs = dict(chunk_size=2, pad_last_chunk=pad_last_chunk)
        _assert_matches_f(chunk_map(f, (None, 0), **kwargs)(PARAMS, x), x)
        assert batch_sizes == [2 * NDEV] * 5 + [last * NDEV]
        # groups of 4, 4 and 3 samples, the last one padded to 4 or not
        assert slices == [(4, 2, 2), (4, 2, 2), (2 + last, 2, 2)]
        # the non-array leaves of the outputs are kept, for one group and for more
        for m in [3 * NDEV, n]:
            g = chunk_map(lambda x: {"y": 2 * x, "name": "S"}, **kwargs)
            out = g(x[:m])
            np.testing.assert_array_equal(out["y"], 2 * np.asarray(x[:m]))
            assert out["name"] == "S"
        # the sums of the groups are added
        out, count = chunk_map(sum_f, (None, 0, 0), None, **kwargs)(PARAMS, x, mask)
        np.testing.assert_allclose(
            out["sum"], 3 * np.sum(np.asarray(x) ** 2), rtol=1e-6
        )
        assert int(count) == n
