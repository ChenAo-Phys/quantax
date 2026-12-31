import numpy as np
import pytest
import jax
from jax.sharding import NamedSharding
from quantax.utils import (
    make_mesh,
    get_distributed_P,
    get_distributed_sharding,
    get_replicated_sharding,
)

NDEV = jax.device_count()


def test_mesh_and_sharding_layouts():
    mesh = make_mesh()
    # a (process, device) mesh spanning every device of the job
    assert mesh.axis_names == ("process", "device")
    assert mesh.devices.shape == (jax.process_count(), jax.local_device_count())
    assert set(mesh.devices.flat) == set(jax.devices())

    # distributed: the first axis is split evenly, one distinct block per device
    x = np.arange(2 * NDEV * 3).reshape(2 * NDEV, 3)
    dist = jax.device_put(x, get_distributed_sharding())
    blocks = sorted(np.asarray(s.data).tolist() for s in dist.addressable_shards)
    assert blocks == [x[2 * i : 2 * i + 2].tolist() for i in range(NDEV)]
    # get_distributed_P(axis) splits another axis instead
    y = jax.device_put(x.T, NamedSharding(mesh, get_distributed_P(1)))
    assert all(s.data.shape == (3, 2) for s in y.addressable_shards)
    # The spec leaves out the mesh axes of size 1, here the "process" axis of a single
    # process, as JAX does for the outputs of jitted functions, which then compare
    # equal to the distributed sharding.
    assert get_distributed_sharding().spec == (jax.P("device") if NDEV > 1 else jax.P())
    assert get_distributed_P(1) == (jax.P(None, "device") if NDEV > 1 else jax.P())
    with pytest.raises(ValueError, match="non-negative"):
        get_distributed_P(-1)
    assert jax.jit(lambda a: a.sum(1))(dist).sharding == get_distributed_sharding()
    if NDEV > 2 and NDEV % 2 == 0:
        # another mesh, e.g. the compile-only mesh of the precompile skill
        devices = np.array(jax.devices()).reshape(2, NDEV // 2)
        mesh2 = jax.sharding.Mesh(devices, ("process", "device"))
        assert get_distributed_P(1, mesh2) == jax.P(None, ("process", "device"))
    # replicated: a full copy on every device
    repl = jax.device_put(x, get_replicated_sharding())
    assert len(repl.addressable_shards) == NDEV
    for s in repl.addressable_shards:
        np.testing.assert_array_equal(s.data, x)
