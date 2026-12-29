"""
Helpers for building the JAX device mesh and the shardings Quantax uses to
distribute or replicate arrays across all available devices.

The mesh is two-dimensional, ``("process", "device")``, with one axis of size
`jax.process_count` and another of size :func:`jax.local_device_count`,
so that its size always matches the total number of devices in the job.
Distributed arrays are split along their first dimension over the flattened
mesh; replicated arrays are copied to every device.
"""

import numpy as np
import jax
from jax.sharding import NamedSharding, Mesh, AxisType


def make_mesh() -> Mesh:
    """
    Build the device mesh spanning all devices in :func:`jax.devices`.

    :return:
        A ``("process", "device")`` :class:`jax.sharding.Mesh` whose two axes
        have sizes `jax.process_count` and :func:`jax.local_device_count`.
    """
    # `jax.make_mesh` rejects multi-slice topologies, e.g. several GPU nodes since JAX
    # 0.10. `jax.devices` is ordered by process, so the reshape gives the same layout.
    devices = np.array(jax.devices()).reshape(
        jax.process_count(), jax.local_device_count()
    )
    return Mesh(
        devices, ("process", "device"), axis_types=(AxisType.Auto, AxisType.Auto)
    )


def get_distributed_P(axis: int = 0, mesh: Mesh | None = None) -> jax.P:
    """
    The `jax.sharding.PartitionSpec` (``jax.P``) that distributes an array along the
    given axis over the axes of the mesh, default to `make_mesh`. The mesh axes of size
    1 are left out, e.g. ``P("device")`` in a single process.
    """
    if axis < 0:
        raise ValueError(f"`axis` should be non-negative, got {axis}.")
    if mesh is None:
        mesh = make_mesh()
    # JAX spells the sharding of the outputs of jitted functions in the same way, without
    # the axes of size 1, so that they compare equal to the one built from this spec.
    names = tuple(name for name, size in mesh.shape.items() if size > 1)
    if not names:
        return jax.P()  # a single device
    return jax.P(*((None,) * axis), names)


def get_distributed_sharding() -> NamedSharding:
    """
    The sharding that splits an array's first dimension evenly across all
    devices in :func:`jax.devices`.

    :return:
        A :class:`jax.sharding.NamedSharding` combining :func:`make_mesh` with
        :func:`get_distributed_P`.
    """
    mesh = make_mesh()
    return NamedSharding(mesh, get_distributed_P(mesh=mesh))


def get_replicated_sharding() -> NamedSharding:
    """
    The sharding that replicates an array on every device in
    :func:`jax.devices`.

    :return:
        A :class:`jax.sharding.NamedSharding` combining :func:`make_mesh` with
        an empty `jax.sharding.PartitionSpec`.
    """
    mesh = make_mesh()
    return NamedSharding(mesh, jax.P())
