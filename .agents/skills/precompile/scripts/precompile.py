"""Precompile the expensive jitted functions of a VMC run for a larger target topology.

Run this as a single process on one node of the same cluster, in the same environment
(jax/jaxlib, CUDA, XLA_FLAGS, GPU model) as the target run; one GPU is enough. It
writes the executables of

- the Metropolis sweep (`Metropolis._sweep_variational`, wave function included),
- the local-energy forward (`Variational._batch_forward`, used by `state(s)`),
- the Jacobian (`Variational._grad_vmap`, used by `state.jacobian`),

compiled for the target layout of TARGET_PROCESSES processes x
TARGET_DEVICES_PER_PROCESS devices, into the persistent compilation cache CACHE_DIR.
The target run (see target.py) loads them instead of compiling.

The CONFIG block must be identical to the target run: every argument of the
lattice, Hamiltonian-independent model and state settings, `max_parallel`, the
sampler class and its arguments, `nsamples`, default dtype, and matmul precision.
"""

import os

# persistent compilation cache on a filesystem shared with the target run
CACHE_DIR = "<shared path>/jax_cache"
# process layout of the target run, which enters the cache key, not only the total
# device count: (nodes, GPUs per node) for process_per_node.slurm, and
# (nodes * GPUs per node, 1) for process_per_gpu.slurm. E.g. 8 nodes of 4 GPUs:
TARGET_PROCESSES = 8
TARGET_DEVICES_PER_PROCESS = 4

# Since jaxlib 0.12.2, XLA compiles convolutions as cuDNN fusions and builds their
# cuDNN graphs at compile time. For a target with another device count than this
# job, the compilation has no device and needs the deviceless mode of cuDNN. The
# flag is hashed into the cache key, so target.py appends the same one. It must be
# set before importing jax.
os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "")
    + " --xla_gpu_cudnn_deviceless_compilation_mode=CUDNN_DEVICELESS_COMPILATION_AUTO"
)

import jax

# The cache must be configured before the first compilation, i.e. before
# importing quantax.
jax.config.update("jax_compilation_cache_dir", CACHE_DIR)
# The ahead-of-time compiles below reuse the autotuning results of the warm-up and
# are often shorter than the default 1 s threshold, under which nothing is written.
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

import numpy as np
import jax.numpy as jnp
import equinox as eqx
from equinox._jit import _preprocess  # equinox internals, checked with equinox 0.13
from jax.experimental import topologies
from jax.sharding import NamedSharding, Mesh, AxisType
from jax._src import cache_key as _cache_key  # jax internals of the cache key
import quantax as qtx
from quantax.utils import get_distributed_P, to_distributed_array
from quantax.utils.function import _AsyncJit


def use_portable_compilation_cache() -> None:
    """
    Make persistent-cache keys portable across device topologies of the same
    hardware (the same function is in target.py). Stock jax hashes the full topology
    fingerprint into every key. It differs between a compile-only topology and the
    same devices in a real multi-node run, which host layout metadata enters,
    although the compiled executable is identical. This hashes the device model(s)
    and the device count instead; the other components of the key (computation,
    compile options, jaxlib and CUDA versions, XLA flags) are hashed as usual.
    """

    def _hash_accelerator_config(hash_obj, accelerators) -> None:
        # a numpy array of devices up to jax 0.12.1, a DeviceList since 0.12.2
        devices = list(getattr(accelerators, "flat", accelerators))
        kinds = sorted({str(d.device_kind) for d in devices})
        _cache_key._hash_string(hash_obj, ",".join(kinds))
        hash_obj.update(len(devices).to_bytes(8, byteorder="big"))

    _cache_key._hash_accelerator_config = _hash_accelerator_config


def make_precompile_mesh(num_processes: int, local_device_count: int) -> Mesh:
    """
    Compile-only ``("process", "device")`` mesh of ``num_processes`` processes x
    ``local_device_count`` devices, mirroring `quantax.utils.make_mesh` of the target
    run without owning its devices. Arrays can't be created on it; it can only be
    used to trace, lower and compile. Only supported on GPU, with the same GPU
    model, CUDA, jaxlib and XLA flags as the target run, since the cache keys hash
    all of them.
    """
    backend = jax.local_devices()[0].client
    if backend.platform != "gpu":
        raise NotImplementedError(
            f"Compile-only meshes are only supported on GPU, got '{backend.platform}'."
        )
    use_portable_compilation_cache()
    # The compile-only PJRT client reports the device name as platform_version,
    # while the real runtime client reports the CUDA version ("PJRT C API\ncuda
    # ..."). The string is hashed into the cache key, so entries compiled here would
    # never be found by the real run: hash the strings of the real client instead.
    platform, platform_version = backend.platform, backend.platform_version

    def _hash_platform(hash_obj, backend) -> None:
        _cache_key._hash_string(hash_obj, platform)
        _cache_key._hash_string(hash_obj, platform_version)

    _cache_key._hash_platform = _hash_platform

    # partitions x hosts x devices, with every process in a partition of its own. The
    # devices of a partition are taken as connected by NVLink, for which XLA chooses
    # all-reduce kernels that fail between nodes at runtime (seen on GH200 nodes).
    topology = topologies.get_topology_desc(
        platform="cuda", topology=f"{num_processes}x1x{local_device_count}"
    )
    devices = np.array(topology.devices).reshape(num_processes, local_device_count)
    return Mesh(
        devices, ("process", "device"), axis_types=(AxisType.Auto, AxisType.Auto)
    )


# compile-only mesh of the target run; also makes the cache keys topology-portable
mesh = make_precompile_mesh(TARGET_PROCESSES, TARGET_DEVICES_PER_PROCESS)

# ------------------------------- CONFIG ---------------------------------------
# Must be identical to the target run.
NSAMPLES = 4096  # global number of samples of the target run
MAX_PARALLEL = (4096, 64, 4096)  # (forward, backward, ref) chunk per device
# type of the solver of the optimizer in the target run, i.e. its `solver_type`: auto
# for the default `auto_shift_eig`
SOLVER_TYPE = qtx.optimizer.SOLVER_TYPE.auto

qtx.sites.Square(8, Nparticles=(32, 32))
symm = qtx.symmetry.Rotation(np.pi / 2) @ qtx.symmetry.Flip()
symm = symm @ qtx.symmetry.SpinInverse()
model = qtx.model.ResConv(nblocks=4, channels=16, kernel_size=3)
state = qtx.state.Variational(model, symm=symm, max_parallel=MAX_PARALLEL)


def make_sampler(state, nsamples):
    # same sampler class and arguments as the target run, except `nsamples`
    # (scaled to the devices of this job) and no thermalization. MixSampler: split
    # `nsamples` among the components in the target's ratio, thermal_steps=0 for all
    return qtx.sampler.SpinExchange(state, nsamples, thermal_steps=0)


# ------------------------------------------------------------------------------


def aot_compile(jit_fn, args, shardings):
    """
    Lower and compile a jitted function for the target mesh, which is an equinox
    ``filter_jit`` wrapper or the `_AsyncJit` of quantax/utils/function.py.

    ``args`` are example arguments with the global shapes of the target run, and
    ``shardings`` gives, per argument, the target sharding of all its array leaves
    (None for unspecified, e.g. numpy scalars). The array leaves are replaced by
    `jax.ShapeDtypeStruct` templates. For ``filter_jit`` this is done after equinox
    splits the arguments, because its ``lower`` treats ShapeDtypeStruct as a static
    leaf. Mirrors `_call` of equinox/_jit.py.
    """
    target = {}
    for arg, sharding in zip(args, shardings):
        for leaf in jax.tree.leaves(eqx.filter(arg, eqx.is_array)):
            target[id(leaf)] = sharding

    def to_struct(x):
        if eqx.is_array(x):
            return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=target[id(x)])
        return x

    if isinstance(jit_fn, _AsyncJit):
        jit_fn.lower(*jax.tree.map(to_struct, args)).compile()
        return

    info = (
        jit_fn._signature,
        jit_fn._dynamic_fun,
        jit_fn._static_fun,
        jit_fn.donate_first,
        jit_fn.donate_rest,
    )
    donate, nodonate, static = _preprocess(info, args, {}, return_static=True)
    donate = jax.tree.map(to_struct, donate)
    nodonate = jax.tree.map(to_struct, nodonate)
    jit_fn._cached.lower(donate, nodonate, static).compile()


def cache_entries():
    names = os.listdir(CACHE_DIR) if os.path.isdir(CACHE_DIR) else []
    return {n for n in names if n.endswith("-cache")}


entries_before = cache_entries()

ndev = jax.device_count()  # devices of this single-process job
if NSAMPLES % mesh.size != 0:
    raise ValueError(f"NSAMPLES={NSAMPLES} is not divisible by {mesh.size} devices.")
ns_dev = NSAMPLES // mesh.size  # samples per device in the target run
s0 = np.asarray(qtx.utils.rand_states()).reshape(1, -1)
rows = lambda n: np.repeat(s0, n, axis=0)

# Same number of chains per device as the target run. The sampler sweeps them in
# chunks of `forward_chunk` (`ref_chunk` for local updates) per device if there
# are more chains than that, with a shorter last chunk if the chunk doesn't divide
# them, for which the sweep is compiled once more.
sampler = make_sampler(state, ns_dev * ndev)
# MixSampler: nsamples is the sum of the components'
assert sampler.nsamples == ns_dev * ndev, "make_sampler must give ns_dev * ndev chains"
chunk = state.ref_chunk if sampler.use_ref else state.forward_chunk
if chunk is None or chunk >= ns_dev:
    sweep_devs = [ns_dev]  # chains per device of the sweep calls in the target
elif ns_dev % chunk == 0:
    sweep_devs = [chunk]
else:
    sweep_devs = [chunk, ns_dev % chunk]

# The zero columns that `StochasticQNGD.get_Obar` appends to the Jacobian in the target
# run, up to a multiple of its device count: for a solver of type minnorm, and for one
# of type auto if the Jacobian has fewer rows than columns
VS_TYPE = qtx.state.VS_TYPE
nrows = NSAMPLES * (1 if state.vs_type == VS_TYPE.real_or_holomorphic else 2)
ncols = state.nparams * (2 if state.vs_type == VS_TYPE.non_holomorphic else 1)
is_minnorm = SOLVER_TYPE == qtx.optimizer.SOLVER_TYPE.minnorm
is_auto = SOLVER_TYPE == qtx.optimizer.SOLVER_TYPE.auto
pad_nparams = -ncols % mesh.size if is_minnorm or (is_auto and nrows < ncols) else 0

# 1. Warm-up on the real devices with the per-device batches of the target run.
# cuDNN/GEMM autotuning can't profile on compile-only devices, and an executable
# compiled with unresolved engine choices crashes at runtime. The autotuning
# results of the warm-up are stored in the per-fusion autotune cache next to the
# persistent cache (`jax_persistent_cache_enable_xla_caches`, enabled by default)
# and reused by the ahead-of-time compiles below.
if state.forward_chunk is not None:
    state(rows(state.forward_chunk * ndev))
s = to_distributed_array(jnp.asarray(rows(ns_dev * ndev)))
state.jacobian(s, pad_nparams=pad_nparams)
sampler.sweep(1)

# 2. Rebind the jitted functions of the state to the target mesh, so that the
# trace-time chunking and shard_map resolve to the target topology. The state
# and sampler can't run computations afterwards.
state._init_forward(mesh)
state._init_backward(mesh)
# Drop the in-memory traces of the warm-up. If the target has as many devices as
# this job, the global shapes coincide and jit would reuse the sweep traced on the
# local devices ("Received incompatible devices").
jax.clear_caches()

# 3. Ahead-of-time compile for the target mesh.
replicated = NamedSharding(mesh, jax.P())
# The cache key contains the sharding of the arguments as spelled by its spec.
# `get_distributed_P` leaves out the mesh axes of size 1, as JAX does for the
# outputs of jitted functions (e.g. the spins of a sweep), so that the arrays put
# by `to_distributed_array` and these outputs are spelled alike.
distributed = NamedSharding(mesh, get_distributed_P(mesh=mesh))

model = state.model
key = qtx.get_subkeys()
nsweeps = np.asarray(1, dtype=np.int32)  # traced, any value

# local energy forward
if state.forward_chunk is not None:
    s = rows(state.forward_chunk * mesh.size)
    aot_compile(state._batch_forward, (model, s), (replicated, distributed))

# Metropolis sweep, called by `sampler.sweep()`
for sweep_dev in sweep_devs:
    s = rows(sweep_dev * mesh.size)
    args = (sampler, key, nsweeps, s, model)
    shardings = (None, replicated, None, distributed, replicated)
    aot_compile(type(sampler)._sweep_variational, args, shardings)

# Jacobian of all samples, called by `StochasticQNGD.get_Obar` (SR, AdamSR, ...)
s = rows(NSAMPLES)
aot_compile(state._grad_vmap, (model, s, pad_nparams), (replicated, distributed, None))

PRECOMPILED = ("jit__sweep_variational", "jit_batch_forward", "jit_jacobian_fn")
new = sorted(n for n in cache_entries() - entries_before if n.startswith(PRECOMPILED))
# compare with the mesh and device kind printed by target.py
kind = mesh.devices.flat[0].device_kind
print(f"Target mesh {dict(mesh.shape)}, device kind: {kind}")
print("New cache entries (warm-up included):")
for name in new:
    print("  ", name[:60])
