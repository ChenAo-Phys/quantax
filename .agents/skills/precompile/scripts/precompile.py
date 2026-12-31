"""Precompile the expensive jitted functions of a VMC run for a larger target topology.

Run this as a single process on one node of the same cluster, in the same environment
(jax/jaxlib, CUDA, XLA_FLAGS, GPU model) as the target run, with the GPUs of one
process of the target run. It writes the executables of

- the Metropolis sweep (`Metropolis._sweep_variational`, wave function included),
- the local-energy forward (`Variational._batch_forward`, used by `state(s)`),
- the Jacobian (`Variational._grad_vmap`, used by `state.jacobian`),
- the solve (`Updater.update` with the solver, used by `optimizer.solve`),

compiled for the target layout of TARGET_PROCESSES processes x
TARGET_DEVICES_PER_PROCESS devices, into the persistent compilation cache CACHE_DIR.
The target run (see target.py) loads them instead of compiling.

The CONFIG block must be identical to the target run: every argument of the
lattice, Hamiltonian-independent model and state settings, `max_parallel`, the
sampler class and its arguments, `nsamples`, default dtype, matmul precision, and
the optimizer with its solver and their arguments.
"""

import functools
import os
import subprocess
import sys

# persistent compilation cache on a filesystem shared with the target run
CACHE_DIR = "<shared path>/jax_cache"
# process layout of the target run, which enters the cache key, not only the total
# device count: (nodes, GPUs per node) for process_per_node.slurm, and
# (nodes * GPUs per node, 1) for process_per_gpu.slurm. E.g. 8 nodes of 4 GPUs:
TARGET_PROCESSES = 8
TARGET_DEVICES_PER_PROCESS = 4

# The solve is autotuned by a second process of this script, see step 0 below. It
# runs first, before this process takes the memory of the GPUs.
AUTOTUNE_SOLVE = "PRECOMPILE_AUTOTUNE_SOLVE" in os.environ
if not AUTOTUNE_SOLVE:
    env = dict(os.environ, PRECOMPILE_AUTOTUNE_SOLVE="1")
    subprocess.run([sys.executable, *sys.argv], env=env, check=True)

# Since jaxlib 0.12.2, XLA compiles convolutions as cuDNN fusions and builds their
# cuDNN graphs at compile time. For a target with another device count than this
# job, the compilation has no device and needs the deviceless mode of cuDNN. The
# flag is hashed into the cache key, so target.py appends the same one. It must be
# set before importing jax.
os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "")
    + " --xla_gpu_cudnn_deviceless_compilation_mode=CUDNN_DEVICELESS_COMPILATION_AUTO"
)
if AUTOTUNE_SOLVE:
    # Every process of a run autotunes a share of the kernels and waits for the
    # results of the others, which don't exist here.
    os.environ["XLA_FLAGS"] += " --xla_gpu_shard_autotuning=false"

import jax

# The GPUs of one process of the target run, the first ones of this job: the mock
# topology below needs exactly these.
devices = ",".join(str(i) for i in range(TARGET_DEVICES_PER_PROCESS))
jax.config.update("jax_cuda_visible_devices", devices)

if AUTOTUNE_SOLVE:
    # The devices of the target run, of which the local ones exist. Programs for all
    # of them are compiled and autotuned on the local ones, but can't communicate.
    topology = f"{TARGET_PROCESSES}x1x{TARGET_DEVICES_PER_PROCESS}"
    jax.config.update("jax_mock_gpu_topology", topology)
    # jax compares every array it puts on the devices between the processes
    from jax.experimental import multihost_utils

    multihost_utils.assert_equal = lambda *args, **kwargs: None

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


if AUTOTUNE_SOLVE:
    mesh = qtx.utils.make_mesh()  # the mock devices
else:
    # compile-only mesh of the target run; also makes the cache keys topology-portable
    mesh = make_precompile_mesh(TARGET_PROCESSES, TARGET_DEVICES_PER_PROCESS)

# ------------------------------- CONFIG ---------------------------------------
# Must be identical to the target run.
NSAMPLES = 4096  # global number of samples of the target run
MAX_PARALLEL = (4096, 64, 4096)  # (forward, backward, ref) chunk per device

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


# The optimizer class, the solver and their arguments are compiled into the solve.
# The Hamiltonian isn't, and may differ from the one of the target run.
H = qtx.operator.Heisenberg(J=[1.0, 0.5], neighbor=[1, 2], msr=True)
optimizer = qtx.optimizer.SR(state, H)
# ------------------------------------------------------------------------------


def aot_compile(jit_fn, args, shardings):
    """
    Lower and compile a jitted function for the target mesh, which is an equinox
    ``filter_jit`` wrapper, the `_AsyncJit` of quantax/utils/function.py, or a
    ``jax.jit``.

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

    if not hasattr(jit_fn, "_cached"):  # `_AsyncJit` or `jax.jit`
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


if NSAMPLES % mesh.size != 0:
    raise ValueError(f"NSAMPLES={NSAMPLES} is not divisible by {mesh.size} devices.")

# The Jacobian of the target run, as `QNGD.solve` passes it to the solver: distributed
# over its columns for a solver of type minnorm, and for one of type auto (the default
# `auto_shift_eig`) if it has fewer rows than columns. `StochasticQNGD.get_Obar` then
# appends zero columns up to a multiple of the device count. For an iterative solver
# it appends them up to a multiple of 1024 per device if there are more than 2^15
# columns per device, and otherwise of 1024 if there are more than 2^15.
VS_TYPE = qtx.state.VS_TYPE
SOLVER_TYPE = qtx.optimizer.SOLVER_TYPE
nrows = NSAMPLES * (1 if state.vs_type == VS_TYPE.real_or_holomorphic else 2)
ncols = state.nparams * (2 if state.vs_type == VS_TYPE.non_holomorphic else 1)
stype = optimizer.solver.solver_type
by_columns = stype == SOLVER_TYPE.minnorm or (
    stype == SOLVER_TYPE.auto and nrows < ncols
)
if by_columns:
    pad_nparams = -ncols % mesh.size
elif stype == SOLVER_TYPE.iterative and ncols > 2**15 * mesh.size:
    pad_nparams = -ncols % (1024 * mesh.size)
elif stype == SOLVER_TYPE.iterative and ncols > 2**15:
    pad_nparams = -ncols % 1024
else:
    pad_nparams = 0

# The dtypes of the Jacobian and of Ebar, which real-time evolution makes complex
dtype = jnp.dtype(qtx.get_default_dtype())
if state.vs_type != VS_TYPE.real_or_holomorphic:
    dtype = jnp.finfo(dtype).dtype
Ebar_dtype = optimizer._prepare_Ebar(np.zeros(2, dtype)).dtype


def precompile_solve():
    """
    Compile the solve for the mesh from the shapes of its arguments in the target
    run, without an array of the size of the Jacobian.
    """
    replicated = NamedSharding(mesh, jax.P())
    by_rows = NamedSharding(mesh, get_distributed_P(mesh=mesh))
    Obar_sharding = NamedSharding(mesh, get_distributed_P(1 if by_columns else 0, mesh))
    Ebar_sharding = replicated if by_columns else by_rows
    # examples of the arguments without memory
    Obar = np.broadcast_to(np.zeros((), dtype), (nrows, ncols + pad_nparams))
    Ebar = np.broadcast_to(np.zeros((), Ebar_dtype), (nrows,))
    updater, solver = optimizer.updater, optimizer.solver
    if hasattr(type(updater).update, "_cached"):
        # SR, SPRING: `update` is one jitted function with the solver traced in it
        fn, args = type(updater).update, (updater, Obar, Ebar, optimizer._buffers)
    else:
        # MARCH, AdamSR: the solver is called between jitted functions of the updater
        fn, args = type(solver).__call__, (solver, Obar, Ebar)
    aot_compile(fn, args, (None, Obar_sharding, Ebar_sharding, replicated))


# 0. In the second process: the solve is compiled for the mock devices of the target
# run, which autotunes its kernels on the local GPUs for the ahead-of-time compile of
# step 3. This allocates the part of the Jacobian of one device.
if AUTOTUNE_SOLVE:
    # the rule above is the one of the package, which reads the mock devices here
    assert pad_nparams == optimizer._pad_nparams(NSAMPLES)
    precompile_solve()
    sys.exit()

entries_before = cache_entries()

ndev = jax.device_count()  # devices of this single-process job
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

# 1. Warm-up on the real devices with the per-device batches of the target run.
# Autotuning can't profile on compile-only devices, and an executable compiled with
# unresolved cuDNN choices crashes at runtime. The autotuning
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

# The solve, called by `optimizer.solve`. Its trace takes the devices from jax instead
# of a mesh, so the functions of jax that quantax reads them from answer for the target
# mesh from here on.
jax.devices = lambda: list(mesh.devices.flat)
jax.device_count = lambda: mesh.size
jax.process_count = lambda: mesh.devices.shape[0]
jax.local_device_count = lambda: mesh.devices.shape[1]
precompile_solve()
# Without the autotuning results of step 0, the solve is compiled with default kernels
# and is slower. Compiled once more with the results required, it fails in that case.
options = {"xla_gpu_require_complete_aot_autotune_results": True}
Lowered = jax.stages.Lowered
Lowered.compile = functools.partialmethod(Lowered.compile, compiler_options=options)
precompile_solve()

# the solve is `jit_update` (SR, SPRING) or `jit___call` (MARCH, AdamSR)
PRECOMPILED = (
    "jit__sweep_variational",
    "jit_batch_forward",
    "jit_jacobian_fn",
    "jit_update",
    "jit___call",
)
new = sorted(n for n in cache_entries() - entries_before if n.startswith(PRECOMPILED))
# compare with the mesh and device kind printed by target.py
kind = mesh.devices.flat[0].device_kind
print(f"Target mesh {dict(mesh.shape)}, device kind: {kind}")
print("New cache entries (warm-up included):")
for name in new:
    print("  ", name[:60])
