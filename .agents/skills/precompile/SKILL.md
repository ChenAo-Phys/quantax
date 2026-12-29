---
name: precompile
description: Precompile the expensive XLA compilations of a large multi-node VMC run in a cheap single-node job, through the persistent compilation cache. Use when the compilation at the start of a multi-node job is a significant cost, e.g. before a large production run whose model, sampler, and topology are fixed.
---

# What it does

At the start of a run, every process traces and compiles the jitted functions before the first VMC step. For big networks the three expensive compilations take minutes, paid on every node of the job. Precompilation moves their XLA compilation to a single-node job: it compiles the executables for the **target** topology on a compile-only mesh and writes them into the persistent compilation cache. The target run loads them from the cache instead of compiling.

| Jitted function (cache entry name) | Called by | Global batch compiled |
| --- | --- | --- |
| `Metropolis._sweep_variational` (`jit__sweep_variational`) | `sampler.sweep()` | `min(nsamples // ndevices, chunk) * ndevices`, `chunk` = `forward_chunk` (`ref_chunk` for local updates), and `(nsamples // ndevices) % chunk * ndevices` of the shorter last chunk if a smaller chunk doesn't divide `nsamples // ndevices` |
| `Variational._batch_forward` (`jit_batch_forward`) | `state(s)`: local energy, psi refill | `forward_chunk * ndevices` |
| `Variational._grad_vmap` (`jit_jacobian_fn`) | `state.jacobian` in `StochasticQNGD.get_Obar` (`SR`, `SPRING`, `MARCH`, `AdamSR`, `Supervised`) | `nsamples` |

The sweep includes the wave function, and the local updates for states with `use_ref`. Not covered, paid in the target run as usual:

- Python tracing and lowering of every function, on every process: the cache key is computed from the lowered module, so a hit saves only the XLA compilation and autotuning. For models with long trace times (e.g. tensor-network contractions), check in a 1-GPU pilot that compilation dominates: `jax.config.update("jax_log_compiles", True)` logs the tracing, lowering and XLA-compile times separately.
- About a hundred small helper jits, mostly well below 1 s.
- The local-energy helpers: `_get_conn` and `_get_Olocx` in `operator/operator.py`, and the `chunk_map` helpers `_take_group`, `_take_chunks`, `_merge_chunks` and `_put_group` in `utils/function.py`. Their shapes depend on `conn_size`, the largest per-device number of connected configurations rounded up to a multiple of `forward_chunk`, which depends on the samples. They compile on the first step and again on any later step whose `conn_size` reaches a new multiple. A larger `forward_chunk` gives fewer distinct sizes.
- The SR solver (~1 s).
- The local energy of states with local updates (`init_internal`, `segment_ref_forward`).
- Non-`Variational` states.
- The Jacobian batches of `TimeEvol`, which are `backward_chunk * ndevices`, and `(nsamples // ndevices) % backward_chunk * ndevices` of a shorter last chunk. Adapt the template batch in `scripts/precompile.py` if needed.

Fix `max_parallel` and `nsamples` with the `time-bench` skill first: any change of the configuration invalidates the precompiled executables.

# Requirements

The cache key of every executable hashes the following components. A difference in any of them is a cache miss, and the target run silently compiles as usual:

- **computation**: everything defining the computation must be identical in both jobs. This includes the lattice, the model and its dtype, `symm`, `max_parallel`, `nsamples`, the sampler class and its arguments, the default dtype, and `jax_default_matmul_precision`. The Hamiltonian and the optimizer don't enter the covered functions, except for the type of the solver: zero columns are appended to the Jacobian, up to a multiple of the device count, for a minnorm solver, and for an auto solver (the default) if the Jacobian has fewer rows than columns. Set `SOLVER_TYPE` in `precompile.py` accordingly.
- **jaxlib version, CUDA version, XLA_FLAGS**: same environment and the same slurm template (it exports `XLA_FLAGS`). Every `--xla_*` entry of `XLA_FLAGS` is hashed in any order (a short list of dump and cache-path flags excepted), including flags that only multi-GPU jobs need, e.g. `--xla_gpu_enable_command_buffer=` (see the `hpc-usage` skill). Keep them in the precompiling job, don't edit the template's `XLA_FLAGS` between the two submissions, and diff the `XLA_FLAGS` exports of the two job scripts. Both scripts append one more flag themselves, see How it works 7.
- **GPU model**: the key hashes the `device_kind` of the devices, so e.g. two memory sizes or form factors of the same GPU are different models. On heterogeneous partitions one `--constraint` can match several models: make sure both jobs land on the same one. Both scripts print the device kind.
- **target process layout**: the mesh shape (processes, devices per process) enters the computation, not only the total device count. Use (nodes, GPUs per node) for `process_per_node.slurm` and (nodes × GPUs per node, 1) for `process_per_gpu.slurm` of the `hpc-usage` skill.

Also:

- `CACHE_DIR` must be on a filesystem shared by both jobs. Configure it **before importing quantax**: the cache initializes at the first compilation and can't be enabled afterwards.
- `CACHE_DIR` must be the **same string** in both scripts. The key hashes the path of the autotune cache inside it, so a symlink alias, a resolved path, or a copied or moved cache gives misses.
- Existing entries are never overwritten. Rerun a failed or changed precompile into a fresh `CACHE_DIR`.
- The target run must append the XLA flag of `scripts/target.py` to `XLA_FLAGS` before importing jax, and call `use_portable_compilation_cache()`, defined in `scripts/target.py`, before the first compilation of the precompiled functions. The precompiling job applies the same function through `make_precompile_mesh`. Both are defined in the scripts, not in quantax, and patch jax internals (`jax._src.cache_key`).
- Only process 0 of a run writes cache entries, but all processes read them.

# Workflow

1. Copy [scripts/precompile.py](scripts/precompile.py) and [scripts/target.py](scripts/target.py) into the project. Fill in `CACHE_DIR` and the target process layout (`TARGET_PROCESSES`, `TARGET_DEVICES_PER_PROCESS`, see Requirements). The `CONFIG` blocks must be identical; `make_sampler` in `precompile.py` only changes `nsamples` and drops the thermalization. For a `MixSampler`:
   - `NSAMPLES` is its `nsamples`, the **sum** of the components' `nsamples`. Split it among the components in the same ratio in both scripts: the ratio is compiled into the sweep.
   - Pass `thermal_steps=0` to every component in **both** scripts. Otherwise each component thermalizes on construction through its own sweep at its own batch, a full wave-function compile that is not precompiled (`cache MISS jit__sweep_variational` in the target). The `MixSampler` thermalizes all chains anyway.
2. Submit `precompile.py` as a **single process on one node** of the same cluster, e.g. the `process_per_node.slurm` template of the `hpc-usage` skill with 1 node. One GPU is enough, and more local GPUs also work: the warm-up adapts its batches to the local device count. It prints the target mesh, the device kind, and the new cache entries of the three functions. If the target layout equals the local one (e.g. one process with 4 GPUs), the warm-up already writes most target entries, and the ahead-of-time compiles warn `Error reading persistent compilation cache entry ... PjRtCompiler must be constructed with a Client`. This is harmless.
3. Submit the target run after the precompiling job has finished. Process 0 prints the mesh and the device kind, which must match those of the precompiling job, and `cache hit` or `cache MISS` for the three functions, with two lines for the sweep if a smaller chunk doesn't divide the chains per device. On a miss, see Troubleshooting. With `use_ref`, `jit_batch_forward` may not appear, because the local energy uses the local updates. Their uncovered `init_internal` also compiles, but isn't reported.

# How it works

These are the pitfalls the scripts handle. Keep them in mind when adapting the scripts.

1. **Compile-only mesh**: `make_precompile_mesh(P, D)` in `scripts/precompile.py` describes `P` processes × `D` devices without owning them. It also patches two components of the cache key that differ between compile-only and real devices: the topology fingerprint becomes the device model and count, and the platform version becomes that of the real GPU client.
2. **Autotuning warm-up**: cuDNN/GEMM autotuning can't profile on compile-only devices, and an executable compiled with unresolved engine choices crashes at runtime (`CUDNN_STATUS_BAD_PARAM`). The script first runs the forward, the Jacobian, and one sweep on the local devices, with the per-device batches of the target. The autotuning results are recorded in the per-fusion autotune cache inside `CACHE_DIR`, enabled by the default `jax_persistent_cache_enable_xla_caches`, and the ahead-of-time compiles reuse them.
3. **Rebinding to the target mesh**: `state._init_forward(mesh)` and `state._init_backward(mesh)` rebuild the jitted functions, so the trace-time chunking and `shard_map` resolve to the target topology. The sweep picks them up through `state._fulljit_forward`. The script then calls `jax.clear_caches()`: when the target has as many devices as the precompiling job, `jit` would otherwise reuse the sweep traced on the local devices. The state and the sampler can't run computations afterwards, which is why precompilation is a dedicated job.
4. **Ahead-of-time lowering**: `filter_jit(...).lower` treats `jax.ShapeDtypeStruct` as a static leaf, so `aot_compile` goes through the equinox internals (`_preprocess`, `_cached.lower`), except for `Variational._batch_forward`, an `_AsyncJit` of `utils/function.py`, whose `lower` takes the templates. It replaces the array leaves by templates sharded on the target mesh. This was checked with equinox 0.13.
5. **Sharding spelling**: the computation hash contains the sharding of the arguments *as spelled*, so equivalent specs that name different mesh axes give different keys. JAX leaves the mesh axes of size 1 out of the sharding of the outputs of jitted functions: `P("device")` with one process, `P("process")` with one GPU per process. `get_distributed_P` spells the distributed spec in the same way, so the arrays from `to_distributed_array`, the outputs of jitted functions (e.g. the spins of a sweep, which feed the next sweep and the Jacobian) and the chunks of `chunk_map` share one spelling. The script takes it from the target mesh, `get_distributed_P(mesh=mesh)`.
6. **Minimum compile time**: thanks to the warm-up, the ahead-of-time compiles are often shorter than the threshold `jax_persistent_cache_min_compile_time_secs`. The JAX default is 1 s, and job scripts may set it higher. Executables below the threshold are not written, so the script sets the threshold to 0.
7. **Deviceless cuDNN**: since jaxlib 0.12.2, XLA compiles convolutions as cuDNN fusions (`conv_fprop_fusion`) and builds their cuDNN graphs at compile time. A compile-only mesh with another device count than the precompiling job is compiled without a device, which fails with `StreamExecutor is null and deviceless cuDNN compilation is not enabled` unless `XLA_FLAGS` contains `--xla_gpu_cudnn_deviceless_compilation_mode=CUDNN_DEVICELESS_COMPILATION_AUTO`. The flag is hashed into the cache key (`XLA flags` and `compile_options`), so both scripts append it to `XLA_FLAGS` before importing jax. With a device, i.e. in the warm-up and in the target run, it changes nothing else. The deviceless compilation takes the cuDNN plan of every fusion from the autotuning results of the warm-up, and the first plan without them. Don't skip the warm-up to get around the error: without the flag and without autotuning results, the compilation succeeds with unresolved convolution fusions, and the executables are loaded by the target run but return a wrong Jacobian. A jaxlib that doesn't know the flag (it exists since 0.12.1 at least) aborts at startup with `Unknown flag in XLA_FLAGS`: delete the line in both scripts.

# Troubleshooting a cache miss

Log the hash of every cache-key component in both jobs and compare the entries of the missing function:

```python
import logging

logger = logging.getLogger("jax._src.cache_key")
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())
# prints "get_cache_key hash of serialized <component>: <hash>" per compilation
```

- `computation` differs: the configuration, the mesh shape (process layout), or the sharding spelling of an argument differs, e.g. a spec that names a mesh axis of size 1. To find the difference, wrap `jax._src.cache_key.get` to dump `module.operation.get_asm(large_elements_limit=20)` of the module in both jobs and diff the files.
- `backend version` or `accelerator_config` differs: different CUDA or GPU model, or the target didn't call `use_portable_compilation_cache()`.
- `XLA flags` differs: different `XLA_FLAGS`.
- `compile_options` differs: different device count or partitioning, or a different `CACHE_DIR` string.
- An extra `jit__sweep_variational` miss next to its hit: with a `MixSampler`, a component thermalizes on construction, see Workflow step 1. With a sweep chunk that doesn't divide the chains per device, the `precompile.py` in use predates the shorter last chunk and compiles only the full chunk; copy the script again.
