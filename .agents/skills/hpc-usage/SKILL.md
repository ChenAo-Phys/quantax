---
name: hpc-usage
description: Submit JAX and Quantax jobs to slurm GPU clusters. Use when running simulations on HPC - writing slurm scripts, setting up multi-node JAX, submitting and monitoring jobs, and debugging hung multi-node jobs or broken cluster environments.
---

# CRITICAL: General rules

- Choose the **number of nodes** deliberately per job: too many wastes budget, too few delays the run or overflows GPU memory. Scale to the problem size, not the template default.
- Run a small-scale time benchmark before starting a big simulation (see the `time-bench` skill).
- If the compilation at the start of a big multi-node simulation is costly, precompile it in a single-node job (see the `precompile` skill).

# Job scripts

There are 3 ways to submit JAX jobs to HPC clusters as listed below, each with a slurm template in `scripts/`. The templates take the python script as the first sbatch argument (`$1`), which is how the submit scripts below invoke them: `sbatch <template> <python_script>`.

The templates are probably not directly usable: fill in their `<placeholders>` and check the cluster documentation for required additions (see [Cluster-specific usage](#cluster-specific-usage)). Do **NOT** modify the templates in `scripts/`. Copy them into the project directory and modify the copy.

## Option 1: Single-node, only one process

See `scripts/single_node.slurm` for the job script. Nothing else is needed in the Python script. The resource allocation might be tricky if the job doesn't occupy a whole node.

## Option 2: Multi-node, one process per GPU

This is the recommended mode for submitting jobs.

See `scripts/process_per_gpu.slurm` for the job script, and initialize JAX as in [Distributed initialization](#distributed-initialization). Keep `--gpus-per-node` with `--gpu-bind=none`: each rank picks its GPU by `SLURM_LOCALID` in the node's full GPU list (a bare `jax.distributed.initialize()` does the same). Any per-task binding (`--gpu-bind=map_gpu:...`/`single`, or the binding a bare `--gpus-per-task` implies) renumbers each rank's GPU to ordinal 0, and ranks 1..n-1 die with `invalid device ordinal`. The template's `srun --distribution=block:block --cpu-bind=sockets` puts rank k on the CPU socket of GPU k where every GPU has its own socket (GH200); check it once with `os.sched_getaffinity(0)` on each rank.

Why one process per GPU: with one process per node, inter-node point-to-point traffic (the all-to-all of a reshard, collective permutes) is capped per process when several GPUs of a node send at once.

## Option 3: Multi-node, one process per node

See `scripts/process_per_node.slurm` for the job script, and initialize JAX as in [Distributed initialization](#distributed-initialization). A bare `jax.distributed.initialize()` sets `local_device_ids=[SLURM_LOCALID]`, so every node silently uses only its first GPU.

This approach provides faster compilation but slower communications. In most cases, option 2 is still recommended.

## Distributed initialization

Run this at the top of the Python script, before any other JAX call. It is correct under both multi-process templates, as it relies on their `--ntasks-per-node` and `--gpu-bind=none`.

```python
import os
import jax

# Skip JAX's CPU (gloo) collectives, unused by GPU runs: their per-rank hostname
# DNS lookup can fail transiently and kill a large multi-node job at startup.
jax.config.update("jax_cpu_collectives_implementation", None)

g = int(os.environ["SLURM_GPUS_ON_NODE"])  # GPUs of the node
t = int(os.environ.get("SLURM_NTASKS_PER_NODE", 1))  # tasks per node
lid = int(os.environ["SLURM_LOCALID"])
jax.distributed.initialize(
    num_processes=int(os.environ["SLURM_NTASKS"]),
    process_id=int(os.environ["SLURM_PROCID"]),
    local_device_ids=list(range(lid * g // t, (lid + 1) * g // t)),
)
if jax.process_index() == 0:
    print(
        f"processes: {jax.process_count()}, devices: {jax.device_count()}", flush=True
    )
```

- Check the first stdout line: `devices` must equal the number of GPUs allocated. `SLURM_GPUS_ON_NODE` counts the node's GPUs, not the task's, so the form `local_device_ids=list(range(SLURM_GPUS_ON_NODE))` under one process per GPU makes every rank claim all GPUs of its node, and the job OOMs at the first allocation.
- The snippet trusts `SLURM_NTASKS_PER_NODE`. An `srun` inside a job script or `salloc` shell takes the job's `SLURM_NTASKS` as its `-n`, so a step asking for more tasks per node than the job was allocated silently runs fewer, while `SLURM_NTASKS_PER_NODE` still reports the request and `devices` comes out short. Request each layout when allocating (in `#SBATCH`, or in the hold of [Submission on a compute node](#submission-on-a-compute-node)), not only on the step.
- Drop the `jax_cpu_collectives_implementation` line for multi-process runs on the CPU backend: without gloo, every cross-process CPU computation fails with `Multiprocess computations aren't implemented on the CPU backend`.

## XLA flags

All templates (and `submit_compute.sh`) export the same `XLA_FLAGS`, explained in their comments. Unknown flags are fatal at startup, so check new ones against the cluster's jaxlib, e.g. `JAX_PLATFORMS=cpu XLA_FLAGS="..." python -c "import jax; jax.numpy.ones(1)"` on a login node.

- `--xla_gpu_nccl_termination_timeout_seconds=600` makes a stuck NCCL rendezvous fail after 10 min instead of hanging (see [Troubleshooting](#troubleshooting-broken-environments)). Raise it for very large jobs: a healthy 1024-GPU clique init took ~9 min.
- Multi-GPU executables with XLA command buffers (CUDA graphs) can crash with `Failed to add memset node to a CUDA graph: CUDA_ERROR_INVALID_VALUE`, typically in the sampler's `jit_batch_forward`, because CUDA graphs cannot capture memsets on `cuda_async`-allocated memory. Append `--xla_gpu_enable_command_buffer=` to `XLA_FLAGS` whenever you set `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` or see this error. It has a cost: every while-loop condition becomes a host sync (a small 2-GPU run with the default allocator ran clean and ~9% faster with command buffers on). Single-GPU jobs are unaffected.

## GPU memory

- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` if the Jacobian takes more than half of the memory of a GPU. JAX by default preallocates one pool, which gets fragmented: small arrays end up in the place of the last Jacobian, and the next one doesn't fit any more, after a few to some tens of steps. The symptom is an OOM at step >= 1 on a single huge allocation, while the total free memory is ample. Without the preallocation the same runs passed at the same speed. The fraction is needed because JAX otherwise can't use more than 75 % of the memory without the preallocation; take 0.8 for solvers with `use_jaxmg=True`, which allocate about 5 GB on their own.
- `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` also avoids the fragmentation, but in multi-GPU jobs the temporary buffers of a Jacobian chunk can then lie outside the preallocated pool and need free memory there. Combined with `XLA_PYTHON_CLIENT_PREALLOCATE=false`, JAX reports a memory limit of 0, and `quantax.utils.to_columns` always takes its slower in-place exchange.
- Retry after an OOM in a fresh process: a process that has OOMed keeps its leftover buffers.

# Submit jobs

Pick the submit script below matching where the agent is running. As with the slurm templates, do **NOT** modify the submit scripts in `scripts/`: copy the script into the project directory and fill in the `<placeholders>` in its CONFIG block (or override them via environment variables; see each script's header comment for details).

All submit scripts take the same arguments:

```bash
submit_<where>.sh <python_script_path> <job_folder_path>
```

They create the job folder, copy in a timestamped python script (plus the slurm script when applicable), write an `info_<timestamp>.txt` recording the quantax version and `pip list` for reproducibility, then launch the job. The **last line of output** is the job ID (or PID on a compute node).

- The recorded SHA is the HEAD of the quantax clone. For a non-editable install it equals the installed code only if `pip install` was rerun after the last pull (compare `HEAD date` with `installed`). For an editable install, uncommitted edits show up as `-dirty` and in the change list.
- Only the python script (and slurm file) is copied, and the job runs inside the job folder. Input files the script opens by relative path (initial parameters, checkpoints, saved chains) must be copied into the job folder or referenced by absolute path; check that they exist on the cluster before submitting.
- Python puts the script's directory first on `sys.path`. Never put helper files named like stdlib or third-party modules (`bisect.py`, `random.py`, `json.py`, `types.py`, `copy.py`, `signal.py`, `inspect.py`, `jax.py`, `numpy.py`, ...) in a job folder: every run there breaks, e.g. `import jax` fails with `ImportError: cannot import name 'bisect' from 'bisect' (<job_folder>/bisect.py)`. Use prefixed names such as `<project>_diag.py`.

## Submission from the local machine

If the agent is running on a local machine, use `scripts/submit_remote.sh`. It creates everything remotely over ssh/scp and runs `sbatch` on the cluster; the job folder path is a remote path.

It needs an ssh alias with a persistent ControlMaster; `scripts/config` is a template for `~/.ssh/config` (with `ProxyJump`, the master belongs on the jump host's alias).

- On clusters that accept only password + 2FA (no publickey, so `IdentityFile` does nothing), the agent cannot authenticate itself. Ask the user to run `ssh <alias>` once in a terminal; `ControlPersist yes` then keeps the socket for later scripts. Check it with `ssh -O check <alias>`.
- An ssh connect timeout usually means the pinned login node is down: point `HostName` at another login node of the cluster, after which the user must log in interactively once more.
- When the master socket dies, every ssh/scp fails immediately (an authentication error or no output), which looks like a remote-side failure. Long transfer or retry loops must wait until `ssh -o BatchMode=yes <alias> true` succeeds instead of retrying immediately.

## Submission on a login node

If the agent is running on a cluster login node, use `scripts/submit_login.sh`. It runs `sbatch` directly.

## Submission on a compute node

If the agent is running on a compute node, it is already inside a slurm allocation, so there is no `sbatch` and no slurm template. `scripts/submit_compute.sh` launches the python script detached with `nohup` using the allocation's resources and prints the PID. The default launcher is `python -u` (option 1); for the multi-process layouts set `RUN_CMD="srun --distribution=block:block --cpu-bind=sockets python -u"` (option 2) or `RUN_CMD="srun --cpu-bind=none python -u"` (option 3).

To get an allocation for debugging or timing without the agent sitting on the node, hold one with `salloc --no-shell -N <nodes> --ntasks-per-node=<tasks> -t 01:00:00 <cluster args>` or `sbatch -N <nodes> --ntasks-per-node=<tasks> -t 01:00:00 <cluster args> --wrap 'sleep 3600'`, where `<tasks>` is the layout you will run (the GPUs per node for option 2, 1 for option 3). Then run commands from the login node with `setsid nohup srun --jobid=<J> --overlap -N <nodes> --ntasks-per-node=<tasks> <cmd> > <log> 2>&1 < /dev/null &`. Pass `-N` and `--ntasks-per-node` to every step: the [Distributed initialization](#distributed-initialization) snippet reads `SLURM_NTASKS_PER_NODE`, which such a step gets only from that option. Without `< /dev/null`, `srun` forwards the caller's stdin to the first task. `scancel <J>` as soon as you are done, because the held node is charged and blocked until then.

# Troubleshooting broken environments

- A multi-process job can hang as RUNNING instead of failing: `squeue` keeps showing `R` and gpu-err may stay empty. Seen causes: an OOM (also a compile-time autotuner OOM) on some ranks while the others block in an NCCL rendezvous, `--xla_gpu_shard_autotuning=false` (see the comments of the templates), an NCCL core/plugin version skew at the first clique init (see `clusters/perlmutter.md`), and two CUDA PJRT plugins splitting the ranks (see [Troubleshooting](#troubleshooting-broken-environments)). Judge liveness by progress lines in gpu-out (e.g. a per-step print) and their timestamps.

- **Ranks hang with 0 bytes of stdout, or a 2-rank job dies on a Triton MLIR parse error**, and stderr contains `ALREADY_EXISTS: PJRT_Api already exists for device type cuda`: two CUDA PJRT plugins are installed (e.g. a leftover jax-cuda12 plugin after a CUDA-13 upgrade), and each rank picks one at random. Uninstall the stale pair (`pip uninstall -y jax-cuda12-plugin jax-cuda12-pjrt`); `ls site-packages/jax_plugins` must show exactly one entry.
- **`jax.device_count()` equals the process count, or "cuDNN not found"**: JAX fell back to CPU. The `nvidia-{cudnn,nccl,nvshmem}-cu12`/`-cu13` twins share `site-packages/nvidia/<lib>/`, so uninstalling one deletes the other's files. After removing cu12 twins, run `pip install --force-reinstall --no-deps nvidia-cudnn-cu13==<v> nvidia-nccl-cu13==<v> nvidia-nvshmem-cu13==<v>` (the installed versions), then check that `nvidia/cudnn/lib/libcudnn.so.9` and `nvidia/nccl/lib/libnccl.so.2` exist.
- **The job dies at the first optimizer step with `ncclAlltoAll ... unhandled system error`** after sampling worked: the NCCL 2.27.x grouped send/recv bug (it reproduces on one node). Upgrade the pip NCCL (2.29-2.31 work), except where it must match a site plugin (NERSC).
- **`pip install <anything>` can silently upgrade jax/jaxlib** while leaving the CUDA plugin behind. Pin jax, jaxlib and the plugin in the same command (or use `--no-deps`), then check `pip list | grep -E '^jax|nccl'`. When downgrading CUDA wheels, pin the whole `nvidia-*` set.
- After fixing an env, clear the persistent compilation cache (`JAX_COMPILATION_CACHE_DIR`). After any jax/NCCL/dependency upgrade, rerun a known-good configuration before production: a dependency can add a few GiB and turn a near-capacity run into an OOM.
- **Startup dies with `gloo/transport/tcp/device.cc ... -3 vs 0`** on some ranks and `GetKeyValue() timed out ... cpu:local_topology` on the rest: a transient DNS failure (EAI_AGAIN) in JAX's CPU gloo setup. Resubmit; the `jax_cpu_collectives_implementation` line of [Distributed initialization](#distributed-initialization) avoids it.

# Cluster-specific usage

Before writing a job script or submitting to one of these clusters, read its file in `clusters/`: required `#SBATCH` lines, environment setup, limits, and known failures.

- NERSC Perlmutter: `clusters/perlmutter.md`
- Caltech Resnick: `clusters/resnick.md`
- Flatiron Rusty: `clusters/rusty.md`
- CSCS Clariden: `clusters/clariden.md`

For a cluster without a file, check its documentation and add a file here once its setup is verified.
