# CSCS Clariden

Alps GH200 nodes (aarch64): 4 GPUs with 96 GB HBM each, 4 Grace sockets of 72 cores (one per GPU), and ~850 GB memory per node. Every job gets whole nodes. Build the Python env on Clariden itself (aarch64 wheels; the system python is 3.6, so use `uv`) in `$HOME`.

Include the following lines in the job script.

```bash
#SBATCH --account=<account_name>
#SBATCH --partition=normal   # normal: 12 h; debug: 1:30 h, <= 4 nodes, for smoke tests; low: 6 h, <= 10 nodes; preemptable: 24 h
#SBATCH -c 72                # option 2: one Grace socket per process
#SBATCH --uenv=prgenv-gnu/26.9:v3  # only for the NCCL network plugin, see below

...

ulimit -c 0  # an aborted step can leave a core file of tens of GB in the job folder

# Slingshot network: NCCL needs the aws-ofi-nccl (libfabric/CXI) plugin, which the pip wheels lack.
OFI_LIB=$(ls -d /user-environment/linux-neoverse_v2/aws-ofi-nccl-*/lib | head -n 1)
export LD_LIBRARY_PATH=$OFI_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# CSCS settings (docs.cscs.ch/software/communication/nccl)
export NCCL_NET="AWS Libfabric"  # never NCCL_NET_PLUGIN=ofi
export NCCL_NET_GDR_LEVEL=PHB
export NCCL_CROSS_NIC=1
export NCCL_PROTO=^LL128
export FI_CXI_DEFAULT_CQ_SIZE=131072
export FI_CXI_DEFAULT_TX_SIZE=16384
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_CXI_RX_MATCH_MODE=software
export FI_MR_CACHE_MONITOR=userfaultfd
```

- Delete the `--mem=0` line of the templates: the default memory request is the whole node, and `--mem=0` does not work here.
- Use one process per GPU ([option 2](../SKILL.md#option-2-multi-node-one-process-per-gpu)); the template's `--distribution=block:block --cpu-bind=sockets` binds rank k to the socket of GPU k. With one process per node, inter-node all-to-all/ppermute reached only 6.5-8.6 GB/s per GPU on 2 nodes (38-40 GB/s with option 2); `NCCL_P2P_NET_CHUNKSIZE=1048576 NCCL_BUFFSIZE=8388608` recovers it at ~1.2 GiB more memory per GPU.
- Jobs so far appended `--xla_gpu_enable_command_buffer=` to `XLA_FLAGS` (see [XLA flags](../SKILL.md#xla-flags)) and set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.92` (default 0.75 of the 96 GB). Use 0.8 for the solvers with `use_jaxmg=True`, which allocate about 5 GB outside of this pool: with 0.92 they hung or ran out of memory.
- Check the network once with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET` on 2 nodes: healthy logs show `Using network AWS Libfabric` and `.../GDRDMA` on every channel (`NET/Socket` = TCP fallback); all-reduce bus bandwidth ~90 GB/s at 1 GB per GPU.
- Keep jax's pip NCCL (2.32.7 with jax 0.12.1 runs with plugin 1.19.0). Unlike on Perlmutter, pinning it to the plugin's build version (`nvidia-nccl-cu13==2.29.7`) breaks the plugin: `version OPENSSL_3.3.0 not found`, then `Failed to initialize any NET plugin`.

## Storage

- `$HOME` (VAST, 50 GB / 500k inodes, not purged): the env, the plugin copy and any source tree on `PYTHONPATH` (run with `PYTHONDONTWRITEBYTECODE=1`). The quota fills fast: keep `ulimit -c 0` (an aborted step left a 25 GB core file) and check `du -sh` of test folders.
- `$SCRATCH` = `/iopsstor/scratch/cscs/$USER` (Lustre, 14-day purge). When it is overfull (CSCS: keep < 60 %, severe slowdown > 80 %; check `lfs df -h $SCRATCH`), I/O on it can stall for minutes: git, `.pyc` imports, the uenv mount and job startup. Then put job folders, `JAX_COMPILATION_CACHE_DIR` and the uenv repo on `/capstor/scratch/cscs/$USER` (Lustre, 30-day purge, only 1M inodes). Check that staged inputs survived the purge before submitting.

## The aws-ofi-nccl plugin

The uenv image is a squashfs file in the uenv repo (default `$SCRATCH/.uenv-images`), read cold by the first NCCL clique initialization on each node. With the repo on an overfull `$SCRATCH` this can take tens of minutes, past XLA's NCCL termination timeout, and looks like an NCCL wedge. Then move the repo to capstor: in `~/.config/uenv/config.toml` add a `[[repositories]]` entry with `name = 'default'` and `path = '/capstor/scratch/cscs/<user>/.uenv-images'`, then pull the image again (also after a purge). The uenv is not mounted on the login node, nor in `srun --overlap --jobid` steps started from it.

A copy in `$HOME` avoids scratch entirely (8 of 8 cold nodes initialized in 2 s): drop `--uenv` and put `$HOME/ofi_bundle` on `LD_LIBRARY_PATH`. Build it once (tested 2026-12-21) in a one-node job with the uenv mounted (`patchelf` from pip):

```bash
d=$(ls -d /user-environment/linux-neoverse_v2/aws-ofi-nccl-*/lib | head -n 1)
mkdir -p $HOME/ofi_bundle/deps && cd $HOME/ofi_bundle
cp -L $d/libnccl-net.so $d/libnccl-net-ofi.so .
ldd $d/libnccl-net.so | grep -o '/user-environment[^ ]*' | xargs -I{} cp -L {} deps/
rm -f deps/libcudart.so.13  # JAX has loaded its own before NCCL loads the plugin
patchelf --set-rpath '$ORIGIN/deps' libnccl-net.so libnccl-net-ofi.so
for f in deps/*; do patchelf --set-rpath '$ORIGIN' $f; done
```

`libcxi`, `libnl-3`, `libcuda` and `libnvidia-ml` come from the system, so rebuild the copy when CSCS replaces the uenv or the Slingshot libraries.

## Queue and access

- `debug` allows at most 4 nodes and 90 node-minutes per job (2 nodes x 90 min pends forever), and one running and two submitted jobs per user. `normal` can start within minutes; keep its jobs at 128 nodes or fewer. The batch script can take ~3 min before its first line of output.
- ssh goes through the jump host `ela.cscs.ch` and needs a CSCS-signed certificate for the key, valid for 1 day (`cscs-key`, with MFA, at most 5 signings per day). When ssh fails with `Permission denied`, ask the user to renew it.
