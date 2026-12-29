# NERSC Perlmutter

Include the following lines in the job script.

```bash
#SBATCH --constraint=gpu  # A100 40GB; for 80GB nodes use --constraint='gpu&hbm80g'
#SBATCH --qos=regular  # x1 (x0.75 at >= 128 nodes). premium: starts much sooner, x2 (x4 once 20% of the allocation went to premium), max 5 submitted jobs. debug: 30 min, x1, for smoke tests
#SBATCH --account=<account_name>

...

# Slingshot network: the nccl module supplies NERSC's aws-ofi-nccl (CXI) net plugin.
# Without it, NCCL silently falls back to TCP (~12-25x slower inter-node).
# JAX loads its own pip NCCL (nvidia-nccl-cuXX), so pick the module for jax's CUDA
# major and pin the pip NCCL to the module's version, e.g. for jax cuda13:
#   module load nccl/2.29.2-cu13  +  pip install --no-deps nvidia-nccl-cu13==2.29.2
# nccl/2.24.3 is the cuda12 pairing; it swaps cudatoolkit 13.2 for 12.9.
module load nccl/2.29.2-cu13  # check `module avail nccl` and `pip list | grep nccl`
export FI_MR_CACHE_MONITOR=userfaultfd  # FI_* and NCCL_CROSS_NIC: stability insurance, ~0 throughput effect
export FI_CXI_DEFAULT_CQ_SIZE=131072
export NCCL_CROSS_NIC=1
```

- A pip NCCL newer than the plugin's (2.31.2 against the 2.29.2 module) stochastically wedged the first multi-node clique init: the job stays RUNNING, the GPUs spin at 100%, and nothing is printed. Re-check `pip list | grep nccl` after any jax/pip change, because re-pulling the bundled NCCL brings the wedge back.
- To confirm the RDMA path once, run with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET`. Healthy logs show `Using network AWS Libfabric` and `via NET/AWS Libfabric/{0..3}/GDRDMA`; `NET/Socket` means a TCP fallback. A `NCCL WARN NCCL library version is too old` line (jaxlib built against a newer 2.29.x) is harmless with this pin. Do not leave `NCCL_DEBUG` on in production.
- Walltime is limited to 48 hours (debug 30 min, interactive 4 h). Each node has 4 A100 GPUs.
- Before a large job, estimate the charge = nodes x hours x QOS factor and check the balance with `iris` (the GPU allocation is the `<project>_g` row). A regular job with 127 nodes or fewer pays the full rate, so 128 nodes cost less per node-hour than 120.
- Job folders belong under `$SCRATCH`, not the home directory. `$SCRATCH` is purged: inputs staged there (initial parameters, checkpoints, saved chains) can disappear between runs, so check that they exist before submitting and keep master copies outside scratch.
- To hold a node for debugging or timing (see [Submission on a compute node](../SKILL.md#submission-on-a-compute-node)): `salloc --no-shell -q interactive -C 'gpu&hbm80g' -N 1 --ntasks-per-node=<tasks> --gpus-per-node=4 -t 01:00:00 -A <account>`.
