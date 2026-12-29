# Flatiron Rusty

Include the following lines in the job script.

```bash
#SBATCH --partition=gpu      # or gpuxl, see below
#SBATCH --constraint=<type>  # gpu: h100 (4x SXM5 or 8x PCIe nodes), a100-80gb (4/node); gpuxl: h200 (4 or 8/node), h100 (4x SXM5)
#SBATCH --mem=<N>G           # not --mem=0 on multi-node jobs: it exceeds the per-user QOS memory cap (QOSMaxMemoryPerUser)
```

- The A100-40GB nodes are gone, so `-C a100-40gb` matches no node. `-C h100` matches both the 4-GPU SXM5 and the 8-GPU PCIe nodes, so `--gpus-per-node=8` lands on PCIe nodes only.
- The `gpu` QoS allows 7 days and at most 16 GPUs per user. The `gpuxl` QoS allows at most 3 days and needs at least 4 GPUs per job (smaller requests are rejected with `QOSMinGRES`), so request whole nodes. Queue times differ a lot between node types; gpuxl often starts sooner.
- JAX ships its own CUDA via pip wheels: do not `module load cuda/...` before jax, because it breaks the pip cuSPARSE.

Multi-GPU (sharded) jobs on Rusty H100 nodes have crashed at the first sharded op with `Failed to add memset node to a CUDA graph` (see [XLA flags](../SKILL.md#xla-flags)), although a later small 2-GPU run there with the default allocator was clean. Until command buffers are re-tested on your model, disable them in multi-GPU Rusty jobs:

```bash
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_command_buffer="
```
