# Caltech Resnick

Instead of `#SBATCH --gpus-per-node=<count>`, use `#SBATCH --gres=gpu:<type>:<count>`. For [option 2](../SKILL.md#option-2-multi-node-one-process-per-gpu) the verified form is `--ntasks-per-node=<GPUs per node> --gres=gpu:<type>:<GPUs per node> --gpu-bind=none`.
Valid types: p100, v100, h100, nvidia_h200, nvidia_l40s, nvidia_b300_sxm6_ac.
Also include the following lines in the job script.

```bash
#SBATCH --partition=gpu
##SBATCH --reservation=<reservation_name>  # include if there is reservation
```

Jobs in a reservation are killed at its end time (`ResvOverRun=0`), and reservations have been extended silently. Re-check `scontrol show reservation <name>` close to the deadline before sizing `--time` or cutting a run short for the end date, and prefer a stop time the job reads at runtime over a hard-coded one.

There is no `$SCRATCH`; the templates then fall back to `$HOME/jax_cache` for the compilation cache — point `JAX_COMPILATION_CACHE_DIR` elsewhere if the home quota is tight.
