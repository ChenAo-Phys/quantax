#!/bin/bash
# Run a job from a COMPUTE node the agent is already on. A compute node sits
# inside an existing slurm allocation, so there is no sbatch and no slurm
# template: the python script is launched directly (detached with nohup) using
# the allocation's resources. Project-agnostic.
#
# Usage: submit_compute.sh <python_script_path> <folder_path>
#   <python_script_path>  Path to the python script to run.
#   <folder_path>         Folder where the job is set up and run (created if
#                         missing). Output goes to gpu-out.<ts> / gpu-err.<ts>
#                         there.
#
# Example: submit_compute.sh ~/code/test.py $SCRATCH/myrun/test1
#   -> creates $SCRATCH/myrun/test1, copies the script in (timestamped), writes
#      info_<ts>.txt there, and launches the job in the background; prints the PID.
#
# Before first use, fill in the <placeholders> in the CONFIG block below (or
# override them via environment variables). RUN_CMD is the launcher prepended
# to the python script:
#   - single process (option 1 in SKILL.md):    python -u           (default)
#   - one process per GPU (option 2):            srun --distribution=block:block --cpu-bind=sockets python -u
#   - one process per node (option 3):           srun --cpu-bind=none python -u
#     (srun inside an allocation reuses that allocation; the process layout is
#     the one the allocation was created with.)
#
# Steps:
#   1. mkdir -p the job folder.
#   2. Copy the python script into it, timestamped.
#   3. Write info_<ts>.txt (slurm job ID, quantax git SHA/describe/status,
#      install time, python env pip list).
#   4. Launch detached with nohup and print the PID (last line of output).
#      Monitor with the gpu-out/gpu-err files; stop with kill <PID>.

set -uo pipefail

# ====================== CONFIG: fill in for your cluster ======================
QUANTAX_DIR=${QUANTAX_DIR:-<path_to_quantax_repo>}    # quantax repo (for the git SHA in info_<ts>.txt)
PYTHON_ENV=${PYTHON_ENV:-<path_to_python_env>}        # venv root to activate
RUN_CMD=${RUN_CMD:-python -u}                         # launcher; see header for multi-process runs
# ==============================================================================

case "$QUANTAX_DIR$PYTHON_ENV" in *'<'*)
    echo "ERROR: fill in the <placeholders> in the CONFIG block of $0 first." >&2
    exit 1
esac

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <python_script_path> <folder_path>" >&2
    exit 1
fi
PY_SRC="$1"
JOB_FOLDER="$2"

[ -f "$PY_SRC" ] || { echo "Python script not found: $PY_SRC" >&2; exit 1; }

TS=$(date +%Y%m%d_%H%M%S)
TS_HUMAN=$(date '+%Y-%m-%dT%H:%M:%S%z')
py_base=$(basename "$PY_SRC")                     # test.py
PY_NAME="${py_base%.py}_${TS}.py"                 # test_<ts>.py
INFO_NAME="info_${TS}.txt"                        # info_<ts>.txt

echo "=== 1. Create job folder: $JOB_FOLDER ==="
mkdir -p "$JOB_FOLDER" || exit 1

echo "=== 2. Copy python script (timestamp $TS) ==="
cp "$PY_SRC" "$JOB_FOLDER/$PY_NAME" || exit 1
echo "  $PY_NAME"

echo "=== 3. Write $INFO_NAME (allocation + quantax version + pip list) ==="
SHA=$(git -C "$QUANTAX_DIR" rev-parse HEAD 2>/dev/null)
[ -n "$SHA" ] || echo "WARNING: could not read quantax SHA from $QUANTAX_DIR." >&2
{
    echo "started:       $TS_HUMAN"
    echo "python script: $PY_SRC -> $PY_NAME"
    echo "run command:   $RUN_CMD"
    echo "slurm job:     ${SLURM_JOB_ID:-<none>} on ${SLURM_JOB_NODELIST:-$(hostname)}"
    echo
    echo "=== quantax ($QUANTAX_DIR) ==="
    echo "SHA:       $SHA"
    echo "describe:  $(git -C "$QUANTAX_DIR" describe --always --dirty 2>/dev/null)"
    echo "HEAD date: $(git -C "$QUANTAX_DIR" log -1 --format=%ci 2>/dev/null)"
    echo "installed: $(stat -c '%y %n' "$PYTHON_ENV"/lib/python3*/site-packages/quantax-*.dist-info 2>/dev/null)"
    echo "uncommitted changes:"
    git -C "$QUANTAX_DIR" status --short 2>/dev/null | head -50
    echo
    echo "=== pip list ($PYTHON_ENV) ==="
    "$PYTHON_ENV/bin/pip" list
} > "$JOB_FOLDER/$INFO_NAME"
echo "  wrote $JOB_FOLDER/$INFO_NAME"

echo
echo "=== 4. Launch ==="
source "$PYTHON_ENV/bin/activate"
# Same environment as the slurm templates beside this script
export JAX_COMPILATION_CACHE_DIR=${SCRATCH:-$HOME}/jax_cache
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=10
# The fusion autotuner OOMs on near-GPU-sized arrays; a stuck NCCL rendezvous
# aborts after 10 min. See the slurm templates (also for the flags to avoid and for
# compile-time autotuning OOMs).
export XLA_FLAGS="--xla_gpu_experimental_enable_fusion_autotuner=false --xla_gpu_nccl_termination_timeout_seconds=600"
cd "$JOB_FOLDER"
nohup $RUN_CMD "$PY_NAME" > "gpu-out.$TS" 2> "gpu-err.$TS" </dev/null &
PID=$!
echo "Launched job in $JOB_FOLDER (output: gpu-out.$TS, errors: gpu-err.$TS)"
echo "$PID"
