#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH -t 06:00:00
#SBATCH -J w1_gpu
#SBATCH -o /lustre/home/i2sysbio/iheslenji/af3/logs/d06d_w1_gpu_%A_%a.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/af3/logs/d06d_w1_gpu_%A_%a.err
# W1 GPU production (step 2 of ~/docs/af3_w1_gpu_proposal_2026-10-15.md).
# Task k folds w1/gpu/tasks/t<k>.txt (d06c_make_gpu_tasks.py; ~4 h est, -t = 1.5x) into w1/gpu/t<k>/.
# Submit: sbatch --array=0-<N-1>%8 d06d_infer_w1.sbatch. Restart-safe: a timed-out or failed
# task is resubmitted with the same index and skips structures already 'ok' in its manifest.
# JAX cache per task on local scratch (the shared cache did not save compile time in B1/test,
# and concurrent writers to one cache dir are avoided).
set -euo pipefail

module purge
module load rama0.4 GCC/13.3.0 OpenMPI/5.0.3 AlphaFold3/3.0.1 HMMER/3.4
source "$AF3_VENV/bin/activate"

export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_CLIENT_MEM_FRACTION=0.95
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"

K=${SLURM_ARRAY_TASK_ID:?run as an array}
# Other waves: sbatch --export=ALL,WAVE_DIR=<dir>,TAG=<tag> -J/-o/-e ... (default W1).
G=${WAVE_DIR:-/lustre/home/i2sysbio/iheslenji/af3/w1}/gpu
TAG=${TAG:-w1}
SCRIPTS=/lustre/home/i2sysbio/iheslenji/af3/scripts
LIST=$G/tasks/t$K.txt
OUT=$G/t$K
SCRATCH=${TMPDIR:-/tmp}/d06d_${SLURM_ARRAY_JOB_ID}_$K
mkdir -p "$SCRATCH/jax_cache" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT

echo "task $K  node $(hostname)  GPU $(nvidia-smi --query-gpu=name --format=csv,noheader)  start $(date)"
echo "inputs $(wc -l < "$LIST")"
rc=0
python "$SCRIPTS/d03_infer_driver.py" --inputs "$LIST" --out_dir "$OUT" \
    --model_dir "$AF3_MODELS_DIR" --jax_cache "$SCRATCH/jax_cache" --scratch "$SCRATCH" \
    --pass_tag "${TAG}_t$K" --prefetch || rc=$?
echo "ok rows $(tail -n +2 "$OUT/manifest.tsv" | grep -c $'\tok\t' || true) of $(wc -l < "$LIST")  exit $rc  end $(date)"
exit $rc
