#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH -t 05:00:00
#SBATCH -J w1_gpu_test
#SBATCH -o /lustre/home/i2sysbio/iheslenji/af3/logs/d06a_gpu_test_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/af3/logs/d06a_gpu_test_%j.err
# W1 GPU test (step 1 of ~/docs/af3_w1_gpu_proposal_2026-10-15.md), lists from d06_gpu_test_sample.py.
# Pass A: ab_small (buckets 256-768), no prefetch   -> w1/gpu/test_noprefetch (A/B reference only)
# Pass B: ab_small, --prefetch                      -> w1/gpu/test  (kept: counts toward W1)
# Pass C: large (buckets 1024-3072), --prefetch     -> w1/gpu/test  (kept)
# Each pass is a new process (model load + compile per bucket); a failed pass does not stop the next.
set -euo pipefail

module purge
module load rama0.4 GCC/13.3.0 OpenMPI/5.0.3 AlphaFold3/3.0.1 HMMER/3.4
source "$AF3_VENV/bin/activate"

# As in B1: AF3 Docker defaults, the whole GPU is ours.
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_CLIENT_MEM_FRACTION=0.95
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"

G=/lustre/home/i2sysbio/iheslenji/af3/w1/gpu
L=$G/test_lists
SCRIPTS=/lustre/home/i2sysbio/iheslenji/af3/scripts
CACHE=$G/jax_cache
SCRATCH=${TMPDIR:-/tmp}/d06a_$SLURM_JOB_ID
mkdir -p "$SCRATCH" "$CACHE"
trap 'rm -rf "$SCRATCH"' EXIT

echo "Node: $(hostname)  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)  start $(date)"
run() {  # tag list out_dir [--prefetch]
  local tag=$1 list=$2 out=$3; shift 3
  echo "=== $tag  $(date)"
  local s=$SECONDS rc=0
  python "$SCRIPTS/d03_infer_driver.py" --inputs "$list" --out_dir "$out" \
      --model_dir "$AF3_MODELS_DIR" --jax_cache "$CACHE" --scratch "$SCRATCH" \
      --pass_tag "$tag" "$@" || rc=$?
  echo "$tag wall: $(( SECONDS - s )) s  exit $rc"
}
run A_noprefetch "$L/ab_small.txt" "$G/test_noprefetch"
run B_prefetch   "$L/ab_small.txt" "$G/test" --prefetch
run C_large      "$L/large.txt"    "$G/test" --prefetch
echo "files per structure: $(ls "$G/test/models" | wc -l) files / $(tail -n +2 "$G/test/manifest.tsv" | grep -c $'\tok\t') ok"
echo "end $(date)"
