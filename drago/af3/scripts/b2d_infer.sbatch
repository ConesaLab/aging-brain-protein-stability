#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH -t 05:00:00
#SBATCH -J af3_b2
#SBATCH -o /lustre/home/i2sysbio/iheslenji/af3/logs/b2d_infer_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/af3/logs/b2d_infer_%j.err
# B2 folds: arm J (stock jackhmmer MSAs) and arm M (MMseqs2 MSAs), same driver,
# same settings, same JAX cache. Inputs sorted by length (one compile per bucket).
set -euo pipefail

module purge
module load rama0.4 GCC/13.3.0 OpenMPI/5.0.3 AlphaFold3/3.0.1 HMMER/3.4
source "$AF3_VENV/bin/activate"
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_CLIENT_MEM_FRACTION=0.95
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"

B2=/lustre/home/i2sysbio/iheslenji/af3/b2
SCRIPTS=/lustre/home/i2sysbio/iheslenji/af3/scripts
SCRATCH=${TMPDIR:-/tmp}/b2d_$SLURM_JOB_ID
mkdir -p "$SCRATCH" "$B2/jax_cache"
trap 'rm -rf "$SCRATCH"' EXIT

for arm in J M; do
  python - "$B2/${arm}_msa" "$B2/${arm}_inputs.txt" <<'PY'
import json, sys, pathlib
paths = sorted(pathlib.Path(sys.argv[1]).glob("*/*_data.json"))
n = {p: len(json.load(open(p))["sequences"][0]["protein"]["sequence"]) for p in paths}
pathlib.Path(sys.argv[2]).write_text("".join(f"{p}\n" for p in sorted(paths, key=n.get)))
print(sys.argv[1], len(paths), "inputs")
PY
  python "$SCRIPTS/d03_infer_driver.py" --inputs "$B2/${arm}_inputs.txt" \
      --out_dir "$B2/fold_$arm" --model_dir "$AF3_MODELS_DIR" --jax_cache "$B2/jax_cache" \
      --scratch "$SCRATCH" --pass_tag "$arm" || echo "arm $arm had failures (see manifest)"
done
