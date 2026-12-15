#!/bin/bash
#SBATCH --job-name=b05_feat
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-8
#SBATCH -o /storage/gge/Igor/per_read_alejandro/logs/b05_feat_%A_%a.out
#SBATCH -e /storage/gge/Igor/per_read_alejandro/logs/b05_feat_%A_%a.err
# Rule-based productive vs non-productive for Alejandro's brain samples. Same as p04.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate sqanti3
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

ROOT=/storage/gge/Igor/per_read_alejandro
OUT=$ROOT/features
mkdir -p "$OUT" "$OUT/summaries"

SAMPLE=$(awk -F'\t' -v n=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==n{print $1}' "$ROOT/samples.tsv")
[[ -n "$SAMPLE" ]] || { echo "no sample at array index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

python /home/iheslenj/scripts/aging_brain/p04_internal_features.py \
  --sample  "$SAMPLE" \
  --chains  "$ROOT/chains/${SAMPLE}.chains.tsv.gz" \
  --orfs    "$ROOT/cds/${SAMPLE}.orfs.tsv.gz" \
  --out     "$OUT/${SAMPLE}.features.tsv.gz" \
  --summary "$OUT/summaries/${SAMPLE}.summary.tsv"
