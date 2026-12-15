#!/bin/bash
#SBATCH --job-name=p04_features
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-15
#SBATCH -o /storage/gge/Igor/per_read/logs/p04_features_%A_%a.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p04_features_%A_%a.err
# Axis 1 internal features. Run after p03:
#   sbatch --dependency=afterok:<p03 jobid> p04_internal_features.sbatch
# Memory is the per-read ORF dict (~1.5M rows held while streaming the chain table).
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate sqanti3
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

ROOT=/storage/gge/Igor/encode4_brain
PR=/storage/gge/Igor/per_read
OUT=$PR/features
mkdir -p "$OUT" "$OUT/summaries"

SAMPLE=$(awk -F'\t' -v n=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==n{print $1}' "$ROOT/samples.tsv")
[[ -n "$SAMPLE" ]] || { echo "no sample at array index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

python /home/iheslenj/scripts/aging_brain/p04_internal_features.py \
  --sample  "$SAMPLE" \
  --chains  "$PR/chains/${SAMPLE}.chains.tsv.gz" \
  --orfs    "$PR/cds/${SAMPLE}.orfs.tsv.gz" \
  --out     "$OUT/${SAMPLE}.features.tsv.gz" \
  --summary "$OUT/summaries/${SAMPLE}.summary.tsv"
