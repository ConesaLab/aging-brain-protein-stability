#!/bin/bash
# Aggregate the per-sample summaries into the burden analysis. Cheap — login node is fine.
# Run after the p04 array has finished all 16 samples.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate sqanti3
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

PR=/storage/gge/Igor/per_read
N=$(ls "$PR"/features/summaries/*.summary.tsv 2>/dev/null | wc -l)
[[ "$N" -eq 16 ]] || echo "WARNING: $N/16 per-sample summaries present" >&2

python /home/iheslenj/scripts/aging_brain/p05_burden.py \
  --summaries  "$PR/features/summaries" \
  --covariates "$PR/covariates.tsv" \
  --out        "$PR/burden_per_sample.tsv" \
  | tee "$PR/burden_report.txt"
