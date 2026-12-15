#!/bin/bash
#SBATCH --job-name=a07_cov
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o /storage/gge/Igor/per_read_apply/logs/a07_cov_%j.out
#SBATCH -e /storage/gge/Igor/per_read_apply/logs/a07_cov_%j.err
# Compute covariates from chain tables, then run axis-1 burden analysis.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

ROOT=/storage/gge/Igor/per_read_apply

echo "=== Step 1: covariates ==="
python /home/iheslenj/scripts/aging_brain/a07_covariates.py \
  --samples    "$ROOT/samples.tsv" \
  --chains-dir "$ROOT/chains" \
  --out        "$ROOT/covariates.tsv"

echo ""
echo "=== Step 2: burden vs age ==="
python /home/iheslenj/scripts/aging_brain/p05_burden.py \
  --summaries  "$ROOT/features/summaries" \
  --covariates "$ROOT/covariates.tsv" \
  --out        "$ROOT/burden_per_sample.tsv"
