#!/bin/bash
#SBATCH --job-name=b06_analysis
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o /storage/gge/Igor/per_read_alejandro/logs/b06_analysis_%j.out
#SBATCH -e /storage/gge/Igor/per_read_alejandro/logs/b06_analysis_%j.err
# Full analysis pipeline for Alejandro's brain data:
#   covariates → burden → classifier features → apply classifier → filtered burden → length-matched
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

ROOT=/storage/gge/Igor/per_read_alejandro
CLF=$ROOT/classifier
SCRIPTS=/home/iheslenj/scripts/aging_brain

echo "=== Step 1: covariates ==="
python "$SCRIPTS/a07_covariates.py" \
  --samples    "$ROOT/samples.tsv" \
  --chains-dir "$ROOT/chains" \
  --out        "$ROOT/covariates.tsv"

echo ""
echo "=== Step 2: axis-1 burden (unfiltered) ==="
python "$SCRIPTS/p05_burden.py" \
  --summaries  "$ROOT/features/summaries" \
  --covariates "$ROOT/covariates.tsv" \
  --out        "$ROOT/burden_per_sample.tsv"

echo ""
echo "=== Step 3: classifier features ==="
python "$SCRIPTS/p08_assemble_features.py" \
  --chains-dir  "$ROOT/chains" \
  --covariates  "$ROOT/covariates.tsv" \
  --recur-dir   "$ROOT/recurrence_reads" \
  --out         "$CLF/features.parquet"

echo ""
echo "=== Step 4: apply brain classifier ==="
python "$SCRIPTS/a08_apply_classifier.py" \
  --model      /storage/gge/Igor/per_read/classifier/model.json \
  --features   "$CLF/features.parquet" \
  --covariates "$ROOT/covariates.tsv" \
  --outdir     "$CLF"

echo ""
echo "=== Step 5: classifier-filtered burden ==="
python "$SCRIPTS/a09_classifier_burden.py" \
  --model       /storage/gge/Igor/per_read/classifier/model.json \
  --chains-dir  "$ROOT/chains" \
  --recur-dir   "$ROOT/recurrence_reads" \
  --feat-dir    "$ROOT/features" \
  --covariates  "$ROOT/covariates.tsv" \
  --outdir      "$CLF" \
  --threshold   0.5

echo ""
echo "=== Step 6: burden on filtered reads ==="
python "$SCRIPTS/p05_burden.py" \
  --summaries  "$CLF/filtered_summaries_t0.5" \
  --covariates "$ROOT/covariates.tsv" \
  --out        "$CLF/burden_filtered_t0.5.tsv"

echo ""
echo "=== Step 7: length-matched burden ==="
python "$SCRIPTS/length_matched_burden.py" \
  --chains-dir  "$ROOT/chains" \
  --feat-dir    "$ROOT/features" \
  --covariates  "$ROOT/covariates.tsv" \
  --outdir      "$ROOT/length_matched" \
  --bin-size    200 \
  --seed        42
