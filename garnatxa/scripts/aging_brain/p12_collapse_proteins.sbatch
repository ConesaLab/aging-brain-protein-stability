#!/bin/bash
#SBATCH --job-name=p12_collapse
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o /storage/gge/Igor/per_read/logs/p12_collapse_%j.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p12_collapse_%j.err
# Collapse per-read proteins by identical AA sequence within each gene.
# Run after p03: sbatch p12_collapse_proteins.sbatch
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

CHAINS=/storage/gge/Igor/per_read/chains
CDS=/storage/gge/Igor/per_read/cds
OUT=/storage/gge/Igor/per_read/protein

SAMPLES=(
  cortex_old_PB392 cortex_old_PB393 cortex_old_PB394 cortex_old_PB395
  cortex_young_PB388 cortex_young_PB389 cortex_young_PB390 cortex_young_PB391
  hippo_old_PB384 hippo_old_PB385 hippo_old_PB386 hippo_old_PB387
  hippo_young_PB380 hippo_young_PB381 hippo_young_PB382 hippo_young_PB383
)

echo "=== p12: collapse proteins across ${#SAMPLES[@]} samples ==="
echo "start: $(date)"
T0=$SECONDS

python /home/iheslenj/scripts/aging_brain/p12_collapse_proteins.py \
  --chains-dir "$CHAINS" \
  --cds-dir "$CDS" \
  --out-dir "$OUT" \
  --samples "${SAMPLES[@]}"

T1=$SECONDS
echo "elapsed: $((T1 - T0))s"
echo "end: $(date)"
