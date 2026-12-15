#!/bin/bash
#SBATCH --job-name=p13_cds_gtf
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH -o /storage/gge/Igor/per_read/logs/p13_cds_gtf_%j.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p13_cds_gtf_%j.err
# Build CDS GTF from collapsed proteins (for SQANTI-Protein input).
# Run after p12: sbatch p13_build_cds_gtf.sbatch
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

PROTEIN=/storage/gge/Igor/per_read/protein
CDS=/storage/gge/Igor/per_read/cds

SAMPLES=(
  cortex_old_PB392 cortex_old_PB393 cortex_old_PB394 cortex_old_PB395
  cortex_young_PB388 cortex_young_PB389 cortex_young_PB390 cortex_young_PB391
  hippo_old_PB384 hippo_old_PB385 hippo_old_PB386 hippo_old_PB387
  hippo_young_PB380 hippo_young_PB381 hippo_young_PB382 hippo_young_PB383
)

echo "=== p13: build CDS GTF ==="
echo "start: $(date)"
T0=$SECONDS

python /home/iheslenj/scripts/aging_brain/p13_build_cds_gtf.py \
  --collapsed "$PROTEIN/collapsed_proteins.tsv.gz" \
  --cds-dir "$CDS" \
  --samples "${SAMPLES[@]}" \
  --out-dir "$PROTEIN"

T1=$SECONDS
echo "elapsed: $((T1 - T0))s"
echo "end: $(date)"
