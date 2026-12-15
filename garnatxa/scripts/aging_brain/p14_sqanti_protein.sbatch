#!/bin/bash
#SBATCH --job-name=p14_sqprot
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o /storage/gge/Igor/per_read/logs/p14_sqprot_%j.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p14_sqprot_%j.err
# SQANTI-Protein classification of collapsed proteins.
# Run after p13: sbatch p14_sqanti_protein.sbatch
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

PROTEIN=/storage/gge/Igor/per_read/protein
REF=/storage/gge/Igor/aging_brain/ref/gencode.vM36.primary_assembly.annotation.gtf.gz

echo "=== p14: SQANTI-Protein classification ==="
echo "start: $(date)"
T0=$SECONDS

python /home/iheslenj/scripts/aging_brain/p14_sqanti_protein.py \
  --gtf "$PROTEIN/isoforms.gtf" \
  --ref-gtf "$REF" \
  --collapsed "$PROTEIN/collapsed_proteins.tsv.gz" \
  --out-dir "$PROTEIN"

T1=$SECONDS
echo "elapsed: $((T1 - T0))s"
echo "end: $(date)"
