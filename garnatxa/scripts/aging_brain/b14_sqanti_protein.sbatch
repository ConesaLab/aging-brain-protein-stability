#!/bin/bash
#SBATCH --job-name=b14_sqprot
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o /storage/gge/Igor/per_read_alejandro/logs/b14_sqprot_%j.out
#SBATCH -e /storage/gge/Igor/per_read_alejandro/logs/b14_sqprot_%j.err
# p14 on Alejandro: SQANTI-Protein classification (post-audit p14, same GENCODE vM36 GTF as brain).
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

PROTEIN=/storage/gge/Igor/per_read_alejandro/protein
REF=/storage/gge/Igor/aging_brain/ref/gencode.vM36.primary_assembly.annotation.gtf.gz

echo "=== b14 (p14): SQANTI-Protein classification ==="
echo "start: $(date)"; T0=$SECONDS

python /home/iheslenj/scripts/aging_brain/p14_sqanti_protein.py \
  --gtf       "$PROTEIN/isoforms.gtf" \
  --ref-gtf   "$REF" \
  --collapsed "$PROTEIN/collapsed_proteins.tsv.gz" \
  --out-dir   "$PROTEIN"

echo "elapsed: $((SECONDS - T0))s"; echo "end: $(date)"
