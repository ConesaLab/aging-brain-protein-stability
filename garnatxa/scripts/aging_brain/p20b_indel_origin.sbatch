#!/bin/bash
#SBATCH --job-name=p20b_indel
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o /storage/gge/Igor/per_read/logs/p20b_indel_%j.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p20b_indel_%j.err
# Read error vs CAST allele for the frameshifts in p20's non-clean CDS structures.
# Needs p20 output + CAST_EiJ_indels.tsv.gz (aging_brain/ref/mgp_REL2021/download.sbatch).
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

echo "start: $(date)"; T0=$SECONDS
python /home/iheslenj/scripts/aging_brain/p20b_indel_origin.py --threads 8
echo "elapsed: $((SECONDS - T0))s"; echo "end: $(date)"
