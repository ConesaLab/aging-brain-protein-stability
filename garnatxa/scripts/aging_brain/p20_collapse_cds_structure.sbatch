#!/bin/bash
#SBATCH --job-name=p20_cds_struct
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -o /storage/gge/Igor/per_read/logs/p20_cds_struct_%j.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p20_cds_struct_%j.err
# Collapse the protein catalog by genomic CDS structure -> AF set in per_read/af_set_cds/.
# The AA-level 431K set is untouched (frozen copy: per_read/af_set_431k_frozen/).
# Run after p19: sbatch p20_collapse_cds_structure.sbatch
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

P=/storage/gge/Igor/per_read

echo "=== p20: CDS-structure collapse ==="
echo "start: $(date)"
T0=$SECONDS

python /home/iheslenj/scripts/aging_brain/p20_collapse_cds_structure.py \
  --categories "$P/protein/protein_categories.tsv" \
  --gtf        "$P/protein/isoforms.gtf" \
  --fasta      "$P/protein/collapsed_proteins.fasta" \
  --genome     /storage/gge/Igor/aging_brain/ref/GRCm39.primary_assembly.genome.fa \
  --frozen     "$P/af_set_431k_frozen/filtered_proteins.tsv" \
  --out-dir    "$P/af_set_cds"

echo "elapsed: $((SECONDS - T0))s"
echo "end: $(date)"
