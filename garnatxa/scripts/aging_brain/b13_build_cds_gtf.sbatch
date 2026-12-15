#!/bin/bash
#SBATCH --job-name=b13_cds_gtf
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o /storage/gge/Igor/per_read_alejandro/logs/b13_cds_gtf_%j.out
#SBATCH -e /storage/gge/Igor/per_read_alejandro/logs/b13_cds_gtf_%j.err
# p13 on Alejandro: CDS GTF from the collapsed proteins (SQANTI-Protein input).
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

ROOT=/storage/gge/Igor/per_read_alejandro
PROTEIN=$ROOT/protein
mapfile -t SAMPLES < <(awk -F'\t' 'NR>1 && $1!=""{print $1}' "$ROOT/samples.tsv")
[[ ${#SAMPLES[@]} -eq 9 ]] || { echo "expected 9 samples, got ${#SAMPLES[@]}" >&2; exit 1; }

echo "=== b13 (p13): build CDS GTF ==="
echo "start: $(date)"; T0=$SECONDS

python /home/iheslenj/scripts/aging_brain/p13_build_cds_gtf.py \
  --collapsed "$PROTEIN/collapsed_proteins.tsv.gz" \
  --cds-dir   "$ROOT/cds" \
  --samples   "${SAMPLES[@]}" \
  --out-dir   "$PROTEIN"

echo "elapsed: $((SECONDS - T0))s"; echo "end: $(date)"
