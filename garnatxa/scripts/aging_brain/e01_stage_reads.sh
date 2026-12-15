#!/bin/bash
# e01_stage_reads.sh — symlink the 16 ENCODE fastqs to readable names + build the minimap2 index.
# RUN ON LOGIN/TRANSFER NODE (no internet needed, but it is cheap and the index build is I/O bound).
# Reads are SYMLINKED, not copied: they already live on /storage/gge and are read-only inputs
# (unlike compare4, where our own reads were copied into the working folder).
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate lrtools

ROOT=/storage/gge/Igor/encode4_brain
GENOME=/storage/gge/Igor/aging_brain/ref/GRCm39.primary_assembly.genome.fa
SHEET=$ROOT/samples.tsv

[[ -s "$SHEET" ]] || { echo "no samples.tsv — run e00_sample_sheet.sh on a login node first" >&2; exit 1; }

mkdir -p "$ROOT/reads"
while IFS=$'\t' read -r sample_id encff tissue age sex biosample alias fastq; do
  [[ -s "$fastq" ]] || { echo "MISSING input fastq for $sample_id: $fastq" >&2; exit 1; }
  ln -sfn "$fastq" "$ROOT/reads/${sample_id}.fastq.gz"
done < <(tail -n +2 "$SHEET")

echo "staged $(find "$ROOT/reads" -name '*.fastq.gz' | wc -l) read files"

# The minimap2 index is built ONCE so the 16 e03 tasks don't each re-index the genome — but it
# CANNOT be built here: the login node caps processes at `ulimit -v` 12G and minimap2 segfaults
# indexing GRCm39 under it. Hence e01b_build_index.sbatch.
MMI=$ROOT/GRCm39.splice_hq.mmi
rm -f "$MMI.tmp"
if [[ -s "$MMI" ]]; then
  echo "index present: $MMI"
else
  rm -f "$MMI"   # clear any 0-byte remnant from a failed build
  echo "NOTE: index missing — submit it before e03:  sbatch e01b_build_index.sbatch"
fi

ls -lL "$ROOT/reads" | head -20
