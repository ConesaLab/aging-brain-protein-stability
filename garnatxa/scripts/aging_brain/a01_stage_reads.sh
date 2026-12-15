#!/bin/bash
# a01_stage_reads.sh — symlink the 16 application-arm FASTQs to readable names.
# RUN ON LOGIN NODE after a00_sample_sheet.py has built samples.tsv.
# Reuses the existing GRCm39 minimap2 index from encode4_brain (no rebuild needed).
set -euo pipefail

ROOT=/storage/gge/Igor/per_read_apply
SHEET=$ROOT/samples.tsv

[[ -s "$SHEET" ]] || { echo "no samples.tsv — run a00_sample_sheet.py first" >&2; exit 1; }

mkdir -p "$ROOT/reads" "$ROOT/align" "$ROOT/logs" "$ROOT/chains" \
         "$ROOT/orfs" "$ROOT/recurrence_reads"

while IFS=$'\t' read -r sample_id encff tissue age sex biosample alias fastq; do
  [[ -s "$fastq" ]] || { echo "MISSING input fastq for $sample_id: $fastq" >&2; exit 1; }
  ln -sfn "$fastq" "$ROOT/reads/${sample_id}.fastq.gz"
done < <(tail -n +2 "$SHEET")

N=$(find "$ROOT/reads" -name '*.fastq.gz' | wc -l)
echo "staged $N read files"

MMI=/storage/gge/Igor/encode4_brain/GRCm39.splice_hq.mmi
if [[ -s "$MMI" ]]; then
  echo "reusing index: $MMI"
else
  echo "ERROR: missing index $MMI — need to build it first" >&2
  exit 1
fi

ls -lL "$ROOT/reads"
