#!/bin/bash
# Stage Alejandro's brain FASTQs into per_read_alejandro/reads/ with consistent naming.
# Alejandro's files are uncompressed .fastq — symlink as-is, minimap2 handles both.
set -euo pipefail

ROOT=/storage/gge/Igor/per_read_alejandro
mkdir -p "$ROOT/reads"

while IFS=$'\t' read -r sample age_group age_months tissue pool fq; do
  [[ "$sample" == "sample_id" ]] && continue
  [[ -s "$fq" ]] || { echo "MISSING: $fq" >&2; exit 1; }
  ln -sf "$fq" "$ROOT/reads/${sample}.fastq"
  echo "  $sample -> $(basename $fq)"
done < "$ROOT/samples.tsv"

echo "=== $(ls "$ROOT/reads/" | wc -l) samples staged ==="
ls -lh "$ROOT/reads/"
