#!/bin/bash
#SBATCH --job-name=b02_align
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-8
#SBATCH -o /storage/gge/Igor/per_read_alejandro/logs/b02_align_%A_%a.out
#SBATCH -e /storage/gge/Igor/per_read_alejandro/logs/b02_align_%A_%a.err
# Align Alejandro's 9 brain samples to GRCm39. PacBio Iso-Seq HiFi.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate lrtools

ROOT=/storage/gge/Igor/per_read_alejandro
SAMPLE=$(awk -F'\t' -v n=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==n{print $1}' "$ROOT/samples.tsv")
[[ -n "$SAMPLE" ]] || { echo "no sample at array index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

MMI=/storage/gge/Igor/encode4_brain/GRCm39.splice_hq.mmi
[[ -s "$MMI" ]] || { echo "missing index $MMI" >&2; exit 1; }

FQ="$ROOT/reads/${SAMPLE}.fastq"
[[ -s "$FQ" ]] || { echo "missing FASTQ for $SAMPLE" >&2; exit 1; }

minimap2 -t "$SLURM_CPUS_PER_TASK" -ax splice:hq -ub -G500k "$MMI" "$FQ" \
  | samtools sort -@ "$SLURM_CPUS_PER_TASK" -o "$ROOT/align/${SAMPLE}.sorted.bam"
samtools index "$ROOT/align/${SAMPLE}.sorted.bam"

echo "=== $SAMPLE ==="
samtools flagstat "$ROOT/align/${SAMPLE}.sorted.bam"
