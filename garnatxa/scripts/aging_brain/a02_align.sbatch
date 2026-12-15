#!/bin/bash
#SBATCH --job-name=a02_align
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-15
#SBATCH -o /storage/gge/Igor/per_read_apply/logs/a02_align_%A_%a.out
#SBATCH -e /storage/gge/Igor/per_read_apply/logs/a02_align_%A_%a.err
# minimap2 -> sorted+indexed BAM for the 16 application-arm samples
# (gastrocnemius + heart). Reuses the brain GRCm39 index.
# Submit AFTER a01_stage_reads.sh.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate lrtools

ROOT=/storage/gge/Igor/per_read_apply
SAMPLE=$(awk -F'\t' -v n=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==n{print $1}' "$ROOT/samples.tsv")
[[ -n "$SAMPLE" ]] || { echo "no sample at array index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

MMI=/storage/gge/Igor/encode4_brain/GRCm39.splice_hq.mmi
[[ -s "$MMI" ]] || { echo "missing index $MMI" >&2; exit 1; }

minimap2 -t "$SLURM_CPUS_PER_TASK" -ax splice:hq -ub -G500k "$MMI" "$ROOT/reads/${SAMPLE}.fastq.gz" \
  | samtools sort -@ "$SLURM_CPUS_PER_TASK" -o "$ROOT/align/${SAMPLE}.sorted.bam"
samtools index "$ROOT/align/${SAMPLE}.sorted.bam"

echo "=== $SAMPLE ==="
samtools flagstat "$ROOT/align/${SAMPLE}.sorted.bam"
