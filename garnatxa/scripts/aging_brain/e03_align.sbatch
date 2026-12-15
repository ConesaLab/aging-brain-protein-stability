#!/bin/bash
#SBATCH --job-name=e03_align
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-15
#SBATCH -o /storage/gge/Igor/encode4_brain/logs/e03_align_%A_%a.out
#SBATCH -e /storage/gge/Igor/encode4_brain/logs/e03_align_%A_%a.err
# minimap2 -> sorted+indexed BAM for the 16 ENCODE brain samples.
# Submit AFTER the index exists: sbatch --dependency=afterok:<e01b jobid> e03_align.sbatch
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate lrtools

ROOT=/storage/gge/Igor/encode4_brain
SAMPLE=$(awk -F'\t' -v n=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==n{print $1}' "$ROOT/samples.tsv")
[[ -n "$SAMPLE" ]] || { echo "no sample at array index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

# Same GENCODE GRCm39 / vM36 pair as aging_brain and compare4 — a shared reference is what makes
# these runs comparable to the existing 8 SQANTI3 runs.
MMI=$ROOT/GRCm39.splice_hq.mmi
[[ -s "$MMI" ]] || { echo "missing index $MMI — run e01b_build_index.sbatch" >&2; exit 1; }

# -ax splice:hq : PacBio HiFi/CCS preset (these are /ccs reads from Sequel II).
# -ub           : resolve GT-AG on BOTH strands. ENCODE ships these as output_type=reads, i.e.
#                 raw CCS rather than FLNC — primers/polyA are still on and orientation is
#                 unconfirmed, same situation as our Iso-Seq in c02.
# -G500k        : allow long mouse introns (matters for the long-gene aging signal).
minimap2 -t "$SLURM_CPUS_PER_TASK" -ax splice:hq -ub -G500k "$MMI" "$ROOT/reads/${SAMPLE}.fastq.gz" \
  | samtools sort -@ "$SLURM_CPUS_PER_TASK" -o "$ROOT/align/${SAMPLE}.sorted.bam"
samtools index "$ROOT/align/${SAMPLE}.sorted.bam"

echo "=== $SAMPLE ==="
samtools flagstat "$ROOT/align/${SAMPLE}.sorted.bam"
