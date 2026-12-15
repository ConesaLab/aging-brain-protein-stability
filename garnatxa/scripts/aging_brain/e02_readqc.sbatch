#!/bin/bash
#SBATCH --job-name=e02_readqc
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-15
#SBATCH -o /storage/gge/Igor/encode4_brain/logs/e02_readqc_%A_%a.out
#SBATCH -e /storage/gge/Igor/encode4_brain/logs/e02_readqc_%A_%a.err
# NanoPlot read QC on the 16 ENCODE brain samples. Submit: sbatch e02_readqc.sbatch
# The N50 this produces is NOT optional decoration: read length was perfectly confounded with age
# group in the GSE233836 ONT set, which is what invalidated that comparison. e07 carries N50 as a
# covariate so we can show it is NOT confounded here (both age groups are the same PacBio protocol).
# No pychopper — same call as 03_readqc.sbatch, and these are CCS reads.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate lrtools

ROOT=/storage/gge/Igor/encode4_brain
# Sheet has a header, so array task N is sheet line N+2.
SAMPLE=$(awk -F'\t' -v n=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==n{print $1}' "$ROOT/samples.tsv")
[[ -n "$SAMPLE" ]] || { echo "no sample at array index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

mkdir -p "$ROOT/qc/$SAMPLE"
NanoPlot --fastq "$ROOT/reads/${SAMPLE}.fastq.gz" -o "$ROOT/qc/$SAMPLE" \
         -t "$SLURM_CPUS_PER_TASK" --prefix "${SAMPLE}_"

echo "=== $SAMPLE ==="
grep -iE 'number of reads|read length N50|Mean read length' "$ROOT/qc/$SAMPLE/${SAMPLE}_NanoStats.txt" || true
