#!/bin/bash
#SBATCH --job-name=a03_chains
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-15
#SBATCH -o /storage/gge/Igor/per_read_apply/logs/a03_chains_%A_%a.out
#SBATCH -e /storage/gge/Igor/per_read_apply/logs/a03_chains_%A_%a.err
# Application-arm p02: per-read junction chains for gastrocnemius + heart.
# Reuses the brain reference index and the same p02 Python script.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate sqanti3
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

ROOT=/storage/gge/Igor/per_read_apply
OUT=$ROOT/chains
IDX=/storage/gge/Igor/per_read/ref/vM36_index.pkl
mkdir -p "$OUT"

[[ -s "$IDX" ]] || { echo "missing reference index $IDX — run p01_ref_index.sbatch" >&2; exit 1; }

SAMPLE=$(awk -F'\t' -v n=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==n{print $1}' "$ROOT/samples.tsv")
[[ -n "$SAMPLE" ]] || { echo "no sample at array index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

python /home/iheslenj/scripts/aging_brain/p02_read_chains.py \
  --sample "$SAMPLE" \
  --bam    "$ROOT/align/${SAMPLE}.sorted.bam" \
  --index  "$IDX" \
  --outdir "$OUT" \
  "$@"   # e.g. --no-fasta for a chains-only rerun (p03 needs the FASTA)
