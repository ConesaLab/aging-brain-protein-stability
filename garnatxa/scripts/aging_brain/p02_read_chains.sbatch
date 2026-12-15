#!/bin/bash
#SBATCH --job-name=p02_chains
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-15
#SBATCH -o /storage/gge/Igor/per_read/logs/p02_chains_%A_%a.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p02_chains_%A_%a.err
# Per-read junction chains + chain-only classification + strand-oriented FASTA.
# Needs p01_ref_index.sbatch to have written the pickle first.
#
# Single-threaded Python over ~1.2M primary alignments per sample; the chr19 test ran at
# ~5k reads/s, so a full sample is ~5 min. Memory is dominated by the reference index
# (~1 GB unpickled) plus pysam buffers, so 24G is generous; the whole array fits inside the
# short-QoS per-user cap (16 x 2 cpu, 16 x 24G) with room to spare.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate sqanti3
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

ROOT=/storage/gge/Igor/encode4_brain
OUT=/storage/gge/Igor/per_read/chains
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
