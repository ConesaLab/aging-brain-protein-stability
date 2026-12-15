#!/bin/bash
#SBATCH --job-name=e01b_index
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /storage/gge/Igor/encode4_brain/logs/e01b_index_%j.out
#SBATCH -e /storage/gge/Igor/encode4_brain/logs/e01b_index_%j.err
# Build the minimap2 splice:hq index once, so the 16 e03 tasks don't each re-index the genome.
# MUST be a batch job: the login node has ulimit -v = 12G and minimap2 segfaults indexing GRCm39
# under that cap. Submit: sbatch e01b_build_index.sbatch
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate lrtools

ROOT=/storage/gge/Igor/encode4_brain
GENOME=/storage/gge/Igor/aging_brain/ref/GRCm39.primary_assembly.genome.fa
MMI=$ROOT/GRCm39.splice_hq.mmi

# The preset must match e03's -ax splice:hq — `-d` bakes -k/-w into the index.
# Write to a temp name and move on success, so an interrupted build can't leave a
# truncated .mmi that later stages would happily use.
minimap2 -x splice:hq -t "$SLURM_CPUS_PER_TASK" -d "$MMI.tmp" "$GENOME"
mv "$MMI.tmp" "$MMI"

ls -l "$MMI"
