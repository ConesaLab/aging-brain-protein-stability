#!/bin/bash
#SBATCH --job-name=p01_ref_index
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -o /storage/gge/Igor/per_read/logs/p01_ref_index_%j.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p01_ref_index_%j.err
# Build the GENCODE vM36 pickle that p02/p04 load. Run this ONCE, before the arrays.
# Single-threaded and memory-bound (holds every exon of every transcript at peak).
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate sqanti3
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

mkdir -p /storage/gge/Igor/per_read/logs
python /home/iheslenj/scripts/aging_brain/p01_ref_index.py
