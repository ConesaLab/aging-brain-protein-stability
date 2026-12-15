#!/bin/bash
#SBATCH --job-name=a10_lenmatch
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o /storage/gge/Igor/per_read_apply/logs/a10_lenmatch_%j.out
#SBATCH -e /storage/gge/Igor/per_read_apply/logs/a10_lenmatch_%j.err
# Application arm: read-length-matched subsampling burden analysis.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

python /home/iheslenj/scripts/aging_brain/length_matched_burden.py \
  --chains-dir  /storage/gge/Igor/per_read_apply/chains \
  --feat-dir    /storage/gge/Igor/per_read_apply/features \
  --covariates  /storage/gge/Igor/per_read_apply/covariates.tsv \
  --outdir      /storage/gge/Igor/per_read_apply/length_matched \
  --bin-size    200 \
  --seed        42
