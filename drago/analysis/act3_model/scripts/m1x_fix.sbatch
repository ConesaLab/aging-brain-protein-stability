#!/bin/bash
#SBATCH -p express
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/act3_model/logs/%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/act3_model/logs/%x_%j.err
# Audit 2026-11-17 fixes. STEP = cv (v1_esm rerun: per-repeat outputs + dpTM-rounding fixed sensitivity label)
#                         | m12 (burden gate per repeat) | any python script via SCRIPT="<script> <args>"
set -euo pipefail
module purge
module load rama0.4 GCC/13.2.0
module load scikit-learn/1.4.0
module load statsmodels/0.14.1
module load matplotlib/3.8.2
B=/lustre/home/i2sysbio/iheslenji/analysis/act3_model
S=$B/scripts
case "$STEP" in
  cv) ACT3_FEATURE_SET=v1_esm python3 $S/m11_cv.py --dataset $B/out_fix/dataset_ptmfix.tsv.gz \
        --join $B/out_esm/esm_features.tsv.gz --outdir $B/out_fix/v1_esm --n_jobs ${SLURM_CPUS_PER_TASK} --no_figures ;;
  py) python3 $S/$SCRIPT ;;
  *) echo "unknown STEP $STEP"; exit 1 ;;
esac
