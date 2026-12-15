#!/bin/bash
#SBATCH -p express
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/act3_model/logs/%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/act3_model/logs/%x_%j.err
# ESM ablation (approved 2026-11-10). STEP = m14 | cv | m15 | smoke. For cv: ACT3_FEATURE_SET = v1 | v1_esm | core_esm.
set -euo pipefail
module purge
module load rama0.4 GCC/13.2.0
module load scikit-learn/1.4.0
module load statsmodels/0.14.1
module load matplotlib/3.8.2
B=/lustre/home/i2sysbio/iheslenji/analysis/act3_model
S=$B/scripts
case "$STEP" in
  m14) python3 $S/m14_esm_features.py ;;
  cv)  python3 $S/m11_cv.py --dataset $B/out/dataset.tsv.gz --join $B/out_esm/esm_features.tsv.gz --outdir $B/out_abl/$ACT3_FEATURE_SET \
         --n_jobs ${SLURM_CPUS_PER_TASK} ;;
  m15) python3 $S/m15_esm_compare.py ;;
  m12) python3 $S/m12_burden_check.py --outdir $B/out_abl/v1_esm ;;
  m16) python3 $S/m16_freeze.py ;;
  smoke)
    python3 $S/m14_esm_features.py
    for fs in v1_esm core_esm; do
      ACT3_FEATURE_SET=$fs python3 $S/m11_cv.py --dataset $B/out/dataset.tsv.gz --join $B/out_esm/esm_features.tsv.gz --outdir $B/out_abl_smoke/$fs \
        --n_jobs ${SLURM_CPUS_PER_TASK} --repeats 1 --boot 20
    done ;;
  *) echo "unknown STEP $STEP"; exit 1 ;;
esac
