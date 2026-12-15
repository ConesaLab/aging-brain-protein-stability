#!/bin/bash
#SBATCH -p express
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -J act3_v1
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/act3_model/logs/%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/act3_model/logs/%x_%j.err
# Act 3 model v1 (approved 2026-11-02): m10 dataset -> m11 nested grouped CV -> m12 burden gate.
set -euo pipefail
module purge
module load rama0.4 GCC/13.2.0
module load scikit-learn/1.4.0
module load statsmodels/0.14.1
module load matplotlib/3.8.2
S=/lustre/home/i2sysbio/iheslenji/analysis/act3_model/scripts
python3 $S/m10_dataset.py
python3 $S/m11_cv.py --n_jobs ${SLURM_CPUS_PER_TASK}
python3 $S/m12_burden_check.py
