#!/bin/bash
#SBATCH -p express
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -J act3_w3
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/act3_model/logs/%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/act3_model/logs/%x_%j.err
# Act 3 secondary model (W3, sensitivity only): STEP=dataset (m20 primary + single-seq + leak-guard test) or STEP=cv
# (m21 + m22 on out_w3, then out_w3_ss). Usage: sbatch --export=ALL,STEP=dataset m2x_w3_run.sbatch
set -euo pipefail
module purge
module load rama0.4 GCC/13.2.0
module load scikit-learn/1.4.0
module load statsmodels/0.14.1
module load matplotlib/3.8.2
S=/lustre/home/i2sysbio/iheslenji/analysis/act3_model/scripts
B=/lustre/home/i2sysbio/iheslenji/analysis/act3_model
if [ "${STEP:-cv}" = dataset ]; then
    python3 $S/m20_w3_dataset.py --outdir $B/out_w3
    python3 $S/m20_w3_dataset.py --outdir $B/out_w3_ss --include_single_seq
    if python3 $S/m20_w3_dataset.py --outdir $B/out_w3_leaktest --extra_feature mean_plddt; then
        echo "LEAK TEST FAILED: guard did not stop mean_plddt"; exit 1
    else
        echo "LEAK TEST PASSED: guard stopped mean_plddt"
    fi
    rm -rf $B/out_w3_leaktest
else
    for O in out_w3 out_w3_ss; do
        python3 $S/m21_w3_cv.py --outdir $B/$O --n_jobs ${SLURM_CPUS_PER_TASK}
        python3 $S/m22_w3_burden.py --outdir $B/$O
    done
fi
