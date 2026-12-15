#!/bin/bash
#SBATCH -p express
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J t3_w12
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/t3_paired_w12/logs/%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/t3_paired_w12/logs/%x_%j.err
# T3 paired analysis on W1 + W2 (novel vs FPM partner).
set -euo pipefail
module purge
module load rama0.4 GCC/13.2.0 statsmodels/0.14.1 matplotlib/3.8.2
python3 /lustre/home/i2sysbio/iheslenji/analysis/t3_paired_w12/scripts/${SCRIPT:-t3_paired_w12.py} "$@"
