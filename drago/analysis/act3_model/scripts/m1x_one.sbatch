#!/bin/bash
#SBATCH -p express
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/act3_model/logs/%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/act3_model/logs/%x_%j.err
# Run one Act 3 script: sbatch -J <name> --export=ALL,SCRIPT=<file.py> m1x_one.sbatch
set -euo pipefail
module purge
module load rama0.4 GCC/13.2.0
module load scikit-learn/1.4.0
module load statsmodels/0.14.1
module load matplotlib/3.8.2
python3 /lustre/home/i2sysbio/iheslenji/analysis/act3_model/scripts/${SCRIPT}
