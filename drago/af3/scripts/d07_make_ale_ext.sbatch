#!/bin/bash
#SBATCH -p express
#SBATCH -J ale_ext_make
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o /lustre/home/i2sysbio/iheslenji/af3/logs/d07_make_ale_ext_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/af3/logs/d07_make_ale_ext_%j.err
set -euo pipefail
module purge
module load rama0.4 GCC/13.3.0 SciPy-bundle/2024.05
python3 /lustre/home/i2sysbio/iheslenji/af3/scripts/d07_make_ale_ext.py
