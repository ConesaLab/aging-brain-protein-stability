#!/bin/bash
#SBATCH -p express
#SBATCH -J b23c
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o logs/b23c_%x.%j.out
#SBATCH -e logs/b23c_%x.%j.err
# usage: sbatch -J b23c_<dataset> --export=ALL,DATASET=<alejandro|brain> b23c_run.sbatch
set -euo pipefail
module purge
module load rama0.4 GCC/13.3.0 SciPy-bundle/2024.05
cd ~/analysis/b23c_alejandro_ipm
echo "DATASET=$DATASET start $(date)"
for s in b23c_step1.py b23c_step1u.py b23c_step1t.py b23c_apply.py; do
    echo "=== $s $(date +%T)"
    python3 "$s"
done
echo "end $(date)"
