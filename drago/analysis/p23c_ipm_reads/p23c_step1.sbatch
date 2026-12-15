#!/bin/bash
#SBATCH -p express
#SBATCH -J p23c_s1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o logs/p23c_s1.%j.out
#SBATCH -e logs/p23c_s1.%j.err
set -euo pipefail
module purge
module load rama0.4 GCC/13.3.0 SciPy-bundle/2024.05
cd ~/analysis/p23c_ipm_reads
python3 p23c_step1_ipm_frame_breaks.py
