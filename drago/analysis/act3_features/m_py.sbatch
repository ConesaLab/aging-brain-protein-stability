#!/bin/bash
#SBATCH -p express
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/act3_features/logs/%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/act3_features/logs/%x_%j.err
# Python step of the Act 3 feature table.
# usage: sbatch -J <name> --export=ALL,DATASET=<brain|ale_ext> [--cpus-per-task=N] m_py.sbatch <script.py>
set -euo pipefail
module purge
module load rama0.4 GCC/13.3.0 OpenMPI/5.0.3 SciPy-bundle/2024.05 Biopython/1.84
cd /lustre/home/i2sysbio/iheslenji/analysis/act3_features
python3 -c "import Bio, pandas; print('biopython', Bio.__version__, 'pandas', pandas.__version__)"
python3 "$1"
