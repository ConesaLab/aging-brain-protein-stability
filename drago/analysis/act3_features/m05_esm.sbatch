#!/bin/bash
#SBATCH -p express
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J m05_esm
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/act3_features/logs/%x_%A_%a.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/act3_features/logs/%x_%A_%a.err
# m05 ESM-2 650M. Args passed through to m05_esm.py; shard = array index if run as an array.
# Timing test: sbatch m05_esm.sbatch --fasta brain/seqs.fasta --blocks brain/aln_blocks.tsv.gz --out esm/test --tag test --sample 500
set -euo pipefail
module purge
module load rama0.3
module load GCC/10.3.0
module load OpenMPI/4.1.1
module load ESM-2/2.0.0
cd /lustre/home/i2sysbio/iheslenji/analysis/act3_features
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  python m05_esm.py "$@" --shard "$SLURM_ARRAY_TASK_ID" --nshards "$SLURM_ARRAY_TASK_COUNT"
else
  python m05_esm.py "$@"
fi
