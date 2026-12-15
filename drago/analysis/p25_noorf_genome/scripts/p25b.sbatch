#!/bin/bash
#SBATCH -p express
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J p25b
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/p25_noorf_genome/logs/%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/p25_noorf_genome/logs/%x_%j.err
# p25b: annotated-CDS rescue of p25 non_productive calls (approved 2026-11-02; gene level primary,
# ref_tx-only and no-PSAURON sensitivities). Reads the Garnatxa p25 output, writes out/p25b/.
set -euo pipefail
module purge
module load rama0.4 GCC/13.2.0 statsmodels/0.14.1 matplotlib/3.8.2
D=/lustre/home/i2sysbio/iheslenji/analysis/p25_noorf_genome
python3 $D/scripts/p25b_refcds_rescue.py --p25 $D/out/noorf_genome \
  --gtf /lustre/home/i2sysbio/iheslenji/ref/gencode.vM36.primary_assembly.annotation.gtf.gz \
  --outdir $D/out/p25b
