#!/bin/bash
# 00_envs.sh — provision conda envs + SQANTI3 checkout. RUN ON LOGIN NODE (needs internet).
# Part of the aged-mouse-brain ONT -> SQANTI3 pipeline (GSE233836 / PRJNA978072).
set -euo pipefail

module load anaconda/anaconda3_2026

ROOT=/storage/gge/Igor/aging_brain
mkdir -p "$ROOT"/{raw,qc,ref,align,isoquant,sqanti3,logs}

# 1) SQANTI3 — current release ships the TUSCO panels (src/utilities/report_qc/tusco_mouse.tsv).
cd "$ROOT"
if [ ! -d SQANTI3 ]; then
    git clone https://github.com/ConesaLab/SQANTI3.git
fi
# Creates env 'SQANTI3.env' (confirm with `conda env list`); used in 05_sqanti3.sbatch.
mamba env create -f SQANTI3/SQANTI3.conda_env.yml

# 2) Long-read tooling: download + alignment + reconstruction + read QC (mamba solve).
#    If this single env won't resolve, split: `mamba create -n sra sra-tools` and
#    `mamba create -n lrtools minimap2 samtools isoquant pychopper nanoplot`, and point
#    01_download at 'sra'.
mamba create -y -n lrtools -c bioconda -c conda-forge \
    sra-tools minimap2 samtools isoquant pychopper nanoplot

echo "Done. Confirm env names:  conda env list"
