#!/bin/bash
# 02_ref.sh — stage GENCODE GRCm39 genome + annotation. RUN ON LOGIN/TRANSFER NODE (internet).
# Open Q3: pin the GENCODE vM to match the TUSCO/SQANTI3 release cloned in 00 (target: vM36).
set -euo pipefail

ROOT=/storage/gge/Igor/aging_brain
cd "$ROOT/ref"

BASE=https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M36
wget -c "$BASE/GRCm39.primary_assembly.genome.fa.gz"
wget -c "$BASE/gencode.vM36.primary_assembly.annotation.gtf.gz"
gunzip -k ./*.gz

# Alternative already on cluster (GRCm39, but ncbiRefSeq annotation, not GENCODE):
#   /storage/gge/genomes/mouse_ref_NIH/reference_genome/mm39.fa (+ mm39.ncbiRefSeq.gtf)
