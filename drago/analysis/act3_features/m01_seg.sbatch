#!/bin/bash
#SBATCH -p express
#SBATCH -J m01_seg
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/act3_features/logs/m01_seg_%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/act3_features/logs/m01_seg_%x_%j.err
# m01: SEG low-complexity intervals (segmasker defaults; 0-based inclusive) for every sequence of <dataset>.
# usage: sbatch --export=ALL,DATASET=<brain|ale_ext> m01_seg.sbatch
set -euo pipefail
module purge
module load BLAST/2.11.0-Linux_x86_64
D=/lustre/home/i2sysbio/iheslenji/analysis/act3_features/$DATASET
segmasker -version
segmasker -in "$D/seqs.fasta" -infmt fasta -outfmt interval -out "$D/seg_intervals.txt"
n=$(grep -c '>' "$D/seqs.fasta"); m=$(grep -c '>' "$D/seg_intervals.txt")
echo "sequences $n, segmasker records $m"
[ "$n" -eq "$m" ]
