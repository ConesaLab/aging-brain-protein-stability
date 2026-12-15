#!/bin/bash
#SBATCH --job-name=p24_noorf
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o /storage/gge/Igor/per_read/logs/p24_noorf_%j.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p24_noorf_%j.err
# How many no-ORF reads a junction-chain recurrence filter keeps (16 brain samples).
# Reads only the p02 chain tables and p04 features; writes a small summary, then packs it.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

PR=/storage/gge/Igor/per_read
OUT=$PR/noorf_chain

echo "start: $(date)"
python /home/iheslenj/scripts/aging_brain/p24_noorf_chain_count.py \
  --samples      /storage/gge/Igor/encode4_brain/samples.tsv \
  --chains-dir   "$PR/chains" \
  --features-dir "$PR/features" \
  --outdir       "$OUT"

cd "$OUT"
md5sum per_sample.tsv by_category.tsv summary.txt > MD5SUMS
TAR=/storage/gge/Igor/noorf_chain_2026-10-27.tar.gz
tar -czf "$TAR" -C "$PR" noorf_chain
md5sum "$TAR" > "$TAR.md5"
cat "$TAR.md5"
echo "end: $(date)"
