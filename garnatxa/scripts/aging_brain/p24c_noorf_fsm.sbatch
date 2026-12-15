#!/bin/bash
#SBATCH --job-name=p24c_v2_fsm_noorf
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o /storage/gge/Igor/per_read/logs/p24c_v2_fsm_noorf_%j.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p24c_v2_fsm_noorf_%j.err
# v2 2026-10-28: ref_frame_broken parsed as p04 0/1 (v1 read it as True/False, bucket empty).
# Why FSM-chain reads of protein-coding genes have no ORF (1,130,964 in p24b): ordered buckets
# (non-coding ref transcript, short ref CDS, ORF found by TD2.LongOrfs but dropped by PSAURON,
# start codon outside the read, frame-broken CDS). Same inputs as p24b plus the p03 TD2 work
# dirs (per_read/cds/<sample>/); if longest_orfs.pep is missing there the PSAURON bucket is
# skipped and the run still completes. Writes a small summary, then packs it.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

PR=/storage/gge/Igor/per_read
OUT=$PR/noorf_fsm_v2

echo "start: $(date)"
echo "LongOrfs files under $PR/cds:"
find "$PR/cds" -maxdepth 3 -name 'longest_orfs.pep*' -exec ls -l {} + || true

python /home/iheslenj/scripts/aging_brain/p24c_noorf_fsm.py \
  --samples      /storage/gge/Igor/encode4_brain/samples.tsv \
  --chains-dir   "$PR/chains" \
  --features-dir "$PR/features" \
  --ref-gtf      /storage/gge/Igor/aging_brain/ref/gencode.vM36.primary_assembly.annotation.gtf.gz \
  --longorfs-dir "$PR/cds" \
  --outdir       "$OUT"

cd "$OUT"
md5sum cascade.tsv ref_fields.tsv ref_tx_type.tsv fsm_genes.tsv per_sample.tsv summary.txt > MD5SUMS
TAR=/storage/gge/Igor/noorf_fsm_v2_2026-10-28.tar.gz
tar -czf "$TAR" -C "$PR" noorf_fsm_v2
md5sum "$TAR" > "$TAR.md5"
cat "$TAR.md5"
echo "end: $(date)"
