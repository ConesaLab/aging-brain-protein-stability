#!/bin/bash
#SBATCH --job-name=p24b_biotype
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH -o /storage/gge/Igor/per_read/logs/p24b_biotype_%j.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p24b_biotype_%j.err
# p24 no-ORF counts split by gene class (protein_coding sense / antisense / lncRNA / other / intergenic).
# Same inputs as p24 plus the GENCODE vM36 GTF p14 used; writes a small summary, then packs it.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

PR=/storage/gge/Igor/per_read
OUT=$PR/noorf_biotype

echo "start: $(date)"
python /home/iheslenj/scripts/aging_brain/p24b_noorf_biotype.py \
  --samples      /storage/gge/Igor/encode4_brain/samples.tsv \
  --chains-dir   "$PR/chains" \
  --features-dir "$PR/features" \
  --ref-gtf      /storage/gge/Igor/aging_brain/ref/gencode.vM36.primary_assembly.annotation.gtf.gz \
  --outdir       "$OUT"

cd "$OUT"
md5sum per_sample_class.tsv by_category_class.tsv no_orf_gene_type.tsv summary.txt > MD5SUMS
TAR=/storage/gge/Igor/noorf_biotype_2026-10-28.tar.gz
tar -czf "$TAR" -C "$PR" noorf_biotype
md5sum "$TAR" > "$TAR.md5"
cat "$TAR.md5"
echo "end: $(date)"
