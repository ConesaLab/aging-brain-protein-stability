#!/bin/bash
#SBATCH --job-name=p25_noorf_genome
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH -o /storage/gge/Igor/per_read/logs/p25_noorf_genome_%j.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p25_noorf_genome_%j.err
# No-ORF reads: call the ORF on the GENOME sequence of each >= 2-read junction chain (and
# mono-exon bin) instead of on the read. Rule decided 2026-10-30: genome ORF -> the
# read's no-ORF is error (undetermined); no genome ORF -> non_productive; reference CDS
# < 90 aa -> discarded. TD2 exactly as p03 (LongOrfs -S, Predict -P 0.5 strict).
# build (thesis env) -> TD2 (sqanti3 env) -> verdict (thesis env) -> pack.
set -euo pipefail

module load anaconda/anaconda3_2026
PR=/storage/gge/Igor/per_read
OUT=$PR/noorf_genome
SCRIPT=/home/iheslenj/scripts/aging_brain/p25_noorf_genome.py
PSAURON=0.5

echo "start: $(date)"
rm -rf "$OUT"; mkdir -p "$OUT"

conda activate thesis
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python "$SCRIPT" build \
  --samples      /storage/gge/Igor/encode4_brain/samples.tsv \
  --chains-dir   "$PR/chains" \
  --features-dir "$PR/features" \
  --ref-gtf      /storage/gge/Igor/aging_brain/ref/gencode.vM36.primary_assembly.annotation.gtf.gz \
  --genome       /storage/gge/Igor/aging_brain/ref/GRCm39.primary_assembly.genome.fa \
  --outdir       "$OUT"
conda deactivate

echo "genome.fa: $(grep -c '^>' "$OUT/genome.fa") sequences"
conda activate sqanti3
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
WD="$OUT/td2"
mkdir -p "$WD"
cd "$WD"
T0=$SECONDS
TD2.LongOrfs -t "$OUT/genome.fa" -O "$WD" -S --threads "$SLURM_CPUS_PER_TASK" > longorfs.log 2>&1
TD2.Predict -t "$OUT/genome.fa" -O "$WD" -P "$PSAURON" --retain-long-orfs-mode strict > predict.log 2>&1
echo "TD2 $((SECONDS - T0)) s"
PEP=$(find "$WD" -maxdepth 1 -name '*.TD2.pep' | head -1)
LO=$(find "$WD" -name 'longest_orfs.pep' | head -1)
[[ -s "${PEP:-}" ]] || { echo "TD2 produced no peptide file" >&2; exit 1; }
[[ -s "${LO:-}" ]] || { echo "no longest_orfs.pep under $WD" >&2; exit 1; }
conda deactivate

conda activate thesis
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python "$SCRIPT" verdict --outdir "$OUT" --pep "$PEP" --longorfs "$LO"

cd "$OUT"
gzip -c "$PEP" > td2_predict.pep.gz
cp "$WD/longorfs.log" "$WD/predict.log" .
FILES="summary.txt build_regression.txt units.tsv.gz read_units.tsv.gz per_sample.tsv
       per_sample_reads.tsv by_class.tsv top_genes.tsv control.tsv control_units.tsv.gz
       td2_predict.pep.gz longorfs.log predict.log"
md5sum $FILES > MD5SUMS
TAR=/storage/gge/Igor/noorf_genome_2026-10-30.tar.gz
tar -czf "$TAR" -C "$PR" $(for f in $FILES MD5SUMS; do echo "noorf_genome/$f"; done)
md5sum "$TAR" > "$TAR.md5"
cat "$TAR.md5"
# genome.fa and the TD2 work dir are large and rebuilt by rerunning this job (space is low)
rm -rf "$WD" "$OUT/genome.fa"
echo "end: $(date)"
