#!/bin/bash
#SBATCH --job-name=b20_cds_struct
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o /storage/gge/Igor/per_read_alejandro/logs/b20_cds_struct_%j.out
#SBATCH -e /storage/gge/Igor/per_read_alejandro/logs/b20_cds_struct_%j.err
# p20 on Alejandro: collapse by genomic CDS structure, genome translation, category_cds.
# Alejandro has no frozen 431K set, so --frozen gets a header-only table (p20 uses it only
# for bookkeeping columns). Then packs everything Drago needs into one tarball.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

ROOT=/storage/gge/Igor/per_read_alejandro
P=$ROOT/protein
FROZEN=$P/no_frozen_set.tsv
printf 'protein_id\tcategory\n' > "$FROZEN"

echo "=== b20 (p20): CDS-structure collapse ==="
echo "start: $(date)"; T0=$SECONDS

python /home/iheslenj/scripts/aging_brain/p20_collapse_cds_structure.py \
  --categories "$P/protein_categories.tsv" \
  --gtf        "$P/isoforms.gtf" \
  --fasta      "$P/collapsed_proteins.fasta" \
  --genome     /storage/gge/Igor/aging_brain/ref/GRCm39.primary_assembly.genome.fa \
  --frozen     "$FROZEN" \
  --out-dir    "$ROOT/af_set_cds"

echo "elapsed p20: $((SECONDS - T0))s"

# ---- pack for Drago (one tarball; GTF and FASTA compressed; logs of b12-b20 included)
PACK=/storage/gge/Igor/alejandro_protein_2026-10-15
rm -rf "$PACK"; mkdir -p "$PACK/protein" "$PACK/af_set_cds" "$PACK/logs"
cp "$P/collapsed_proteins.tsv.gz" "$P/read_to_protein.tsv.gz" "$P/mapped_orfs.tsv" "$PACK/protein/"
gzip -c "$P/protein_categories.tsv"   > "$PACK/protein/protein_categories.tsv.gz"
gzip -c "$P/protein_expression.tsv"   > "$PACK/protein/protein_expression.tsv.gz"
gzip -c "$P/collapsed_proteins.fasta" > "$PACK/protein/collapsed_proteins.fasta.gz"
gzip -c "$P/isoforms.gtf"             > "$PACK/protein/isoforms.gtf.gz"
cp "$ROOT/af_set_cds/"* "$PACK/af_set_cds/"
cp "$ROOT/samples.tsv" "$PACK/"
cp "$ROOT"/logs/b1[234]_*.out "$ROOT"/logs/b1[234]_*.err "$ROOT"/logs/b20_*.out "$PACK/logs/" 2>/dev/null || true
(cd "$PACK" && find . -type f ! -name MD5SUMS -print0 | sort -z | xargs -0 md5sum > MD5SUMS)
tar czf "$PACK.tar.gz" -C "$(dirname "$PACK")" "$(basename "$PACK")"
md5sum "$PACK.tar.gz"
ls -lh "$PACK.tar.gz"
echo "end: $(date)"
