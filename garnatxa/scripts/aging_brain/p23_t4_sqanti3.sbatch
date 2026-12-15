#!/bin/bash
# p23 (T4): SQANTI3 QC on the representative read of every >=2-read CDS structure
# (758,568 structures; 113,090 in the AF set), so SQANTI3 FSM can be cross-tabbed
# against category_cds (FPM) on Drago. Exon chains only; no ORF calling (--include_ORF off).
# Output shipped back: one tarball with classification.txt.gz + manifest.
#SBATCH -J p23_t4_sqanti3
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /storage/gge/Igor/per_read/t4_sqanti3/logs/%x.%j.out
#SBATCH -e /storage/gge/Igor/per_read/t4_sqanti3/logs/%x.%j.err
#SBATCH --partition=global
#SBATCH --qos=short
set -euo pipefail

# Same SQANTI3 v6.0.1, genome and annotation as 05_sqanti3.sbatch
AB=/storage/gge/Igor/aging_brain
SQ_DIR=$AB/SQANTI3
GENOME=$AB/ref/GRCm39.primary_assembly.genome.fa
REF_GTF=$AB/ref/gencode.vM36.primary_assembly.annotation.gtf

PR=/storage/gge/Igor/per_read
STRUCT=$PR/af_set_cds/structures.tsv
ISO_GTF=$PR/protein/isoforms.gtf
OUT=$PR/t4_sqanti3
mkdir -p "$OUT/logs" "$OUT/sqanti3"

module load anaconda/anaconda3_2026
conda activate sqanti3
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

for f in "$SQ_DIR/sqanti3_qc.py" "$GENOME" "$REF_GTF" "$STRUCT" "$ISO_GTF"; do
  [[ -s $f ]] || { echo "missing: $f" >&2; exit 1; }
done

# 1. rep_protein -> struct_id (+ in_af_set) from structures.tsv
awk -F'\t' 'NR==1{for(i=1;i<=NF;i++)c[$i]=i; next}
            {print $c["rep_protein"]"\t"$c["struct_id"]"\t"$c["in_af_set"]}' \
    "$STRUCT" > "$OUT/rep_to_struct.tsv"

# 2. transcript + exon lines of those proteins, transcript_id renamed to struct_id
awk -F'\t' -v OFS='\t' '
  NR==FNR{m[$1]=$2; next}
  $3=="exon" || $3=="transcript"{
    if(!match($9,/transcript_id "[^"]+"/)) next
    p=substr($9,RSTART+15,RLENGTH-16)
    if(!(p in m)) next
    sub(/transcript_id "[^"]+"/,"transcript_id \"" m[p] "\"",$9)
    print
  }' "$OUT/rep_to_struct.tsv" "$ISO_GTF" > "$OUT/structures_rep.gtf"

# manifest check: every structure must have exons
n_exp=$(wc -l < "$OUT/rep_to_struct.tsv")
n_got=$(grep -o 'transcript_id "[^"]*"' "$OUT/structures_rep.gtf" | sort -u | wc -l)
echo "structures expected $n_exp, in GTF $n_got"
[[ $n_exp -eq $n_got ]] || { echo "structure count mismatch" >&2; exit 1; }

# 3. SQANTI3 QC (same genome/annotation as 05; no ORFs, no report, no --tusco:
#    the 22 TUSCO genes are cross-tabbed on Drago from classification.txt).
#    --chunks parallelises classification; --cpus only affects the aligner (unused for GTF input).
python "$SQ_DIR/sqanti3_qc.py" --isoforms "$OUT/structures_rep.gtf" \
    --refGTF "$REF_GTF" --refFasta "$GENOME" \
    --dir "$OUT/sqanti3" --output t4 --cpus 10 --chunks 10 --report skip

CL=$OUT/sqanti3/t4_classification.txt
n_cl=$(($(wc -l < "$CL") - 1))
echo "classification rows $n_cl"
[[ $n_cl -eq $n_exp ]] || { echo "classification row count mismatch" >&2; exit 1; }

# 4. tarball for Drago
cd "$OUT"
gzip -c "$CL" > t4_classification.txt.gz
md5sum t4_classification.txt.gz rep_to_struct.tsv > MD5SUMS
tar -cf t4_sqanti3_results.tar t4_classification.txt.gz MD5SUMS
echo "done: $OUT/t4_sqanti3_results.tar"
