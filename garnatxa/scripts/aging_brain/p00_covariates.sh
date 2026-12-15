#!/bin/bash
# The frozen per-sample covariate table.
#
# Read length has now manufactured a spurious age signal in four separate analyses
# (aging-brain stage-05 novel-isoform rate, e07 cortex non-productive rate, the compare4
# NNC counts, and the u03 5'-end accuracy age comparison, where the effect REVERSED sign
# between cortex and hippocampus). The recurring failure mode is that each analysis
# recomputed read length its own way, so "adjusted for N50" meant something slightly
# different every time and the adjustments were not comparable across analyses.
#
# This writes N50 once, from the e02 NanoPlot run, and every downstream script joins
# against this file rather than deriving read length itself. If N50 needs to change, it
# changes here and nowhere else.
#
# Cheap enough for a login node: NanoStats is already computed, and mapped-read counts
# come from the BAM index rather than a pass over the alignments.
set -euo pipefail

ROOT=/storage/gge/Igor/encode4_brain
OUT=/storage/gge/Igor/per_read
mkdir -p "$OUT"
COV="$OUT/covariates.tsv"

module load anaconda/anaconda3_2026
conda activate sqanti3

# NanoStats prints thousands separators ("1,329,429.0"); strip commas and the .0 before use.
nstat () {  # nstat <file> <field label>
  grep -m1 "^$2:" "$1" | cut -d: -f2 | tr -d ' ,' | cut -d. -f1
}

printf 'sample_id\ttissue\tage_group\tsex\tbiosample\tn_reads\tn_mapped\tpct_mapped\tmedian_len\tmean_len\tn50\ttotal_bases\n' > "$COV"

# Skip the samples.tsv header; keep its row order so the covariate table and the array
# indices in p02/p03 refer to the same sample for the same index.
tail -n +2 "$ROOT/samples.tsv" | while IFS=$'\t' read -r sample encff tissue age sex biosample lib fq; do
  [[ -n "$sample" ]] || continue
  NS="$ROOT/qc/$sample/${sample}_NanoStats.txt"
  BAM="$ROOT/align/${sample}.sorted.bam"
  [[ -s "$NS"  ]] || { echo "missing NanoStats for $sample" >&2; exit 1; }
  [[ -s "$BAM" ]] || { echo "missing BAM for $sample" >&2; exit 1; }

  NREADS=$(nstat "$NS" "Number of reads")
  MEDLEN=$(nstat "$NS" "Median read length")
  MEANLEN=$(nstat "$NS" "Mean read length")
  N50=$(nstat "$NS" "Read length N50")
  TOTBP=$(nstat "$NS" "Total bases")

  # idxstats col3 = mapped reads, summed over references. This counts alignment records,
  # so it includes secondary/supplementary; used only as a mapping-rate sanity check, never
  # as a denominator. Per-read denominators come from the p02 chain tables, which are
  # restricted to primary alignments.
  MAPPED=$(samtools idxstats "$BAM" | awk '{m+=$3} END{print m}')
  PCT=$(awk -v m="$MAPPED" -v n="$NREADS" 'BEGIN{printf "%.1f", (n>0)?100*m/n:0}')

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$sample" "$tissue" "$age" "$sex" "$biosample" \
    "$NREADS" "$MAPPED" "$PCT" "$MEDLEN" "$MEANLEN" "$N50" "$TOTBP" >> "$COV"
done

echo "=== frozen covariates -> $COV ==="
column -t "$COV"

# The confound this table exists to make visible. If N50 separates the age groups within a
# tissue, an uncorrected age effect on any read-length-sensitive metric is not interpretable.
echo
echo "=== N50 by tissue x age (the confound, stated up front) ==="
awk -F'\t' 'NR>1 {k=$2" "$3; n[k]++; s[k]+=$11; if(mn[k]==""||$11<mn[k])mn[k]=$11; if($11>mx[k])mx[k]=$11}
END{
  printf "%-14s %4s %10s %10s %10s\n","tissue/age","n","mean_n50","min","max"
  for (k in n) printf "%-14s %4d %10.0f %10d %10d\n", k, n[k], s[k]/n[k], mn[k], mx[k]
}' "$COV" | sort
