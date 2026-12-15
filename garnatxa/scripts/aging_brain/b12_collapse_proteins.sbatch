#!/bin/bash
#SBATCH --job-name=b12_collapse
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH -o /storage/gge/Igor/per_read_alejandro/logs/b12_collapse_%j.out
#SBATCH -e /storage/gge/Igor/per_read_alejandro/logs/b12_collapse_%j.err
# p12 on Alejandro's 9 brain samples: collapse per-read proteins by identical AA within gene.
# Same script and arguments as the ENCODE brain run; only paths and sample list differ.
# Submitted by b_submit_p12_p20.sh (b12 -> b13 -> b14 -> b20).
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate thesis

ROOT=/storage/gge/Igor/per_read_alejandro
OUT=$ROOT/protein
mkdir -p "$OUT"

mapfile -t SAMPLES < <(awk -F'\t' 'NR>1 && $1!=""{print $1}' "$ROOT/samples.tsv")
[[ ${#SAMPLES[@]} -eq 9 ]] || { echo "expected 9 samples in samples.tsv, got ${#SAMPLES[@]}" >&2; exit 1; }

# Preflight: every input p12 and p13 read must exist (b04 deleted only the oriented FASTA)
for S in "${SAMPLES[@]}"; do
  for F in "$ROOT/chains/$S.chains.tsv.gz" "$ROOT/cds/$S.orfs.tsv.gz" \
           "$ROOT/cds/$S/$S.oriented.fasta.TD2.pep" "$ROOT/cds/$S/$S.oriented.fasta.TD2.cds"; do
    [[ -s "$F" ]] || { echo "missing input: $F" >&2; exit 1; }
  done
done
echo "preflight OK: ${SAMPLES[*]}"

echo "=== b12 (p12): collapse proteins across ${#SAMPLES[@]} samples ==="
echo "start: $(date)"; T0=$SECONDS

python /home/iheslenj/scripts/aging_brain/p12_collapse_proteins.py \
  --chains-dir "$ROOT/chains" \
  --cds-dir    "$ROOT/cds" \
  --out-dir    "$OUT" \
  --samples    "${SAMPLES[@]}"

echo "elapsed: $((SECONDS - T0))s"; echo "end: $(date)"
