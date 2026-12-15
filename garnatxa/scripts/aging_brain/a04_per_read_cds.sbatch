#!/bin/bash
#SBATCH --job-name=a04_cds
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=0-15%8
#SBATCH -o /storage/gge/Igor/per_read_apply/logs/a04_cds_%A_%a.out
#SBATCH -e /storage/gge/Igor/per_read_apply/logs/a04_cds_%A_%a.err
# Application-arm TD2 per-read CDS. Same logic as p03, pointed at per_read_apply/.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate sqanti3
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

ROOT=/storage/gge/Igor/per_read_apply
CH=$ROOT/chains
OUT=$ROOT/cds
PSAURON=0.5

SAMPLE=$(awk -F'\t' -v n=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==n{print $1}' "$ROOT/samples.tsv")
[[ -n "$SAMPLE" ]] || { echo "no sample at array index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

FA="$CH/${SAMPLE}.oriented.fasta"
[[ -s "$FA" ]] || { echo "missing oriented FASTA for $SAMPLE — run a03 first" >&2; exit 1; }

WD="$OUT/$SAMPLE"
rm -rf "$WD"; mkdir -p "$WD"
cd "$WD"

echo "=== $SAMPLE: $(grep -c '^>' "$FA") reads ==="
T0=$SECONDS
TD2.LongOrfs -t "$FA" -O "$WD" -S --threads "$SLURM_CPUS_PER_TASK" > longorfs.log 2>&1
T1=$SECONDS
TD2.Predict -t "$FA" -O "$WD" -P "$PSAURON" --retain-long-orfs-mode strict > predict.log 2>&1
T2=$SECONDS
echo "LongOrfs $((T1-T0))s | Predict $((T2-T1))s | total $((T2-T0))s"

PEP=$(find "$WD" -maxdepth 1 -name '*.TD2.pep' | head -1)
[[ -s "${PEP:-}" ]] || { echo "TD2 produced no peptide file for $SAMPLE" >&2; exit 1; }

python /home/iheslenj/scripts/aging_brain/p03_parse_orfs.py \
  --sample "$SAMPLE" --pep "$PEP" --out "$OUT/${SAMPLE}.orfs.tsv.gz"

rm -f "$FA"
