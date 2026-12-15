#!/bin/bash
#SBATCH -p generic
#SBATCH -N 1
#SBATCH --cpus-per-task=48
#SBATCH -t 05:00:00
#SBATCH -J w1_tmpl
#SBATCH -o /lustre/home/i2sysbio/iheslenji/af3/logs/d05b_templates_%A_%a.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/af3/logs/d05b_templates_%A_%a.err
# W1 AF3 template search for one task of one chunk
# (usage: sbatch --array=0-7 d05b_templates.sbatch <chunk>; array index = task).
# Input w1/c<k>/json/<struct_id>.json (from d05a), output w1/data/<af3_name>/<af3_name>_data.json.
# Idempotent: structures with a complete data.json are skipped, so a rerun only redoes
# the missing ones. 6 shards x hmmsearch 8 threads = 48 cores (as in B2 / d04).
# The input JSON is deleted once its data.json is complete.
set -euo pipefail
C=$1
T=$SLURM_ARRAY_TASK_ID

module purge
module load rama0.4 GCC/13.3.0 OpenMPI/5.0.3 AlphaFold3/3.0.1 HMMER/3.4
source "$AF3_VENV/bin/activate"

R=${W1_DIR:-/lustre/home/i2sysbio/iheslenji/af3/w1}   # W1_DIR: smoke test only
J=$R/c$C/json
OUT=$R/data
LOGS=$R/c$C/logs/task_$T
W=${TMPDIR:-/tmp}/d05b_${SLURM_ARRAY_JOB_ID}_$T
trap 'rm -rf "$W"' EXIT
NSHARD=6
mkdir -p "$W" "$OUT" "$LOGS"

complete() { [ -s "$1" ] && [ "$(tail -c 1 "$1")" = "}" ]; }

# struct_id <tab> af3_name for this chunk + task
awk -F'\t' -v c="$C" -v t="$T" 'NR > 1 && $10 == c && $11 == t {print $1 "\t" $2}' \
    "$R/w1_manifest.tsv" > "$W/list.tsv"
N=$(wc -l < "$W/list.tsv")
[ "$N" -gt 0 ] || { echo "ERROR: empty task list" >&2; exit 1; }

i=0
while IFS=$'\t' read -r sid name; do
  complete "$OUT/$name/${name}_data.json" && continue
  [ -s "$J/$sid.json" ] || { echo "ERROR: missing input $sid" >&2; exit 1; }
  rm -rf "$OUT/$name" "$OUT/${name}"_20*      # partial earlier run (AF3 would timestamp a new dir)
  d="$W/s$(( i % NSHARD ))"; mkdir -p "$d"; ln -s "$J/$sid.json" "$d/"
  i=$(( i + 1 ))
done < "$W/list.tsv"
echo "Node: $(hostname) | chunk $C task $T | $N structures, $i to run | start $(date)"

s=$SECONDS
for d in "$W"/s*; do
  [ -d "$d" ] || continue
  python "$AF3_ROOT/src/run_alphafold.py" --input_dir="$d" --output_dir="$OUT" \
    --model_dir="$AF3_MODELS_DIR" --db_dir="$DB_DIR" --run_inference=false \
    > "$LOGS/$(basename "$d").log" 2>&1 &
done
wait
echo "templates seconds $(( SECONDS - s ))"

ok=0
while IFS=$'\t' read -r sid name; do
  if complete "$OUT/$name/${name}_data.json"; then
    ok=$(( ok + 1 )); rm -f "$J/$sid.json"
  else
    echo "MISSING $sid"
  fi
done < "$W/list.tsv"
echo "complete $ok of $N | end $(date)"
[ "$ok" -eq "$N" ]
