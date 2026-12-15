#!/bin/bash
#SBATCH -p memory
#SBATCH -N 1
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH -t 24:00:00
#SBATCH -J b2_mmseqs
#SBATCH -o /lustre/home/i2sysbio/iheslenji/af3/logs/b2c_mmseqs_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/af3/logs/b2c_mmseqs_%j.err
# B2 arm M (pre-declared settings, M1): MMseqs2 single search per DB, -s 7.5,
# E 1e-4 (as AF3's jackhmmer), no MSA filtering; per-DB a3m merged with AF3's own
# Msa code (caps 10k/5k/5k, order uniref90, small_bfd, mgnify, dedup); then AF3
# template search only (unpairedMsa set, pairedMsa "", templates unset).
set -euo pipefail

module purge
module load rama0.4 GCC/13.3.0 OpenMPI/5.0.3 AlphaFold3/3.0.1 HMMER/3.4
source "$AF3_VENV/bin/activate"

MM=/lustre/home/i2sysbio/iheslenji/tools/mmseqs/bin/mmseqs
DBS=/lustre/home/i2sysbio/iheslenji/af3/mmseqs_db
B2=/lustre/home/i2sysbio/iheslenji/af3/b2
SCRIPTS=/lustre/home/i2sysbio/iheslenji/af3/scripts
W=${TMPDIR:-/tmp}/b2c_$SLURM_JOB_ID
trap 'rm -rf "$W"' EXIT
mkdir -p "$W" "$B2/M_a3m" "$B2/M_timing"
T="$B2/M_timing/steps.tsv"; echo -e "step\tseconds" > "$T"

$MM version
$MM createdb "$B2/queries.fasta" "$W/q" > /dev/null
cp "$W/q.lookup" "$B2/M_a3m/queries.lookup"   # key -> struct_id

for db in uniref90 small_bfd mgnify; do
  s=$SECONDS
  $MM search "$W/q" "$DBS/$db" "$W/res_$db" "$W/tmp_$db" -s 7.5 -e 1e-4 \
      --max-seqs 10000 --num-iterations 1 -a 1 --split-memory-limit 300G \
      --threads $SLURM_CPUS_PER_TASK > "$B2/M_timing/search_$db.log" 2>&1
  echo -e "search_$db\t$(( SECONDS - s ))" >> "$T"
  s=$SECONDS
  $MM result2msa "$W/q" "$DBS/$db" "$W/res_$db" "$W/msa_$db" --msa-format-mode 5 \
      --filter-msa 0 --threads $SLURM_CPUS_PER_TASK > /dev/null
  mkdir -p "$B2/M_a3m/$db"
  $MM unpackdb "$W/msa_$db" "$B2/M_a3m/$db" --unpack-name-mode 0 --unpack-suffix .a3m > /dev/null
  echo -e "result2msa_$db\t$(( SECONDS - s ))" >> "$T"
  rm -rf "$W/tmp_$db"
done

# Merge into AF3 JSONs with unpairedMsa, then AF3 template search only.
s=$SECONDS
python "$SCRIPTS/b2_merge_mmseqs_msa.py" --queries "$B2/queries.fasta" \
    --a3m_dir "$B2/M_a3m" --out_dir "$B2/json_M"
echo -e "merge\t$(( SECONDS - s ))" >> "$T"

NSHARD=6
rm -rf "$B2/M_shards"; mkdir -p "$B2/M_shards" "$B2/M_msa" "$B2/M_logs"
i=0
for j in $(ls "$B2/json_M"/*.json | sort); do
  d="$B2/M_shards/s$(( i % NSHARD ))"; mkdir -p "$d"; ln -s "$j" "$d/"; i=$(( i + 1 ))
done
s=$SECONDS
for d in "$B2"/M_shards/s*; do
  python "$AF3_ROOT/src/run_alphafold.py" --input_dir="$d" --output_dir="$B2/M_msa" \
    --model_dir="$AF3_MODELS_DIR" --db_dir="$DB_DIR" --run_inference=false \
    > "$B2/M_logs/$(basename "$d").log" 2>&1 &
done
wait
echo -e "templates_all\t$(( SECONDS - s ))" >> "$T"
cat "$T"
echo "n_data_json $(ls "$B2"/M_msa/*/*_data.json | wc -l)"
