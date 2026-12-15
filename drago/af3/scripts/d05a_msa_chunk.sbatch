#!/bin/bash
#SBATCH -p memory
#SBATCH -N 1
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH -t 12:00:00
#SBATCH -J w1_msa
#SBATCH -o /lustre/home/i2sysbio/iheslenji/af3/logs/d05a_msa_chunk_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/af3/logs/d05a_msa_chunk_%j.err
# W1 production MSA, one chunk (usage: sbatch d05a_msa_chunk.sbatch <chunk 1-4>).
# MMseqs2 search (settings M1 = B2 arm M / d04, unchanged) over uniref90, small_bfd,
# mgnify -> per-DB a3m -> merged AF3 JSONs (unpairedMsa, pairedMsa "", no templates)
# in w1/c<k>/json/. The template search runs afterwards in d05b (generic partition).
# Per-DB a3m are deleted once every query has its JSON.
set -euo pipefail
C=$1

module purge
module load rama0.4 GCC/13.3.0 OpenMPI/5.0.3 AlphaFold3/3.0.1 HMMER/3.4
source "$AF3_VENV/bin/activate"

MM=/lustre/home/i2sysbio/iheslenji/tools/mmseqs/bin/mmseqs
DBS=/lustre/home/i2sysbio/iheslenji/af3/mmseqs_db
SCRIPTS=/lustre/home/i2sysbio/iheslenji/af3/scripts
D=${W1_DIR:-/lustre/home/i2sysbio/iheslenji/af3/w1}/c$C   # W1_DIR: other wave dirs (e.g. af3/ale_ext)
W=${TMPDIR:-/tmp}/d05a_$SLURM_JOB_ID
trap 'rm -rf "$W"' EXIT
mkdir -p "$W" "$D/a3m" "$D/logs"
T="$D/steps.tsv"; echo -e "step\tseconds" > "$T"
N=$(grep -c '>' "$D/queries.fasta")
echo "Node: $(hostname) | chunk $C | queries: $N | start $(date)"

$MM version
$MM createdb "$D/queries.fasta" "$W/q" > /dev/null
cp "$W/q.lookup" "$D/a3m/queries.lookup"   # key -> struct_id

for db in uniref90 small_bfd mgnify; do
  s=$SECONDS
  $MM search "$W/q" "$DBS/$db" "$W/res_$db" "$W/tmp_$db" -s 7.5 -e 1e-4 \
      --max-seqs 10000 --num-iterations 1 -a 1 --split-memory-limit 300G \
      --threads $SLURM_CPUS_PER_TASK > "$D/logs/search_$db.log" 2>&1
  echo -e "search_$db\t$(( SECONDS - s ))" >> "$T"
  s=$SECONDS
  $MM result2msa "$W/q" "$DBS/$db" "$W/res_$db" "$W/msa_$db" --msa-format-mode 5 \
      --filter-msa 0 --threads $SLURM_CPUS_PER_TASK > /dev/null
  mkdir -p "$D/a3m/$db"
  $MM unpackdb "$W/msa_$db" "$D/a3m/$db" --unpack-name-mode 0 --unpack-suffix .a3m > /dev/null
  echo -e "result2msa_$db\t$(( SECONDS - s ))" >> "$T"
  rm -rf "$W/tmp_$db" "$W/res_$db"* "$W/msa_$db"*
  echo "done $db $(date)"
done

s=$SECONDS
python "$SCRIPTS/b2_merge_mmseqs_msa.py" --queries "$D/queries.fasta" \
    --a3m_dir "$D/a3m" --out_dir "$D/json" --depth_tsv "$D/msa_depth.tsv"
echo -e "merge\t$(( SECONDS - s ))" >> "$T"

NJ=$(find "$D/json" -name '*.json' | wc -l)
echo "n_json $NJ of $N"
du -sb "$D/a3m" "$D/json" | tee "$D/sizes_bytes.tsv"
cat "$T"
if [ "$NJ" -ne "$N" ]; then
  echo "ERROR: JSON count mismatch, a3m kept" >&2
  exit 1
fi
rm -rf "$D/a3m"/{uniref90,small_bfd,mgnify}
echo "a3m deleted | end $(date)"
