#!/bin/bash
#SBATCH -p memory
#SBATCH -N 1
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH -t 24:00:00
#SBATCH -J b2_jackRAM
#SBATCH -o /lustre/home/i2sysbio/iheslenji/af3/logs/b2b_jackRAM_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/af3/logs/b2b_jackRAM_%j.err
# B2 arm J: stock AF3 data pipeline (jackhmmer, AF3 settings) with the three
# unpaired-MSA databases copied to /dev/shm. UniProt points at a 1-sequence dummy:
# its hits only feed the paired MSA, which AF3 drops for single chains, so the
# model input is identical to stock AF3. Gives the reference MSAs + in-RAM timing.
set -euo pipefail

module purge
module load rama0.4 GCC/13.3.0 OpenMPI/5.0.3 AlphaFold3/3.0.1 HMMER/3.4
source "$AF3_VENV/bin/activate"

B2=/lustre/home/i2sysbio/iheslenji/af3/b2
SHM=/dev/shm/af3db_$SLURM_JOB_ID
NSHARD=4          # concurrent proteins
NCPU=4            # jackhmmer threads per DB search (3 real searches per protein)
trap 'rm -rf "$SHM"' EXIT
mkdir -p "$SHM" "$B2/J_msa" "$B2/J_logs"

echo "Node: $(hostname)  shm: $(df -h /dev/shm | tail -1)"
s=$SECONDS
for f in uniref90_2022_05.fa mgy_clusters_2022_05.fa bfd-first_non_consensus_sequences.fasta; do
  cp "$DB_DIR/$f" "$SHM/" &
done
wait
printf ">dummy\nMKV\n" > "$SHM/uniprot_dummy.fa"
echo "copy_to_shm_s $(( SECONDS - s ))"

# Shard inputs round-robin (sorted by name) into NSHARD dirs.
rm -rf "$B2/J_shards"; mkdir -p "$B2/J_shards"
i=0
for j in $(ls "$B2/json_J"/*.json | sort); do
  d="$B2/J_shards/s$(( i % NSHARD ))"; mkdir -p "$d"; ln -s "$j" "$d/"; i=$(( i + 1 ))
done

s=$SECONDS
for d in "$B2"/J_shards/s*; do
  python "$AF3_ROOT/src/run_alphafold.py" \
    --input_dir="$d" --output_dir="$B2/J_msa" --model_dir="$AF3_MODELS_DIR" \
    --db_dir="$DB_DIR" --run_inference=false --jackhmmer_n_cpu=$NCPU \
    --uniref90_database_path="$SHM/uniref90_2022_05.fa" \
    --mgnify_database_path="$SHM/mgy_clusters_2022_05.fa" \
    --small_bfd_database_path="$SHM/bfd-first_non_consensus_sequences.fasta" \
    --uniprot_cluster_annot_database_path="$SHM/uniprot_dummy.fa" \
    > "$B2/J_logs/$(basename "$d").log" 2>&1 &
done
wait
echo "msa_wall_s $(( SECONDS - s ))  n_data_json $(ls "$B2"/J_msa/*/*_data.json | wc -l)"
