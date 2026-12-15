#!/bin/bash
#SBATCH -p express
#SBATCH -N 1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH -J mm_createdb
#SBATCH -o /lustre/home/i2sysbio/iheslenji/af3/logs/b2a_createdb_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/af3/logs/b2a_createdb_%j.err
# B2 prep: MMseqs2 DBs of the three AF3 databases that feed the unpaired MSA.
# UniProt is skipped: AF3 uses it only for the paired MSA, which monomers ignore.
set -euo pipefail
MM=/lustre/home/i2sysbio/iheslenji/tools/mmseqs/bin/mmseqs
SRC=/lustre/databases/alphafold3
OUT=/lustre/home/i2sysbio/iheslenji/af3/mmseqs_db
$MM version
declare -A DBS=(
  [uniref90]=$SRC/uniref90_2022_05.fa
  [mgnify]=$SRC/mgy_clusters_2022_05.fa
  [small_bfd]=$SRC/bfd-first_non_consensus_sequences.fasta
)
for name in "${!DBS[@]}"; do
  ( s=$SECONDS
    $MM createdb "${DBS[$name]}" "$OUT/$name" --dbtype 1 --compressed 0 > "$OUT/$name.createdb.log" 2>&1
    echo "$name done in $(( SECONDS - s )) s: $(wc -l < "$OUT/$name.index") sequences" ) &
done
wait
du -sh "$OUT"
