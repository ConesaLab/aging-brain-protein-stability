#!/bin/bash
#SBATCH -p generic
#SBATCH -J m02_pfam
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/act3_features/logs/m02_pfam_%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/act3_features/logs/m02_pfam_%x_%j.err
# m02: Pfam-A 38.2 domains (hmmscan --cut_ga, domtblout) for every sequence of <dataset>; 48 shards x 1 CPU.
# Pfam-A.hmm is unpacked + hmmpressed on first use (~/ref/pfam). Completeness: one 'Query:' per input sequence.
# usage: sbatch --export=ALL,DATASET=<brain|ale_ext> m02_pfam.sbatch
set -euo pipefail
module purge
module load rama0.4 GCC/13.3.0 OpenMPI/5.0.3 HMMER/3.4
P=/lustre/home/i2sysbio/iheslenji/ref/pfam
D=/lustre/home/i2sysbio/iheslenji/analysis/act3_features/$DATASET
W=${TMPDIR:-/tmp}/m02_$SLURM_JOB_ID
trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
if [ ! -s "$P/Pfam-A.hmm.h3m" ]; then
  (cd "$P" && md5sum -c MD5SUMS && gunzip -c Pfam-A.hmm.gz > Pfam-A.hmm && hmmpress Pfam-A.hmm > hmmpress.log)
fi
NS=$SLURM_CPUS_PER_TASK
awk -v ns="$NS" -v w="$W" '/^>/{i++} {print > (w "/s" (i % ns) ".fa")}' "$D/seqs.fasta"
s=$SECONDS
for f in "$W"/s*.fa; do
  b=${f%.fa}
  hmmscan --cut_ga --noali --cpu 1 --domtblout "$b.dom" -o "$b.out" "$P/Pfam-A.hmm" "$f" &
done
wait
echo "hmmscan seconds $(( SECONDS - s ))"
n=$(grep -c '>' "$D/seqs.fasta"); q=$(cat "$W"/s*.out | grep -c '^Query:')
echo "sequences $n, hmmscan queries $q"
[ "$n" -eq "$q" ]
cat "$W"/s*.dom | grep -v '^#' > "$D/pfam_domtbl.txt"
echo "domain lines $(wc -l < "$D/pfam_domtbl.txt")"
