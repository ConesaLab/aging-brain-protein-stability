#!/bin/bash
#SBATCH --job-name=p03_cds
#SBATCH --partition=global
#SBATCH --qos=short
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=0-15%8
#SBATCH -o /storage/gge/Igor/per_read/logs/p03_cds_%A_%a.out
#SBATCH -e /storage/gge/Igor/per_read/logs/p03_cds_%A_%a.err
# Per-read CDS with TD2. Run after p02: sbatch --dependency=afterok:<p02 jobid> p03_per_read_cds.sbatch
#
# NO 5' COLLAPSING. That is the whole point of this stage, and it is a settled decision
# rather than a default:
#
#   * Runtime was the original argument for collapsing first, and u02 killed it. TD2 costs
#     1.41 ms/read at the margin (measured at 10k/50k/200k), so a 1.3M-read library is about
#     30 min of Predict. Collapsing to save that is not worth any loss of resolution.
#   * The 5' end cannot be collapsed safely anyway. u01 puts the mouse median 5'UTR at
#     150 nt at transcript level, and 35.4% of transcripts have a 5'UTR shorter than 100 nt,
#     so TAMA's symmetric default (-a 100 -z 100) would merge across the start codon in
#     roughly a third of transcripts. Matching 5' risk to the 3' risk needs -a 25-30, which
#     is not collapsing.
#   * The ends are asymmetric: shortening a 3'UTR does not move the stop codon, so 3'
#     variation is far less consequential than 5' variation.
#
# So the 5' end is left alone and 5'-end support is treated as a FEATURE (how many reads
# share an end) rather than as a merge, which is what p05 aggregates.
#
# -S is required: the p02 FASTA is already oriented to the transcript strand, so TD2 must
# not go looking on the reverse strand. Feeding it unoriented reads and dropping -S would
# double the search space and let it pick ORFs off the antisense strand.
set -euo pipefail

module load anaconda/anaconda3_2026
conda activate sqanti3

# Force the env's libstdc++ ahead of the OpenHPC gcc module's older one, else TD2.Predict
# dies on `ImportError: GLIBCXX_3.4.29 not found` when pandas loads. Same fix as e06/u02.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

ROOT=/storage/gge/Igor/encode4_brain
CH=/storage/gge/Igor/per_read/chains
OUT=/storage/gge/Igor/per_read/cds
PSAURON=0.5

SAMPLE=$(awk -F'\t' -v n=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==n{print $1}' "$ROOT/samples.tsv")
[[ -n "$SAMPLE" ]] || { echo "no sample at array index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

FA="$CH/${SAMPLE}.oriented.fasta"
[[ -s "$FA" ]] || { echo "missing oriented FASTA for $SAMPLE — run p02 first" >&2; exit 1; }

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

# The oriented FASTA is ~3 GB per sample and is fully reproducible from the BAM via p02.
# The ORF table is what p04 consumes, so the FASTA goes once it has been parsed.
rm -f "$FA"
