#!/bin/bash
#SBATCH -p express
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH -t 01:30:00
#SBATCH -J figs_1214
#SBATCH -o /lustre/home/i2sysbio/iheslenji/analysis/figs_thesis/logs/%x_%j.out
#SBATCH -e /lustre/home/i2sysbio/iheslenji/analysis/figs_thesis/logs/%x_%j.err
# 2026-12-14: "=" in every stat label (p = , n = , r(age, N50) = , Lin's CCC = , prevalence = , median = , AP = , prior = ).
# fig1-3 (f01), fig4-8 (f02), fig9 (f03, frozen model), fig10 (f04) into the 2026-12-14 folders; internal diagnostic PNGs
# redrawn from saved outputs (m11/m21 --figures_only, no CV); p22 rerun into a temp dir, tables must equal the old ones.
set -euo pipefail
module purge
module load rama0.4
module load GCC/13.2.0
module load scikit-learn/1.4.0
module load statsmodels/0.14.1
module load matplotlib/3.8.2
A=/lustre/home/i2sysbio/iheslenji/analysis
S=$A/act3_model/scripts
B=$A/act3_model
mkdir -p $B/figs_ana_2026-12-14 $A/figs_thesis/figs_2026-12-14
python3 $S/f01_figs_ana.py
python3 $A/figs_thesis/scripts/f02_figs_missing.py
python3 $A/figs_thesis/scripts/f03_pdp_frozen.py
python3 $A/figs_thesis/scripts/f04_act1_pooled.py --pooled /lustre/home/i2sysbio/iheslenji/pooled_model_41samples.tsv --out $A/figs_thesis/figs_2026-12-14
# internal: classifier CV diagnostics
python3 $S/m11_cv.py --figures_only --dataset $B/out/dataset.tsv.gz --outdir $B/out
for fs in v1 v1_esm core_esm; do
  ACT3_FEATURE_SET=$fs python3 $S/m11_cv.py --figures_only --dataset $B/out/dataset.tsv.gz --join $B/out_esm/esm_features.tsv.gz --outdir $B/out_abl/$fs
done
for O in out_w3 out_w3_ss; do python3 $S/m21_w3_cv.py --figures_only --outdir $B/$O; done
# internal: gene x category (p22), into a temp dir first
T=$A/t2_gene_category
TMP=$T/redraw_2026-12-14
rm -rf $TMP; mkdir -p $TMP
python3 $T/p22_gene_category_membership.py --out_dir $TMP
for f in $TMP/*; do
  b=$(basename $f)
  case $b in *.png|*.pdf) ;; *) if [ -f $T/$b ]; then cmp $f $T/$b && echo "p22 $b identical"; fi ;; esac
done
cp -p $TMP/*.png $TMP/*.pdf $T/
echo DONE
