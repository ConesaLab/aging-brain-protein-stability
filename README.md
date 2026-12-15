# Structural stability of novel protein isoforms in the aging mouse brain

Code of the master's thesis (TFM) of Igor Heslenji, ConesaLab, i2SysBio (Universitat de València / CSIC),
2026, co-supervised at UP FAMNIT (University of Primorska).

**Question.** Does transcript divergence produce structurally stable proteins, and does this change with age?

**Approach in three parts.**

1. **Rule-based burden.** Per-read junction chains and ORFs from PacBio HiFi long reads; the per-sample share
   of reads with a premature stop, retained intron or no ORF, tested against age. Result: no consistent age
   effect (pooled model, bounded to under ~0.5 percentage points).
2. **Structural stability.** Novel protein isoforms (SQANTI-Protein categories IPM / NPE / NPC) are folded with
   AlphaFold3 and compared with the reference protein (FPM) of the same transcript (ΔpLDDT, ΔpTM, disorder).
   High pLDDT does not prove that a protein exists in vivo, and many real proteins are intrinsically
   disordered, so AlphaFold metrics are always read relative to the reference protein, never against
   absolute thresholds.
3. **Classifier.** A gradient-boosted classifier trained on the folded pairs predicts destabilisation
   (ΔpLDDT ≤ −10) from cheap features, validated on a held-out external cohort, and is used to recompute
   the per-sample burden against age.

**Data.** ENCODE4 PacBio HiFi mouse brain (strain B6CASTF1/J; cortex and hippocampus, 4 young / 4 old each),
ENCODE4 gastrocnemius and heart (rule-based burden only), and the i2SysBio Iso-Seq brain cohort (9 samples;
external test set). Reference GRCm39 + GENCODE vM36.

## Repository layout

The code ran on two SLURM clusters with no connection between them, and the layout mirrors where each
script lived, so every path in a script can be traced back to its cluster.

```
garnatxa/scripts/aging_brain/   per-read pipeline on Garnatxa (i2SysBio cluster): reads -> ORFs -> protein categories
drago/af3/                      AlphaFold3 pipeline on Drago (CSIC cluster): fold sets, MSA, GPU inference, merge
drago/analysis/                 paired analysis, artifact checks, no-ORF analysis, classifier, figures
DATA_LOCATIONS.md               where inputs and results live on both clusters
```

Files and folders named `alejandro_*`, `ale_*`, `ale_ext`, `ale_app` or `b*` (b01–b23c) belong to the
i2SysBio Iso-Seq brain cohort. `act3_*` and `m*` scripts are the classifier; `t3*` the paired AlphaFold
analysis; `w1`/`w2`/`w3` the three fold waves.

Scripts are kept as they ran; only a few comments were reworded for publication. **Paths are hard-coded** to the original home directories
(`/home/iheslenj`, `/storage/gge/Igor` on Garnatxa; `/lustre/home/i2sysbio/iheslenji` on Drago); change them
before rerunning. Scripts written on Drago but run on Garnatxa (b12–b20, p23–p25) are under `garnatxa/`.

**What is not here.** The repository holds the code behind the thesis results only. Left out: exploratory
work that no result depends on (a public ONT aged-brain dataset, GSE233836, dropped because read length is
fully confounded with age; IsoQuant / FLAIR / SQANTI3 transcript-level comparisons; UTR and TransDecoder2
profiling), a withdrawn AlphaFold Server pilot, an earlier read-level classifier used only as a methods check,
superseded versions of scripts, synthetic-data tests, arrival and consistency checks, compute-sizing runs, the
independent recomputes of the code audit, and backup jobs.

## Pipeline, in run order

### 0. Setup and alignment (Garnatxa, `garnatxa/scripts/aging_brain/`)

| Scripts | Step |
|---|---|
| 00_envs.sh | conda environments (`sqanti3`, `lrtools`) |
| 02_ref.sh | GRCm39 primary assembly + GENCODE vM36 annotation |
| e00–e03 | ENCODE4 brain: sample sheet from the ENCODE API, read staging, minimap2 splice index (also used by a02 / b02), read QC (NanoPlot N50, read into the covariates by p00), alignment to the sorted BAMs read by p02 |

### 1. Per-read pipeline (Garnatxa, `garnatxa/scripts/aging_brain/`)

| Scripts | Step |
|---|---|
| p00–p01 | covariates (N50, mapped reads), reference index |
| p02 | junction chain per read (minimap2 alignment; match to GENCODE on the chain only, no end requirement) |
| p03 | TransDecoder2 ORF per read, on the raw read sequence (ORF ≥ 90 aa that passes PSAURON ≥ 0.5) |
| p04–p05, p10 | per-read features and rule-based burden (premature stop, retained intron, no ORF); length-matched burden |
| p11, p11a | pooled age model (age × tissue, cluster-robust SEs by harvest group); sample metadata |
| p12 | collapse identical protein sequences within a gene |
| p13 | CDS GTF per protein |
| p14 | SQANTI-Protein classification (reimplementation of LRP2 `04_sqanti3_protein.py` + `04_protein_classification.R`) |
| p19 | protein summary; read-support filter (the frozen ≥ 2-read set read by p20) |
| p20, p20b | collapse to CDS structures, genome-clean check, origin of read indels (PacBio error vs CAST allele) |
| `length_matched_burden.py` | burden after matching read-length distributions within each tissue (called by p10 / a10) |
| a00–a10 | same per-read steps and burden for ENCODE4 gastrocnemius + heart; a07 writes the per-sample burden |
| b01–b06 | same per-read steps for the i2SysBio cohort; b06 also calls the earlier read-level classifier (a08, a09, p08), which is not included: only its covariate and burden steps (a07, p05) feed the results |
| b12–b20 | p12–p20 for the i2SysBio cohort (as run; b12 with 128 GB) |
| p23 | SQANTI3 QC of one read per CDS structure (the cross-tab is on Drago, `analysis/t4_sqanti3/`) |
| p24, p24b, p24c, p25 | no-ORF counts and genome-sequence ORF calls, as run on Garnatxa (written on Drago) |

### 2. Artifact clean-up and fold set (Drago)

| Scripts | Step |
|---|---|
| `analysis/t2_gene_category/p22*` | gene × category membership |
| `analysis/t4_sqanti3/p23*` | SQANTI3 QC of one read per structure (run on Garnatxa) and cross-tab with the protein categories |
| `analysis/p23c_ipm_reads/` | IPM truncations caused by read frame breaks; 5'-fragment check |
| `analysis/b23c_alejandro_ipm/` | the same IPM clean-up for the i2SysBio cohort (also reproduces the brain lists) |
| `af3/scripts/d05_make_w1.py`, `d08`, `d10` | fold set (50,563 structures) and the three fold waves |

### 3. AlphaFold3 at scale (Drago, `drago/af3/`)

| Scripts | Step |
|---|---|
| b2* | MSA route benchmark (MMseqs2 + AlphaFold3 template search vs stock jackhmmer); `b2a` builds the MMseqs2 databases and `b2_merge_mmseqs_msa.py` is reused by d05a |
| d05a–d05d | MSA per chunk (MMseqs2), template search, verification against the manifest, drop lists |
| d06–d06e | GPU inference tasks by length bucket, inference driver, verify + merge per wave |
| d07, d07b, d11, d11b | external-cohort fold sets (held-out test pairs; reference partners) and their merge |
| d01, d03 | output parser (pLDDT, pTM, disorder fraction, per-residue pLDDT); inference driver |

### 4. Paired structural analysis (`drago/analysis/t3_paired_w12/`)

`t3_paired_w12.py` builds the novel-vs-reference pairs and tests ΔpLDDT, ΔpTM and disorder over genes (gene-mean
signed-rank, gene-cluster bootstrap, mixed model with a gene random effect). `t3b_*` repeats the comparison on
the reference region the novel protein keeps and on identical aligned residues only. `t3c_ipm_strict.py`
splits IPM into strict truncations and those with a novel splice or C-terminus.

### 5. Reads without an ORF (`garnatxa/…/p24*`, `p25*`; `drago/analysis/p25_noorf_genome/`)

p24 counts no-ORF reads by junction chain; p24b splits them by gene biotype; p24c explains no-ORF reads of
full-splice-match chains (small annotated proteins, ORFs removed by PSAURON, read frame breaks). p25 calls
ORFs on the genome sequence of each junction chain (run on Garnatxa) to separate read error from genuine
no-ORF chains; p25b (Drago) rescues chains that contain a complete annotated CDS (selenoproteins, PSAURON misses).

### 6. Classifier (`drago/analysis/act3_features/`, `act3_model/`)

| Scripts | Step |
|---|---|
| m00–m04 | feature table: rows, low-complexity (SEG), Pfam, homology groups (MMseqs2 clusters), alignment to the reference partner |
| m05 | ESM-2 embeddings and log-probabilities |
| m10–m11 | dataset and nested homology-grouped cross-validation (logistic, gradient boosting, rule baselines, isotonic calibration) |
| m12–m13 | burden gate (predicted vs AlphaFold per-sample burden); arithmetic baseline |
| m14–m16 | ESM-2 ablation, pre-set adoption rule, frozen final model |
| m17–m19 | external-cohort features, one-time held-out evaluation, application to the external cohort with the age contrast |
| m20–m22 | secondary model for unpaired proteins (absolute well-folded label) |
| m23 | audit fixes (single-model AUPRC, animal-level age tests) |

### 7. Figures

`analysis/figs_thesis/scripts/` (f02–f04) and `act3_model/scripts/f01_figs_ana.py` draw the thesis figures
from existing outputs and assert every reported number; `figs_thesis/scripts/f_all_2026-12-14.sbatch` runs
them all.

## Software

- **Garnatxa:** conda envs `sqanti3` (SQANTI3 v6.0.1, TransDecoder2 + PSAURON) and `thesis` (pandas, numpy,
  scipy, statsmodels, matplotlib, xgboost); `lrtools` (minimap2, samtools, NanoPlot; 00_envs.sh). On login nodes set
  `LD_LIBRARY_PATH=$CONDA_PREFIX/lib`.
- **Drago:** environment modules, loaded one per line:
  - AlphaFold3: `rama0.4 GCC/13.3.0 OpenMPI/5.0.3 AlphaFold3/3.0.1 HMMER/3.4`; MMseqs2 static binary in `~/tools/mmseqs/` (version 8cc5ce367b5638c4306c2d7cfc652dd099a4643f), databases built from the AlphaFold3 FASTA files by `b2a_mmseqs_createdb.sbatch`.
  - analysis and figures: `rama0.4`, `GCC/13.2.0`, `statsmodels/0.14.1`, `matplotlib/3.8.2`.
  - classifier: as above plus `scikit-learn/1.4.0` (a single combined `module load` line leaves sklearn unimportable).
  - ESM-2: `rama0.3`, `GCC/10.3.0`, `OpenMPI/4.1.1`, `ESM-2/2.0.0` (model `esm2_t33_650M_UR50D`).

## Decisions fixed before results were seen

- Thesis population: proteins supported by ≥ 2 reads; only genome-clean CDS structures that start with Met
  and end with a stop; read-error IPM truncations and 5' fragments removed.
- Pairing: each novel structure is compared with the reference protein of its own best reference transcript.
- Label: destabilised = ΔpLDDT(novel − reference) ≤ −10; sensitivity −5 / −15 / ΔpTM ≤ −0.1.
- Cross-validation grouped by homology (MMseqs2 clusters of the reference partners, 30% identity / 80%
  coverage; all structures of a gene in one fold); class weights, no resampling.
- The external cohort was opened once, after the model was frozen.
- An age effect counts only if its sign agrees in the hippocampus and in the external cohort.

## Cluster acknowledgement

The computational resources used in this work were provided by the Drago high-performance computing cluster,
operated by the Scientific Computing Area of SGAI-CSIC.
