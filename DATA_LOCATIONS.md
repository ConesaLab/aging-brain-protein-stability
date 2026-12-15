# Where the data live

No data are stored in this repository. Inputs and results sit on two clusters. Drago has **no backup**:
copies of the Drago results were made off-cluster (see the end of this file).

## Garnatxa (i2SysBio), user `iheslenj`

Scripts: `/home/iheslenj/scripts/aging_brain/` (this repository's `garnatxa/` folder).
Data root: `/storage/gge/Igor/`.

| Path (under `/storage/gge/Igor/`) | Contents |
|---|---|
| `per_read/` | per-read pipeline output for the 16 ENCODE4 brain samples; `sample_metadata.tsv` (41 samples, harvest groups), `burden_per_sample.tsv`, `pooled_model_41samples.tsv` |
| `per_read/cds/` | TransDecoder2 output per sample (incl. `longest_orfs.pep`) |
| `per_read/protein/` | `protein_categories.tsv` (6.3M proteins), `isoforms.gtf` (CDS GTF), `collapsed_proteins.tsv.gz`, `protein_expression.tsv` (CPM per sample) |
| `per_read/summary/` | `filtered_proteins.fasta` (431,190 proteins with ≥ 2 reads), equivalence tables, read-support figures |
| `per_read/af_set_cds/` | `structures.tsv` (all CDS structures; filter `in_af_set`, label `category_cds`), `structures.fasta` (113,090), `protein_to_structure.tsv.gz`, indel-origin files |
| `per_read/af_set_431k_frozen/` | read-only copy of the 431K protein set + MD5SUMS |
| `per_read/noorf_*` | no-ORF analyses (chain count, biotype split, full-splice-match causes, genome ORF check) |
| `per_read_apply/` | gastrocnemius + heart arm (rule-based burden) |
| `per_read_alejandro/` | i2SysBio Iso-Seq brain cohort: alignments, chains, per-read CDS (276 GB in `cds/`), burden |
| `alejandro_protein_2026-10-15.tar.gz` | protein set of the i2SysBio cohort (p12–p20 rerun) |
| `preaudit_2026-09-23/` | backups of every file the 2026-09-23 audit overwrote |
| `per_read/af3_full/` | intended destination for AlphaFold3 results (space on Garnatxa is low; see below) |

## Drago (CSIC), user `iheslenji`, home `/lustre/home/i2sysbio/iheslenji`

| Path (under the home) | Contents |
|---|---|
| `af3/inputs/` | fold-set inputs copied from Garnatxa (`structures.tsv`, `structures.fasta`) |
| `af3/drops/` | structures removed from the fold set (IPM read-error truncations, 5' fragments) |
| `af3/w1/`, `w2/`, `w3/` | wave manifests, MSA depth tables, GPU logs, models (`gpu/`). The `*_data.json` MSA files were deleted after inference |
| `af3/results/` | merged AlphaFold3 metrics: `w1_af3.tsv` + `w1_per_residue.tsv.gz` (wave 1), `w2/`, `w3/` (same file names), `ale_ext_*` (held-out external pairs), `ale_partners_*` and `ale_partner_metrics.tsv` (external-cohort reference partners) |
| `alejandro_protein/` | i2SysBio cohort protein set, eligible set, drop lists |
| `analysis/` | one folder per analysis; each has `out*/` with `summary*.txt` next to its scripts |
| `analysis/act3_model/frozen/` | frozen classifier `act3_model_v1_esm.joblib` + MD5 |
| `analysis/act3_features/esm/` | ESM-2 embeddings |
| `analysis/act3_model/figs_ana_2026-12-14/`, `analysis/figs_thesis/figs_2026-12-14/` | current thesis figures 1–10 |

## Off-cluster copies

Backups of the Drago results (AlphaFold3 tables and models of all waves, analysis outputs, the frozen model)
were copied with MD5 checks to Igor Heslenji's laptop on 2026-10-28, 2026-11-09 and 2026-11-19.
