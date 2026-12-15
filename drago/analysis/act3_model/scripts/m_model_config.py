"""Act 3 model v1: shared config (approved 2026-11-02, ~/docs/act3_model_v1_proposal_2026-11-02.md).

Feature groups are the design-matrix allowlist. check_columns() is the leakage guard: it stops if any column that
could carry the novel structure's own AF3 output, MSA/template information, age/sample/batch, or identity reaches X.
"""
import re
from pathlib import Path

HOME = Path.home()
BASE = HOME / "analysis/act3_model"
FEATURES_TSV = HOME / "analysis/act3_features/brain/features.tsv.gz"
GROUPS_TSV = HOME / "analysis/act3_features/brain/groups.tsv"
PAIRS_TSV = HOME / "analysis/t3_paired_w12/out/pairs_region.tsv"
IPM_DIAG = HOME / "analysis/act3_features/diag/ipm_check_rows.tsv"
INPUTS = HOME / "af3/inputs"
COLLAPSED = HOME / "analysis/p23c_ipm_reads/data/collapsed_proteins.tsv.gz"

LABEL = "destab10"
SENS_LABELS = ["destab5", "destab15", "flip", "destab_ptm"]
CONT_TARGET = "d_plddt"

COMP = ["hyd", "chg", "netq", "P", "G", "C", "kd", "topidp"]
GROUPS = {
    "category": ["cat_NPE", "cat_NPC", "st_novel_nterm", "st_novel_splice", "st_combo_splice", "st_novel_cterm",
                 "st_combo_nterm", "st_ntrunc"],
    "size": ["log_aa_len", "log_partner_len", "n_cds_exons"],
    "relation": ["frac_kept", "frac_aligned", "ident_aligned", "nterm_lost", "cterm_lost", "nterm_novel",
                 "cterm_novel", "int_del", "int_ins", "novel_aa", "novel_run_max", "lost_len"],
    "composition": [f"all_{c}" for c in COMP] + [f"nov_{c}" for c in COMP] + [f"lost_{c}" for c in COMP],
    "low_complexity": ["seg_frac", "nov_seg_frac"],
    "domains": ["n_pfam", "partner_n_pfam", "dom_intact", "dom_cut", "dom_lost", "frac_dom_res_kept"],
    "support": ["log_reads", "frac_samples", "reads_pct"],
    "partner_af": ["p_mean_plddt", "p_ptm", "p_disorder_frac", "p_kept_plddt", "p_lost_plddt"],
}
TWO_FEATURE = ["frac_kept", "p_mean_plddt"]

# ESM ablation (approved 2026-11-10, ~/docs/act3_esm_ablation_proposal_2026-11-09.md). Feature set chosen by the
# environment variable ACT3_FEATURE_SET so joblib workers see the same lists; unset = v1 (unchanged).
ESM_FEATURES = (["esm_logp_nov", "esm_logp_par", "esm_logp_diff", "esm_logp_new", "esm_logp_par_kept",
                 "esm_logp_par_lost", "esm_cos_np", "esm_cos_new_par"] + [f"esm_pc{k:02d}" for k in range(1, 17)])
V1_GROUPS = dict(GROUPS)
FEATURE_SET = __import__("os").environ.get("ACT3_FEATURE_SET", "v1")
if FEATURE_SET == "v1":
    pass
elif FEATURE_SET == "v1_esm":
    GROUPS = {**V1_GROUPS, "esm": ESM_FEATURES}
elif FEATURE_SET == "core_esm":
    GROUPS = {k: V1_GROUPS[k] for k in ("category", "size")} | {"esm": ESM_FEATURES}
else:
    raise SystemExit(f"unknown ACT3_FEATURE_SET {FEATURE_SET}")
ALL_FEATURES = [c for g in GROUPS.values() for c in g]          # m3 / m4 design matrix
# baselines (m1, m2) always use their own columns, so X carries them even when the model set does not
X_COLUMNS = ALL_FEATURES + [c for c in TWO_FEATURE + V1_GROUPS["category"] if c not in ALL_FEATURES]
APPROVED = {c for g in V1_GROUPS.values() for c in g} | set(ESM_FEATURES)

# columns that must never reach the design matrix (novel's own AF3 output, MSA/templates, batch, identity, labels)
FORBIDDEN = re.compile(
    r"^(mean_plddt|ptm|disorder_frac|well_folded|wf|p_wf|p_well_folded|n_novel_res|n_matched)$"
    r"|^(d_|q_)|msa|templ|wave|age|tissue|sample|n50|batch|gene|group|cluster|struct|row_id|partner_id|key"
    r"|destab|flip|improved|single_seq|label",
    re.I)
ALLOWED_EXCEPTIONS = {"frac_samples"}   # pooled over all samples and both ages (design: support feature)


def check_columns(cols):
    bad = [c for c in cols if c not in ALLOWED_EXCEPTIONS and FORBIDDEN.search(c)]
    if bad:
        raise SystemExit(f"LEAKAGE GUARD: forbidden columns in the design matrix: {bad}")
    unknown = [c for c in cols if c not in APPROVED]
    if unknown:
        raise SystemExit(f"LEAKAGE GUARD: columns outside the approved feature list: {unknown}")
