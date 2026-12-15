"""Act 3 secondary model (W3): shared config. Design approved 2026-10-21 (act3_classifier_design_2026-10-15.md,
decision 4: unpaired novel + "other", absolute label, sensitivity analysis only); built 2026-11-09 (Igor asked).

Rows: W3 = fold set minus W1/W2 = unpaired IPM/NPE/NPC + "other" (17,972). Single-sequence folds (msa_depth <= 1)
excluded from the primary run (as T3 / v1), included in the sensitivity run (--include_single_seq).
Label: notwf = NOT (mean pLDDT >= 70 and pTM >= 0.5) (thesis "well-folded" definition; d06e well_folded). Positive = burden side.
Features: only those defined without an FPM partner (no relation / partner_af / nov_ / lost_ / partner domains), no ESM
(ESM decision pending, 2026-11-10). Bar (pre-specified 2026-11-09, before results): logistic on
whole-protein TOP-IDP disorder propensity + log length.
"""
import re
from pathlib import Path

from m_model_config import COLLAPSED, FEATURES_TSV, GROUPS_TSV, INPUTS  # noqa: F401  (same inputs as v1)

HOME = Path.home()
BASE = HOME / "analysis/act3_model"
W3_RESULTS = HOME / "af3/results/w3/w1_af3.tsv"     # d06e keeps the w1_ file names
W12_RESULTS = [HOME / "af3/results/w1_af3.tsv", HOME / "af3/results/w2/w1_af3.tsv"]

LABEL = "notwf"
SENS_LABELS = ["notwf_plddt70", "notwf_plddt50", "notwf_ptm05"]
CONT_TARGET = "mean_plddt"

COMP = ["hyd", "chg", "netq", "P", "G", "C", "kd", "topidp"]
GROUPS = {
    "category": ["cat_IPM", "cat_NPE", "cat_NPC", "st_novel_nterm", "st_novel_splice", "st_combo_splice",
                 "st_novel_cterm", "st_combo_nterm", "st_ntrunc"],
    "size": ["log_aa_len", "n_cds_exons"],
    "composition": [f"all_{c}" for c in COMP],
    "low_complexity": ["seg_frac"],
    "domains": ["n_pfam"],
    "support": ["log_reads", "frac_samples", "reads_pct"],
}
ALL_FEATURES = [c for g in GROUPS.values() for c in g]
TWO_FEATURE = ["all_topidp", "log_aa_len"]

FORBIDDEN = re.compile(
    r"^(mean_plddt|ptm|disorder_frac|well_folded|wf|p_wf|p_well_folded|n_novel_res|n_matched|notwf.*)$"
    r"|^(d_|q_|p_)|partner|msa|templ|wave|age|tissue|sample|n50|batch|gene|group|cluster|struct|row_id|key"
    r"|destab|flip|improved|single_seq|label|ranking|disorder",
    re.I)
ALLOWED_EXCEPTIONS = {"frac_samples"}   # pooled over all samples and both ages (as v1)


def check_columns(cols):
    bad = [c for c in cols if c not in ALLOWED_EXCEPTIONS and FORBIDDEN.search(c)]
    if bad:
        raise SystemExit(f"LEAKAGE GUARD: forbidden columns in the design matrix: {bad}")
    unknown = [c for c in cols if c not in ALL_FEATURES]
    if unknown:
        raise SystemExit(f"LEAKAGE GUARD: columns outside the approved feature list: {unknown}")
