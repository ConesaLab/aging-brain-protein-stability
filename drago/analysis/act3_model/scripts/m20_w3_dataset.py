#!/usr/bin/env python3
"""m20: Act 3 secondary (W3) training table. Rows = W3 AF3 results (unpaired novel + other), features from
act3_features/brain (partner-free columns only, see m_w3_config), homology groups from m03.
Output: <outdir>/dataset.tsv.gz + summary_m10.txt (name kept so m21/m22 mirror m11/m12)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_w3_config import (ALL_FEATURES, BASE, CONT_TARGET, FEATURES_TSV, GROUPS, GROUPS_TSV, LABEL, SENS_LABELS,
                         W12_RESULTS, W3_RESULTS, check_columns)

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default=str(BASE / "out_w3"))
ap.add_argument("--include_single_seq", action="store_true", help="sensitivity: keep msa_depth <= 1 folds")
ap.add_argument("--extra_feature", default="", help="TEST ONLY: append a column to the feature list (must trip guard)")
a = ap.parse_args()
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


w = pd.read_csv(W3_RESULTS, sep="\t").set_index("struct_id")
say(f"W3 results rows {len(w):,}; by category {w.category.value_counts().to_dict()}")
if w.index.duplicated().any():
    sys.exit("duplicate struct_id in W3 results")
for p12 in W12_RESULTS:
    ids12 = set(pd.read_csv(p12, sep="\t", usecols=["struct_id"]).struct_id)
    if ids12 & set(w.index):
        sys.exit(f"W3 overlaps {p12}")
if w[["mean_plddt", "ptm", "msa_depth"]].isna().any().any():
    sys.exit("W3 rows with missing pLDDT / pTM / msa_depth")
wf = ((w.mean_plddt >= 70) & (w.ptm >= 0.5)).astype(int)
if not (wf == w.well_folded.astype(int)).all():
    sys.exit("well_folded (d06e) != (pLDDT >= 70 and pTM >= 0.5)")

f = pd.read_csv(FEATURES_TSV, sep="\t", low_memory=False).set_index("row_id")
missing = set(w.index) - set(f.index)
if missing:
    sys.exit(f"{len(missing)} W3 structures not in the feature table")
f = f.loc[w.index]
if (f.category.values != w.category.values).any():
    sys.exit("category differs between features and W3 results")
pr = f.paired.astype(str).isin(["True", "1"])
say(f"rows flagged paired in features: {int(pr.sum())} (by category {f[pr].category.value_counts().to_dict()}); "
    "their partner columns are not used")
g = pd.read_csv(GROUPS_TSV, sep="\t").set_index("row_id")["group"]

ss = w.msa_depth <= 1
say(f"single-sequence folds (msa_depth <= 1): {int(ss.sum()):,} {w[ss].category.value_counts().to_dict()}; "
    + ("KEPT (sensitivity run)" if a.include_single_seq else "excluded (primary)"))
if not a.include_single_seq:
    w, f = w[~ss], f[~ss]

d = pd.DataFrame(index=w.index)
d["category"] = w["category"]
d["gene_id"] = f["gene_id"]
d["group"] = g.reindex(d.index)
if d["group"].isna().any():
    sys.exit(f"{int(d.group.isna().sum())} rows without a homology group")
d["len_bin"] = f["len_bin"]
d["read_bin"] = f["read_bin"]
d["single_seq"] = (w.msa_depth <= 1).astype(int)
d[LABEL] = 1 - wf.loc[d.index]
d["notwf_plddt70"] = (w.mean_plddt < 70).astype(int)
d["notwf_plddt50"] = (w.mean_plddt < 50).astype(int)
d["notwf_ptm05"] = (w.ptm < 0.5).astype(int)
d[CONT_TARGET] = w["mean_plddt"]
assert set(SENS_LABELS) <= set(d.columns)

st = f["protein_subtype"].astype(str)
for c in ("IPM", "NPE", "NPC"):
    d[f"cat_{c}"] = (d.category == c).astype(int)
for tok in ["novel_nterm", "novel_splice", "combo_splice", "novel_cterm", "combo_nterm"]:
    d[f"st_{tok}"] = st.str.contains(tok).astype(int)
d["st_ntrunc"] = (st == "ntrunc").astype(int)
d["log_aa_len"] = np.log10(f["aa_len"])
for c in ALL_FEATURES:
    if c not in d.columns:
        d[c] = pd.to_numeric(f[c], errors="coerce")
d["ipm_pairing_mismatch"] = 0   # not defined without a partner; kept so m21 mirrors m11

feats = ALL_FEATURES + ([a.extra_feature] if a.extra_feature else [])
if a.extra_feature and a.extra_feature not in d.columns:
    d[a.extra_feature] = w.loc[d.index, a.extra_feature] if a.extra_feature in w.columns else 0.0
check_columns(feats)

say(f"rows {len(d):,}; positives (not well-folded) {int(d[LABEL].sum()):,} ({d[LABEL].mean():.4f}); "
    f"genes {d.gene_id.nunique():,}; homology groups {d.group.nunique():,}; "
    f"largest group {d.group.value_counts().iloc[0]} rows ({d.group.value_counts(normalize=True).iloc[0]:.4f})")
say("by category: " + d.groupby("category")[LABEL].agg(["size", "sum", "mean"]).round(4).to_string().replace("\n", " | "))
say("sensitivity label rates: " + str(d[SENS_LABELS].mean().round(4).to_dict()))
say(f"{CONT_TARGET}: median {d[CONT_TARGET].median():.1f}")
miss = d[ALL_FEATURES].isna().mean()
say("missing fraction (> 0): " + str(miss[miss > 0].round(4).to_dict()))
if (miss > 0.05).any():
    sys.exit("a feature is missing in > 5% of rows")
for k, cols in GROUPS.items():
    say(f"group {k}: {len(cols)} features")
d.index.name = "struct_id"
out = Path(a.outdir)
out.mkdir(parents=True, exist_ok=True)
d.to_csv(out / "dataset.tsv.gz", sep="\t")
(out / "summary_m10.txt").write_text("\n".join(L) + "\n")
