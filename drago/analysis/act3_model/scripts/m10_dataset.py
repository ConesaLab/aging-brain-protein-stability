#!/usr/bin/env python3
"""m10: Act 3 model v1 training table. Rows = T3 primary pairs (W1 + W2; single-sequence folds excluded),
features from act3_features/brain, partner AF metrics from T3/T3b (partner's own fold only), homology groups.
Output: out/dataset.tsv.gz + out/summary_m10.txt."""
import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from m_model_config import (BASE, FEATURES_TSV, GROUPS_TSV, PAIRS_TSV, IPM_DIAG, ALL_FEATURES, LABEL, SENS_LABELS,
                            CONT_TARGET, GROUPS, check_columns)

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default=str(BASE / "out"))
ap.add_argument("--extra_feature", default="", help="TEST ONLY: append a column to the feature list (must trip guard)")
a = ap.parse_args()
L = []


def say(*x):
    s = " ".join(str(v) for v in x); L.append(s); print(s, flush=True)


f = pd.read_csv(FEATURES_TSV, sep="\t", low_memory=False)
f = f[f["paired"].astype(str).isin(["True", "1"])].set_index("row_id")
g = pd.read_csv(GROUPS_TSV, sep="\t").set_index("row_id")["group"]
p = pd.read_csv(PAIRS_TSV, sep="\t").set_index("struct_id")
say(f"features paired rows {len(f):,}; T3 pairs {len(p):,}")
if set(f.index) != set(p.index):
    sys.exit(f"feature rows and T3 pairs differ: {len(set(f.index) ^ set(p.index))} ids")
if (f.loc[p.index, "partner_id"].values != p["ref_struct_id"].values).any():
    sys.exit("partner_id (features) != ref_struct_id (T3)")
ss = p["single_seq"].astype(str).isin(["True", "1"])
p = p[~ss]
say(f"single-sequence folds excluded: {int(ss.sum())}; rows {len(p):,}")

d = pd.DataFrame(index=p.index)
d["category"] = p["category"]
d["gene_id"] = f.loc[d.index, "gene_id"]
d["group"] = g.reindex(d.index)
if d["group"].isna().any():
    sys.exit(f"{int(d.group.isna().sum())} rows without a homology group")
d["len_bin"] = f.loc[d.index, "len_bin"]
d["read_bin"] = f.loc[d.index, "read_bin"]
for c in [LABEL] + SENS_LABELS:
    d[c] = p[c].astype(str).isin(["True", "1"]).astype(int)
d[CONT_TARGET] = p[CONT_TARGET]
# reproduce the T3 label definition from the AF3 numbers (frozen rule: dpLDDT <= -10)
if not ((p["d_plddt"] <= -10).astype(int) == d[LABEL]).all():
    sys.exit("destab10 != (d_plddt <= -10)")

st = f.loc[d.index, "protein_subtype"].astype(str)
d["cat_NPE"] = (d.category == "NPE").astype(int)
d["cat_NPC"] = (d.category == "NPC").astype(int)
for tok in ["novel_nterm", "novel_splice", "combo_splice", "novel_cterm", "combo_nterm"]:
    d[f"st_{tok}"] = st.str.contains(tok).astype(int)
d["st_ntrunc"] = (st == "ntrunc").astype(int)
d["log_aa_len"] = np.log10(f.loc[d.index, "aa_len"])
d["log_partner_len"] = np.log10(f.loc[d.index, "partner_len"])
for c in ALL_FEATURES:
    if c in d.columns:
        continue
    src = p if c in p.columns and c.startswith("p_") else f
    d[c] = pd.to_numeric(src.loc[d.index, c], errors="coerce")
diag = pd.read_csv(IPM_DIAG, sep="\t")
mm = diag[(diag.dataset == "brain") & diag["mode"].isin(["start_outside_partner_cds", "start_out_of_frame"])].row_id
d["ipm_pairing_mismatch"] = d.index.isin(set(mm)).astype(int)

feats = ALL_FEATURES + ([a.extra_feature] if a.extra_feature else [])
if a.extra_feature and a.extra_feature not in d.columns:
    d[a.extra_feature] = p.loc[d.index, a.extra_feature] if a.extra_feature in p.columns else 0.0
check_columns(feats)

say(f"rows {len(d):,}; positives {int(d[LABEL].sum()):,} ({d[LABEL].mean():.4f}); genes {d.gene_id.nunique():,}; "
    f"homology groups {d.group.nunique():,}")
say("by category: " + d.groupby("category")[LABEL].agg(["size", "sum", "mean"]).round(4).to_string().replace("\n", " | "))
say(f"IPM pairing mismatch rows: {int(d.ipm_pairing_mismatch.sum())}")
miss = d[ALL_FEATURES].isna().mean()
say("missing fraction (> 0): " + str(miss[miss > 0].round(4).to_dict()))
for k, cols in GROUPS.items():
    say(f"group {k}: {len(cols)} features")
d.index.name = "struct_id"
out = __import__("pathlib").Path(a.outdir)
out.mkdir(parents=True, exist_ok=True)
d.to_csv(out / "dataset.tsv.gz", sep="\t")
(out / "summary_m10.txt").write_text("\n".join(L) + "\n")
