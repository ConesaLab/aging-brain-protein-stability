#!/usr/bin/env python3
"""b23c apply: rule B + 5'-fragment drop lists, eligible set, regression / cross-dataset checks (run per DATASET).

Rules (brain, decided 2026-10-14): rule B drops IPM with verdict all_break or some_break (paired from step 1,
unpaired from step 1u); the 5' rule drops the step-1t targets, only if gate_5p.tsv says PASS.
Rule-B gate: among covering reads with a break, the IPM start must be the first reference Met after the break in
>= 90% (paired and unpaired separately; brain 99.1%), otherwise nothing is written.

DATASET=brain: drop sets must equal ~/af3/drops/*.tsv exactly (regression of the b23c copies).
DATASET=alejandro: drops -> ~/alejandro_protein/drops/, eligible set -> ~/alejandro_protein/eligible_set.tsv, and
the IPM verdicts are cross-tabulated against brain on exact `key` matches (report only).

Outputs: DROPS/ipm_ruleB.tsv, DROPS/ipm_5p_fragments.tsv, eligible_set.tsv, concordance tables, summary_apply.txt.
"""
import sys
from datetime import date

import numpy as np
import pandas as pd

from b23c_config import (ALE, BRAIN_DROPS, BRAIN_INP, BRAIN_P23C, DATASET, DROPS, INP, OUT, load_structures)

MET_MIN = 0.90
TODAY = date.today().isoformat()

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


def write_summary():
    (OUT / "summary_apply.txt").write_text("\n".join(log_lines) + "\n")


log(f"dataset {DATASET}")
cols = ["struct_id", "in_af_set", "category_cds", "starts_M", "has_stop", "key", "gene_id", "gene_name",
        "ref_struct_id", "n_reads", "n_proteins", "aa_len"]
st = load_structures(INP / "structures.tsv", usecols=cols)
fold = st[st.in_af_set & st.starts_M & st.has_stop].copy()
log(f"fold set {len(fold):,}", fold.category_cds.value_counts().to_dict())
ipm_ids = set(fold.struct_id[fold.category_cds == "IPM"])

v1 = pd.read_csv(OUT / "ipm_struct_verdict.tsv", sep="\t", usecols=["struct_id", "verdict"]).assign(test="paired")
vu = pd.read_csv(OUT / "ipm_unpaired_verdict.tsv", sep="\t", usecols=["struct_id", "verdict"]).assign(test="unpaired")
ver = pd.concat([v1, vu], ignore_index=True)
assert not ver.struct_id.duplicated().any(), "IPM tested both paired and unpaired"
assert set(ver.struct_id) == ipm_ids, "verdicts do not cover the fold-set IPM exactly"
log("verdicts:", pd.crosstab(ver.test, ver.verdict).to_dict("index"))

# ---------------------------------------------------------------- rule-B gate
for tag, f in (("paired", "ipm_read_windows.tsv.gz"), ("unpaired", "ipm_unpaired_read_windows.tsv.gz")):
    w = pd.read_csv(OUT / f, sep="\t", usecols=["cover", "break_off", "mets_between", "null_mets_between"])
    b = w[(w.cover == "ok") & w.break_off.notna()]
    met, null = (b.mets_between == 0).mean(), (b.null_mets_between == 0).mean()
    log(f"rule-B evidence [{tag}]: covering reads {int((w.cover == 'ok').sum()):,}, with break {len(b):,}; "
        f"IPM start = first ref Met after break {met:.4f} (random break {null:.4f})")
    if not met >= MET_MIN:
        log(f"STOP: first-Met-after-break {met:.4f} < {MET_MIN} [{tag}]; no drops written")
        write_summary()
        sys.exit(1)

# ---------------------------------------------------------------- drops
DROPS.mkdir(parents=True, exist_ok=True)
fk = fold.set_index("struct_id")
rb = ver[ver.verdict.isin(["all_break", "some_break"])].copy()
rb["reason"] = np.where(rb.test == "paired",
                        "b23c step1: read frame break between partner FPM ATG and IPM start (rule B)",
                        "b23c step1u: read frame break between GENCODE ref ATG and IPM start (rule B)")
gate = pd.read_csv(OUT / "gate_5p.tsv", sep="\t").iloc[0]
log(f"5' gate: {gate.gate} (targets {gate.targets_at_tss:.4f}, FPM {gate.fpm_at_tss:.4f}, "
    f"no-Met IPM {gate.nomet_ipm_at_tss:.4f}, midpoint {gate.midpoint:.4f})")
tgt = pd.read_csv(OUT / "ipm_5p_targets.tsv", sep="\t")
assert not tgt.struct_id.isin(rb.struct_id).any()
if gate.gate == "PASS":
    fr = tgt.assign(verdict="reads_start_downstream_ref_atg",
                    reason=f"b23c step1t: rep reads start downstream of the ref ATG; 5' ends at annotated TSS "
                           f"{gate.targets_at_tss:.0%} vs FPM {gate.fpm_at_tss:.0%} (5' fragments)")
else:
    fr = tgt.iloc[:0].assign(verdict=[], reason=[])
    log("5' gate FAILED: no 5'-fragment drops written (decision for Igor)")


def drop_table(d):
    out = pd.DataFrame({"struct_id": d.struct_id.values, "category": "IPM", "verdict": d.verdict.values,
                        "wave": "NA", "reason": d.reason.values, "decided": TODAY})
    out["key"] = fk.loc[out.struct_id, "key"].values
    out["dataset"] = DATASET
    return out


drb, dfr = drop_table(rb), drop_table(fr)
drb.to_csv(DROPS / "ipm_ruleB.tsv", sep="\t", index=False)
dfr.to_csv(DROPS / "ipm_5p_fragments.tsv", sep="\t", index=False)
log(f"drops: rule B {len(drb):,} (paired {int((rb.test == 'paired').sum()):,}, unpaired "
    f"{int((rb.test == 'unpaired').sum()):,}); 5' fragments {len(dfr):,} -> {DROPS}")

dropped = set(drb.struct_id) | set(dfr.struct_id)
elig = fold[~fold.struct_id.isin(dropped)].copy()
log(f"eligible set {len(elig):,}", elig.category_cds.value_counts().to_dict())
kept = ver[~ver.struct_id.isin(dropped)]
log("IPM left by verdict:", kept.verdict.value_counts().to_dict())

# ---------------------------------------------------------------- brain: regression against ~/af3/drops
if DATASET == "brain":
    ref = {n: set(pd.read_csv(BRAIN_DROPS / f, sep="\t").struct_id)
           for n, f in (("ruleB_paired", "ipm_ruleB_paired.tsv"), ("ruleB_unpaired", "ipm_ruleB_unpaired.tsv"),
                        ("5p", "ipm_5p_fragments.tsv"))}
    got = {"ruleB_paired": set(rb.struct_id[rb.test == "paired"]),
           "ruleB_unpaired": set(rb.struct_id[rb.test == "unpaired"]), "5p": set(dfr.struct_id)}
    ok = True
    for n in ref:
        same = ref[n] == got[n]
        ok &= same
        log(f"REGRESSION {n}: b23c {len(got[n]):,} vs ~/af3/drops {len(ref[n]):,} -> "
            f"{'IDENTICAL' if same else f'DIFFER (only b23c {len(got[n] - ref[n])}, only af3 {len(ref[n] - got[n])})'}")
    log(f"REGRESSION overall: {'PASS' if ok else 'FAIL'}; eligible {len(elig):,} (expected 50,563)")
    write_summary()
    sys.exit(0 if ok else 1)

# ---------------------------------------------------------------- alejandro: eligible set + brain concordance
bst = load_structures(BRAIN_INP / "structures.tsv", usecols=cols)
bfold = bst[bst.in_af_set & bst.starts_M & bst.has_stop]
bdrop = {}
for f in ("ipm_ruleB_paired.tsv", "ipm_ruleB_unpaired.tsv", "ipm_5p_fragments.tsv"):
    d = pd.read_csv(BRAIN_DROPS / f, sep="\t")
    bdrop.update(dict(zip(d.struct_id, d.verdict)))
bver = pd.concat([pd.read_csv(BRAIN_P23C / f, sep="\t", usecols=["struct_id", "verdict"])
                  for f in ("ipm_struct_verdict.tsv", "ipm_unpaired_verdict.tsv")]).set_index("struct_id").verdict
assert bfold.key.is_unique and fold.key.is_unique, "structure keys not unique"
bk = bfold.set_index("key")
bk = bk.assign(brain_dropped=bk.struct_id.isin(bdrop.keys()))
elig["brain_struct_id"] = elig.key.map(bk.struct_id)
elig["brain_match_fold"] = elig.brain_struct_id.notna()
elig["brain_match_eligible"] = elig.brain_match_fold & ~elig.key.map(bk.brain_dropped).fillna(True).astype(bool)
ecols = ["struct_id", "key", "gene_id", "gene_name", "category_cds", "ref_struct_id", "n_reads", "n_proteins", "aa_len",
         "brain_struct_id", "brain_match_fold", "brain_match_eligible"]
elig[ecols].to_csv(ALE.parent / "eligible_set.tsv", sep="\t", index=False)
log(f"eligible set written: {ALE.parent / 'eligible_set.tsv'}; brain key match: fold "
    f"{int(elig.brain_match_fold.sum()):,}, brain-eligible {int(elig.brain_match_eligible.sum()):,}")
log("eligible x brain_match_eligible:", pd.crosstab(elig.category_cds, elig.brain_match_eligible).to_dict("index"))


def status(verdict, is_rb, is_5p):
    return np.where(is_rb, "drop_ruleB", np.where(is_5p, "drop_5p", "keep_" + verdict.astype(str)))


ai = ver.merge(fold[["struct_id", "key"]], on="struct_id")
ai["ale"] = status(ai.verdict, ai.struct_id.isin(drb.struct_id), ai.struct_id.isin(dfr.struct_id))
bi = bfold[bfold.category_cds == "IPM"][["struct_id", "key"]].copy()
bi["bverdict"] = bi.struct_id.map(bver)
bi["brain"] = status(bi.bverdict, bi.struct_id.map(bdrop).isin(["all_break", "some_break"]),
                     bi.struct_id.map(bdrop).eq("reads_start_downstream_ref_atg"))
m = ai.merge(bi[["key", "struct_id", "brain"]], on="key", suffixes=("", "_brain"))
log(f"\n== concordance: Alejandro IPM vs brain IPM on exact key ({len(m):,} of {len(ai):,} Alejandro IPM) ==")
ct = pd.crosstab(m.ale, m.brain, margins=True)
log(ct.to_string())
ct.to_csv(OUT / "concordance_ipm_vs_brain.tsv", sep="\t")
agree = (m.ale.str.startswith("drop") == m.brain.str.startswith("drop")).mean()
log(f"drop/keep agreement: {agree:.4f}")
flag = m[m.brain.str.startswith("drop") & (m.ale == "keep_no_break")]
flag.to_csv(OUT / "brain_drop_alejandro_nobreak.tsv", sep="\t", index=False)
log(f"brain dropped but Alejandro no_break with covering reads: {len(flag):,} -> brain_drop_alejandro_nobreak.tsv")
write_summary()
