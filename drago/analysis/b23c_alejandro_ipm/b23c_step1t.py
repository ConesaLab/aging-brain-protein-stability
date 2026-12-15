#!/usr/bin/env python3
"""b23c step 1t: at-TSS calibration and pre-specified gate for the 5'-fragment IPM drop (run per DATASET).

Trimmed from p23c step 1t, keeping only the feature that separated the controls in brain: a rep read's 5' end within
50 nt of an annotated GENCODE transcript 5' end (any transcript, same strand). The composite rule (peak / alt_exon)
failed its control in brain and is not used.

Targets (the brain drop rule of 2026-10-14, reproduced exactly):
  paired    step-1 verdict no_covering_read and most rep reads (step-1 windows) start downstream of the ref ATG
  unpaired  step-1u verdict no_covering_read and cover_main read_5p_downstream_of_ref_atg
Scored reads: the 5'-downstream rep reads of target structures. Controls: rep reads of fold-set FPM (full-length) and
of AF-set no-Met IPM structures (5'-cut reference CDS; brain at-TSS 0.221, the cleanest fragment control).

Gate, fixed 2026-10-21 before the Alejandro data were seen (proposal ~/docs/b23c_alejandro_ipm_drops_proposal_2026-10-21.md):
PASS if the pooled target at-TSS rate is below the midpoint of the FPM and no-Met IPM rates (and FPM > no-Met IPM).
Otherwise FAIL: no 5' drops, report.

Outputs: ipm_5p_targets.tsv, ipm_5p_reads.tsv.gz, gate_5p.tsv, summary_5p.txt.
"""
import gzip
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from b23c_config import COLLAPSED, DATASET, GTF, INP, OUT, load_structures

W_TSS = 50
DOWN = "read_5p_downstream_of_ref_atg"

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


log(f"dataset {DATASET}")

# ---------------------------------------------------------------- GENCODE TSS
ATTR = re.compile(r'(\S+) "([^"]*)"')
tx_5p = {}
with gzip.open(GTF, "rt") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        f = line.split("\t", 9)
        if f[2] != "exon":
            continue
        tid = ATTR.search(f[8][f[8].index("transcript_id"):]).group(2)
        s, e = int(f[3]), int(f[4])
        p = s if f[6] == "+" else e
        k = (f[0], f[6], tid)
        if k not in tx_5p:
            tx_5p[k] = p
        else:
            tx_5p[k] = min(tx_5p[k], p) if f[6] == "+" else max(tx_5p[k], p)
tss = defaultdict(list)
for (chrom, strand, _), p in tx_5p.items():
    tss[(chrom, strand)].append(p)
tss = {k: np.unique(np.array(v)) for k, v in tss.items()}
log(f"GENCODE transcripts {len(tx_5p):,}; distinct TSS {sum(len(v) for v in tss.values()):,}")

# ---------------------------------------------------------------- targets
v1 = pd.read_csv(OUT / "ipm_struct_verdict.tsv", sep="\t", usecols=["struct_id", "verdict"])
w1 = pd.read_csv(OUT / "ipm_read_windows.tsv.gz", sep="\t", usecols=["struct_id", "protein_id", "cover"])
main1 = w1.groupby("struct_id").cover.agg(lambda x: x.value_counts().index[0])
v1 = v1.join(main1.rename("cover_main"), on="struct_id")
vu = pd.read_csv(OUT / "ipm_unpaired_verdict.tsv", sep="\t", usecols=["struct_id", "verdict", "cover_main"])
wu = pd.read_csv(OUT / "ipm_unpaired_read_windows.tsv.gz", sep="\t", usecols=["struct_id", "protein_id", "cover"])
tp = v1[(v1.verdict == "no_covering_read") & (v1.cover_main == DOWN)][["struct_id"]].assign(set="paired")
tu = vu[(vu.verdict == "no_covering_read") & (vu.cover_main == DOWN)][["struct_id"]].assign(set="unpaired")
tgt = pd.concat([tp, tu], ignore_index=True)
assert not tgt.struct_id.duplicated().any()
tgt.to_csv(OUT / "ipm_5p_targets.tsv", sep="\t", index=False)
log(f"target IPM: paired {len(tp):,}, unpaired {len(tu):,}")
win = pd.concat([w1, wu])
down_prot = set(win[win.struct_id.isin(tgt.struct_id) & (win.cover == DOWN)].protein_id)

# ---------------------------------------------------------------- controls
st = load_structures(INP / "structures.tsv",
                     usecols=["struct_id", "in_af_set", "category_cds", "starts_M", "has_stop", "n_reads"])
fpm = st[st.in_af_set & st.starts_M & st.has_stop & (st.category_cds == "FPM")].struct_id
nomet = st[st.in_af_set & ~st.starts_M & (st.category_cds == "IPM")].struct_id
log(f"controls: fold-set FPM {len(fpm):,}; AF-set no-Met IPM {len(nomet):,}")
groups = pd.concat([tgt, pd.DataFrame({"struct_id": fpm, "set": "ctl_FPM"}),
                    pd.DataFrame({"struct_id": nomet, "set": "ctl_noMet_IPM"})], ignore_index=True)
assert not groups.struct_id.duplicated().any()
g_set = groups.set_index("struct_id").set

p2s = pd.read_csv(INP / "protein_to_structure.tsv.gz", sep="\t", usecols=["protein_id", "struct_id"])
p2s = p2s[p2s.struct_id.isin(g_set.index)]
prot2struct = dict(zip(p2s.protein_id, p2s.struct_id))

cols = ["protein_id", "chrom", "strand", "aln_start", "aln_end", "n_reads"]
keep = []
for ch in pd.read_csv(COLLAPSED, sep="\t", usecols=cols, chunksize=500_000):
    k = ch.protein_id.isin(prot2struct.keys())
    if k.any():
        keep.append(ch[k])
rd = pd.concat(keep, ignore_index=True)
rd["struct_id"] = rd.protein_id.map(prot2struct)
rd["set"] = rd.struct_id.map(g_set)
rd = rd[rd.set.str.startswith("ctl") | rd.protein_id.isin(down_prot)].reset_index(drop=True)
rd["five"] = np.where(rd.strand == "+", rd.aln_start, rd.aln_end)
log("scored rep reads:", rd.set.value_counts().to_dict())

d = np.full(len(rd), np.nan)
for (c, s), idx in rd.groupby(["chrom", "strand"]).groups.items():
    t = tss.get((c, s))
    if t is None or not len(t):
        continue
    p = rd.loc[idx, "five"].to_numpy()
    i = np.searchsorted(t, p)
    lo = np.abs(p - t[np.clip(i - 1, 0, len(t) - 1)])
    hi = np.abs(t[np.clip(i, 0, len(t) - 1)] - p)
    d[rd.index.get_indexer(idx)] = np.minimum(lo, hi)
rd["d_tss"] = d
rd["at_tss"] = rd.d_tss <= W_TSS
rd.to_csv(OUT / "ipm_5p_reads.tsv.gz", sep="\t", index=False)

# ---------------------------------------------------------------- rates and gate
order = ["ctl_FPM", "ctl_noMet_IPM", "paired", "unpaired"]
tab = rd.groupby("set").agg(n=("five", "size"), at_tss=("at_tss", "mean"), med_d_tss=("d_tss", "median")).reindex(order)
log("\n== per rep read: at annotated TSS (<= 50 nt) ==")
log(tab.round(4).to_string())
t_all = rd[rd.set.isin(["paired", "unpaired"])]
r_fpm, r_nm, r_t = tab.at["ctl_FPM", "at_tss"], tab.at["ctl_noMet_IPM", "at_tss"], t_all.at_tss.mean()
mid = (r_fpm + r_nm) / 2
gate = "PASS" if (r_fpm > r_nm and r_t < mid) else "FAIL"
log(f"\ntargets pooled at-TSS {r_t:.4f} (n={len(t_all):,}); FPM {r_fpm:.4f}; no-Met IPM {r_nm:.4f}; midpoint {mid:.4f}")
log(f"GATE 5' fragment drop: {gate}")

rb = t_all.join(st.set_index("struct_id").n_reads.rename("struct_reads"), on="struct_id")
rb["bin"] = pd.cut(rb.struct_reads, [1, 2, 4, 9, 49, np.inf], labels=["2", "3-4", "5-9", "10-49", "50+"])
log("targets at-TSS by structure read support:",
    rb.groupby("bin", observed=True).at_tss.agg(["size", "mean"]).round(4).to_dict("index"))
ps = t_all.groupby("struct_id").at_tss.mean()
log(f"target structures with >= half of their scored reads at a TSS: {(ps >= 0.5).sum():,} of {len(ps):,}")

pd.DataFrame([dict(dataset=DATASET, gate=gate, targets_at_tss=r_t, n_target_reads=len(t_all), fpm_at_tss=r_fpm,
                   nomet_ipm_at_tss=r_nm, midpoint=mid, n_targets=len(tgt))]).to_csv(OUT / "gate_5p.tsv", sep="\t",
                                                                                      index=False)
(OUT / "summary_5p.txt").write_text("\n".join(log_lines) + "\n")
