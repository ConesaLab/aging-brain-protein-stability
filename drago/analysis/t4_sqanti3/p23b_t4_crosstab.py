#!/usr/bin/env python3
"""T4: SQANTI3 QC structural category vs category_cds (FPM/IPM/NPE/NPC/other).

Input: SQANTI3 v6.0.1 classification of the representative read of every >=2-read CDS structure
(758,568; job p23 on Garnatxa, exon chains renamed to struct_id, no ORF calling), structures.tsv,
GENCODE vM36 GTF (same release SQANTI3 used; downloaded from EBI 2026-10-07, MD5 checked).

Outputs (in --out_dir):
  crosstab_<set>.tsv         category_cds x SQANTI3 category (counts) for all / clean / AF set / fold set
  af_set_sqanti3.tsv         per AF-set structure: SQANTI3 call, associated transcript, why FSM != FPM
  summary.txt                key numbers

"why" (FSM structures only) compares our CDS start with the CDS start of the SQANTI3 associated
transcript: same start / ref non-coding / ref cds_start_NF / read 5' end past the ref start codon /
ref start codon inside the read but our ORF starts elsewhere.

Run: bash -lc 'module purge; module load rama0.4 GCC/13.3.0 SciPy-bundle/2024.05;
     python3 p23b_t4_crosstab.py'
"""

import argparse
import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
CATS = ["FPM", "IPM", "NPE", "NPC", "other"]
SQ = {"full-splice_match": "FSM", "incomplete-splice_match": "ISM", "novel_in_catalog": "NIC",
      "novel_not_in_catalog": "NNC", "genic": "genic", "genic_intron": "genic_intron",
      "fusion": "fusion", "antisense": "antisense", "intergenic": "intergenic"}
SQ_ORDER = list(SQ.values())
TUSCO = ["Efhd2", "Rab10", "Smim13", "2310022B05Rik", "Timm29", "Brk1", "Spcs3", "Smim12",
         "Tmem223", "Irf2bp2", "Txn1", "Rasd1", "Bysl", "Cmtm4", "Abt1", "Sdf2l1", "Rflnb", "Taf7",
         "Tigd2", "Mrm2", "Arl4d", "4930579G24Rik"]


def read_ref(gtf):
    """transcript_id -> type, cds_start_NF, CDS start (genomic, start codon side), CDS length (nt)."""
    rows = {}
    with gzip.open(gtf, "rt") as f:
        for line in f:
            if line[0] == "#":
                continue
            p = line.split("\t")
            if p[2] not in ("transcript", "CDS"):
                continue
            tid = re.search(r'transcript_id "([^"]+)"', p[8]).group(1)
            if p[2] == "transcript":
                rows[tid] = {"ref_type": re.search(r'transcript_type "([^"]+)"', p[8]).group(1),
                             "ref_strand": p[6], "ref_start_nf": 'tag "cds_start_NF"' in p[8],
                             "lo": np.nan, "hi": np.nan, "ref_cds_nt": 0}
            else:
                r = rows[tid]
                s, e = int(p[3]), int(p[4])
                r["lo"] = np.nanmin([r["lo"], s])
                r["hi"] = np.nanmax([r["hi"], e])
                r["ref_cds_nt"] += e - s + 1
    ref = pd.DataFrame.from_dict(rows, orient="index")
    ref["ref_cds_start"] = np.where(ref["ref_strand"] == "+", ref["lo"], ref["hi"])
    ref.loc[ref["ref_cds_nt"] == 0, "ref_cds_start"] = np.nan
    return ref[["ref_type", "ref_start_nf", "ref_cds_start", "ref_cds_nt"]]


def cds_start(key):
    _, _, strand, ex = key.split("|")
    xs = [int(v) for e in ex.split(",") for v in e.split("-")]
    return min(xs) if strand == "+" else max(xs)


def why(r):
    if pd.isna(r.ref_cds_start):
        t = r.ref_type if r.ref_type in ("retained_intron", "nonsense_mediated_decay") else "other"
        return "ref non-coding (" + t + ")"
    if r.d_start == 0:
        return "same CDS start"
    if r.ref_start_nf:
        return "ref cds_start_NF"
    if not r.read_has_ref_start:
        return "read 5' end past ref start"
    return "ref start in read, ORF starts " + ("downstream" if r.d_start > 0 else "upstream")


def main():
    ap = argparse.ArgumentParser()
    d = HOME / "analysis/t4_sqanti3"
    ap.add_argument("--classification", default=str(d / "data/t4_classification.txt.gz"))
    ap.add_argument("--structures_tsv", default=str(HOME / "af3/inputs/structures.tsv"))
    ap.add_argument("--ref_gtf", default=str(HOME / "ref/gencode.vM36.primary_assembly.annotation.gtf.gz"))
    ap.add_argument("--out_dir", default=str(d))
    a = ap.parse_args()
    out = Path(a.out_dir)
    L = []

    def say(s=""):
        L.append(s)

    def pct(x, n):
        return "{:,} ({:.1f}%)".format(x, 100 * x / n if n else 0)

    cl = pd.read_csv(a.classification, sep="\t", low_memory=False,
                     usecols=["isoform", "strand", "start", "end", "exons", "structural_category",
                              "subcategory", "associated_gene", "associated_transcript"])
    st = pd.read_csv(a.structures_tsv, sep="\t", dtype=str, keep_default_na=False,
                     usecols=["struct_id", "in_af_set", "clean", "gene_name", "category_cds",
                              "starts_M", "n_reads", "aa_len", "best_ref_tx", "ref_struct_id", "key"])
    assert cl["isoform"].is_unique
    assert len(cl) == len(st) == 758568, (len(cl), len(st))
    assert set(cl["isoform"]) == set(st["struct_id"])
    m = st.merge(cl, left_on="struct_id", right_on="isoform")
    m["sq"] = m["structural_category"].map(SQ)
    assert m["sq"].notna().all()
    m["n_reads"] = m["n_reads"].astype(int)
    m["aa_len"] = m["aa_len"].astype(int)
    for c in ("in_af_set", "clean", "starts_M"):
        m[c] = m[c] == "True"

    say("T4: SQANTI3 v6.0.1 QC (rep read of each >=2-read CDS structure) vs category_cds")
    say("classification rows {:,} = structures.tsv rows; every struct_id matched".format(len(m)))
    say("ref for 'why': " + a.ref_gtf)
    say()

    sets = {"all_ge2reads": m, "clean": m[m["clean"]], "af_set": m[m["in_af_set"]],
            "fold_set": m[m["in_af_set"] & m["starts_M"]]}
    say("1. category_cds x SQANTI3 structural category (row %)")
    for name, s in sets.items():
        ct = pd.crosstab(s["category_cds"], s["sq"]).reindex(index=CATS, columns=SQ_ORDER,
                                                               fill_value=0)
        ct = ct.loc[:, ct.sum() > 0]
        ct.assign(total=ct.sum(axis=1)).to_csv(out / "crosstab_{}.tsv".format(name), sep="\t")
        say("  {} (n = {:,})".format(name, len(s)))
        rp = ct.div(ct.sum(axis=1), axis=0) * 100
        say("    {:6s} {:>8s} ".format("", "n") + " ".join("{:>7s}".format(c[:7]) for c in ct.columns))
        for c in CATS:
            say("    {:6s} {:>8,} ".format(c, int(ct.loc[c].sum())) +
                " ".join("{:7.1f}".format(v) for v in rp.loc[c]))
    say()

    # reference CDS starts for the FSM analysis
    ref = read_ref(a.ref_gtf)
    af = sets["af_set"].join(ref, on="associated_transcript")
    sgn = np.where(af["strand"] == "+", 1, -1)
    af["cds_start"] = af["key"].map(cds_start)
    af["read5"] = np.where(af["strand"] == "+", af["start"], af["end"])
    af["d_start"] = (af["cds_start"] - af["ref_cds_start"]) * sgn   # >0: our ORF starts downstream
    af["read_has_ref_start"] = (af["ref_cds_start"] - af["read5"]) * sgn >= 0
    af["ref_start_nf"] = af["ref_start_nf"].astype("boolean").fillna(False)
    af["why"] = ""
    fsm = af["sq"] == "FSM"
    af.loc[fsm, "why"] = af[fsm].apply(why, axis=1)
    af["trunc_aa"] = np.where(fsm & af["ref_cds_start"].notna(),
                              af["ref_cds_nt"] / 3 - af["aa_len"], np.nan)

    f = af[af["category_cds"] == "FPM"]
    nf = len(f)
    say("2. FPM in the AF set (n = {:,})".format(nf))
    say("  SQANTI3 FSM {}; FSM to the same transcript as best_ref_tx {}".format(
        pct(int((f["sq"] == "FSM").sum()), nf),
        pct(int(((f["sq"] == "FSM") & (f["associated_transcript"] == f["best_ref_tx"])).sum()), nf)))
    say("  FPM but not FSM (CDS chain matches, read chain differs, i.e. UTR splicing/IR or ends):")
    nn = f[f["sq"] != "FSM"].groupby(["sq", "subcategory"]).size().sort_values(ascending=False)
    for (s, sub), n in nn.items():
        say("    {:8s} {:34s} {:>6,}".format(s, sub, n))
    say()

    say("3. SQANTI3 FSM in the AF set by category_cds and reason (CDS start vs associated transcript)")
    w = pd.crosstab(af.loc[fsm, "why"], af.loc[fsm, "category_cds"]).reindex(columns=CATS,
                                                                               fill_value=0)
    w["total"] = w.sum(axis=1)
    say("    {:42s} ".format("") + " ".join("{:>7s}".format(c) for c in w.columns))
    for i, r in w.iterrows():
        say("    {:42s} ".format(i) + " ".join("{:>7,}".format(v) for v in r))
    say("    {:42s} ".format("total") + " ".join("{:>7,}".format(v) for v in w.sum()))
    say("  FSM total {:,}; of these not FPM {}".format(
        int(fsm.sum()), pct(int((fsm & (af["category_cds"] != "FPM")).sum()), int(fsm.sum()))))
    say()

    ipm = af[af["category_cds"] == "IPM"]
    x = ipm[(ipm["why"] == "ref start in read, ORF starts downstream") &
            (ipm["associated_transcript"] == ipm["best_ref_tx"])]
    say("4. IPM whose read is FSM to its own best_ref_tx, ref CDS complete, ref start codon in the read")
    say("  n = {:,} of {:,} AF-set IPM ({:.1f}%); Met-starting {:,}".format(
        len(x), len(ipm), 100 * len(x) / len(ipm), int(x["starts_M"].sum())))
    fr = x["trunc_aa"] / (x["ref_cds_nt"] / 3)
    say("  N-terminal loss: median {:.0f} aa (IQR {:.0f}-{:.0f}); fraction of ref protein median "
        "{:.2f} (IQR {:.2f}-{:.2f})".format(x["trunc_aa"].median(), x["trunc_aa"].quantile(.25),
                                            x["trunc_aa"].quantile(.75), fr.median(),
                                            fr.quantile(.25), fr.quantile(.75)))
    b = pd.cut(fr, [0, .1, .25, .5, .75, 1]).value_counts().sort_index()
    say("  loss fraction bins: " + ", ".join("{} {:,}".format(k, v) for k, v in b.items()))
    fpm_reads = af[af["category_cds"] == "FPM"].set_index("struct_id")["n_reads"]
    pr = x["ref_struct_id"].map(fpm_reads)
    say("  reads: these IPM median {:.0f}; their FPM partner median {:.0f}".format(
        x["n_reads"].median(), pr.median()))
    per = x[x["ref_struct_id"] != ""].groupby("ref_struct_id").size()
    rho = pd.Series(per.values).corr(pd.Series(fpm_reads.reindex(per.index).values),
                                     method="spearman")
    say("  such IPM per FPM partner: median {:.0f}, max {}; Spearman rho with partner reads "
        "{:.2f} ({:,} partners)".format(per.median(), per.max(), rho, len(per)))
    say("  Reading: the read carries the reference exon chain and the reference start codon, the IPM")
    say("  ORF is genome-clean, yet it starts deep inside the protein. A long ORF from the")
    say("  reference ATG would win unless the read breaks that frame upstream of the IPM start, which")
    say("  the p20 clean check (CDS window only) cannot see. Expected signature of read-error")
    say("  truncation: spread-out losses, many IPM per FPM, count rising with FPM reads.")
    say("  Not yet verified on the reads themselves (needs the rep read alignments, Garnatxa).")
    say()

    say("5. No-Met structures (starts_M False) vs Met-starting, AF set: ISM 3prime_fragment")
    say("  (SQANTI3 3prime_fragment = matches the 3' part of the reference, i.e. 5' exons missing)")
    for c in ["IPM", "NPE", "other", "all"]:
        s = af if c == "all" else af[af["category_cds"] == c]
        for flag, lab in [(False, "no-Met"), (True, "Met")]:
            t = s[s["starts_M"] == flag]
            if len(t) == 0:
                continue
            say("  {:6s} {:7s} n {:>7,}  3prime_fragment {:>16s}  FSM {:>16s}".format(
                c, lab, len(t), pct(int((t["subcategory"] == "3prime_fragment").sum()), len(t)),
                pct(int((t["sq"] == "FSM").sum()), len(t))))
    say()

    say("6. TUSCO genes (22), SQANTI3 category by read share")
    for name in ("all_ge2reads", "af_set"):
        s = sets[name]
        s = s[s["gene_name"].isin(TUSCO)]
        tot = s["n_reads"].sum()
        sh = s.groupby("sq")["n_reads"].sum().reindex(SQ_ORDER).dropna() / tot
        say("  {:13s} {:>4,} structures, {:>6,} reads: ".format(name, len(s), tot) +
            ", ".join("{} {:.3f}".format(k, v) for k, v in sh.items()))
    t = af[af["gene_name"].isin(TUSCO)]
    ct = pd.crosstab(t["category_cds"], t["sq"], values=t["n_reads"], aggfunc="sum").fillna(0)
    say("  AF set, reads, category_cds x SQANTI3:")
    say("    {:6s} ".format("") + " ".join("{:>8s}".format(c[:8]) for c in ct.columns))
    for i, r in ct.iterrows():
        say("    {:6s} ".format(i) + " ".join("{:>8,}".format(int(v)) for v in r))
    g = t.groupby("gene_name").apply(lambda d: pd.Series({
        "structures": len(d), "reads": d["n_reads"].sum(),
        "FSM_share": d.loc[d["sq"] == "FSM", "n_reads"].sum() / d["n_reads"].sum(),
        "FPM_share": d.loc[d["category_cds"] == "FPM", "n_reads"].sum() / d["n_reads"].sum()}),
        include_groups=False)
    say("  per gene (AF set):  structures  reads  FSM_share  FPM_share")
    for i, r in g.sort_values("reads", ascending=False).iterrows():
        say("    {:14s} {:>5.0f} {:>7,.0f} {:>9.2f} {:>9.2f}".format(i, r["structures"], r["reads"],
                                                                 r["FSM_share"], r["FPM_share"]))

    say()
    st2 = pd.read_csv(a.structures_tsv, sep="\t", dtype=str, usecols=["struct_id", "has_stop"])
    af = af.merge(st2, on="struct_id")
    fs = af[af["starts_M"]]
    say("7. 3'-partial ORFs (has_stop False) in the fold set (starts_M True), the mirror of no-Met")
    ns = fs[fs["has_stop"] != "True"]
    say("  " + ", ".join("{} {}".format(c, pct(int((ns["category_cds"] == c).sum()),
                                               int((fs["category_cds"] == c).sum()))) for c in CATS))
    say("  total {:,}; fold set without them {:,}".format(len(ns), len(fs) - len(ns)))
    q = af[(af["category_cds"] == "NPE") & (af["why"] == "same CDS start")]
    say("  NPE, FSM read, same CDS start as ref: {:,}, of which no stop codon {:,} (read ends before the"
        " ref stop)".format(len(q), int((q["has_stop"] != "True").sum())))

    cols = ["struct_id", "gene_name", "category_cds", "starts_M", "n_reads", "aa_len", "sq",
            "subcategory", "associated_transcript", "best_ref_tx", "ref_type", "why", "trunc_aa"]
    af[cols].to_csv(out / "af_set_sqanti3.tsv", sep="\t", index=False)
    (out / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
