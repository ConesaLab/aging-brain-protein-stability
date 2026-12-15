#!/usr/bin/env python3
"""
p25b: annotated-CDS rescue of p25 non_productive calls (Drago only; approved by Igor 2026-11-02,
proposal ~/docs/p25b_refcds_rescue_proposal_2026-11-02.md).

p25 called a >= 2-read no-ORF unit non_productive when TD2 (LongOrfs + Predict, PSAURON >= 0.5)
found no ORF on its genome sequence. TD2 misses some known coding sequences: selenoproteins (UGA =
Sec ends the ORF) and short CDSs that PSAURON scores < 0.5. p25b checks by coordinates alone
whether a unit's spliced span contains a complete annotated CDS unchanged:

  contained(tx) = CDS + stop_codon of tx (GENCODE, no cds_start_NF / cds_end_NF) lies inside
                  [span_start, span_end) and the chain introns that overlap the CDS are exactly
                  the CDS introns of tx. The unit's genome sequence then holds that ORF.

Verdicts (first match wins; computed for every unit, all gene classes):
  verdict_b      discard_small > undetermined (TD2 ORF) > undetermined_refcds (a complete CDS
                 >= 273 nt of ANY transcript of the unit's gene is contained) > non_productive
  verdict_b_ref  same, rescue only by the unit's own ref_tx (sensitivity)
  verdict_b_med  p25's median-span verdict + the same rescue. The median span ends are not in the
                 p25 outputs, so containment is tested on the PRIMARY span (upper bound on rescue).
  verdict_nops   as verdict_b, but a TD2.LongOrfs ORF >= 90 aa counts as an ORF (no PSAURON)
Regression (hard stop): with the rescue off, verdict_b == p25 verdict on every unit and the read
table equals p25 by_class.tsv exactly. Coordinate check (hard stop): FSM_chain pc_sense units that
p25 called undetermined and whose ref_tx has a complete CDS >= 273 nt must contain it for >= 95%
of their reads.
"""
import argparse
import gzip
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

MIN_CDS_NT = 273
ORDER = ["low_support", "discard_small", "undetermined", "undetermined_refcds",
         "non_productive", "no_sequence"]
RE_TX = re.compile(r'transcript_id "([^"]+)"')
RE_G = re.compile(r'gene_id "([^"]+)"')
RE_TAG = re.compile(r'tag "([^"]+)"')


def log(m):
    print(m, flush=True)


def read_cds(path):
    """tx -> (lo, hi, cds introns, nt) for complete CDSs, 0-based half-open; gene -> [tx];
    set of Sec transcripts."""
    seg, tx_gene, incomplete, sec = defaultdict(list), {}, set(), set()
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            if line[0] == "#":
                continue
            p = line.split("\t", 8)
            if len(p) < 9 or p[2] not in ("CDS", "stop_codon", "transcript", "Selenocysteine"):
                continue
            t = RE_TX.search(p[8]).group(1)
            if p[2] == "transcript":
                tx_gene[t] = RE_G.search(p[8]).group(1)
                if {"cds_start_NF", "cds_end_NF"} & set(RE_TAG.findall(p[8])):
                    incomplete.add(t)
            elif p[2] == "Selenocysteine":
                sec.add(t)
            else:
                seg[t].append((int(p[3]) - 1, int(p[4])))
    cds = {}
    for t, s in seg.items():
        if t in incomplete or t not in tx_gene:
            continue
        s.sort()
        m = [list(s[0])]
        for a, b in s[1:]:
            if a <= m[-1][1]:
                m[-1][1] = max(m[-1][1], b)
            else:
                m.append([a, b])
        cds[t] = (m[0][0], m[-1][1],
                  tuple((m[i][1], m[i + 1][0]) for i in range(len(m) - 1)),
                  sum(b - a for a, b in m))
    gene_tx = defaultdict(list)
    for t in cds:
        gene_tx[tx_gene[t]].append(t)
    if not cds:
        sys.exit(f"no complete CDS in {path}")
    return cds, gene_tx, sec


def contains(c, ss, se, introns):
    lo, hi, cin, _ = c
    if not (ss <= lo and hi <= se):
        return False
    return tuple(iv for iv in introns if iv[1] > lo and iv[0] < hi) == cin


def assign(u, has_orf, rescue):
    v = pd.Series("non_productive", index=u.index)
    v[rescue] = "undetermined_refcds"
    v[has_orf] = "undetermined"
    v[u["small"]] = "discard_small"
    v[~u["has_seq"]] = "no_sequence"
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p25", required=True, help="p25 output dir (noorf_genome)")
    ap.add_argument("--gtf", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--fsm-check", type=float, default=0.95)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    u = pd.read_csv(os.path.join(args.p25, "units.tsv.gz"), sep="\t", index_col=0,
                    keep_default_na=False, na_values=[""],
                    dtype={"chain_key": str, "ref_tx": str, "gene_id": str, "gene_name": str})
    for c in ("chain_key", "ref_tx", "gene_id", "gene_name"):
        u[c] = u[c].fillna("")
    rc = pd.read_csv(os.path.join(args.p25, "read_units.tsv.gz"), sep="\t", keep_default_na=False)
    meta = pd.read_csv(os.path.join(args.p25, "per_sample_reads.tsv"), sep="\t")
    by25 = pd.read_csv(os.path.join(args.p25, "by_class.tsv"), sep="\t",
                       index_col=["gene_class", "kind"])
    cds, gene_tx, sec = read_cds(args.gtf)
    log(f"units {len(u):,}; read_units rows {len(rc):,}; complete CDS transcripts {len(cds):,}")

    # ---- containment per unit
    ref_ok, gene_ok, c_tx, c_nt, c_sec = [], [], [], [], []
    for r in u.itertuples():
        ck = r.chain_key
        introns = ([tuple(map(int, iv.split("-"))) for iv in ck.split(":", 1)[1].split(",")]
                   if ck else [])
        ss, se = int(r.span_start), int(r.span_end)
        rt = r.ref_tx
        rok = rt in cds and cds[rt][3] >= MIN_CDS_NT and contains(cds[rt], ss, se, introns)
        hits = [t for t in gene_tx.get(r.gene_id, [])
                if cds[t][3] >= MIN_CDS_NT and contains(cds[t], ss, se, introns)]
        best = rt if rok else (max(hits, key=lambda t: (cds[t][3], t)) if hits else "")
        ref_ok.append(rok)
        gene_ok.append(bool(hits))
        c_tx.append(best)
        c_nt.append(cds[best][3] if best else -1)
        c_sec.append(any(t in sec for t in hits))
    u["ref_cds_contained"] = ref_ok
    u["gene_cds_contained"] = gene_ok
    u["contained_tx"] = c_tx
    u["contained_cds_nt"] = c_nt
    u["contained_sec"] = c_sec
    # ref_tx with CDS rescue implies a gene hit (same gene); guard against ref_tx of another gene
    bad = u["ref_cds_contained"] & ~u["gene_cds_contained"]
    if bad.any():
        log(f"note: {int(bad.sum()):,} units whose ref_tx CDS is contained but ref_tx is not a "
            f"transcript of the unit's modal gene; gene-level rescue includes them")
        u.loc[bad, "gene_cds_contained"] = True

    # ---- coordinate check
    fsm = u[(u["kind"] == "M") & (u["gene_class"] == "pc_sense") & (u["category"] == "FSM_chain")
            & (u["verdict"] == "undetermined")
            & u["ref_tx"].map(lambda t: t in cds and cds[t][3] >= MIN_CDS_NT)]
    fsm_rate = float(np.average(fsm["ref_cds_contained"], weights=fsm["n_noorf"])) \
        if len(fsm) else float("nan")
    log(f"FSM coordinate check: {fsm_rate:.4f} of reads (n units {len(fsm):,})")
    if not fsm_rate >= args.fsm_check:
        sys.exit(f"COORDINATE CHECK FAILED: FSM containment {fsm_rate:.4f} < {args.fsm_check}")

    # ---- verdicts
    u["small"] = (u["ref_cds_len"] > 0) & (u["ref_cds_len"] < MIN_CDS_NT)
    u["has_seq"] = u["seq_len"].notna()
    td2 = u["n_orf"] > 0
    td2_med = u["n_orf_med"] > 0
    lo = u["lo_aa"] >= 90
    none = pd.Series(False, index=u.index)
    off = assign(u, td2, none)
    nreg = int((off != u["verdict"]).sum())
    off_med = assign(u, td2_med, none)
    nreg_med = int((off_med != u["verdict_med"]).sum())
    u["verdict_b"] = assign(u, td2, u["gene_cds_contained"])
    u["verdict_b_ref"] = assign(u, td2, u["ref_cds_contained"])
    u["verdict_b_med"] = assign(u, td2_med, u["gene_cds_contained"])
    u["verdict_nops"] = assign(u, td2 | lo, u["gene_cds_contained"])
    resc = u["verdict_b"] == "undetermined_refcds"
    u["rescue_reason"] = ""
    u.loc[resc, "rescue_reason"] = np.where(u.loc[resc, "contained_sec"], "sec",
                                            np.where(lo[resc], "psauron", "longorfs_none"))
    u["rescue_level"] = ""
    u.loc[resc, "rescue_level"] = np.where(u.loc[resc, "ref_cds_contained"], "ref_tx", "gene")

    # ---- reads (gene class per read, as p25)
    def table(col):
        rc["v"] = rc["unit"].map(u[col]).where(rc["unit"] != "", "low_support")
        if rc["v"].isna().any():
            sys.exit("read_units has units missing from units.tsv.gz")
        return rc.pivot_table(index=["gene_class", "kind"], columns="v", values="n_noorf",
                              aggfunc="sum", fill_value=0).reindex(columns=ORDER, fill_value=0)

    u["verdict_off"] = off
    t_off = table("verdict_off")
    a_, b_ = t_off[list(by25.columns)].astype(int).sort_index(), by25.astype(int).sort_index()
    reg_tab = (list(a_.index) == list(b_.index) and a_.shape == b_.shape
               and bool((a_.values == b_.values).all())
               and int(t_off["undetermined_refcds"].sum()) == 0)
    if nreg or nreg_med or not reg_tab:
        sys.exit(f"REGRESSION FAILED vs p25: units differing {nreg} (median span {nreg_med}); "
                 f"read table equal {reg_tab}")
    log("regression vs p25: OK (rescue off == p25 on every unit and the read table)")
    u = u.drop(columns=["verdict_off"])

    tabs = {c: table(c) for c in ("verdict_b", "verdict_b_ref", "verdict_b_med", "verdict_nops")}
    rc["verdict_b"] = rc["unit"].map(u["verdict_b"]).where(rc["unit"] != "", "low_support")
    rc["verdict_nops"] = rc["unit"].map(u["verdict_nops"]).where(rc["unit"] != "", "low_support")
    rc = rc.drop(columns="v")
    ps = rc.pivot_table(index=["sample_id", "gene_class", "kind"], columns="verdict_b",
                        values="n_noorf", aggfunc="sum", fill_value=0
                        ).reindex(columns=ORDER, fill_value=0).reset_index()
    ps = ps.merge(meta[["sample_id", "tissue", "age_group", "sex"]], on="sample_id")
    ps.to_csv(os.path.join(args.outdir, "per_sample.tsv"), sep="\t", index=False)
    psn = rc.pivot_table(index=["sample_id", "gene_class", "kind"], columns="verdict_nops",
                         values="n_noorf", aggfunc="sum", fill_value=0
                         ).reindex(columns=ORDER, fill_value=0).reset_index()
    psn = psn.merge(meta[["sample_id", "tissue", "age_group", "sex"]], on="sample_id")
    psn.to_csv(os.path.join(args.outdir, "per_sample_nops.tsv"), sep="\t", index=False)
    tabs["verdict_b"].to_csv(os.path.join(args.outdir, "by_class.tsv"), sep="\t")
    tabs["verdict_nops"].to_csv(os.path.join(args.outdir, "by_class_nops.tsv"), sep="\t")
    rescued = u[resc].sort_values("n_noorf", ascending=False)
    rescued[["kind", "gene_class", "category", "gene_name", "ref_tx", "contained_tx",
             "contained_cds_nt", "rescue_reason", "rescue_level", "lo_aa", "n_noorf",
             "n_all_reads"]].to_csv(os.path.join(args.outdir, "rescued_units.tsv"), sep="\t")
    u.drop(columns=["small", "has_seq"]).to_csv(os.path.join(args.outdir, "units.tsv.gz"),
                                                sep="\t")

    # ---- summary
    out = ["p25b: annotated-CDS rescue of p25 non_productive calls (16 brain)",
           "regression vs p25 (rescue off): OK on every unit (primary and median span) and on "
           "the read table",
           f"coordinate check: FSM_chain pc_sense undetermined units containing their ref CDS "
           f"{fsm_rate:.4f} of reads (n units {len(fsm):,}; stop < {args.fsm_check})", ""]
    p25s = open(os.path.join(args.p25, "summary.txt")).read().splitlines()
    out += ["p25 positive control (biased: chains with no no-ORF read): " + p25s[1]]
    ctl = u[(u["kind"] == "M") & (u["gene_class"] == "pc_sense") & u["ref_cds_contained"]
            & ~u["small"] & u["has_seq"]]
    miss = ctl["n_orf"] == 0
    out += [f"unbiased TD2 control: pc_sense chains whose ref_tx CDS >= 273 nt is contained: "
            f"{len(ctl):,} units, TD2 finds no ORF in {int(miss.sum()):,} "
            f"({miss.mean():.4f}); reads {int(ctl.loc[miss, 'n_noorf'].sum()):,} of "
            f"{int(ctl['n_noorf'].sum()):,} ({ctl.loc[miss, 'n_noorf'].sum() / ctl['n_noorf'].sum():.4f})",
            ""]
    out += ["rescued units (verdict_b undetermined_refcds), all classes, by reason x level:"]
    g = rescued.groupby(["gene_class", "kind", "rescue_reason", "rescue_level"]).agg(
        units=("n_noorf", "size"), noorf_reads=("n_noorf", "sum"))
    out += [g.to_string(), ""]
    for name, col in (("primary verdict_b (gene level)", "verdict_b"),
                      ("sensitivity verdict_b_ref (ref_tx only)", "verdict_b_ref"),
                      ("sensitivity verdict_b_med (p25 median span + rescue on primary span)",
                       "verdict_b_med"),
                      ("sensitivity verdict_nops (LongOrfs ORF >= 90 aa counts, no PSAURON)",
                       "verdict_nops")):
        out += [f"{name}: reads by gene class x kind", tabs[col].to_string(), ""]
    p25_np = by25.loc[("pc_sense", "multi"), "non_productive"]
    out += ["pc_sense multi-exon non_productive reads: "
            f"p25 {p25_np:,} -> ref_tx rescue {tabs['verdict_b_ref'].loc[('pc_sense', 'multi'), 'non_productive']:,}"
            f" -> gene rescue (primary) {tabs['verdict_b'].loc[('pc_sense', 'multi'), 'non_productive']:,}"
            f" -> no PSAURON {tabs['verdict_nops'].loc[('pc_sense', 'multi'), 'non_productive']:,}",
            "pc_sense mono-exon non_productive reads: "
            f"p25 {by25.loc[('pc_sense', 'mono'), 'non_productive']:,} -> primary "
            f"{tabs['verdict_b'].loc[('pc_sense', 'mono'), 'non_productive']:,} -> no PSAURON "
            f"{tabs['verdict_nops'].loc[('pc_sense', 'mono'), 'non_productive']:,}", ""]
    pm = u[(u["kind"] == "M") & (u["gene_class"] == "pc_sense")]
    for a, b in (("verdict_b", "verdict_b_ref"), ("verdict_b", "verdict_b_med"),
                 ("verdict_b", "verdict_nops")):
        out.append(f"pc_sense chains: {a} vs {b} unit agreement {(pm[a] == pm[b]).mean():.4f}")
    out += ["", "pc_sense chains by p02 category x verdict_b (reads, unit-level class):",
            pm.pivot_table(index="category", columns="verdict_b", values="n_noorf",
                           aggfunc="sum", fill_value=0).to_string(), "",
            "top rescued genes (no-ORF reads):",
            rescued.groupby("gene_name")["n_noorf"].sum().sort_values(ascending=False)
            .head(25).to_string(), ""]

    def age(p, label):
        t = p[p["gene_class"] == "pc_sense"].pivot_table(index="sample_id", columns="kind",
                                                         values="non_productive", fill_value=0)
        t = t.join(meta.set_index("sample_id")[["tissue", "age_group", "n_reads_pc_sense"]])
        cols = []
        for k in ("multi", "mono"):
            if k in t:
                t[f"pct_np_{k}"] = 100 * t[k] / t["n_reads_pc_sense"]
                cols.append(f"pct_np_{k}")
        return [f"young vs old, mean % of pc_sense reads non_productive ({label}; descriptive, "
                "n = 4 vs 4, no p-values):",
                t.groupby(["tissue", "age_group"])[cols].mean().round(3).to_string(), ""]
    out += age(ps, "verdict_b") + age(psn, "verdict_nops")
    with open(os.path.join(args.outdir, "summary.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
