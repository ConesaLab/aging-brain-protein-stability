#!/usr/bin/env python3
"""p24c: why do FSM-chain reads of protein-coding genes have no ORF?

p24b found 1,130,964 pc_sense FSM_chain reads with undetermined_reason == no_orf (99.5%
keep_A, 70% of pc_sense keep_A). An FSM read shares the full junction chain of an annotated
transcript, so a missing ORF needs a cause. p24c splits pc_sense no-ORF reads into ordered,
exclusive buckets (first match wins), per p02 category:

  no_ref_tx            p02 matched no transcript (NNC, most NIC): nothing to compare with
  noncoding_ref        every transcript the chain matches lacks a CDS (p02 best_tx prefers
                       a CDS transcript, so ref_cds_len == -1 means none of them has one)
  ref_cds_short        matched CDS shorter than TD2's 90-aa minimum (ref_cds_len < 273 nt,
                       terminator included; +-1 codon at the cutoff)
  longorf_scored_out   TD2.LongOrfs found an ORF >= 90 aa on the read, so the read lost it
                       in TD2.Predict (PSAURON < 0.5, p03 -P 0.5). Only with --longorfs-dir.
  ref_start_not_in_read  annotated start codon does not map into the read (5' truncated)
  ref_frame_broken     both codons map but the read-space CDS span is off-frame (p04
                       ref_frame_broken: indel inside the CDS)
  other                none of the above

Population: pc_sense reads exactly as p24b (gene_type protein_coding from --ref-gtf, p02
gene_id, locus_class not antisense). ORF reads of the same categories are tabulated with
the same reference fields as a control (they must be mostly coding_ref).

Outputs in --outdir: cascade.tsv (category x bucket, no-ORF reads), ref_fields.tsv
(category x orf_status: reference-side marginals), ref_tx_type.tsv (category x orf_status x
transcript_type of p02 ref_tx), fsm_genes.tsv (FSM_chain pc_sense reads per gene),
per_sample.tsv (FSM no-ORF buckets per sample), summary.txt.
"""
import argparse
import glob
import gzip
import os
import re
import subprocess
import sys
from collections import Counter

import pandas as pd

CHAIN_COLS = ["read_id", "aln_len", "n_jxn", "category", "gene_id", "gene_name",
              "locus_class", "ref_tx", "ref_cds_start_readpos", "ref_cds_end_readpos",
              "ref_cds_len", "n_ins", "n_del"]
FEAT_COLS = ["read_id", "strand_src", "ref_frame_broken", "undetermined_reason"]
CATS = ["FSM_chain", "ISM_chain", "NIC", "NNC", "mono_exon"]
BUCKETS = ["no_ref_tx", "noncoding_ref", "ref_cds_short", "longorf_scored_out",
           "ref_start_not_in_read", "ref_frame_broken", "other"]
MIN_CDS_NT = 273            # 90 aa + terminator; TD2.LongOrfs default -m 90
INCOMPLETE_TAGS = {"cds_start_NF", "cds_end_NF", "mRNA_start_NF", "mRNA_end_NF"}
RE_ATTR = {k: re.compile(rf'{k} "([^"]+)"') for k in
           ("gene_id", "gene_type", "transcript_id", "transcript_type")}
RE_TAG = re.compile(r'tag "([^"]+)"')
# TD2 header ends in READ:START-END(STRAND), like the .TD2.pep header p03 parses. The read
# id contains '/' but never ':', so the last ':' splits it off.
RE_COORDS = re.compile(r"(\S+):(\d+)-(\d+)\(([+-])\)\s*$")
RE_LEN = re.compile(r"len:(\d+)")


def read_gtf(path):
    opener = gzip.open if path.endswith(".gz") else open
    gtype, tx = {}, {}
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 8)
            if len(p) < 9:
                continue
            if p[2] == "gene":
                g, t = RE_ATTR["gene_id"].search(p[8]), RE_ATTR["gene_type"].search(p[8])
                if g and t:
                    gtype[g.group(1)] = t.group(1)
            elif p[2] == "transcript":
                t, tt = (RE_ATTR["transcript_id"].search(p[8]),
                         RE_ATTR["transcript_type"].search(p[8]))
                if t:
                    tags = set(RE_TAG.findall(p[8]))
                    tx[t.group(1)] = (tt.group(1) if tt else "NA",
                                      bool(tags & INCOMPLETE_TAGS))
    if not gtype or not tx:
        sys.exit(f"no gene/transcript records with types in {path}")
    return gtype, tx


def find_longorfs(d, sid):
    hits = sorted(glob.glob(os.path.join(d, sid, "**", "longest_orfs.pep*"), recursive=True))
    return hits[0] if hits else None


def scan_longorfs(path, targets):
    """targets: read_id -> 0-based ref start readpos (-1 if unmapped).
    Returns read_id -> [n_orfs, max_aa, inframe_ref_start], or a str on a parse failure."""
    if path.endswith(".gz"):
        src = (l for l in gzip.open(path, "rt") if l.startswith(">"))
        proc = None
    else:
        proc = subprocess.Popen(["grep", "^>", path], stdout=subprocess.PIPE, text=True)
        src = proc.stdout
    res, n_hdr = {}, 0
    for line in src:
        n_hdr += 1
        m = RE_COORDS.search(line)
        if not m:
            if proc:
                proc.kill()
            return f"unparsed LongOrfs header in {path}: {line.strip()[:160]}"
        rid = m.group(1)
        if rid not in targets:
            continue
        s, e = int(m.group(2)) - 1, int(m.group(3)) - 1
        if s > e:
            s, e = e, s
        ml = RE_LEN.search(line)
        aa = int(ml.group(1)) if ml else (e - s + 1) // 3
        r = res.setdefault(rid, [0, 0, False])
        r[0] += 1
        r[1] = max(r[1], aa)
        rs = targets[rid]
        if m.group(4) == "+" and rs >= 0 and s <= rs <= e and (rs - s) % 3 == 0:
            r[2] = True
    if proc:
        proc.wait()
        if proc.returncode not in (0, 1):
            return f"grep failed on {path} (exit {proc.returncode})"
    if n_hdr == 0:
        return f"no headers in {path}"
    return res


def bucket(df, use_lo):
    b = pd.Series("other", index=df.index)
    # assigned in reverse priority so the first rule in BUCKETS wins
    b[df["ref_frame_broken"]] = "ref_frame_broken"
    b[df["ref_start_rp"] < 0] = "ref_start_not_in_read"
    if use_lo:
        b[df["lo_n"] > 0] = "longorf_scored_out"
    b[df["ref_cds_len"] < MIN_CDS_NT] = "ref_cds_short"
    b[df["ref_cds_len"] <= 0] = "noncoding_ref"
    b[df["ref_tx"] == ""] = "no_ref_tx"
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--chains-dir", required=True)
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--ref-gtf", required=True)
    ap.add_argument("--longorfs-dir", default="",
                    help="p03 TD2 work dir root (<dir>/<sample>/.../longest_orfs.pep); "
                         "optional, the longorf_scored_out bucket is skipped without it")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    gtypes, txinfo = read_gtf(args.ref_gtf)
    print(f"GTF: {len(gtypes):,} genes, {len(txinfo):,} transcripts", flush=True)
    samples = pd.read_csv(args.samples, sep="\t")

    lo_paths, lo_note = {}, "not requested"
    if args.longorfs_dir:
        lo_paths = {s: find_longorfs(args.longorfs_dir, s) for s in samples["sample_id"]}
        miss = [s for s, p in lo_paths.items() if p is None]
        if miss:
            lo_note = f"DISABLED: no longest_orfs.pep for {len(miss)} samples, e.g. {miss[:3]}"
            lo_paths = {}
        else:
            lo_note = f"found for all {len(lo_paths)} samples, e.g. {next(iter(lo_paths.values()))}"
    print(f"LongOrfs: {lo_note}", flush=True)
    use_lo = bool(lo_paths)

    parts, n_noorf_all = [], 0
    for _, r in samples.iterrows():
        sid = r["sample_id"]
        ch = pd.read_csv(os.path.join(args.chains_dir, f"{sid}.chains.tsv.gz"), sep="\t",
                         usecols=CHAIN_COLS, keep_default_na=False,
                         dtype={c: str for c in ["gene_id", "gene_name", "locus_class",
                                                 "ref_tx", "category"]})
        ft = pd.read_csv(os.path.join(args.features_dir, f"{sid}.features.tsv.gz"), sep="\t",
                         usecols=FEAT_COLS, dtype=str, keep_default_na=False)
        if len(ch) != len(ft):
            sys.exit(f"{sid}: {len(ch):,} chain rows vs {len(ft):,} feature rows")
        df = ch.merge(ft, on="read_id", how="left", validate="one_to_one")
        if df["undetermined_reason"].isna().any():
            sys.exit(f"{sid}: chain reads missing from features")
        sm = pd.read_csv(os.path.join(args.features_dir, "summaries", f"{sid}.summary.tsv"),
                         sep="\t")
        no = df["undetermined_reason"] == "no_orf"
        if int(sm["n_no_orf"].iloc[0]) != int(no.sum()):
            sys.exit(f"{sid}: p04 summary n_no_orf {sm['n_no_orf'].iloc[0]} != {no.sum()}")
        n_noorf_all += int(no.sum())

        has_gene = df["gene_id"] != ""
        missing = set(df.loc[has_gene, "gene_id"]) - gtypes.keys()
        if missing:
            sys.exit(f"{sid}: {len(missing):,} gene_ids not in the GTF, e.g. {sorted(missing)[:3]}")
        gt = df["gene_id"].map(gtypes).fillna("")
        pc = (gt == "protein_coding") & (df["locus_class"] != "antisense")   # p24b pc_sense
        df = df[pc].copy()
        df["no_orf"] = no[pc]

        has_tx = df["ref_tx"] != ""
        missing = set(df.loc[has_tx, "ref_tx"]) - txinfo.keys()
        if missing:
            sys.exit(f"{sid}: {len(missing):,} ref_tx not in the GTF, e.g. {sorted(missing)[:3]}")
        df["ref_tx_type"] = df["ref_tx"].map(lambda t: txinfo[t][0] if t else "")
        df["ref_incomplete"] = df["ref_tx"].map(lambda t: txinfo[t][1] if t else False)
        df["ref_start_rp"] = pd.to_numeric(df.pop("ref_cds_start_readpos")).astype("int64")
        df["ref_end_rp"] = pd.to_numeric(df.pop("ref_cds_end_readpos")).astype("int64")
        df["ref_cds_len"] = pd.to_numeric(df["ref_cds_len"]).astype("int64")
        # p04 writes int(ref_frame_broken), i.e. "0"/"1". v1 compared with "True" and
        # silently emptied this bucket (fix 2026-10-28); anything else now stops the run.
        bad = set(df["ref_frame_broken"].unique()) - {"0", "1"}
        if bad:
            sys.exit(f"{sid}: ref_frame_broken values not 0/1: {sorted(bad)[:5]}")
        df["ref_frame_broken"] = df["ref_frame_broken"] == "1"
        df["indels_per_kb"] = 1000 * (df.pop("n_ins") + df.pop("n_del")) / df["aln_len"].clip(lower=1)

        df["lo_n"], df["lo_max_aa"], df["lo_inframe_ref_start"] = 0, 0, False
        if use_lo:
            tg = df.loc[df["no_orf"]]
            got = scan_longorfs(lo_paths[sid], dict(zip(tg["read_id"], tg["ref_start_rp"])))
            if isinstance(got, str):
                print(f"LongOrfs DISABLED: {got}", flush=True)
                lo_note, use_lo = f"DISABLED during run: {got}", False
                for p in parts:
                    p[["lo_n", "lo_max_aa", "lo_inframe_ref_start"]] = [0, 0, False]
            else:
                lo = pd.DataFrame.from_dict(got, orient="index",
                                            columns=["lo_n", "lo_max_aa", "lo_inframe_ref_start"])
                ix = df["read_id"]
                df["lo_n"] = ix.map(lo["lo_n"]).fillna(0).astype(int).values
                df["lo_max_aa"] = ix.map(lo["lo_max_aa"]).fillna(0).astype(int).values
                df["lo_inframe_ref_start"] = ix.map(lo["lo_inframe_ref_start"]).eq(True).values

        df["sample_id"] = sid
        df = df.drop(columns=["read_id", "locus_class"])
        for c in ["category", "gene_id", "gene_name", "ref_tx", "ref_tx_type", "strand_src",
                  "undetermined_reason", "sample_id"]:
            df[c] = df[c].astype("category")
        parts.append(df)
        print(f"  {sid:<24} pc_sense {len(df):>9,}  no-ORF {int(df['no_orf'].sum()):>8,}  "
              f"FSM no-ORF {int((df['no_orf'] & (df['category'] == 'FSM_chain')).sum()):>8,}",
              flush=True)

    d = pd.concat(parts, ignore_index=True)
    for c in ["category", "gene_id", "gene_name", "ref_tx", "ref_tx_type", "strand_src",
              "sample_id"]:
        d[c] = d[c].astype(str)
    d["orf_status"] = d["no_orf"].map({True: "no_orf", False: "orf"})
    d["bucket"] = bucket(d, use_lo)
    d.loc[~d["no_orf"], "bucket"] = ""
    d["ref_class"] = "coding"
    d.loc[d["ref_cds_len"] < MIN_CDS_NT, "ref_class"] = "coding_short"
    d.loc[d["ref_cds_len"] <= 0, "ref_class"] = "noncoding_ref"
    d.loc[d["ref_tx"] == "", "ref_class"] = "no_ref_tx"
    no = d[d["no_orf"]]

    # ---- tables -------------------------------------------------------------------------
    cas = pd.crosstab(no["category"], no["bucket"]).reindex(index=CATS, columns=BUCKETS,
                                                            fill_value=0)
    cas.insert(0, "n_no_orf", cas.sum(axis=1))
    cas.to_csv(os.path.join(args.outdir, "cascade.tsv"), sep="\t")

    coding = d["ref_class"] == "coding"
    both = coding & (d["ref_start_rp"] >= 0) & (d["ref_end_rp"] >= 0)
    rf = d.assign(noncoding_ref=d["ref_class"] == "noncoding_ref",
                  coding_short=d["ref_class"] == "coding_short",
                  no_ref_tx=d["ref_class"] == "no_ref_tx",
                  ref_incomplete=d["ref_incomplete"] & coding,
                  coding_ref=coding, start_in_read=coding & (d["ref_start_rp"] >= 0),
                  both_codons=both, frame_broken_of_both=both & d["ref_frame_broken"],
                  strand_src_not_chain=d["strand_src"] != "chain") \
        .groupby(["category", "orf_status"]) \
        .agg(n=("no_orf", "size"), no_ref_tx=("no_ref_tx", "sum"),
             noncoding_ref=("noncoding_ref", "sum"), coding_short=("coding_short", "sum"),
             coding_ref=("coding_ref", "sum"), ref_incomplete=("ref_incomplete", "sum"),
             start_in_read=("start_in_read", "sum"), both_codons=("both_codons", "sum"),
             frame_broken_of_both=("frame_broken_of_both", "sum"),
             strand_src_not_chain=("strand_src_not_chain", "sum"),
             med_aln_len=("aln_len", "median"), med_indels_per_kb=("indels_per_kb", "median"))
    rf = rf.reindex([(c, s) for c in CATS for s in ["no_orf", "orf"]]).dropna(how="all")
    rf.to_csv(os.path.join(args.outdir, "ref_fields.tsv"), sep="\t", float_format="%.3f")

    tt = d[d["ref_tx"] != ""].groupby(["category", "orf_status", "ref_tx_type"]).size() \
        .rename("n").reset_index().sort_values(["category", "orf_status", "n"],
                                               ascending=[True, True, False])
    tt.to_csv(os.path.join(args.outdir, "ref_tx_type.tsv"), sep="\t", index=False)

    f = d[d["category"] == "FSM_chain"]
    fg = f.groupby("gene_id").agg(gene_name=("gene_name", "first"), n_fsm=("no_orf", "size"),
                                  n_fsm_no_orf=("no_orf", "sum"))
    fn = f[f["no_orf"]]
    top_tx = fn.groupby(["gene_id", "ref_tx"]).size().rename("n").reset_index() \
        .sort_values("n", ascending=False).drop_duplicates("gene_id").set_index("gene_id")
    fg["top_no_orf_ref_tx"] = top_tx["ref_tx"]
    fg["top_ref_tx_type"] = fg["top_no_orf_ref_tx"].map(
        lambda t: txinfo[t][0] if isinstance(t, str) else "")
    fg["top_bucket"] = fn.groupby("gene_id")["bucket"].agg(lambda s: s.value_counts().index[0])
    fg["med_ref_cds_len_no_orf"] = fn.groupby("gene_id")["ref_cds_len"].median()
    fg["pct_no_orf"] = 100 * fg["n_fsm_no_orf"] / fg["n_fsm"]
    fg = fg.sort_values("n_fsm_no_orf", ascending=False)
    fg.to_csv(os.path.join(args.outdir, "fsm_genes.tsv"), sep="\t", float_format="%.2f")

    meta = samples.set_index("sample_id")[["tissue", "age_group", "sex"]]
    ps = pd.crosstab(fn["sample_id"], fn["bucket"]).reindex(columns=BUCKETS, fill_value=0)
    ps.insert(0, "n_fsm_no_orf", ps.sum(axis=1))
    ps.insert(0, "n_fsm", f.groupby("sample_id").size())
    ps.insert(0, "n_pc_sense", d.groupby("sample_id").size())
    ps = meta.join(ps, how="left").fillna(0)
    ps["pct_fsm_no_orf_of_fsm"] = 100 * ps["n_fsm_no_orf"] / ps["n_fsm"].where(ps["n_fsm"] > 0)
    ps.to_csv(os.path.join(args.outdir, "per_sample.tsv"), sep="\t", float_format="%.4f")

    # ---- summary ------------------------------------------------------------------------
    def pct(k, base):
        return f"{k:>10,}  {100*k/max(base,1):6.2f}%"

    nf = len(fn)
    out = [f"p24c no-ORF reads of protein-coding genes (pc_sense), {len(samples)} samples, pooled",
           f"GTF: {args.ref_gtf} ({len(gtypes):,} genes, {len(txinfo):,} transcripts)",
           f"LongOrfs: {lo_note}",
           "",
           "regression vs p24b (must equal 14,290,692 / 3,838,686 / 1,130,964; all no-ORF 4,917,199):",
           f"  pc_sense reads              {len(d):>10,}",
           f"  pc_sense no-ORF reads       {len(no):>10,}",
           f"  FSM_chain pc_sense no-ORF   {nf:>10,}",
           f"  all no-ORF reads (p04)      {n_noorf_all:>10,}",
           "",
           "no-ORF reads, ordered exclusive buckets (first match wins, order as columns):",
           cas.to_string(),
           "",
           "same, % of each category's no-ORF reads:",
           (100 * cas[BUCKETS].div(cas["n_no_orf"].clip(lower=1), axis=0)).round(2).to_string(),
           "",
           "FSM_chain pc_sense no-ORF reads by bucket:"]
    for b in BUCKETS:
        sb = fn[fn["bucket"] == b]
        med = f"  med indels/kb {sb['indels_per_kb'].median():6.2f}" if len(sb) else ""
        out.append(f"  {b:<24} {pct(len(sb), nf)}{med}")
    out.append(f"  (FSM_chain pc_sense ORF reads, control: med indels/kb "
               f"{f.loc[~f['no_orf'], 'indels_per_kb'].median():.2f})")
    if use_lo:
        so = fn[fn["bucket"] == "longorf_scored_out"]
        out += ["", "  longorf_scored_out detail (TD2.LongOrfs ORFs on these reads):",
                f"    in-frame ORF over the annotated start codon  {pct(int(so['lo_inframe_ref_start'].sum()), len(so))}",
                f"    median longest LongOrfs ORF (aa)             {so['lo_max_aa'].median():>10.0f}",
                f"    median annotated CDS (aa, from ref_cds_len)  {(so['ref_cds_len'] / 3).median():>10.0f}",
                f"  reads with no LongOrfs ORF >= 90 aa at all: "
                f"{pct(int((fn['lo_n'] == 0).sum()), nf)}"]
    out += ["",
            "reference-side fields, FSM_chain pc_sense, no-ORF vs ORF reads (% of n; the",
            "codon/frame rows are % of coding_ref, frame_broken is % of both_codons):"]
    fr = rf.loc["FSM_chain"].T if "FSM_chain" in rf.index.get_level_values(0) else None
    if fr is not None:
        rows = []
        for k in ["no_ref_tx", "noncoding_ref", "coding_short", "coding_ref", "ref_incomplete",
                  "start_in_read", "both_codons", "frame_broken_of_both",
                  "strand_src_not_chain"]:
            base = {"ref_incomplete": "coding_ref", "start_in_read": "coding_ref",
                    "both_codons": "coding_ref", "frame_broken_of_both": "both_codons"}.get(k, "n")
            rows.append([k] + [round(100 * fr.loc[k, s] / max(fr.loc[base, s], 1), 2)
                               for s in fr.columns])
        t = pd.DataFrame(rows, columns=["field"] + list(fr.columns)).set_index("field")
        t.loc["n"] = fr.loc["n"]
        t.loc["med_aln_len"] = fr.loc["med_aln_len"]
        t.loc["med_indels_per_kb"] = fr.loc["med_indels_per_kb"]
        out.append(t.to_string())
    out += ["",
            "transcript_type of p02 ref_tx, FSM_chain pc_sense no-ORF reads (top 12):",
            fn[fn["ref_tx"] != ""]["ref_tx_type"].value_counts().head(12).to_string(),
            "",
            "same for FSM_chain pc_sense ORF reads (control, top 6):",
            f[~f["no_orf"] & (f["ref_tx"] != "")]["ref_tx_type"].value_counts().head(6).to_string(),
            "",
            "gene concentration of FSM_chain pc_sense no-ORF reads:"]
    cs = fg["n_fsm_no_orf"].cumsum()
    for k in (10, 50, 100, 500):
        if len(cs) >= k:
            out.append(f"  top {k:<4} genes  {pct(int(cs.iloc[k-1]), nf)}")
    out.append(f"  genes with >= 1 FSM no-ORF read: {int((fg['n_fsm_no_orf'] > 0).sum()):,}")
    out += ["", "top 25 genes (fsm_genes.tsv has all):",
            fg.head(25)[["gene_name", "n_fsm", "n_fsm_no_orf", "pct_no_orf", "top_no_orf_ref_tx",
                         "top_ref_tx_type", "med_ref_cds_len_no_orf", "top_bucket"]]
            .round(1).to_string(),
            "",
            "FSM no-ORF % of FSM_chain pc_sense reads, young vs old (descriptive, 4 vs 4):",
            ps.groupby(["tissue", "age_group"])["pct_fsm_no_orf_of_fsm"].mean().round(3).to_string()]
    txt = "\n".join(out) + "\n"
    with open(os.path.join(args.outdir, "summary.txt"), "w") as fh:
        fh.write(txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
