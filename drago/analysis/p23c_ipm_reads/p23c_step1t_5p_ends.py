#!/usr/bin/env python3
"""p23c step 1t: are IPM whose reads start downstream of the reference ATG 5' fragments or alternative-TSS proteins?

Target: fold-set IPM that survived rule B with verdict no_covering_read and most rep reads starting downstream of
the reference ATG (paired: step-1 verdict; unpaired: step 1u). The indel test cannot see them: the read never
covers the reference ATG. If the read is a 5'-truncated molecule (degradation / incomplete RT), TD2 takes the first
Met after its 5' end and the protein is an artifact like the no-Met structures already dropped. If the read starts
at a real alternative TSS, the truncated protein can be real.

Per rep read (one per protein; collapsed_proteins holds only the rep read):
  at_tss     5' end within 50 nt of an annotated GENCODE transcript 5' end (any transcript, same strand)
  alt_exon   read's first exon is not a 5'-cut reference exon: 5' end outside the reference transcript's exons, or
             its first intron is not a reference intron
  peak       5' ends of the other 6.3M rep reads pile up at this position: >= 2 within 10 nt and density there
             >= 5x the density 10-200 nt away (a TSS gives a peak, random truncation a flat profile)
  tss_like   any of the three
Calibration on two control groups with known status: rep reads of fold-set FPM (full-length molecules starting
upstream of the reference ATG) and rep reads of the dropped no-Met AF-set structures (5'-truncated fragments, no
Met at the ORF start). A threshold sweep over the peak rule is reported for both.
Per structure: tss_like if >= half of its 5'-downstream rep reads are tss_like, else fragment_like.
Gene-level ladder: distinct IPM start positions per reference transcript among the targets (Brk1 pattern).

Outputs: ipm_5p_reads.tsv.gz, ipm_5p_verdict.tsv, summary_5p.txt.
"""
import gzip
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
INP = HOME / "af3/inputs"
OUT = HOME / "analysis/p23c_ipm_reads"
COLLAPSED = OUT / "data/collapsed_proteins.tsv.gz"
GTF = HOME / "ref/gencode.vM36.primary_assembly.annotation.gtf.gz"
W_TSS = 50
NEAR, FLANK = 10, 200
MIN_NEAR, MIN_ENRICH = 2, 5.0
DS, DE = 1, 0   # chain_key intron convention (step 1 / 1u calibration: +1, +0 matches 100%)

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


INTRON_RE = re.compile(r"(\d+)-(\d+)")


def read_introns(chain):
    if not isinstance(chain, str) or not chain:
        return []
    body = chain.split(":", 1)[1] if ":" in chain else chain
    return sorted((int(a) + DS, int(b) + DE) for a, b in INTRON_RE.findall(body))


def parse_blocks(key):
    _, chrom, strand, blk = key.split("|")
    return chrom, strand, sorted(tuple(int(x) for x in b.split("-")) for b in blk.split(","))


# ---------------------------------------------------------------- GENCODE exons and TSS
ATTR = re.compile(r'(\S+) "([^"]*)"')
exons = defaultdict(list)
tx_strand = {}
with gzip.open(GTF, "rt") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        f = line.split("\t", 9)
        if f[2] != "exon":
            continue
        tid = ATTR.search(f[8][f[8].index("transcript_id"):]).group(2)
        exons[tid].append((int(f[3]), int(f[4])))
        tx_strand[tid] = (f[0], f[6])
tss = defaultdict(list)
ref_ex, ref_in = {}, {}
for tid, ex in exons.items():
    ex.sort()
    chrom, strand = tx_strand[tid]
    tss[(chrom, strand)].append(ex[0][0] if strand == "+" else ex[-1][1])
    ref_ex[tid] = ex
    ref_in[tid] = {(ex[i][1] + 1, ex[i + 1][0] - 1) for i in range(len(ex) - 1)}
tss = {k: np.unique(np.array(v)) for k, v in tss.items()}
log(f"GENCODE transcripts {len(exons):,}; distinct TSS {sum(len(v) for v in tss.values()):,}")

# ---------------------------------------------------------------- target and control structures
st = pd.read_csv(INP / "structures.tsv", sep="\t",
                 usecols=["struct_id", "in_af_set", "category_cds", "starts_M", "has_stop", "best_ref_tx", "key",
                          "n_reads", "n_proteins", "aa_len"])
ctl = pd.read_csv(OUT / "control_paired_gtf_verdict.tsv", sep="\t")
unp = pd.read_csv(OUT / "ipm_unpaired_verdict.tsv", sep="\t")
DOWN = "read_5p_downstream_of_ref_atg"
tp = ctl[(ctl.verdict_step1 == "no_covering_read") & (ctl.cover_main == DOWN)][["struct_id", "ref_tx"]].assign(set="paired")
tu = unp[(unp.verdict == "no_covering_read") & (unp.cover_main == DOWN)][["struct_id", "ref_tx"]].assign(set="unpaired")
tgt = pd.concat([tp, tu], ignore_index=True)
log(f"target IPM: paired {len(tp):,}, unpaired {len(tu):,}")

fpm = st[st.in_af_set & st.starts_M & st.has_stop & (st.category_cds == "FPM")][["struct_id", "best_ref_tx"]]
nomet = st[st.in_af_set & ~st.starts_M.astype(bool)][["struct_id", "best_ref_tx", "category_cds"]]
log(f"controls: fold-set FPM {len(fpm):,}; no-Met AF-set structures {len(nomet):,} "
    f"({nomet.category_cds.value_counts().to_dict()})")

groups = pd.concat([
    tgt.rename(columns={"ref_tx": "ref"}),
    fpm.rename(columns={"best_ref_tx": "ref"}).assign(set="ctl_FPM"),
    nomet[["struct_id", "best_ref_tx"]].rename(columns={"best_ref_tx": "ref"}).assign(set="ctl_noMet"),
], ignore_index=True)
assert not groups.struct_id.duplicated().any()
g_idx = groups.set_index("struct_id")

# read-level status of target reads (only the 5'-downstream reads of target structures are scored)
win = pd.concat([pd.read_csv(OUT / "ipm_read_windows.tsv.gz", sep="\t", usecols=["struct_id", "protein_id", "cover"]),
                 pd.read_csv(OUT / "ipm_unpaired_read_windows.tsv.gz", sep="\t",
                             usecols=["struct_id", "protein_id", "cover"])])
down_prot = set(win[win.struct_id.isin(tgt.struct_id) & (win.cover == DOWN)].protein_id)

p2s = pd.read_csv(INP / "protein_to_structure.tsv.gz", sep="\t", usecols=["protein_id", "struct_id"])
p2s = p2s[p2s.struct_id.isin(g_idx.index)]
prot2struct = dict(zip(p2s.protein_id, p2s.struct_id))

# ---------------------------------------------------------------- all rep-read 5' ends + the reads we score
cols = ["protein_id", "chrom", "strand", "aln_start", "aln_end", "chain_key", "n_reads"]
five_all = defaultdict(list)
keep = []
for ch in pd.read_csv(COLLAPSED, sep="\t", usecols=cols, chunksize=500_000, dtype={"chain_key": str}):
    f5 = np.where(ch.strand == "+", ch.aln_start, ch.aln_end)
    for (c, s), sub in pd.DataFrame({"c": ch.chrom, "s": ch.strand, "p": f5}).groupby(["c", "s"]):
        five_all[(c, s)].append(sub.p.to_numpy())
    k = ch.protein_id.isin(prot2struct.keys())
    if k.any():
        keep.append(ch[k].assign(five=f5[k.to_numpy()]))
five_all = {k: np.sort(np.concatenate(v)) for k, v in five_all.items()}
log(f"rep-read 5' ends pooled: {sum(len(v) for v in five_all.values()):,}")
rd = pd.concat(keep, ignore_index=True)
rd["struct_id"] = rd.protein_id.map(prot2struct)
rd["set"] = rd.struct_id.map(g_idx.set)
rd["ref"] = rd.struct_id.map(g_idx.ref)
rd = rd[(rd.set.str.startswith("ctl")) | rd.protein_id.isin(down_prot)].reset_index(drop=True)
log("scored rep reads:", rd.set.value_counts().to_dict())


# ---------------------------------------------------------------- per-read features
def count_in(arr, lo, hi):
    return int(np.searchsorted(arr, hi, "right") - np.searchsorted(arr, lo, "left"))


recs = []
for r in rd.itertuples(index=False):
    p = int(r.five)
    t = tss.get((r.chrom, r.strand))
    if t is not None and len(t):
        i = np.searchsorted(t, p)
        d = min(abs(int(t[j]) - p) for j in (i - 1, i) if 0 <= j < len(t))
    else:
        d = np.nan
    pool = five_all[(r.chrom, r.strand)]
    n_near = count_in(pool, p - NEAR, p + NEAR) - 1
    n_wide = count_in(pool, p - FLANK, p + FLANK) - 1
    n_flank = n_wide - n_near
    enrich = (n_near / (2 * NEAR + 1)) / ((n_flank + 1) / (2 * (FLANK - NEAR)))
    # first exon vs the reference transcript
    alt = np.nan
    if isinstance(r.ref, str) and r.ref in ref_ex:
        ex = ref_ex[r.ref]
        in_exon = any(s - 3 <= p <= e + 3 for s, e in ex)
        ri = read_introns(r.chain_key)
        if ri:
            first = ri[0] if r.strand == "+" else ri[-1]
            first_ok = first in ref_in[r.ref]
        else:
            first_ok = True
        alt = not (in_exon and first_ok)
    recs.append((d, n_near, n_flank, enrich, alt))
f = pd.DataFrame(recs, columns=["d_tss", "n_near", "n_flank", "enrich", "alt_exon"])
rd = pd.concat([rd, f], axis=1)
rd["at_tss"] = rd.d_tss <= W_TSS
rd["peak"] = (rd.n_near >= MIN_NEAR) & (rd.enrich >= MIN_ENRICH)
rd["alt_exon_b"] = rd.alt_exon.astype("boolean").fillna(False).astype(bool)
rd["tss_like"] = rd.at_tss | rd.peak | rd.alt_exon_b
rd.drop(columns=["chain_key"]).to_csv(OUT / "ipm_5p_reads.tsv.gz", sep="\t", index=False)

order = ["ctl_FPM", "ctl_noMet", "paired", "unpaired"]
log("\n== per rep read: feature rates ==")
tab = rd.groupby("set").agg(n=("five", "size"), at_tss=("at_tss", "mean"), peak=("peak", "mean"),
                            alt_exon=("alt_exon_b", "mean"), tss_like=("tss_like", "mean"),
                            med_d_tss=("d_tss", "median"), med_n_near=("n_near", "median")).reindex(order)
log(tab.round(4).to_string())

log("\npeak-rule sweep (fraction of reads called peak):")
sw = []
for mn in (1, 2, 4, 8):
    for me in (3.0, 5.0, 10.0):
        pk = (rd.n_near >= mn) & (rd.enrich >= me)
        sw.append(dict(min_near=mn, min_enrich=me, **pk.groupby(rd.set).mean().reindex(order).round(4).to_dict()))
log(pd.DataFrame(sw).to_string(index=False))

# ---------------------------------------------------------------- per structure
log("\n== per structure ==")
ps = rd.groupby("struct_id").agg(set=("set", "first"), n_reads_scored=("tss_like", "size"),
                                 frac_tss_like=("tss_like", "mean"), frac_at_tss=("at_tss", "mean"),
                                 frac_peak=("peak", "mean"), frac_alt_exon=("alt_exon_b", "mean"))
ps["verdict_5p"] = np.where(ps.frac_tss_like >= 0.5, "tss_like", "fragment_like")
log(pd.crosstab(ps.set, ps.verdict_5p).reindex(order).to_string())
for s in ("paired", "unpaired"):
    x = ps[ps.set == s]
    log(f"{s}: structures with >=2 scored reads {int((x.n_reads_scored >= 2).sum()):,}; "
        f"tss_like among them {(x[x.n_reads_scored >= 2].verdict_5p == 'tss_like').mean():.4f}")

# gene-level ladder: distinct IPM starts per reference transcript among targets
tk = st.set_index("struct_id").key
lad = tgt.copy()
lad["ipm_start"] = [(lambda c, s, b: b[0][0] if s == "+" else b[-1][1])(*parse_blocks(tk[x])) for x in lad.struct_id]
per_ref = lad.groupby("ref_tx").ipm_start.nunique()
log(f"\nladder: target IPM per reference transcript: median {per_ref.median():.0f}, "
    f">=3 starts {(per_ref >= 3).sum():,} of {len(per_ref):,} transcripts "
    f"({lad[lad.ref_tx.isin(per_ref[per_ref >= 3].index)].shape[0]:,} structures)")
lad = lad.join(lad.groupby("ref_tx").ipm_start.nunique().rename("n_starts_on_ref"), on="ref_tx")
out = ps[ps.set.isin(["paired", "unpaired"])].join(lad.set_index("struct_id")[["ref_tx", "n_starts_on_ref"]])
out = out.join(st.set_index("struct_id")[["n_reads", "n_proteins", "aa_len"]])
out.to_csv(OUT / "ipm_5p_verdict.tsv", sep="\t")
log("verdict_5p x ladder (>=3 starts on the same ref):")
log(pd.crosstab(out.verdict_5p, out.n_starts_on_ref >= 3).to_string())

(OUT / "summary_5p.txt").write_text("\n".join(log_lines) + "\n")
