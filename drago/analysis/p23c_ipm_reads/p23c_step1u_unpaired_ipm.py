#!/usr/bin/env python3
"""p23c step 1u: the step-1 frame-break test for IPM without an FPM partner, against the GENCODE reference CDS.

Step 1 tested the 41,277 paired fold-set IPM against their FPM partner structure (ref_struct_id) and confirmed the
error mechanism (rule B, decided 2026-10-14: drop all_break + some_break). The 12,789 unpaired fold-set IPM have no
FPM partner (their best_ref_tx has no FPM in the AF set), so here the window ref ATG -> IPM start is taken from the
GENCODE vM36 CDS (+ stop_codon) of a reference transcript and the residues from the GENCODE translation.

Reference per IPM: best_ref_tx if the IPM start lies in its CDS, in frame, on a Met and the transcript is not
cds_start_NF; otherwise the compatible coding transcript of the same gene whose CDS shares the most of the IPM's
downstream CDS (tie: longest CDS). No compatible transcript -> verdict no_ref.

Positive control: the same GTF-based code is run on the paired IPM too and its verdicts compared with step 1
(ipm_struct_verdict.tsv, FPM partner blocks). Built-in checks: GTF blocks vs FPM structure keys, CDS length vs
translation length, FPM AA vs GENCODE translation, intron convention of chain_key (as in step 1).

Outputs: ipm_unpaired_read_windows.tsv.gz, ipm_unpaired_verdict.tsv (unpaired structures),
control_paired_gtf_verdict.tsv, summary_unpaired.txt.
"""
import gzip
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
INP = HOME / "af3/inputs"
OUT = HOME / "analysis/p23c_ipm_reads"
COLLAPSED = OUT / "data/collapsed_proteins.tsv.gz"
GTF = HOME / "ref/gencode.vM36.primary_assembly.annotation.gtf.gz"
TRANSL = HOME / "ref/gencode.vM36.pc_translations.fa.gz"
STEP1 = OUT / "ipm_struct_verdict.tsv"
STEP1_SUMMARY = OUT / "summary.txt"
SQ = HOME / "analysis/t4_sqanti3/af_set_sqanti3.tsv"
WAVES = HOME / "af3/w1/waves.tsv"
TOL = 3
SEED = 20261014
rng = np.random.default_rng(SEED)

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


def parse_blocks(key):
    _, chrom, strand, blk = key.split("|")
    blocks = [tuple(int(x) for x in b.split("-")) for b in blk.split(",")]
    return chrom, strand, sorted(blocks)


def cds_start(blocks, strand):
    return blocks[0][0] if strand == "+" else blocks[-1][1]


def g2c(g, blocks, strand, tol=0):
    order = blocks if strand == "+" else blocks[::-1]
    acc = 0
    best = None
    for s, e in order:
        if s - tol <= g <= e + tol:
            gg = min(max(g, s), e)
            off = acc + (gg - s if strand == "+" else e - gg)
            if s <= g <= e:
                return off
            best = off if best is None else best
        acc += e - s + 1
    return best


def cds_len(blocks):
    return sum(e - s + 1 for s, e in blocks)


def introns_of(blocks):
    return [(blocks[i][1] + 1, blocks[i + 1][0] - 1) for i in range(len(blocks) - 1)]


INTRON_RE = re.compile(r"(\d+)-(\d+)")


def parse_chain(chain):
    if not isinstance(chain, str) or not chain:
        return []
    body = chain.split(":", 1)[1] if ":" in chain else chain
    return [(int(a), int(b)) for a, b in INTRON_RE.findall(body)]


def parse_indels(s):
    if not isinstance(s, str) or s in ("", ".", "NA"):
        return []
    out = []
    for tok in s.split(","):
        p, n = tok.split(":")
        out.append((int(p), int(n)))
    return out


def read_fasta(path):
    seqs, name, buf = {}, None, []
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def merge_blocks(bl):
    bl = sorted(bl)
    out = [list(bl[0])]
    for s, e in bl[1:]:
        if s <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out]


# ---------------------------------------------------------------- GENCODE reference CDS + translations
ATTR = re.compile(r'(\S+) "([^"]*)"')
cds = defaultdict(list)
stop = defaultdict(list)
tx_info = {}
start_nf = set()
with gzip.open(GTF, "rt") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if f[2] not in ("CDS", "stop_codon"):
            continue
        at = dict(ATTR.findall(f[8]))
        tid = at["transcript_id"]
        (cds if f[2] == "CDS" else stop)[tid].append((int(f[3]), int(f[4])))
        tx_info[tid] = (at["gene_id"], f[0], f[6])
        if 'tag "cds_start_NF"' in f[8] or 'tag "mRNA_start_NF"' in f[8]:
            start_nf.add(tid)
ref_blocks = {}
for tid, bl in cds.items():
    ref_blocks[tid] = merge_blocks(bl + stop.get(tid, []))
gene_tx = defaultdict(list)
for tid, (gid, _, _) in tx_info.items():
    gene_tx[gid].append(tid)
log(f"GENCODE coding transcripts {len(ref_blocks):,} ({sum(1 for t in ref_blocks if t in stop):,} with stop_codon); "
    f"start_NF {len(start_nf):,}")

tr = {}
for name, seq in read_fasta(TRANSL).items():
    tr[name.split("|")[1]] = seq.rstrip("*")
log(f"GENCODE translations {len(tr):,}")

# ---------------------------------------------------------------- structures
st = pd.read_csv(INP / "structures.tsv", sep="\t",
                 usecols=["struct_id", "in_af_set", "category_cds", "starts_M", "has_stop", "ref_struct_id",
                          "best_ref_tx", "gene_id", "protein_subtype", "n_reads", "n_proteins", "aa_len", "key"])
fold = st[st.in_af_set & st.starts_M & st.has_stop].copy()
log(f"fold set {len(fold):,}")
ipm_all = fold[fold.category_cds == "IPM"].copy()
ipm_all["paired"] = ipm_all.ref_struct_id.notna()
log(f"fold-set IPM {len(ipm_all):,}: paired {ipm_all.paired.sum():,}, unpaired {(~ipm_all.paired).sum():,}")
fpm = fold[fold.category_cds == "FPM"].set_index("struct_id")
aa = read_fasta(INP / "structures.fasta")

# check 1: GTF CDS(+stop) blocks of best_ref_tx == FPM structure key
m = n = 0
for sid, r in fpm.iterrows():
    t = r.best_ref_tx
    if t not in ref_blocks:
        continue
    n += 1
    m += parse_blocks(r.key)[2] == ref_blocks[t]
log(f"check GTF CDS+stop blocks == FPM key: {m:,}/{n:,} ({m / max(n, 1):.4f})")
assert m / max(n, 1) > 0.95, "GTF CDS blocks do not reproduce FPM structure keys"

# check 2: translation consistent with CDS length; FPM AA == translation
# with stop_codon: CDS+stop = 3*(aa+1); cds_end_NF (no stop_codon): floor(CDS/3) = aa
lenok = {t: cds_len(b) // 3 - (t in stop) == len(tr[t]) for t, b in ref_blocks.items() if t in tr}
log(f"check CDS length consistent with translation: {np.mean(list(lenok.values())):.4f} of {len(lenok):,} transcripts")
fa = [(aa.get(s), tr.get(t)) for s, t in zip(fpm.index, fpm.best_ref_tx)]
fa = [(a, b) for a, b in fa if a and b]
log(f"check FPM AA == GENCODE translation of best_ref_tx: {np.mean([a.rstrip('*') == b for a, b in fa]):.4f} "
    f"(n={len(fa):,})")


# ---------------------------------------------------------------- reference choice per IPM
def suffix_shared_nt(ib, rb, strand, ipm_g):
    """nt of the IPM CDS (from its start) that lie in the reference CDS blocks, contiguous from the start."""
    rset = rb
    shared = 0
    order = ib if strand == "+" else ib[::-1]
    for s, e in order:
        ok = any(rs <= s and e <= re_ for rs, re_ in rset)
        if not ok:
            break
        shared += e - s + 1
    return shared


def compatible(t, ipm_g, strand):
    if t not in ref_blocks or t not in tr or t in start_nf or not lenok.get(t, False):
        return None
    rb = ref_blocks[t]
    off = g2c(ipm_g, rb, strand)
    if off is None or off % 3 or off == 0:
        return None
    a = off // 3
    if a >= len(tr[t]) or tr[t][a] != "M":
        return None
    return off


ref_rows = []
for s in ipm_all.itertuples(index=False):
    _, strand, ib = parse_blocks(s.key)
    ipm_g = cds_start(ib, strand)
    choice, src = None, "no_ref"
    off = compatible(s.best_ref_tx, ipm_g, strand)
    if off is not None:
        choice, src = s.best_ref_tx, "best_ref_tx"
    else:
        cands = []
        for t in gene_tx.get(s.gene_id, []):
            o = compatible(t, ipm_g, strand)
            if o is not None:
                cands.append((suffix_shared_nt(ib, ref_blocks[t], strand, ipm_g), cds_len(ref_blocks[t]), t))
        if cands:
            choice, src = max(cands)[2], "other_tx"
    rec = dict(struct_id=s.struct_id, ref_tx=choice, ref_source=src)
    if choice:
        rb = ref_blocks[choice]
        o = g2c(ipm_g, rb, strand)
        rec["ipm_off"] = o
        rec["aa_suffix_match"] = aa[s.struct_id].rstrip("*") == tr[choice][o // 3:]
        rec["ipm_blocks_suffix"] = suffix_shared_nt(ib, rb, strand, ipm_g) == cds_len(ib)
    ref_rows.append(rec)
refs = pd.DataFrame(ref_rows).set_index("struct_id")
ipm_all = ipm_all.set_index("struct_id").join(refs)
for lab, sub in (("paired", ipm_all[ipm_all.paired]), ("unpaired", ipm_all[~ipm_all.paired])):
    log(f"reference choice [{lab}]:", sub.ref_source.value_counts().to_dict(),
        f"| AA = clean suffix of ref: {sub.aa_suffix_match.dropna().astype(bool).mean():.4f}",
        f"| CDS blocks inside ref: {sub.ipm_blocks_suffix.dropna().astype(bool).mean():.4f}")

# ---------------------------------------------------------------- reads
p2s = pd.read_csv(INP / "protein_to_structure.tsv.gz", sep="\t", usecols=["protein_id", "struct_id"])
p2s = p2s[p2s.struct_id.isin(ipm_all.index)]
prot2struct = dict(zip(p2s.protein_id, p2s.struct_id))
log(f"proteins in fold-set IPM structures: {len(prot2struct):,}")
cols = ["protein_id", "representative_read_id", "representative_sample", "n_reads", "chrom", "strand",
        "aln_start", "aln_end", "chain_key", "indel_gpos"]
reads = []
for ch in pd.read_csv(COLLAPSED, sep="\t", usecols=cols, chunksize=500_000,
                      dtype={"chain_key": str, "indel_gpos": str}):
    k = ch.protein_id.isin(prot2struct.keys())
    if k.any():
        reads.append(ch[k])
reads = pd.concat(reads, ignore_index=True)
reads["struct_id"] = reads.protein_id.map(prot2struct)
log(f"matched proteins {len(reads):,} of {len(prot2struct):,}")
assert len(reads) == len(prot2struct)

# intron convention of chain_key vs reference blocks (calibrated on reads of genome-clean, ref-compatible IPM)
cal = reads.merge(ipm_all[ipm_all.ref_tx.notna() & ipm_all.ipm_blocks_suffix.fillna(False).astype(bool)][["key"]],
                  left_on="struct_id", right_index=True).head(20000)
best = None
for ds in (-1, 0, 1):
    for de in (-1, 0, 1):
        hit = tot = 0
        for chain, key in zip(cal.chain_key, cal.key):
            ri = {(a + ds, b + de) for a, b in parse_chain(chain)}
            ki = introns_of(parse_blocks(key)[2])
            tot += len(ki)
            hit += sum(1 for x in ki if x in ri)
        if best is None or hit > best[0]:
            best = (hit, tot, ds, de)
hit, tot, DS, DE = best
log(f"intron convention: chain shifted by ({DS:+d},{DE:+d}) matches {hit:,}/{tot:,} IPM CDS introns "
    f"({hit / max(tot, 1):.4f})")
assert hit / max(tot, 1) > 0.95


def read_introns(chain):
    return [(a + DS, b + DE) for a, b in parse_chain(chain)]


# baseline frame-breaking indel rate from step 1 (all rep reads, >=2-read rep reads)
txt = STEP1_SUMMARY.read_text()
lam = {t: float(re.search(rf"baseline rep reads \[{t}\].*?frame-breaking/kb ([\d.]+)", txt).group(1)) / 1000
       for t in ("all", "ge2")}
log(f"baseline frame-breaking/kb from step 1: all {1000 * lam['all']:.2f}, >=2-read {1000 * lam['ge2']:.2f}")

# ---------------------------------------------------------------- per-read window test (GTF reference)
rows = []
for r in reads.itertuples(index=False):
    s = ipm_all.loc[r.struct_id]
    rec = dict(struct_id=r.struct_id, paired=s.paired, protein_id=r.protein_id, read_id=r.representative_read_id,
               sample=r.representative_sample, prot_reads=r.n_reads, ref_tx=s.ref_tx)
    if not isinstance(s.ref_tx, str):
        rec["cover"] = "no_ref"
        rows.append(rec)
        continue
    _, strand, ib = parse_blocks(s.key)
    rb = ref_blocks[s.ref_tx]
    seq = tr[s.ref_tx]
    atg = cds_start(rb, strand)
    ipm_g = cds_start(ib, strand)
    ipm_off = int(s.ipm_off)
    ipm_aa = ipm_off // 3
    rec["ipm_off"], rec["ipm_aa"] = ipm_off, ipm_aa
    lo, hi = (atg, ipm_g - 1) if strand == "+" else (ipm_g + 1, atg)
    five = r.aln_start if strand == "+" else r.aln_end
    covers_atg = (five <= atg) if strand == "+" else (five >= atg)
    f_in = {x for x in introns_of(rb) if lo <= x[0] and x[1] <= hi}
    r_in = {x for x in read_introns(r.chain_key) if x[0] <= hi and x[1] >= lo}
    if not covers_atg:
        rec["cover"] = "read_5p_downstream_of_ref_atg"
    elif r_in != f_in:
        rec["cover"] = "read_splicing_differs_in_window"
    else:
        rec["cover"] = "ok"
    rec["win_nt"] = ipm_off
    win = []
    for g, ln in parse_indels(r.indel_gpos):
        c = g2c(g, rb, strand, tol=TOL)
        if c is not None and 0 <= c < ipm_off:
            win.append((c, ln, g))
    rec["n_indel_win"] = len(win)
    rec["n_fs_win"] = sum(1 for _, ln, _ in win if ln % 3)
    rec["net_shift_mod3"] = sum(ln for _, ln, _ in win) % 3
    cum, brk = 0, None
    for c, ln, g in sorted(win, reverse=True):
        cum += ln
        if cum % 3:
            brk = (c, g)
            break
    if brk is not None:
        b_aa = brk[0] // 3
        rec["break_off"], rec["break_gpos"], rec["break_aa"] = brk[0], brk[1], b_aa
        rec["mets_between"] = seq[b_aa + 1:ipm_aa].count("M")
        u_aa = int(rng.integers(0, ipm_off)) // 3
        rec["null_mets_between"] = seq[u_aa + 1:ipm_aa].count("M")
    rows.append(rec)
res = pd.DataFrame(rows)


def verdicts(res, ids):
    ok = res[res.cover == "ok"].copy()
    ok["has_break"] = ok.break_off.notna()
    g = ok.groupby("struct_id").agg(n_cov=("has_break", "size"), n_break=("has_break", "sum"))
    g["verdict"] = np.select([g.n_break == g.n_cov, g.n_break == 0], ["all_break", "no_break"], "some_break")
    out = pd.DataFrame(index=pd.Index(ids, name="struct_id")).join(g)
    main = res.groupby("struct_id").cover.agg(lambda x: x.value_counts().index[0])
    out = out.join(main.rename("cover_main"))
    noref = out.cover_main == "no_ref"
    out["verdict"] = np.where(noref, "no_ref", out.verdict.fillna("no_covering_read"))
    b = ok[ok.has_break]
    sh = b.groupby("struct_id").break_gpos.agg(["size", "nunique"])
    sh = sh[sh["size"] >= 2]
    out = out.join((sh["nunique"] == 1).rename("break_shared"))
    return out, ok


def report(tag, res, ids):
    out, ok = verdicts(res, ids)
    log(f"\n== {tag} ==")
    log(f"rep reads {len(res):,} ({res.struct_id.nunique():,} structures)")
    log("window coverage:", res.cover.value_counts().to_dict())
    log(f"covering reads {len(ok):,}; median window {ok.win_nt.median():.0f} nt")
    if len(ok):
        pe = (1 - np.exp(-lam["all"] * ok.win_nt)).mean()
        pe2 = (1 - np.exp(-lam["ge2"] * ok.win_nt)).mean()
        log(f"  with a frame break in the window: {ok.has_break.mean():.4f}  "
            f"(expected from baseline rate: all {pe:.4f}, >=2-read {pe2:.4f})")
        b = ok[ok.has_break]
        if len(b):
            log(f"  break reads: IPM start is the first ref Met after the break: {(b.mets_between == 0).mean():.4f}  "
                f"(uniform random break: {(b.null_mets_between == 0).mean():.4f})")
            log(f"  median distance break -> IPM start {np.median(b.ipm_aa - b.break_aa):.0f} aa")
    log("verdict:", out.verdict.value_counts().to_dict())
    nc = out[out.verdict == "no_covering_read"]
    log("  no_covering_read by main read status:", nc.cover_main.value_counts().to_dict())
    s2 = out.break_shared.dropna()
    log(f"structures with >=2 break reads: {len(s2):,}; break at the same genomic position in all: "
        f"{s2.mean() if len(s2) else float('nan'):.4f}")
    return out


un_ids = ipm_all.index[~ipm_all.paired]
pa_ids = ipm_all.index[ipm_all.paired]
res[~res.paired].to_csv(OUT / "ipm_unpaired_read_windows.tsv.gz", sep="\t", index=False)

# positive control: paired IPM, GTF reference vs step-1 FPM-partner verdicts
ctl = report("CONTROL: paired IPM, GTF reference", res[res.paired], pa_ids)
s1 = pd.read_csv(STEP1, sep="\t", usecols=["struct_id", "verdict"]).set_index("struct_id")
ctl = ctl.join(s1.verdict.rename("verdict_step1"))
ctl = ctl.join(ipm_all[["ref_tx", "ref_source", "best_ref_tx"]])
ctl.to_csv(OUT / "control_paired_gtf_verdict.tsv", sep="\t")
log("control: GTF verdict x step-1 verdict")
log(pd.crosstab(ctl.verdict, ctl.verdict_step1).to_string())
same = ctl[ctl.ref_source == "best_ref_tx"]
log(f"control agreement (ref = best_ref_tx, n={len(same):,}): {(same.verdict == same.verdict_step1).mean():.4f}; "
    f"rule-B drop agreement: "
    f"{(same.verdict.isin(['all_break', 'some_break']) == same.verdict_step1.isin(['all_break', 'some_break'])).mean():.4f}")

# unpaired
un = report("UNPAIRED fold-set IPM, GTF reference", res[~res.paired], un_ids)
un = un.join(ipm_all[["gene_id", "ref_tx", "ref_source", "best_ref_tx", "aa_suffix_match", "ipm_blocks_suffix",
                      "protein_subtype", "n_reads", "aa_len"]])
sq = pd.read_csv(SQ, sep="\t", usecols=["struct_id", "sq", "why"]).set_index("struct_id")
un = un.join(sq).join(pd.read_csv(WAVES, sep="\t").set_index("struct_id"))
un.to_csv(OUT / "ipm_unpaired_verdict.tsv", sep="\t")
log("\nunpaired verdict x reference source:")
log(pd.crosstab(un.ref_source, un.verdict).to_string())
log("\nunpaired verdict x protein_subtype:")
log(pd.crosstab(un.protein_subtype, un.verdict).to_string())
log("\nunpaired verdict x SQANTI3 class:")
log(pd.crosstab(un.sq.fillna("NA"), un.verdict).to_string())
log("\nunpaired waves:", un.wave.value_counts().to_dict())
log(f"rule B (all_break + some_break) would drop {un.verdict.isin(['all_break', 'some_break']).sum():,} "
    f"of {len(un):,} unpaired IPM")

(OUT / "summary_unpaired.txt").write_text("\n".join(log_lines) + "\n")
