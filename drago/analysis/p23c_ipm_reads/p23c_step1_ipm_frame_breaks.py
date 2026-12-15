#!/usr/bin/env python3
"""p23c step 1: do read indels upstream of the IPM start explain the Met-starting IPM truncations?

T4 found 25,370 Met-starting IPM that are SQANTI3 FSM to their own best_ref_tx with the reference start codon inside
the read, yet lose a median 211 aa. If the read carries the reference start and reference splicing, TD2 (longest ORF)
should have called the full reference ORF, so something in the read breaks it between the reference ATG and the IPM
start: a frame-breaking indel (tested here), a substitution stop or a mutated ATG (step 2, needs read SEQ).

Input: collapsed_proteins.tsv.gz (p12, Garnatxa; one row per unique protein with the alignment summary of its
REPRESENTATIVE read: chain_key, indel_gpos 'gpos:+n/-n', + = read has extra bases), structures.tsv/.fasta and
protein_to_structure.tsv.gz (~/af3/inputs), af_set_sqanti3.tsv (T4), waves.tsv (W1).

Population: fold-set IPM (in_af_set, starts_M, has_stop) paired with an FPM partner (ref_struct_id). Each protein of
the structure contributes its own rep read, so structures with several proteins get several independent reads.

Per read: (1) does it cover the window (5' end upstream of the reference ATG, same introns as the FPM partner inside
the window)? (2) indels in the window, mapped to FPM CDS offsets. (3) break point = walking upstream from the IPM
start, the first indel where the cumulative shift is not 0 mod 3; upstream of it the read is out of the reference
frame. Under the error mechanism the IPM start is the first reference Met downstream of the break; tested against
uniform random break positions in the same window.

Baseline: frame-breaking indels per exonic kb over all rep reads -> expected P(break in a window of L nt).
Parser checks: rep reads of genome-clean FPM / IPM rep proteins must have net shift 0 mod 3 over their own CDS.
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
SQ = HOME / "analysis/t4_sqanti3/af_set_sqanti3.tsv"
WAVES = HOME / "af3/w1/waves.tsv"
TOL = 3          # nt; snaps indels at exon edges / junction coordinate conventions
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
    """Genomic position -> 0-based CDS offset in transcript direction; None if outside the blocks (+/- tol)."""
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
    with open(path) as fh:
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


# ---------------------------------------------------------------- structures
st = pd.read_csv(INP / "structures.tsv", sep="\t",
                 usecols=["struct_id", "in_af_set", "category_cds", "starts_M", "has_stop", "ref_struct_id",
                          "rep_protein", "rep_equals_genome", "n_reads", "n_proteins", "aa_len", "key"])
fold = st[st.in_af_set & st.starts_M & st.has_stop].copy()
log(f"fold set {len(fold):,}", fold.category_cds.value_counts().to_dict())
ipm = fold[(fold.category_cds == "IPM") & fold.ref_struct_id.notna()].copy()
fpm = fold[fold.category_cds == "FPM"].set_index("struct_id")
assert ipm.ref_struct_id.isin(fpm.index).all(), "IPM partner missing from fold-set FPM"
log(f"paired fold-set IPM {len(ipm):,}; FPM partners {ipm.ref_struct_id.nunique():,}")

aa = read_fasta(INP / "structures.fasta")
p2s = pd.read_csv(INP / "protein_to_structure.tsv.gz", sep="\t", usecols=["protein_id", "n_reads", "struct_id"])
p2s = p2s[p2s.struct_id.notna()]
want_struct = set(ipm.struct_id) | set(fpm.index)
p2s = p2s[p2s.struct_id.isin(want_struct)]
prot2struct = dict(zip(p2s.protein_id, p2s.struct_id))
log(f"proteins in paired IPM + fold-set FPM structures: {len(prot2struct):,}")

# ---------------------------------------------------------------- collapsed proteins (rep reads)
cols = ["protein_id", "representative_read_id", "representative_sample", "n_reads", "chrom", "strand",
        "aln_start", "aln_end", "chain_key", "indel_gpos", "orf_start", "orf_end", "aa_len"]
reads = []
n_rows = 0
base = Counter()   # baseline indel rate, all rep reads and >=2-read rep reads
for ch in pd.read_csv(COLLAPSED, sep="\t", usecols=cols, chunksize=500_000,
                      dtype={"chain_key": str, "indel_gpos": str}):
    n_rows += len(ch)
    span = (ch.aln_end - ch.aln_start + 1).to_numpy()
    intr = np.array([sum(b - a + 1 for a, b in parse_chain(c)) for c in ch.chain_key])
    exon_nt = span - intr
    ind = [parse_indels(s) for s in ch.indel_gpos]
    nfs = np.array([sum(1 for _, n in x if n % 3) for x in ind])
    nall = np.array([len(x) for x in ind])
    ge2 = (ch.n_reads >= 2).to_numpy()
    for tag, m in (("all", np.ones(len(ch), bool)), ("ge2", ge2)):
        base[f"{tag}_reads"] += int(m.sum())
        base[f"{tag}_exon_nt"] += int(exon_nt[m].sum())
        base[f"{tag}_fs"] += int(nfs[m].sum())
        base[f"{tag}_indels"] += int(nall[m].sum())
        base[f"{tag}_reads_with_fs"] += int((nfs[m] > 0).sum())
    keep = ch.protein_id.isin(prot2struct.keys())
    if keep.any():
        reads.append(ch[keep])
    print(f"  {n_rows:,} rows", file=sys.stderr, flush=True)
reads = pd.concat(reads, ignore_index=True)
reads["struct_id"] = reads.protein_id.map(prot2struct)
log(f"collapsed_proteins rows {n_rows:,}; matched proteins {len(reads):,} of {len(prot2struct):,}")
assert len(reads) == len(prot2struct), "some proteins of the fold set are missing from collapsed_proteins"

lam = {}
for tag in ("all", "ge2"):
    lam[tag] = base[f"{tag}_fs"] / base[f"{tag}_exon_nt"]
    log(f"baseline rep reads [{tag}]: n={base[f'{tag}_reads']:,}  indels/kb "
        f"{1000 * base[f'{tag}_indels'] / base[f'{tag}_exon_nt']:.2f}  frame-breaking/kb {1000 * lam[tag]:.2f}  "
        f"reads with >=1 frame-breaking {base[f'{tag}_reads_with_fs'] / base[f'{tag}_reads']:.3f}")

# ---------------------------------------------------------------- intron coordinate convention (calibrate on FPM)
fr = reads[reads.struct_id.isin(fpm.index)]
best = None
for ds in (-1, 0, 1):
    for de in (-1, 0, 1):
        hit = tot = 0
        for sid, chain in zip(fr.struct_id.head(20000), fr.chain_key.head(20000)):
            ri = {(a + ds, b + de) for a, b in parse_chain(chain)}
            _, _, bl = parse_blocks(fpm.at[sid, "key"])
            ki = introns_of(bl)
            tot += len(ki)
            hit += sum(1 for x in ki if x in ri)
        if best is None or hit > best[0]:
            best = (hit, tot, ds, de)
hit, tot, DS, DE = best
log(f"intron convention: read chain shifted by ({DS:+d},{DE:+d}) matches {hit:,}/{tot:,} FPM CDS introns "
    f"({hit / max(tot, 1):.4f})")
assert hit / max(tot, 1) > 0.95, "chain_key and structure key intron coordinates do not reconcile"


def read_introns(chain):
    return [(a + DS, b + DE) for a, b in parse_chain(chain)]


# ---------------------------------------------------------------- parser check: own-CDS net shift
def own_cds_shift(key, indels):
    _, strand, bl = parse_blocks(key)
    n = 0
    for g, ln in indels:
        if g2c(g, bl, strand, tol=0) is not None:
            n += ln
    return n % 3


rep_ok = st.set_index("struct_id")
for cat, ids in (("FPM", fpm.index), ("IPM", ipm.struct_id)):
    sub = rep_ok.loc[ids]
    sub = sub[sub.rep_equals_genome.astype(str) == "True"]
    rr = reads.set_index("protein_id").loc[sub.rep_protein.values]
    ok = np.mean([own_cds_shift(k, parse_indels(s)) == 0 for k, s in zip(sub.key.values, rr.indel_gpos.values)])
    log(f"parser check {cat}: rep reads of genome-clean rep proteins with net CDS shift 0 mod 3: "
        f"{ok:.4f} (n={len(sub):,})")

# ---------------------------------------------------------------- per-read window test
rows = []
ipm_idx = ipm.set_index("struct_id")
for r in reads[reads.struct_id.isin(ipm_idx.index)].itertuples(index=False):
    s = ipm_idx.loc[r.struct_id]
    partner = s.ref_struct_id
    _, strand, ib = parse_blocks(s.key)
    _, _, fb = parse_blocks(fpm.at[partner, "key"])
    seq = aa[partner]
    atg = cds_start(fb, strand)
    ipm_g = cds_start(ib, strand)
    ipm_off = g2c(ipm_g, fb, strand)
    rec = dict(struct_id=r.struct_id, partner=partner, protein_id=r.protein_id, read_id=r.representative_read_id,
               sample=r.representative_sample, prot_reads=r.n_reads, ipm_off=ipm_off)
    if ipm_off is None or ipm_off % 3:
        rec["cover"] = "ipm_start_not_in_frame_of_partner"
        rows.append(rec)
        continue
    ipm_aa = ipm_off // 3
    rec["ipm_aa"] = ipm_aa
    rec["partner_aa_at_ipm"] = seq[ipm_aa] if ipm_aa < len(seq) else ""
    # window = partner CDS from ATG to IPM start; genomic span of it
    lo, hi = (atg, ipm_g - 1) if strand == "+" else (ipm_g + 1, atg)
    five = r.aln_start if strand == "+" else r.aln_end
    covers_atg = (five <= atg) if strand == "+" else (five >= atg)
    f_in = {x for x in introns_of(fb) if lo <= x[0] and x[1] <= hi}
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
        c = g2c(g, fb, strand, tol=TOL)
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
res.to_csv(OUT / "ipm_read_windows.tsv.gz", sep="\t", index=False)

# ---------------------------------------------------------------- summaries
log("\n== per rep read ==")
log(f"rep reads of paired fold-set IPM: {len(res):,} ({res.struct_id.nunique():,} structures)")
log("window coverage:", res.cover.value_counts().to_dict())
log(f"partner residue at IPM start == 'M': {(res.partner_aa_at_ipm == 'M').mean():.4f}")
ok = res[res.cover == "ok"].copy()
ok["has_break"] = ok.break_off.notna()
ok["p_exp"] = 1 - np.exp(-lam["all"] * ok.win_nt)
ok["p_exp_ge2"] = 1 - np.exp(-lam["ge2"] * ok.win_nt)
log(f"covering reads {len(ok):,}; median window {ok.win_nt.median():.0f} nt")
log(f"  with a frame break in the window: {ok.has_break.mean():.4f}  "
    f"(expected from baseline rate: all {ok.p_exp.mean():.4f}, >=2-read {ok.p_exp_ge2.mean():.4f})")
log(f"  with >=1 frame-breaking indel: {(ok.n_fs_win > 0).mean():.4f}; net shift != 0 mod 3: "
    f"{(ok.net_shift_mod3 != 0).mean():.4f}")
b = ok[ok.has_break]
if len(b):
    log(f"  break reads: IPM start is the first partner Met after the break: {(b.mets_between == 0).mean():.4f}  "
        f"(uniform random break: {(b.null_mets_between == 0).mean():.4f})")
    log(f"  median distance break -> IPM start {np.median(b.ipm_aa - b.break_aa):.0f} aa")

# per structure
g = ok.groupby("struct_id").agg(n_cov=("has_break", "size"), n_break=("has_break", "sum"))
g["verdict"] = np.select([g.n_break == g.n_cov, g.n_break == 0], ["all_break", "no_break"], "some_break")
allst = pd.DataFrame(index=ipm.struct_id)
allst = allst.join(g)
allst["verdict"] = allst.verdict.fillna("no_covering_read")
# shared vs private break positions among structures with >=2 break reads
sh = b.groupby("struct_id").break_gpos.agg(["size", "nunique"])
sh = sh[sh["size"] >= 2]
allst = allst.join((sh["nunique"] == 1).rename("break_shared"))

sq = pd.read_csv(SQ, sep="\t", usecols=["struct_id", "sq", "why"]).set_index("struct_id")
allst = allst.join(sq)
waves = pd.read_csv(WAVES, sep="\t").set_index("struct_id")
allst = allst.join(waves)
allst.to_csv(OUT / "ipm_struct_verdict.tsv", sep="\t")

log("\n== per structure (paired fold-set IPM) ==")
log("verdict:", allst.verdict.value_counts().to_dict())
log(f"structures with >=2 break reads: {len(sh):,}; break at the same genomic position in all: "
    f"{(sh['nunique'] == 1).mean() if len(sh) else float('nan'):.4f}")
t4 = allst[(allst.sq == "FSM") & (allst.why == "ref start in read, ORF starts downstream")]
log(f"\nT4 suspect set (FSM, ref start in read, ORF downstream) in paired fold-set IPM: {len(t4):,}")
log("  verdict:", t4.verdict.value_counts().to_dict())
log("\nverdict x T4 'why':")
log(pd.crosstab(allst.why.fillna("NA"), allst.verdict).to_string())
log("\nW1 IPM picks by verdict:", allst[allst.wave == "W1"].verdict.value_counts().to_dict())
log("W2 by verdict:", allst[allst.wave == "W2"].verdict.value_counts().to_dict())

(OUT / "summary.txt").write_text("\n".join(log_lines) + "\n")
