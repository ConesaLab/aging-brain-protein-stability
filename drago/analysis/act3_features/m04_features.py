#!/usr/bin/env python3
"""m04: assemble the Act 3 feature table for one DATASET (sequence-only features; partner AF metrics come in m06).

Relation to partner (paired rows): global alignment partner (target) vs novel (query), Biopython PairwiseAligner,
BLOSUM62, gap open -11 / extend -1, end gaps free (truncations are not penalised). A partner residue is "kept" if it
is aligned to an identical novel residue. Features: frac_kept, frac_aligned, ident_aligned, nterm_lost / cterm_lost
(partner aa before the first / after the last aligned block), nterm_novel / cterm_novel (novel aa outside the aligned
span), int_del / int_ins (partner / novel aa in internal gaps), novel_aa (novel residues not kept), novel_run_max.
Composition (whole protein; for paired rows also the novel residues and the lost partner residues): hydrophobic,
charged, net charge per residue, P, G, C, Kyte-Doolittle mean, TOP-IDP mean (Campen et al. 2008).
SEG (m01): low-complexity fraction, whole and novel residues.
Pfam (m02): n domains of the row's own sequence; partner domains mapped through the alignment: n intact (>= 90% of the
envelope kept), n cut (10-90%), n lost (< 10%), fraction of partner domain residues kept.
Groups (m03, brain): homology group for CV.

Pre-specified checks: every row present; IPM nterm_lost == CDS offset of the IPM start in the partner / 3 (keys) in
>= 99% of IPM whose start lies in frame inside the partner CDS, else stop (v2 2026-10-28; v1 gated all IPM at 95%);
the IPM pairing-mismatch rate (start outside / out of frame) is reported separately; missing values counted per feature.
Outputs: features.tsv.gz, aln_blocks.tsv.gz (partner->novel blocks, for m06), summary_m04.txt.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

from m_config import DATASET, OUT, read_fasta

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


HYD = set("AILMFVW")
CHG = set("DEKR")
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8,
          P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
TOPIDP = dict(W=-0.884, F=-0.697, Y=-0.510, I=-0.486, M=-0.397, L=-0.326, V=-0.121, N=0.007, C=0.02, T=0.059, A=0.06,
              G=0.166, R=0.180, D=0.192, H=0.303, Q=0.318, S=0.341, K=0.586, E=0.736, P=0.987)
COMP = ["hyd", "chg", "netq", "P", "G", "C", "kd", "topidp"]


def composition(s, pre):
    n = len(s)
    if n == 0:
        return {f"{pre}_{k}": np.nan for k in COMP} | {f"{pre}_len": 0}
    return {f"{pre}_len": n,
            f"{pre}_hyd": sum(c in HYD for c in s) / n, f"{pre}_chg": sum(c in CHG for c in s) / n,
            f"{pre}_netq": (s.count("K") + s.count("R") - s.count("D") - s.count("E")) / n,
            f"{pre}_P": s.count("P") / n, f"{pre}_G": s.count("G") / n, f"{pre}_C": s.count("C") / n,
            f"{pre}_kd": float(np.mean([KD.get(c, 0.0) for c in s])),
            f"{pre}_topidp": float(np.mean([TOPIDP.get(c, 0.0) for c in s]))}


def make_aligner():
    a = Align.PairwiseAligner()
    a.mode = "global"
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score, a.extend_gap_score = -11, -1
    a.target_end_gap_score = a.query_end_gap_score = 0.0
    return a


ALIGNER = None


def align_pair(args):
    rid, p, q = args
    global ALIGNER
    if ALIGNER is None:
        ALIGNER = make_aligner()
    aln = ALIGNER.align(p, q)[0]
    tb, qb = aln.aligned
    kept_p = np.zeros(len(p), bool)
    kept_q = np.zeros(len(q), bool)
    n_al = 0
    for (t0, t1), (q0, q1) in zip(tb, qb):
        n_al += t1 - t0
        idx = np.frombuffer(p[t0:t1].encode(), "S1") == np.frombuffer(q[q0:q1].encode(), "S1")
        kept_p[t0:t1] |= idx
        kept_q[q0:q1] |= idx
    gaps_t = sum(int(tb[i + 1][0] - tb[i][1]) for i in range(len(tb) - 1))
    gaps_q = sum(int(qb[i + 1][0] - qb[i][1]) for i in range(len(qb) - 1))
    nov = ~kept_q
    run = mx = 0
    for v in nov:
        run = run + 1 if v else 0
        mx = max(mx, run)
    f = dict(row_id=rid, partner_len=len(p), frac_kept=kept_p.mean(), frac_aligned=n_al / len(p),
             ident_aligned=kept_p.sum() / n_al if n_al else np.nan,
             nterm_lost=int(tb[0][0]) if len(tb) else len(p), cterm_lost=len(p) - int(tb[-1][1]) if len(tb) else len(p),
             nterm_novel=int(qb[0][0]) if len(qb) else len(q), cterm_novel=len(q) - int(qb[-1][1]) if len(qb) else len(q),
             int_del=gaps_t, int_ins=gaps_q, novel_aa=int(nov.sum()), novel_run_max=mx)
    f |= composition("".join(c for c, k in zip(q, kept_q) if not k), "nov")
    f |= composition("".join(c for c, k in zip(p, kept_p) if not k), "lost")
    blocks = ";".join(f"{t0}-{t1}:{q0}-{q1}" for (t0, t1), (q0, q1) in zip(tb, qb))
    return f, (rid, blocks), kept_p, kept_q


def parse_blocks(key):
    _, chrom, strand, blk = key.split("|")
    return strand, sorted(tuple(int(x) for x in b.split("-")) for b in blk.split(","))


def g2c(g, blocks, strand):
    order = blocks if strand == "+" else blocks[::-1]
    acc = 0
    for s, e in order:
        if s <= g <= e:
            return acc + (g - s if strand == "+" else e - g)
        acc += e - s + 1
    return None


if __name__ == "__main__":
    rows = pd.read_csv(OUT / "rows.tsv.gz", sep="\t", keep_default_na=False,
                       na_values={"reads_pct": [""], "frac_samples": [""]}).set_index("row_id")
    rows["paired"] = rows.paired.astype(str) == "True"
    seq = read_fasta(OUT / "seqs.fasta")
    log(f"dataset {DATASET}: rows {len(rows):,}, paired {int(rows.paired.sum()):,}, sequences {len(seq):,}")

    # ---------------------------------------------------------------- alignment (paired)
    pr = rows[rows.paired]
    jobs = [(r, seq[p], seq[r]) for r, p in zip(pr.index, pr.partner_id)]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))) as pool:
        res = pool.map(align_pair, jobs, chunksize=50)
    rel = pd.DataFrame([r[0] for r in res]).set_index("row_id")
    pd.DataFrame([r[1] for r in res], columns=["row_id", "blocks"]).assign(
        partner_id=pr.partner_id.values).to_csv(OUT / "aln_blocks.tsv.gz", sep="\t", index=False)
    kept = {r[1][0]: (r[2], r[3]) for r in res}
    log(f"aligned {len(rel):,} pairs; frac_kept median by category:",
        rel.join(rows.category).groupby("category").frac_kept.median().round(3).to_dict())

    # check: IPM N-term loss == CDS offset of the IPM start in the partner. The gate tests the alignment only, on IPM
    # whose start lies in frame inside the partner CDS; IPM that start outside or out of frame with the partner CDS
    # truncate a different reference CDS (pairing mismatch, cf. T2 ipm_longer) and are reported, not gated
    # (v2 2026-10-28, approved by Igor; v1 gated all IPM at 0.95, ~/analysis/act3_features/diag/).
    ipm = rows[rows.paired & (rows.category == "IPM")]
    mode = []
    for r, k, pk in zip(ipm.index, ipm.key, ipm.partner_key):
        strand, ib = parse_blocks(k)
        _, pb = parse_blocks(pk)
        off = g2c(ib[0][0] if strand == "+" else ib[-1][1], pb, strand)
        mode.append("start_outside_partner_cds" if off is None else "start_out_of_frame" if off % 3 else
                    "ok" if off // 3 == rel.at[r, "nterm_lost"] else "aln_offset_differs")
    mode = pd.Series(mode, dtype=object)
    n_ipm, n_inframe = len(mode), int(mode.isin(["ok", "aln_offset_differs"]).sum())
    frac_all = float((mode == "ok").mean()) if n_ipm else float("nan")
    frac_ok = float((mode == "ok").sum() / n_inframe) if n_inframe else float("nan")
    log(f"check IPM nterm_lost == partner CDS offset of IPM start / 3, all IPM (v1 metric, not gated): "
        f"{frac_all:.4f} (n={n_ipm:,})")
    log(f"check IPM alignment agreement, start in frame inside partner CDS (gate >= 0.99): {frac_ok:.4f} "
        f"(n={n_inframe:,}; aln_offset_differs {int((mode == 'aln_offset_differs').sum()):,})")
    log(f"IPM pairing mismatch (start outside / out of frame with partner CDS): {1 - n_inframe / n_ipm:.4f} "
        f"(outside {int((mode == 'start_outside_partner_cds').sum()):,}, "
        f"out of frame {int((mode == 'start_out_of_frame').sum()):,}; n={n_ipm:,})" if n_ipm else
        "IPM pairing mismatch: no paired IPM")
    if not frac_ok >= 0.99:
        (OUT / "summary_m04.txt").write_text("\n".join(log_lines) + "\nSTOP: IPM alignment check failed\n")
        sys.exit(1)

    # ---------------------------------------------------------------- whole-protein composition
    whole = pd.DataFrame([composition(seq[r], "all") | {"row_id": r} for r in rows.index]).set_index("row_id")

    # ---------------------------------------------------------------- SEG
    seg, cur = {}, None
    for line in open(OUT / "seg_intervals.txt"):
        if line.startswith(">"):
            cur = line[1:].split()[0]
            seg[cur] = []
        elif line.strip():
            a, b = line.split("-")
            seg[cur].append((int(a), int(b)))
    assert set(seg) == set(seq), "SEG output does not cover every sequence"

    def seg_mask(r):
        m = np.zeros(len(seq[r]), bool)
        for a, b in seg[r]:
            m[a:b + 1] = True
        return m

    segf = {}
    for r in rows.index:
        m = seg_mask(r)
        d = {"seg_frac": m.mean()}
        if r in kept:
            nov = ~kept[r][1]
            d["nov_seg_frac"] = m[nov].mean() if nov.any() else np.nan
        segf[r] = d
    segf = pd.DataFrame.from_dict(segf, orient="index")

    # ---------------------------------------------------------------- Pfam
    # domtblout: whitespace columns, the last (description) may contain spaces
    dl = [ln.split(maxsplit=22) for ln in open(OUT / "pfam_domtbl.txt") if ln.strip()]
    dom = pd.DataFrame({"acc": [x[1] for x in dl], "query": [x[3] for x in dl],
                        "env_from": [int(x[19]) for x in dl], "env_to": [int(x[20]) for x in dl]})
    assert dom["query"].isin(seq.keys()).all()
    byq = {q: list(zip(g.env_from, g.env_to)) for q, g in dom.groupby("query")}
    pf = {}
    for r in rows.index:
        d = {"n_pfam": len(byq.get(r, []))}
        if r in kept:
            pd_ = byq.get(rows.at[r, "partner_id"], [])
            kp = kept[r][0]
            fr = [kp[a - 1:b].mean() for a, b in pd_]
            d |= {"partner_n_pfam": len(fr), "dom_intact": sum(f >= 0.9 for f in fr),
                  "dom_cut": sum(0.1 <= f < 0.9 for f in fr), "dom_lost": sum(f < 0.1 for f in fr),
                  "frac_dom_res_kept": (sum(kp[a - 1:b].sum() for a, b in pd_) / sum(b - a + 1 for a, b in pd_))
                  if pd_ else np.nan}
        pf[r] = d
    pf = pd.DataFrame.from_dict(pf, orient="index")
    log(f"Pfam: sequences with >= 1 domain {dom['query'].nunique():,} of {len(seq):,}; domain hits {len(dom):,}")

    feat = rows.join(rel).join(whole).join(segf).join(pf)
    if (OUT / "groups.tsv").exists():
        feat = feat.join(pd.read_csv(OUT / "groups.tsv", sep="\t").set_index("row_id"))
        assert feat.group.notna().all()
    assert len(feat) == len(rows) and feat.index.is_unique
    feat.index.name = "row_id"
    feat.to_csv(OUT / "features.tsv.gz", sep="\t")

    # ---------------------------------------------------------------- summary
    log(f"\nfeatures.tsv.gz: {len(feat):,} rows x {feat.shape[1]} columns")
    p = feat[feat.paired]
    na = p.isna().mean()
    log("missing in paired rows (> 0):", na[na > 0].round(4).to_dict())
    show = ["frac_kept", "nterm_lost", "cterm_lost", "novel_aa", "novel_run_max", "dom_intact", "dom_cut", "dom_lost",
            "frac_dom_res_kept", "all_topidp", "seg_frac", "frac_samples", "log_reads"]
    log("\npaired rows, medians by category:")
    log(p.groupby("category")[show].median().round(3).to_string())
    log("\nall rows, medians by category:")
    log(feat.groupby("category")[["aa_len", "all_hyd", "all_topidp", "seg_frac", "n_pfam", "frac_samples",
                                  "reads_pct"]].median().round(3).to_string())
    (OUT / "summary_m04.txt").write_text("\n".join(log_lines) + "\n")
