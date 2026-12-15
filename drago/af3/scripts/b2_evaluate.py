#!/usr/bin/env python3
"""B2 verdict: does the MMseqs2 MSA route (M) reproduce stock AF3 MSAs (J)?

Pass criteria (fixed in ~/docs/af3_proposal_2026-10-05.md before any data):
  1. Spearman(mean pLDDT J, mean pLDDT M) >= 0.90 over all B2 structures
  2. median |mean pLDDT J - mean pLDDT M| <= 3
  3. sign of the within-gene delta (novel - FPM, mean pLDDT) agrees between J and M
     in >= 90% of gene pairs
Also reported (not criteria): pTM and disorder agreement, MSA depth J vs M,
J-in-RAM MSA time per protein, MMseqs2 step times, and the 10 pilot proteins
re-folded under J vs the original pilot (determinism / settings check).
"""

import csv
import re
import statistics
import sys
from pathlib import Path

B2 = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "af3" / "b2"
PILOT = Path.home() / "test_batch" / "results" / "af3_test_summary.tsv"


def read_tsv(p, key):
    with open(p) as f:
        return {r[key]: r for r in csv.DictReader(f, delimiter="\t")}


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den


def main():
    sample = read_tsv(B2 / "sample.tsv", "struct_id")
    J = {k: r for k, r in read_tsv(B2 / "fold_J" / "manifest.tsv", "struct_id").items() if r["status"] == "ok"}
    M = {k: r for k, r in read_tsv(B2 / "fold_M" / "manifest.tsv", "struct_id").items() if r["status"] == "ok"}
    both = sorted(set(J) & set(M) & set(sample))
    missing = sorted(set(sample) - set(both))
    f = lambda d, k, c: float(d[k][c])

    out = []
    out.append("B2 evaluation  ({} of {} structures folded in both arms; missing: {})".format(
        len(both), len(sample), ", ".join(missing) or "none"))

    pj = [f(J, k, "mean_plddt") for k in both]
    pm = [f(M, k, "mean_plddt") for k in both]
    rho = spearman(pj, pm)
    absd = [abs(a - b) for a, b in zip(pj, pm)]
    med = statistics.median(absd)
    bias = statistics.median([b - a for a, b in zip(pj, pm)])

    pairs = {}
    for k, r in sample.items():
        if r["pair_id"] and k in both:
            pairs.setdefault(r["pair_id"], {})[r["role"]] = k
    agree, n_pairs, pair_lines = 0, 0, []
    for pid, d in sorted(pairs.items()):
        if "pair_fpm" not in d or "pair_novel" not in d:
            continue
        dj = f(J, d["pair_novel"], "mean_plddt") - f(J, d["pair_fpm"], "mean_plddt")
        dm = f(M, d["pair_novel"], "mean_plddt") - f(M, d["pair_fpm"], "mean_plddt")
        same = (dj > 0) == (dm > 0)
        agree += same
        n_pairs += 1
        pair_lines.append("  {:8s} {:>14s} vs {:>14s}  dJ={:+6.1f}  dM={:+6.1f}  {}".format(
            pid, d["pair_novel"], d["pair_fpm"], dj, dm, "agree" if same else "FLIP"))
    frac = agree / n_pairs if n_pairs else float("nan")

    c1, c2, c3 = rho >= 0.90, med <= 3.0, frac >= 0.90
    out.append("")
    out.append("1. Spearman mean pLDDT J vs M     = {:.3f}   (>= 0.90)  {}".format(rho, "PASS" if c1 else "FAIL"))
    out.append("2. median |dpLDDT| J vs M          = {:.2f}    (<= 3)     {}".format(med, "PASS" if c2 else "FAIL"))
    out.append("3. pair delta sign agreement       = {}/{} = {:.0%}  (>= 90%) {}".format(
        agree, n_pairs, frac, "PASS" if c3 else "FAIL"))
    out.append("   VERDICT: {}".format("B2 PASSES -> MMseqs2 route" if (c1 and c2 and c3) else "B2 FAILS -> do not use MMseqs2 (M1)"))
    out.append("")
    out.append("Context: median (M - J) mean pLDDT = {:+.2f}; Spearman pTM = {:.3f}; Spearman disorder_frac = {:.3f}".format(
        bias, spearman([f(J, k, "ptm") for k in both], [f(M, k, "ptm") for k in both]),
        spearman([f(J, k, "disorder_frac") for k in both], [f(M, k, "disorder_frac") for k in both])))
    dj = [int(J[k]["msa_depth"]) for k in both]
    dm = [int(M[k]["msa_depth"]) for k in both]
    out.append("MSA depth median J = {}, M = {}; Spearman = {:.3f}; M < J/2 in {} structures".format(
        statistics.median(dj), statistics.median(dm), spearman(dj, dm), sum(m < j / 2 for j, m in zip(dj, dm))))
    out.append("")
    out.append("Gene pairs (mean pLDDT novel - FPM):")
    out += pair_lines

    # Per-structure table, worst disagreements first.
    out.append("")
    out.append("Largest |dpLDDT| (struct, category, aa, depth J/M, pLDDT J/M):")
    for k in sorted(both, key=lambda k: -abs(f(J, k, "mean_plddt") - f(M, k, "mean_plddt")))[:10]:
        out.append("  {:>16s} {:6s} {:>5s}  {:>5s}/{:<5s}  {:5.1f} / {:5.1f}".format(
            k, sample[k]["category"], sample[k]["aa_len"], J[k]["msa_depth"], M[k]["msa_depth"],
            f(J, k, "mean_plddt"), f(M, k, "mean_plddt")))

    # Timing: J in RAM (per protein, from AF3 logs), M steps.
    seq2id = {}
    name = None
    for line in open(B2 / "queries.fasta"):
        if line.startswith(">"):
            name = line[1:].strip()
        else:
            seq2id[line.strip()] = name
    tj = []
    for log in sorted((B2 / "J_logs").glob("*.log")):
        for m in re.finditer(r"Getting protein MSAs took ([\d.]+) seconds for sequence (\w+)", log.read_text()):
            tj.append(float(m.group(1)))
    out.append("")
    if tj:
        out.append("J (jackhmmer, DBs in /dev/shm, 4 concurrent x 4 threads/DB): MSA per protein median {:.0f} s, range {:.0f}-{:.0f} s (n={})".format(
            statistics.median(tj), min(tj), max(tj), len(tj)))
    for line in (B2 / "M_timing" / "steps.tsv").read_text().splitlines():
        out.append("M step  " + line)
    for p in sorted(Path.home().glob("af3/logs/b2b_jackRAM_*.out")):
        out += ["J job  " + l for l in p.read_text().splitlines() if l.startswith(("copy_to_shm", "msa_wall"))]

    # Pilot re-fold under J vs the original pilot run.
    if PILOT.exists():
        pilot = read_tsv(PILOT, "protein_id")
        common = [k for k in pilot if k in J]
        if common:
            dd = [f(J, k, "mean_plddt") - float(pilot[k]["mean_plddt"]) for k in common]
            out.append("")
            out.append("Pilot proteins, J re-fold minus original pilot mean pLDDT: median {:+.2f}, max |d| {:.2f} (n={})".format(
                statistics.median(dd), max(abs(x) for x in dd), len(dd)))

    text = "\n".join(out) + "\n"
    (B2 / "b2_report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
