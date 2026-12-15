#!/usr/bin/env python3
"""Report on the W1 GPU test (d06a_gpu_test.sbatch) and re-size W1 inference.

Reads w1/gpu/test_noprefetch/manifest.tsv (pass A), w1/gpu/test/manifest.tsv (passes B, C)
and the job log (pass wall times). Reports:
  - status per pass, failures with their error;
  - per bucket: first structure (pays the compile) and median steady s/structure;
  - prefetch A/B on the same 90 structures: wall, steady s/structure, and whether the
    metrics agree (same seed, same inputs: pLDDT/pTM should match);
  - W1 GPU-h from measured medians (extrapolated t = 34 s x (bucket/768)^2 where untested).
Writes w1/gpu/test_report.txt.
"""

import argparse
import csv
import glob
import os
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BUCKETS = (256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)


def bucket_for(n):
    return next(b for b in BUCKETS if n <= b)


def read(path):
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def steady(rows):
    """Per bucket: (first t_total, median t_total of the rest, n ok)."""
    by = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            by[int(r["bucket"])].append(float(r["t_total"]))
    return {b: (v[0], statistics.median(v[1:]) if len(v) > 1 else v[0], len(v))
            for b, v in by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1_dir", type=Path, default=Path.home() / "af3/w1")
    ap.add_argument("--log", required=True, help="d06a_gpu_test_<jobid>.out")
    ap.add_argument("--drops_dir", default=str(Path.home() / "af3/drops"))
    args = ap.parse_args()
    g = args.w1_dir / "gpu"

    rows_a = read(g / "test_noprefetch" / "manifest.tsv")
    rows_bc = read(g / "test" / "manifest.tsv")
    rows_b = [r for r in rows_bc if r["pass_tag"] == "B_prefetch"]
    rows_c = [r for r in rows_bc if r["pass_tag"] == "C_large"]
    log = Path(args.log).read_text()
    walls = dict(re.findall(r"^(\S+) wall: (\d+) s", log, re.M))
    out = ["W1 GPU test report  (log {})".format(os.path.basename(args.log))]
    out += [l for l in log.splitlines() if l.startswith("Node:")]

    out += ["", "Status per pass"]
    for tag, rows in (("A_noprefetch", rows_a), ("B_prefetch", rows_b), ("C_large", rows_c)):
        c = Counter(r["status"] for r in rows)
        out.append("  {:13s} ok {:3d}  fail {:2d}  wall {} s".format(
            tag, c["ok"], c["fail"], walls.get(tag, "?")))
        for r in rows:
            if r["status"] != "ok":
                out.append("    FAIL {} n_res={} {}".format(r["struct_id"], r["n_res"], r["error"]))

    out += ["", "Per bucket, s/structure (first = model compile; steady = median of the rest)",
            "  bucket  pass           n  first  steady  t_infer_med  t_feat_med  t_wait_med"]
    measured = {}
    for tag, rows in (("A_noprefetch", rows_a), ("B_prefetch", rows_b), ("C_large", rows_c)):
        st = steady(rows)
        for b in sorted(st):
            ok = [r for r in rows if r["status"] == "ok" and int(r["bucket"]) == b][1:]
            med = lambda k: statistics.median(float(r[k]) for r in ok if r.get(k)) \
                if any(r.get(k) for r in ok) else float("nan")
            out.append("  {:6d}  {:13s} {:3d} {:6.0f} {:7.1f} {:12.1f} {:11.1f} {:11.1f}".format(
                b, tag, st[b][2], st[b][0], st[b][1], med("t_infer"), med("t_featurise"),
                med("t_wait")))
            if tag != "A_noprefetch":
                measured[b] = st[b][1]

    a = {r["struct_id"]: r for r in rows_a if r["status"] == "ok"}
    b = {r["struct_id"]: r for r in rows_b if r["status"] == "ok"}
    both = sorted(set(a) & set(b))
    out += ["", "Prefetch A/B ({} structures in both passes)".format(len(both))]
    if both:
        ta = sum(float(a[s]["t_total"]) for s in both)
        tb = sum(float(b[s]["t_total"]) for s in both)
        out.append("  sum t_total: no prefetch {:.0f} s, prefetch {:.0f} s ({:+.1f}%)".format(
            ta, tb, 100 * (tb - ta) / ta))
        for k in ("mean_plddt", "ptm", "disorder_frac"):
            d = [abs(float(a[s][k]) - float(b[s][k])) for s in both]
            out.append("  |A - B| {:13s} max {:.4f}  median {:.4f}".format(k, max(d), statistics.median(d)))

    # Re-size W1 with measured steady times (prefetch passes) where available.
    drops = set()
    for p in glob.glob(os.path.join(args.drops_dir, "*.tsv")):
        with open(p) as f:
            drops |= {r["struct_id"] for r in csv.DictReader(f, delimiter="\t")}
    with open(args.w1_dir / "w1_manifest.tsv") as f:
        n_by = Counter(bucket_for(int(r["aa_len"])) for r in csv.DictReader(f, delimiter="\t")
                       if r["struct_id"] not in drops)
    out += ["", "W1 GPU-h estimate ({:,} structures)".format(sum(n_by.values())),
            "  bucket      n   s/str  source   GPU-h"]
    tot = 0.0
    for bk in sorted(n_by):
        s, src = (measured[bk], "measured") if bk in measured else (34 * (bk / 768) ** 2, "extrap")
        h = n_by[bk] * s / 3600
        tot += h
        out.append("  {:6d} {:6d} {:7.1f}  {:8s} {:6.1f}".format(bk, n_by[bk], s, src, h))
    out.append("  total {:.0f} GPU-h (+ ~50 s compile per bucket per task)".format(tot))

    models = g / "test" / "models"
    if models.exists():
        n_ok = len({r["struct_id"] for r in rows_bc if r["status"] == "ok"})
        out += ["", "Files kept: {} in test/models for {} ok structures".format(
            len(os.listdir(models)), n_ok)]

    (g / "test_report.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
