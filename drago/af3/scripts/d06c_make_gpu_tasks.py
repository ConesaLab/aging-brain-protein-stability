#!/usr/bin/env python3
"""Build the W1 GPU production task lists (step 2 of ~/docs/af3_w1_gpu_proposal_2026-10-15.md).

W1 GPU set = w1_manifest.tsv minus ~/af3/drops/*.tsv, minus structures already 'ok' in
w1/gpu/test/manifest.tsv (GPU test 2149453, kept as W1 results).

Order: block 'paired' first (novel with an FPM ref_struct_id in the set + those FPM
partners), then block 'fpm_unpaired'. Within a block, structures are sorted by bucket
and packed greedily up to --target_h of estimated GPU time per task; tasks never mix
blocks. Estimate per structure = measured steady median (prefetch passes of the test),
plus compile (first structure of the bucket in the test) once per bucket per task,
plus --load_s once per task.

Writes into <w1_dir>/gpu/tasks/: t<k>.txt (data.json paths), tasks.tsv (one row per
task), task_assign.tsv (struct_id -> task). Refuses to overwrite existing task lists.
"""

import argparse
import csv
import glob
import os
import statistics
from collections import defaultdict
from pathlib import Path

BUCKETS = (256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)


def bucket_for(n):
    return next(b for b in BUCKETS if n <= b)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def complete(path):
    try:
        if os.path.getsize(path) == 0:
            return False
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            return f.read(1) == b"}"
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1_dir", type=Path, default=Path.home() / "af3/w1")
    ap.add_argument("--drops_dir", default=str(Path.home() / "af3/drops"))
    ap.add_argument("--target_h", type=float, default=4.0)
    ap.add_argument("--load_s", type=float, default=120.0)
    # Other waves (e.g. ~/af3/ale_ext): reuse the W1 test timings; '--drops_dir none' skips
    # drops (Alejandro struct_ids collide with brain ones); --external_partners accepts novel
    # rows whose FPM partner was folded elsewhere (brain W1).
    ap.add_argument("--timing_manifest", type=Path, default=None,
                    help="default <w1_dir>/gpu/test/manifest.tsv")
    ap.add_argument("--external_partners", action="store_true")
    ap.add_argument("--extrapolate", action="store_true",
                    help="unmeasured buckets: largest measured bucket x (b/bmax)^3 (conservative)")
    args = ap.parse_args()
    d = args.w1_dir
    out = d / "gpu" / "tasks"
    if out.exists() and any(out.glob("t*.txt")):
        raise SystemExit("task lists already exist in {}; move them away first".format(out))

    # Timings from the test (prefetch passes B and C only).
    test = read(args.timing_manifest or d / "gpu" / "test" / "manifest.tsv")
    by = defaultdict(list)
    for r in test:
        if r["status"] == "ok":
            by[int(r["bucket"])].append(float(r["t_total"]))
    steady = {b: statistics.median(v[1:]) if len(v) > 1 else v[0] for b, v in by.items()}
    compile_s = {b: max(v[0] - steady[b], 0.0) for b, v in by.items()}
    done = {r["struct_id"] for r in test if r["status"] == "ok"}

    drops = set()
    if args.drops_dir != "none":
        for p in glob.glob(os.path.join(args.drops_dir, "*.tsv")):
            drops |= {r["struct_id"] for r in read(p)}
    man = [r for r in read(d / "w1_manifest.tsv") if r["struct_id"] not in drops]
    ids = {r["struct_id"] for r in man}

    partners = {r["ref_struct_id"] for r in man
                if r["category"] != "FPM" and r["ref_struct_id"] in ids}
    todo, missing = [], []
    for r in man:
        r["bucket"] = bucket_for(int(r["aa_len"]))
        if r["bucket"] not in steady:
            if not args.extrapolate:
                raise SystemExit("bucket {} not measured in the test".format(r["bucket"]))
            bmax = max(steady)
            steady[r["bucket"]] = steady[bmax] * (r["bucket"] / bmax) ** 3
            compile_s[r["bucket"]] = compile_s[bmax] * (r["bucket"] / bmax) ** 3
            print("EXTRAPOLATED bucket {}: steady {:.0f} s, compile {:.0f} s (from {})".format(
                r["bucket"], steady[r["bucket"]], compile_s[r["bucket"]], bmax))
        r["path"] = str(d / "data" / r["af3_name"] / (r["af3_name"] + "_data.json"))
        if r["category"] != "FPM":
            if r["ref_struct_id"] not in ids and not args.external_partners:
                raise SystemExit("novel without FPM partner in W1: " + r["struct_id"])
            r["block"] = "paired"
        else:
            r["block"] = "paired" if r["struct_id"] in partners else "fpm_unpaired"
        if r["struct_id"] in done:
            continue
        if not complete(r["path"]):
            missing.append(r["struct_id"])
        todo.append(r)
    if missing:
        raise SystemExit("{} data.json missing/incomplete, e.g. {}".format(
            len(missing), missing[:5]))

    target = args.target_h * 3600
    tasks = []  # (block, [rows], est_s)
    for block in ("paired", "fpm_unpaired"):
        rows = sorted((r for r in todo if r["block"] == block),
                      key=lambda r: (r["bucket"], int(r["aa_len"]), r["struct_id"]))
        cur, est, seen = [], args.load_s, set()
        for r in rows:
            add = steady[r["bucket"]] + (0 if r["bucket"] in seen else compile_s[r["bucket"]])
            if cur and est + add > target:
                tasks.append((block, cur, est))
                cur, est, seen = [], args.load_s, set()
                add = steady[r["bucket"]] + compile_s[r["bucket"]]
            cur.append(r)
            seen.add(r["bucket"])
            est += add
        if cur:
            tasks.append((block, cur, est))

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tasks.tsv", "w") as ft, open(out / "task_assign.tsv", "w") as fa:
        ft.write("task\tblock\tn\tbuckets\test_h\n")
        fa.write("struct_id\ttask\tblock\tcategory\tbucket\n")
        for k, (block, rows, est) in enumerate(tasks):
            (out / "t{}.txt".format(k)).write_text("".join(r["path"] + "\n" for r in rows))
            bks = sorted({r["bucket"] for r in rows})
            ft.write("{}\t{}\t{}\t{}\t{:.2f}\n".format(
                k, block, len(rows), ",".join(map(str, bks)), est / 3600))
            for r in rows:
                fa.write("{}\t{}\t{}\t{}\t{}\n".format(
                    r["struct_id"], k, block, r["category"], r["bucket"]))

    n_block = defaultdict(int)
    for r in man:
        n_block[r["block"]] += 1
    print("W1 GPU set {:,}: paired block {:,}, unpaired FPM {:,}; done in test {:,}; to fold {:,}"
          .format(len(man), n_block["paired"], n_block["fpm_unpaired"],
                  len(ids & done), len(todo)))
    for block in ("paired", "fpm_unpaired"):
        tb = [t for t in tasks if t[0] == block]
        print("  {:13s} tasks {:3d}  structures {:6,}  est {:.1f} GPU-h".format(
            block, len(tb), sum(len(t[1]) for t in tb), sum(t[2] for t in tb) / 3600))
    print("tasks {} (0-{}), max est {:.2f} h, total est {:.1f} GPU-h -> {}".format(
        len(tasks), len(tasks) - 1, max(t[2] for t in tasks) / 3600,
        sum(t[2] for t in tasks) / 3600, out))


if __name__ == "__main__":
    main()
