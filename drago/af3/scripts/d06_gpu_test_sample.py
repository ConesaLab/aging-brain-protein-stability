#!/usr/bin/env python3
"""Pick the W1 GPU test set (step 1 of ~/docs/af3_w1_gpu_proposal_2026-10-15.md).

From the W1 GPU set (manifest minus ~/af3/drops/*.tsv) with a complete data.json, draw a
seeded random sample per AF3 length bucket:
  ab_small.txt  buckets 256 / 512 / 768 x 30, run twice (no prefetch vs prefetch)
  large.txt     1024 x 20, 1280 x 15, 1536 x 10, 2048 x 6, 2560 x 3, 3072 x 1
Lists are sorted by bucket so each process compiles each bucket once.

Writes into <w1_dir>/gpu/test_lists/: ab_small.txt, large.txt (data.json paths),
test_sample.tsv (struct_id, category, aa_len, bucket, set).
"""

import argparse
import csv
import glob
import os
import random
from pathlib import Path

BUCKETS = (256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)
N_SMALL = {256: 30, 512: 30, 768: 30}
N_LARGE = {1024: 20, 1280: 15, 1536: 10, 2048: 6, 2560: 3, 3072: 1}


def bucket_for(n):
    return next(b for b in BUCKETS if n <= b)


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
    ap.add_argument("--seed", type=int, default=20261015)
    args = ap.parse_args()
    d = args.w1_dir

    drops = set()
    for p in glob.glob(os.path.join(args.drops_dir, "*.tsv")):
        with open(p) as f:
            drops |= {r["struct_id"] for r in csv.DictReader(f, delimiter="\t")}
    with open(d / "w1_manifest.tsv") as f:
        man = [r for r in csv.DictReader(f, delimiter="\t") if r["struct_id"] not in drops]

    by_bucket = {}
    for r in man:
        r["path"] = str(d / "data" / r["af3_name"] / (r["af3_name"] + "_data.json"))
        r["bucket"] = bucket_for(int(r["aa_len"]))
        if complete(r["path"]):
            by_bucket.setdefault(r["bucket"], []).append(r)

    rng = random.Random(args.seed)
    out = d / "gpu" / "test_lists"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, want in (("ab_small", N_SMALL), ("large", N_LARGE)):
        picked = []
        for b in sorted(want):
            pool = sorted(by_bucket.get(b, []), key=lambda r: r["struct_id"])
            take = rng.sample(pool, min(want[b], len(pool)))
            picked += sorted(take, key=lambda r: int(r["aa_len"]))
            print("{:9s} bucket {:5d}: {} of {} available".format(name, b, len(take), len(pool)))
        (out / (name + ".txt")).write_text("".join(r["path"] + "\n" for r in picked))
        rows += [(r, name) for r in picked]

    with open(out / "test_sample.tsv", "w") as f:
        f.write("struct_id\tcategory\taa_len\tbucket\tset\n")
        for r, name in rows:
            f.write("{}\t{}\t{}\t{}\t{}\n".format(
                r["struct_id"], r["category"], r["aa_len"], r["bucket"], name))
    print("W1 GPU set {:,} (complete data.json {:,}); test {} structures -> {}".format(
        len(man), sum(len(v) for v in by_bucket.values()), len(rows), out))


if __name__ == "__main__":
    main()
