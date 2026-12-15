#!/usr/bin/env python3
"""W2 manifest + MSA chunk inputs (same layout as d05_make_w1.py, so d05a / d05b / d06c /
d06d run on it via W1_DIR / WAVE_DIR / --w1_dir = ~/af3/w2).

W2 = waves.tsv (d05_make_w1.py, seed 20261014) wave W2 minus ~/af3/drops/*.tsv = the paired
novel structures (IPM/NPE/NPC whose ref_struct_id is a fold-set FPM) not picked for W1.
Every partner FPM is in W1 (checked against w1/w1_manifest.tsv). n_cand is recomputed as in
d05 (gene x category pool size over the 98,461 pre-IPM-drop fold set).

The manifest keeps the name w1_manifest.tsv because d05b and d06c read that file name.
Shuffled (seed) and split into --chunks MSA chunks of equal size, each split into template
tasks of <= 1,000 structures.
"""

import argparse
import csv
import glob
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from d05_make_w1 import NOVEL, SEED, TASK_SIZE, af3_name, read_fasta


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures_tsv", default=str(home / "af3/inputs/structures.tsv"))
    ap.add_argument("--structures_fasta", default=str(home / "af3/inputs/structures.fasta"))
    ap.add_argument("--w1_dir", type=Path, default=home / "af3/w1")
    ap.add_argument("--drops_dir", default=str(home / "af3/drops"))
    ap.add_argument("--out_dir", type=Path, default=home / "af3/w2")
    ap.add_argument("--chunks", type=int, default=2)
    args = ap.parse_args()
    out = args.out_dir
    if (out / "w1_manifest.tsv").exists():
        raise SystemExit("{} already has a manifest; move it away first".format(out))
    rng = random.Random(SEED + 2)

    with open(args.w1_dir / "waves.tsv") as f:
        wave = {r["struct_id"]: r["wave"] for r in csv.DictReader(f, delimiter="\t")}
    drops = set()
    for p in glob.glob(os.path.join(args.drops_dir, "*.tsv")):
        with open(p) as f:
            drops |= {r["struct_id"] for r in csv.DictReader(f, delimiter="\t")}
    with open(args.w1_dir / "w1_manifest.tsv") as f:
        w1_fpm = {r["struct_id"] for r in csv.DictReader(f, delimiter="\t") if r["category"] == "FPM"}

    rows = {}
    with open(args.structures_tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["in_af_set"] == "True" and r["starts_M"] == "True" and r["has_stop"] == "True":
                r["cat"] = r["category_cds"] if r["category_cds"] in ("FPM",) + NOVEL else "other"
                rows[r["struct_id"]] = r
    assert len(rows) == 98461, len(rows)
    assert set(rows) == set(wave), "waves.tsv does not match the fold set"
    pools = Counter((r["gene_id"], r["cat"]) for k, r in rows.items() if wave[k] in ("W1", "W2")
                    and r["cat"] in NOVEL)

    w2 = sorted(k for k, w in wave.items() if w == "W2" and k not in drops)
    for k in w2:
        r = rows[k]
        assert r["cat"] in NOVEL, k
        assert r["ref_struct_id"] in w1_fpm, "partner not in W1: " + k
    rng.shuffle(w2)
    chunk_of, task_of = {}, {}
    bounds = [round(i * len(w2) / args.chunks) for i in range(args.chunks + 1)]
    for c in range(args.chunks):
        for i, k in enumerate(w2[bounds[c]:bounds[c + 1]]):
            chunk_of[k], task_of[k] = c + 1, i // TASK_SIZE

    seqs = read_fasta(args.structures_fasta)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["struct_id", "af3_name", "category", "gene_id", "ref_struct_id", "aa_len",
            "len_bin", "read_bin", "n_cand", "chunk", "task"]
    with open(out / "w1_manifest.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for k in w2:
            r = rows[k]
            f.write("\t".join(map(str, [k, af3_name(k), r["cat"], r["gene_id"], r["ref_struct_id"],
                                        r["aa_len"], r["len_bin"], r["read_bin"],
                                        pools[(r["gene_id"], r["cat"])], chunk_of[k], task_of[k]])) + "\n")
    for c in range(1, args.chunks + 1):
        d = out / "c{}".format(c)
        d.mkdir(exist_ok=True)
        ks = [k for k in w2 if chunk_of[k] == c]
        with open(d / "queries.fasta", "w") as f:
            for k in ks:
                assert len(seqs[k]) == int(rows[k]["aa_len"]), k
                f.write(">{}\n{}\n".format(k, seqs[k]))
        for t in sorted({task_of[k] for k in ks}):
            (d / "task_{}.txt".format(t)).write_text(
                "".join(k + "\n" for k in ks if task_of[k] == t))

    n_w2 = sum(w == "W2" for w in wave.values())
    lines = ["W2 = waves.tsv W2 {:,} minus drops {:,} = {:,}".format(n_w2, n_w2 - len(w2), len(w2)),
             "category: " + ", ".join("{} {:,}".format(c, n) for c, n in
                                      sorted(Counter(rows[k]["cat"] for k in w2).items())),
             "genes: {:,}; partner FPM (all in W1): {:,}".format(
                 len({rows[k]["gene_id"] for k in w2}), len({rows[k]["ref_struct_id"] for k in w2})),
             "chunks: " + ", ".join("c{} {:,}".format(c, sum(v == c for v in chunk_of.values()))
                                    for c in range(1, args.chunks + 1)),
             "template tasks per chunk: " + ", ".join(
                 str(len({task_of[k] for k in w2 if chunk_of[k] == c})) for c in range(1, args.chunks + 1)),
             "len_bin: " + ", ".join("{} {:,}".format(b, n) for b, n in
                                     sorted(Counter(rows[k]["len_bin"] for k in w2).items())),
             "total aa {:,}".format(sum(int(rows[k]["aa_len"]) for k in w2))]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
