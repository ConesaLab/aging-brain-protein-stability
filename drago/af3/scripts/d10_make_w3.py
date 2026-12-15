#!/usr/bin/env python3
"""W3 manifest + MSA chunk inputs (same layout as d05_make_w1.py / d08_make_w2.py, so d05a /
d05b / d05c / d06c / d06d / d06e run on it via W1_DIR / WAVE_DIR / --w1_dir = ~/af3/w3).

W3 = waves.tsv (d05_make_w1.py, seed 20261014) wave W3 minus ~/af3/drops/*.tsv = the fold-set
structures with no folded FPM partner: novel (IPM/NPE/NPC) with an empty ref_struct_id or a
partner outside the fold set, plus all 'other' (orphan mono-exon etc.). Sensitivity only
(absolute well-folded label, Act 3 design). With W1 + W2 it covers the 50,563 fold set; this
is checked against the merged W1 / W2 results.

Downstream: d06c needs --external_partners (novel rows without a partner in the manifest);
d06c / d06e then put every W3 row in block 'paired'. That label is meaningless for W3: use
category and ref_struct_id instead.

n_cand here = W3 structures in the same gene x category (W1/W2 used the pre-drop pool size).
The manifest keeps the name w1_manifest.tsv because d05b and d06c read that file name.
"""

import argparse
import csv
import glob
import os
import random
from collections import Counter
from pathlib import Path

from d05_make_w1 import NOVEL, SEED, TASK_SIZE, af3_name, read_fasta


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures_tsv", default=str(home / "af3/inputs/structures.tsv"))
    ap.add_argument("--structures_fasta", default=str(home / "af3/inputs/structures.fasta"))
    ap.add_argument("--w1_dir", type=Path, default=home / "af3/w1")
    ap.add_argument("--drops_dir", default=str(home / "af3/drops"))
    ap.add_argument("--results", nargs="+", default=[str(home / "af3/results/w1_af3.tsv"),
                                                     str(home / "af3/results/w2/w1_af3.tsv")])
    ap.add_argument("--out_dir", type=Path, default=home / "af3/w3")
    ap.add_argument("--chunks", type=int, default=3)
    args = ap.parse_args()
    out = args.out_dir
    if (out / "w1_manifest.tsv").exists():
        raise SystemExit("{} already has a manifest; move it away first".format(out))
    rng = random.Random(SEED + 3)

    with open(args.w1_dir / "waves.tsv") as f:
        wave = {r["struct_id"]: r["wave"] for r in csv.DictReader(f, delimiter="\t")}
    drops = set()
    for p in glob.glob(os.path.join(args.drops_dir, "*.tsv")):
        with open(p) as f:
            drops |= {r["struct_id"] for r in csv.DictReader(f, delimiter="\t")}
    folded = set()
    for p in args.results:
        with open(p) as f:
            folded |= {r["struct_id"] for r in csv.DictReader(f, delimiter="\t")}

    rows = {}
    with open(args.structures_tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["in_af_set"] == "True" and r["starts_M"] == "True" and r["has_stop"] == "True":
                r["cat"] = r["category_cds"] if r["category_cds"] in ("FPM",) + NOVEL else "other"
                rows[r["struct_id"]] = r
    assert len(rows) == 98461, len(rows)
    assert set(rows) == set(wave), "waves.tsv does not match the fold set"

    w3 = sorted(k for k, w in wave.items() if w == "W3" and k not in drops)
    eligible = set(rows) - drops
    assert len(eligible) == 50563, len(eligible)
    assert not folded & set(w3), "W3 structure already folded"
    assert folded | set(w3) == eligible, "W1 + W2 + W3 != fold set"
    for k in w3:
        assert rows[k]["cat"] != "FPM", k
        assert rows[k]["cat"] == "other" or rows[k]["ref_struct_id"] not in folded, \
            "novel with a folded partner in W3: " + k
    rng.shuffle(w3)
    chunk_of, task_of = {}, {}
    bounds = [round(i * len(w3) / args.chunks) for i in range(args.chunks + 1)]
    for c in range(args.chunks):
        for i, k in enumerate(w3[bounds[c]:bounds[c + 1]]):
            chunk_of[k], task_of[k] = c + 1, i // TASK_SIZE
    pools = Counter((rows[k]["gene_id"], rows[k]["cat"]) for k in w3)

    seqs = read_fasta(args.structures_fasta)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["struct_id", "af3_name", "category", "gene_id", "ref_struct_id", "aa_len",
            "len_bin", "read_bin", "n_cand", "chunk", "task"]
    with open(out / "w1_manifest.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for k in w3:
            r = rows[k]
            f.write("\t".join(map(str, [k, af3_name(k), r["cat"], r["gene_id"], r["ref_struct_id"],
                                        r["aa_len"], r["len_bin"], r["read_bin"],
                                        pools[(r["gene_id"], r["cat"])], chunk_of[k], task_of[k]])) + "\n")
    for c in range(1, args.chunks + 1):
        d = out / "c{}".format(c)
        d.mkdir(exist_ok=True)
        ks = [k for k in w3 if chunk_of[k] == c]
        with open(d / "queries.fasta", "w") as f:
            for k in ks:
                assert len(seqs[k]) == int(rows[k]["aa_len"]), k
                f.write(">{}\n{}\n".format(k, seqs[k]))
        for t in sorted({task_of[k] for k in ks}):
            (d / "task_{}.txt".format(t)).write_text(
                "".join(k + "\n" for k in ks if task_of[k] == t))

    n_w3 = sum(w == "W3" for w in wave.values())
    ref_out = [k for k in w3 if rows[k]["cat"] in NOVEL and rows[k]["ref_struct_id"]]
    lines = ["W3 = waves.tsv W3 {:,} minus drops {:,} = {:,}".format(n_w3, n_w3 - len(w3), len(w3)),
             "W1 + W2 folded {:,} + W3 {:,} = fold set {:,}".format(len(folded), len(w3), len(eligible)),
             "category: " + ", ".join("{} {:,}".format(c, n) for c, n in
                                      sorted(Counter(rows[k]["cat"] for k in w3).items())),
             "novel with a ref_struct_id outside the fold set (unpaired here): {} ({})".format(
                 len(ref_out), ", ".join(sorted(ref_out))),
             "genes: {:,}".format(len({rows[k]["gene_id"] for k in w3})),
             "chunks: " + ", ".join("c{} {:,}".format(c, sum(v == c for v in chunk_of.values()))
                                    for c in range(1, args.chunks + 1)),
             "template tasks per chunk: " + ", ".join(
                 str(len({task_of[k] for k in w3 if chunk_of[k] == c})) for c in range(1, args.chunks + 1)),
             "len_bin: " + ", ".join("{} {:,}".format(b, n) for b, n in
                                     sorted(Counter(rows[k]["len_bin"] for k in w3).items())),
             "total aa {:,}".format(sum(int(rows[k]["aa_len"]) for k in w3))]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
