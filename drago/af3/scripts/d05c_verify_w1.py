#!/usr/bin/env python3
"""Check W1 MSA output against the manifest (never a marker file).

Structures listed in --drops_dir/*.tsv are excluded (their chunk-1 data.json was deleted
2026-10-15), so the target is the W1 GPU set.

For every W1 structure: data.json exists, is non-empty and ends with '}'. A seeded 1%
sample (min 50) is fully parsed: name, sequence (vs structures.fasta), unpairedMsa
non-empty, pairedMsa query-only, templates present. MSA depth tables of finished chunks are
concatenated.

Writes into <w1_dir>:
  verify.txt         counts per chunk x task, parse-sample result
  missing.tsv        struct_id, chunk, task of incomplete structures (rerun d05b)
  msa_depth_w1.tsv   per-structure depths (chunks whose d05a finished)
"""

import argparse
import csv
import glob
import json
import os
import random
from collections import Counter
from pathlib import Path


def complete(path):
    try:
        if os.path.getsize(path) == 0:
            return False
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            return f.read(1) == b"}"
    except OSError:
        return False


def read_fasta(path, keep):
    seqs, name = {}, None
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in keep:
                    seqs[name] = []
                else:
                    name = None
            elif name:
                seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1_dir", type=Path, default=Path.home() / "af3/w1")
    ap.add_argument("--drops_dir", default=str(Path.home() / "af3/drops"))
    ap.add_argument("--structures_fasta", default=str(Path.home() / "af3/inputs/structures.fasta"))
    args = ap.parse_args()
    d = args.w1_dir

    with open(d / "w1_manifest.tsv") as f:
        man = list(csv.DictReader(f, delimiter="\t"))
    drops = set()
    for p in glob.glob(os.path.join(args.drops_dir, "*.tsv")):
        with open(p) as f:
            drops |= {r["struct_id"] for r in csv.DictReader(f, delimiter="\t")}
    n_man = len(man)
    man = [r for r in man if r["struct_id"] not in drops]
    path = lambda r: d / "data" / r["af3_name"] / (r["af3_name"] + "_data.json")

    ok, tot, missing = Counter(), Counter(), []
    done = []
    for r in man:
        key = (r["chunk"], r["task"])
        tot[key] += 1
        if complete(path(r)):
            ok[key] += 1
            done.append(r)
        else:
            missing.append(r)

    lines = ["W1 data.json complete: {:,} of {:,} (manifest {:,} minus {:,} dropped)".format(
                 len(done), len(man), n_man, n_man - len(man)), "",
             "chunk\ttask\tcomplete\texpected"]
    for key in sorted(tot, key=lambda k: (int(k[0]), int(k[1]))):
        lines.append("{}\t{}\t{}\t{}".format(*key, ok[key], tot[key]))
    with open(d / "missing.tsv", "w") as f:
        f.write("struct_id\tchunk\ttask\n")
        for r in missing:
            f.write("{}\t{}\t{}\n".format(r["struct_id"], r["chunk"], r["task"]))

    rng = random.Random(20261014)
    sample = rng.sample(done, min(len(done), max(50, len(done) // 100)))
    seqs = read_fasta(args.structures_fasta, {r["struct_id"] for r in sample})
    bad, n_tpl = [], []
    for r in sample:
        try:
            doc = json.load(open(path(r)))
            p = doc["sequences"][0]["protein"]
            assert doc["name"] == r["struct_id"], "name"
            assert p["sequence"] == seqs[r["struct_id"]], "sequence"
            assert p["unpairedMsa"].startswith(">"), "unpairedMsa"
            # merge writes "", AF3 writes it back as the query alone (monomer: unused)
            assert p["pairedMsa"].count(">") <= 1, "pairedMsa"
            assert isinstance(p.get("templates"), list), "templates"
            n_tpl.append(len(p["templates"]))
        except Exception as e:  # noqa: BLE001
            bad.append("{} {}".format(r["struct_id"], e))
    lines += ["", "Parse sample: {} of {} OK".format(len(sample) - len(bad), len(sample))]
    lines += ["  BAD " + b for b in bad]
    if n_tpl:
        n_tpl.sort()
        lines.append("  templates per structure: median {}, zero in {}".format(
            n_tpl[len(n_tpl) // 2], sum(n == 0 for n in n_tpl)))

    header, rows = None, []
    for c in sorted({r["chunk"] for r in man}, key=int):
        p = d / "c{}".format(c) / "msa_depth.tsv"
        if p.exists():
            with open(p) as f:
                header = next(f)
                rows += f.readlines()
    if header:
        (d / "msa_depth_w1.tsv").write_text(header + "".join(rows))
        keep = {r["struct_id"] for r in man}
        rows = [x for x in rows if x.split("\t", 1)[0] in keep]
        merged = sorted(int(x.rstrip("\n").split("\t")[-1]) for x in rows)
        lines.append("MSA depth (merged), {:,} structures: median {}, <= 1 in {}".format(
            len(merged), merged[len(merged) // 2], sum(m <= 1 for m in merged)))

    (d / "verify.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
