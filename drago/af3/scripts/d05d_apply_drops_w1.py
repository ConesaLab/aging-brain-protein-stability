#!/usr/bin/env python3
"""Remove dropped structures (~/af3/drops/*.tsv) from W1 MSA chunks that have not started.

Chunks listed in --frozen_chunks (default 1: MSA done, templates running) keep their manifest
rows unchanged, dropped structures included; those are filtered at the GPU step like every
other wave. For every other chunk, dropped structures leave the manifest, and the remaining
rows (manifest order, which is the seeded shuffle) are re-split into template tasks of
<= 1,000. Rewrites w1_manifest.tsv (atomically; frozen rows byte-identical), c<k>/queries.fasta and
c<k>/task_<t>.txt. The previous manifest and chunk files go to w1/pre_drops_<date>/.
waves.tsv is not touched.
"""

import argparse
import csv
import datetime
import os
import shutil
from collections import Counter
from pathlib import Path

TASK_SIZE = 1000


def read_fasta(path, keep):
    seqs, name = {}, None
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                name = name if name in keep else None
                if name:
                    seqs[name] = []
            elif name:
                seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1_dir", type=Path, default=Path.home() / "af3/w1")
    ap.add_argument("--drops_dir", type=Path, default=Path.home() / "af3/drops")
    ap.add_argument("--structures_fasta", default=str(Path.home() / "af3/inputs/structures.fasta"))
    ap.add_argument("--frozen_chunks", default="1")
    args = ap.parse_args()
    d = args.w1_dir
    frozen = set(args.frozen_chunks.split(","))

    drops = {}
    for p in sorted(args.drops_dir.glob("*.tsv")):
        with open(p) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                drops.setdefault(r["struct_id"], p.name)

    with open(d / "w1_manifest.tsv") as f:
        header = f.readline()
        lines = f.readlines()
    cols = header.rstrip("\n").split("\t")
    ci, ti = cols.index("chunk"), cols.index("task")

    out, kept = [], {}
    stats = Counter()
    for line in lines:
        v = line.rstrip("\n").split("\t")
        c = v[ci]
        if c in frozen:
            out.append(line)
            stats[(c, "frozen_dropped" if v[0] in drops else "frozen_kept")] += 1
            continue
        if v[0] in drops:
            stats[(c, "dropped:" + drops[v[0]])] += 1
            continue
        kept.setdefault(c, []).append(v)
        stats[(c, "kept")] += 1
    for c, rows in kept.items():
        for i, v in enumerate(rows):
            v[ti] = str(i // TASK_SIZE)
            out.append("\t".join(v) + "\n")

    bak = d / "pre_drops_{}".format(datetime.date.today().isoformat())
    bak.mkdir(exist_ok=False)
    shutil.copy2(d / "w1_manifest.tsv", bak / "w1_manifest.tsv")
    for c in kept:
        (bak / "c{}".format(c)).mkdir()
        for p in (d / "c{}".format(c)).iterdir():
            if p.name == "queries.fasta" or p.name.startswith("task_"):
                shutil.move(str(p), bak / "c{}".format(c) / p.name)

    keep_ids = {v[0] for rows in kept.values() for v in rows}
    seqs = read_fasta(args.structures_fasta, keep_ids)
    for c, rows in kept.items():
        cd = d / "c{}".format(c)
        assert not (cd / "json").exists(), "chunk {} already has MSA output".format(c)
        with open(cd / "queries.fasta", "w") as f:
            for v in rows:
                assert len(seqs[v[0]]) == int(v[cols.index("aa_len")]), v[0]
                f.write(">{}\n{}\n".format(v[0], seqs[v[0]]))
        for t in sorted({v[ti] for v in rows}, key=int):
            (cd / "task_{}.txt".format(t)).write_text("".join(v[0] + "\n" for v in rows if v[ti] == t))

    tmp = d / "w1_manifest.tsv.tmp"
    with open(tmp, "w") as f:
        f.write(header)
        f.writelines(out)
    os.replace(tmp, d / "w1_manifest.tsv")

    rep = ["d05d {}: drops applied to W1 chunks {}; frozen {}".format(
               datetime.date.today(), ",".join(sorted(kept)), ",".join(sorted(frozen))),
           "drop files: " + ", ".join(sorted({v for v in drops.values()})),
           "manifest rows: {:,} -> {:,}".format(len(lines), len(out))]
    for k in sorted(stats):
        rep.append("  c{}\t{}\t{:,}".format(k[0], k[1], stats[k]))
    for c, rows in sorted(kept.items()):
        n = Counter(v[ti] for v in rows)
        rep.append("  c{} tasks: {} ({})".format(c, len(n), ", ".join(str(n[t]) for t in sorted(n, key=int))))
    clean = sum(1 for line in out if line.split("\t", 1)[0] not in drops)
    rep.append("W1 after all drops (GPU set): {:,}".format(clean))
    with open(d / "summary.txt", "a") as f:
        f.write("\n" + "\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
