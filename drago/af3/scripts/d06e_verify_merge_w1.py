#!/usr/bin/env python3
"""Verify and merge W1 GPU results (step 3 of ~/docs/af3_w1_gpu_proposal_2026-10-15.md).

Target = w1_manifest.tsv minus ~/af3/drops/*.tsv (22,432). Results are read from the
manifests of w1/gpu/test/ (GPU test 2149453) and w1/gpu/t<k>/ (array d06d); never from
a marker file. A structure counts as done only if it has an 'ok' row AND its model
(.cif.gz), summary_confidences.json and a per-residue pLDDT line of length n_res exist
in the same directory.

Checks: every target done; no result for a dropped or non-W1 struct_id; structures
with an ok row in more than one directory (reported, first kept: test, then t0, t1, ...).

Writes:
  w1/gpu/verify.txt        counts per block / category / task, failures, check results
  w1/gpu/missing.tsv       target not done: struct_id, task, n_fail, last_error, data_json
  w1/gpu/rerun_inputs.txt  data.json paths of missing structures (d03 --inputs)
  only when all done, or with --partial (suffix _partial):
  results/w1_af3.tsv           one row per structure: metadata + AF3 metrics
  results/w1_per_residue.tsv.gz  struct_id, per-residue pLDDT (top model)
--pack (complete set only): results/w1_af3_<date>.tar.gz (tables + verify.txt +
  MD5SUMS) and results/w1_af3_models_<date>.tar (models), for the transfer to Garnatxa
  (/storage/gge/Igor/per_read/af3_full/).
"""

import argparse
import csv
import datetime
import glob
import gzip
import hashlib
import os
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

csv.field_size_limit(sys.maxsize)

META = ["gene_name", "best_ref_tx", "n_reads", "n_proteins"]  # + category_p14 (structures.tsv "category")
METRICS = ["mean_plddt", "ptm", "disorder_frac", "ranking_score", "fraction_disordered",
           "has_clash", "mean_plddt_atom", "msa_depth", "n_templates"]
OUT_COLS = (["struct_id", "category", "block", "gene_id", "gene_name", "ref_struct_id",
             "aa_len", "n_reads", "n_proteins", "category_p14", "best_ref_tx"]
            + METRICS + ["well_folded", "bucket", "task", "gpu", "t_total"])


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def well_folded(r):
    try:
        return int(float(r["mean_plddt"]) >= 70 and float(r["ptm"]) >= 0.5)
    except (TypeError, ValueError):
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1_dir", type=Path, default=Path.home() / "af3/w1")
    ap.add_argument("--drops_dir", default=str(Path.home() / "af3/drops"))
    ap.add_argument("--structures", type=Path, default=Path.home() / "af3/inputs/structures.tsv")
    ap.add_argument("--results_dir", type=Path, default=Path.home() / "af3/results")
    ap.add_argument("--partial", action="store_true", help="merge whatever is done")
    ap.add_argument("--pack", action="store_true", help="tarballs for Garnatxa (complete set only)")
    args = ap.parse_args()
    g = args.w1_dir / "gpu"

    drops = set()
    for p in glob.glob(os.path.join(args.drops_dir, "*.tsv")):
        drops |= {r["struct_id"] for r in read(p)}
    w1_all = read(args.w1_dir / "w1_manifest.tsv")
    target = {r["struct_id"]: r for r in w1_all if r["struct_id"] not in drops}
    w1_ids = {r["struct_id"] for r in w1_all}
    assign = {r["struct_id"]: r for r in read(g / "tasks" / "task_assign.tsv")}
    partners = {r["ref_struct_id"] for r in target.values() if r["category"] != "FPM"}

    def block_of(sid):
        r = target[sid]
        if r["category"] != "FPM" or sid in partners:
            return "paired"
        return "fpm_unpaired"

    # Result directories in priority order: test, then t0, t1, ...
    dirs = [("test", g / "test")]
    dirs += sorted(((p.name[1:], p) for p in g.glob("t[0-9]*") if p.is_dir()),
                   key=lambda x: int(x[0]))

    done = {}                      # sid -> (task, row)
    dup = Counter()
    fails = defaultdict(list)      # sid -> [(task, error)]
    incomplete = Counter()         # ok row but model/per-residue missing
    stray = set()                  # ok result for a struct_id outside the target
    per_res = {}
    for task, d in dirs:
        man = d / "manifest.tsv"
        if not man.exists():
            continue
        pr = {}
        if (d / "per_residue.tsv").exists():
            with open(d / "per_residue.tsv") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) == 2:
                        pr[parts[0]] = parts[1]      # last line wins (rerun after a kill)
        for r in read(man):
            sid, st = r.get("struct_id"), r.get("status")
            if st == "fail":
                fails[sid].append((task, r.get("error") or ""))
                continue
            if st != "ok":
                continue                              # truncated row from a killed job
            if sid not in target:
                stray.add(sid)
                continue
            res = pr.get(sid)
            ok_files = ((d / "models" / (sid + ".cif.gz")).exists()
                        and (d / "models" / (sid + "_summary_confidences.json")).exists()
                        and res is not None and len(res.split(",")) == int(r["n_res"]))
            if not ok_files:
                incomplete[task] += 1
                continue
            if sid in done:
                dup[sid] += 1
                continue
            done[sid] = (task, r)
            per_res[sid] = res

    missing = [sid for sid in target if sid not in done]
    lines = []
    out = lines.append
    out("W1 GPU verify  {}".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M")))
    out("target (W1 manifest {:,} minus drops {:,}): {:,}".format(
        len(w1_all), len(w1_ids & drops), len(target)))
    out("done {:,}  missing {:,}  ({} result dirs)".format(len(done), len(missing), len(dirs)))
    out("")
    out("{:14s} {:>8s} {:>8s} {:>8s}".format("block/category", "target", "done", "missing"))
    for key, f in (("block", block_of), ("category", lambda s: target[s]["category"])):
        tot, dn = Counter(), Counter()
        for sid in target:
            tot[f(sid)] += 1
            dn[f(sid)] += sid in done
        for k in sorted(tot):
            out("{:14s} {:8,} {:8,} {:8,}".format(k, tot[k], dn[k], tot[k] - dn[k]))
    out("")
    out("per task (task_assign.tsv; 'test' = job 2149453)")
    tot, dn = Counter(), Counter()
    for sid in target:
        t = assign[sid]["task"] if sid in assign else "test"
        tot[t] += 1
        dn[t] += sid in done
    for t in sorted(tot, key=lambda x: (x != "test", int(x) if x.isdigit() else -1)):
        flag = "" if dn[t] == tot[t] else "  <- {} missing".format(tot[t] - dn[t])
        out("  {:>5s} {:6,} / {:6,}{}".format(t, dn[t], tot[t], flag))
    out("")
    out("checks")
    out("  dropped or non-W1 struct_id with an ok result: {}{}".format(
        len(stray), "  FAIL " + ",".join(sorted(stray)[:10]) if stray else "  ok"))
    out("  structures with ok results in >1 dir (first kept): {}".format(len(dup)))
    out("  ok rows without model / per-residue (not counted): {}".format(
        sum(incomplete.values()) or 0) + ("  " + dict(incomplete).__repr__() if incomplete else ""))
    out("  structures with >= 1 failed attempt: {:,} (of which still missing {:,})".format(
        len(fails), sum(1 for s in fails if s not in done)))
    errs = Counter(re.sub(r"\d+", "N", e)[:100] for s in fails if s not in done
                   for _, e in fails[s][-1:])
    for e, n in errs.most_common(10):
        out("    {:5d}  {}".format(n, e))
    if done:
        depth1 = sum(1 for _, r in done.values() if r["msa_depth"] and int(r["msa_depth"]) <= 1)
        out("  done with msa_depth <= 1 (single-sequence fold): {}".format(depth1))
    report = "\n".join(lines) + "\n"
    (g / "verify.txt").write_text(report)
    print(report, end="")

    with open(g / "missing.tsv", "w") as f, open(g / "rerun_inputs.txt", "w") as fr:
        f.write("struct_id\ttask\tn_fail\tlast_error\tdata_json\n")
        for sid in missing:
            r = target[sid]
            path = args.w1_dir / "data" / r["af3_name"] / (r["af3_name"] + "_data.json")
            last = fails[sid][-1][1] if fails[sid] else ""
            f.write("{}\t{}\t{}\t{}\t{}\n".format(
                sid, assign[sid]["task"] if sid in assign else "test",
                len(fails[sid]), last.replace("\t", " "), path))
            fr.write("{}\n".format(path))

    complete = not missing and not stray
    if not (complete or args.partial):
        print("not complete: no merge (use --partial to merge what is done)")
        sys.exit(1)

    # Metadata from structures.tsv, target rows only.
    meta = {}
    with open(args.structures) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["struct_id"] in target:
                meta[r["struct_id"]] = r
    lost = set(target) - set(meta)
    if lost:
        sys.exit("{} target struct_id not in {}".format(len(lost), args.structures))
    for sid, r in target.items():          # W1 manifest and structures.tsv must agree
        m = meta[sid]
        if (m["category_cds"], m["gene_id"], m["aa_len"]) != (r["category"], r["gene_id"], r["aa_len"]):
            sys.exit("metadata mismatch for " + sid)

    sfx = "" if complete else "_partial"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    tsv = args.results_dir / "w1_af3{}.tsv".format(sfx)
    prz = args.results_dir / "w1_per_residue{}.tsv.gz".format(sfx)
    with open(tsv, "w") as f, gzip.open(prz, "wt") as fz:
        f.write("\t".join(OUT_COLS) + "\n")
        fz.write("struct_id\tplddt_per_residue\n")
        for sid in target:
            if sid not in done:
                continue
            task, r = done[sid]
            w, m = target[sid], meta[sid]
            row = {"struct_id": sid, "category": w["category"], "block": block_of(sid),
                   "gene_id": w["gene_id"], "ref_struct_id": w["ref_struct_id"],
                   "aa_len": w["aa_len"], "well_folded": well_folded(r), "task": task}
            row.update({k: m[k] for k in META})
            row["category_p14"] = m["category"]
            row.update({k: r[k] for k in METRICS + ["bucket", "gpu", "t_total"]})
            f.write("\t".join(str(row[c]) for c in OUT_COLS) + "\n")
            fz.write("{}\t{}\n".format(sid, per_res[sid]))
    print("merged {:,} structures -> {}, {}".format(len(done), tsv, prz))

    if args.pack:
        if not complete:
            sys.exit("--pack needs the complete set")
        day = datetime.date.today().isoformat()
        md5s = args.results_dir / "MD5SUMS_w1_af3"
        md5s.write_text("".join("{}  {}\n".format(md5(p), p.name) for p in (tsv, prz)))
        tb = args.results_dir / "w1_af3_{}.tar.gz".format(day)
        with tarfile.open(tb, "w:gz") as t:
            for p in (tsv, prz, md5s, g / "verify.txt"):
                t.add(p, arcname="w1_af3/" + p.name)
        tm = args.results_dir / "w1_af3_models_{}.tar".format(day)
        with tarfile.open(tm, "w") as t:          # models are already gzipped
            for sid, (task, _) in done.items():
                d = dict(dirs)[task] / "models"
                for name in (sid + ".cif.gz", sid + "_summary_confidences.json"):
                    t.add(d / name, arcname="w1_af3_models/" + name)
        for p in (tb, tm):
            print("{}  {}  {:.1f} MB".format(md5(p), p, p.stat().st_size / 1e6))


if __name__ == "__main__":
    main()
