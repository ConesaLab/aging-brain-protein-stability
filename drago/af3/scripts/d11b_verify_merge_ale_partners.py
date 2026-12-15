#!/usr/bin/env python3
"""Verify + merge the ale_partners wave (d11; 2,957 Alejandro FPM partners, no novel structures).

Done = 'ok' row in ale_partners/gpu/t<k>/manifest.tsv AND model cif.gz + summary_confidences + per-residue line
with n_res values (same rule as d07b/d06e; never a marker file).

Then resolves AF3 metrics for EVERY Alejandro paired-novel partner listed in ale_partners/partner_sources.tsv
(14,023): brain_w1 -> results/w1_af3.tsv (must be FPM, same aa_len), ale_ext -> results/ale_ext_af3.tsv rows with
role == partner ONLY (the 1,500 hold-out novel rows are never read), ale_partners -> this run.

Outputs:
  ale_partners/gpu/verify.txt, missing.tsv
  results/ale_partners_af3.tsv               one row per folded structure (2,957)
  results/ale_partners_per_residue.tsv.gz    struct_id, per-residue pLDDT
  results/ale_partner_metrics.tsv            one row per partner_sources row (14,023): source + AF3 metrics
"""
import argparse
import csv
import datetime
import gzip
import sys
from collections import Counter, defaultdict
from pathlib import Path

csv.field_size_limit(sys.maxsize)

METRICS = ["mean_plddt", "ptm", "disorder_frac", "ranking_score", "fraction_disordered",
           "has_clash", "mean_plddt_atom", "msa_depth", "n_templates"]
OUT_COLS = (["struct_id", "orig_struct_id", "role", "category", "gene_id", "ref_struct_id", "key", "aa_len",
             "n_reads", "n_novel", "n_novel_reads", "len_bin", "read_bin"]
            + METRICS + ["well_folded", "bucket", "task", "gpu", "t_total"])
PM_COLS = (["orig_struct_id", "key", "source", "metrics_id", "aa_len", "n_reads", "n_novel", "n_novel_reads"]
           + METRICS + ["well_folded", "single_seq"])


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def well_folded(r):
    try:
        return int(float(r["mean_plddt"]) >= 70 and float(r["ptm"]) >= 0.5)
    except (TypeError, ValueError):
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave_dir", type=Path, default=Path.home() / "af3/ale_partners")
    ap.add_argument("--results_dir", type=Path, default=Path.home() / "af3/results")
    args = ap.parse_args()
    g = args.wave_dir / "gpu"

    man = read(args.wave_dir / "w1_manifest.tsv")
    target = {r["struct_id"]: r for r in man}
    if len(target) != len(man):
        sys.exit("duplicate struct_id in the manifest")

    done, per_res = {}, {}
    dup, incomplete = Counter(), Counter()
    fails = defaultdict(list)
    stray, len_mismatch = set(), []
    dirs = sorted(((p.name[1:], p) for p in g.glob("t[0-9]*") if p.is_dir()), key=lambda x: int(x[0]))
    for task, d in dirs:
        mf = d / "manifest.tsv"
        if not mf.exists():
            continue
        pr = {}
        if (d / "per_residue.tsv").exists():
            with open(d / "per_residue.tsv") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) == 2:
                        pr[parts[0]] = parts[1]
        for r in read(mf):
            sid, st = r.get("struct_id"), r.get("status")
            if st == "fail":
                fails[sid].append((task, r.get("error") or ""))
                continue
            if st != "ok":
                continue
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
            if int(r["n_res"]) != int(target[sid]["aa_len"]):
                len_mismatch.append(sid)
            done[sid] = (task, r)
            per_res[sid] = res
    missing = [s for s in target if s not in done]

    # Partner sources -> metrics
    ps = read(args.wave_dir / "partner_sources.tsv")
    w1 = {r["struct_id"]: r for r in read(args.results_dir / "w1_af3.tsv")}
    ale_ext_p = {r["struct_id"]: r for r in read(args.results_dir / "ale_ext_af3.tsv") if r["role"] == "partner"}
    pm_rows, perr = [], []
    for r in ps:
        src, mid = r["source"], r["metrics_id"]
        if src == "brain_w1":
            m = w1.get(mid)
            if m is None or m["category"] != "FPM" or m["aa_len"] != r["aa_len"]:
                perr.append((mid, src, "missing / not FPM / aa_len differs"))
                continue
        elif src == "ale_ext":
            m = ale_ext_p.get(mid)
            if m is None or m["aa_len"] != r["aa_len"]:
                perr.append((mid, src, "missing / aa_len differs"))
                continue
        elif src == "ale_partners":
            m = done[mid][1] if mid in done else None
            if m is None or target[mid]["aa_len"] != r["aa_len"] or target[mid]["key"] != r["key"]:
                perr.append((mid, src, "not folded / aa_len or key differs"))
                continue
        else:
            perr.append((mid, src, "unknown source"))
            continue
        row = {k: r[k] for k in PM_COLS if k in r}
        row.update({k: m[k] for k in METRICS})
        row["well_folded"] = well_folded(m)
        row["single_seq"] = int(int(m["msa_depth"]) <= 1)
        pm_rows.append(row)
    keys = Counter(r["key"] for r in ps)

    lines = []
    out = lines.append
    out("d11b verify ale_partners  {}".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M")))
    out("target (ale_partners manifest): {:,}  roles {}".format(len(target), dict(Counter(r["role"] for r in man))))
    out("done: {:,}   missing: {:,}".format(len(done), len(missing)))
    out("done per task: {}".format(dict(sorted(Counter(t for t, _ in done.values()).items(), key=lambda x: int(x[0])))))
    out("checks:")
    out("  struct_id outside the manifest with an ok result: {}{}".format(len(stray), "  FAIL" if stray else "  ok"))
    out("  n_res != manifest aa_len: {}{}".format(len(len_mismatch), "  FAIL" if len_mismatch else "  ok"))
    out("  structures with ok results in >1 dir (first kept): {}".format(len(dup)))
    out("  ok rows without model / per-residue (not counted): {}".format(sum(incomplete.values())))
    out("  structures with >= 1 failed attempt: {} (still missing {})".format(
        len(fails), sum(1 for s in fails if s not in done)))
    depth1 = sum(1 for _, r in done.values() if r["msa_depth"] and int(r["msa_depth"]) <= 1)
    out("  done with msa_depth <= 1 (single-sequence fold): {}".format(depth1))
    out("partner sources: {:,} rows {}; duplicate keys {}".format(
        len(ps), dict(Counter(r["source"] for r in ps)), sum(1 for k, n in keys.items() if n > 1)))
    out("  resolved with metrics: {:,}; errors {}{}".format(len(pm_rows), len(perr), "  FAIL" if perr else "  ok"))
    for e in perr[:10]:
        out("    {}".format(e))
    if pm_rows:
        for src in ("brain_w1", "ale_ext", "ale_partners"):
            sub = [r for r in pm_rows if r["source"] == src]
            if sub:
                pl = sorted(float(r["mean_plddt"]) for r in sub)
                wf = sum(int(r["well_folded"]) for r in sub) / len(sub)
                out("  {:13s} n {:6,}  median pLDDT {:.1f}  well-folded {:.3f}  single-seq {}".format(
                    src, len(sub), pl[len(pl) // 2], wf, sum(r["single_seq"] for r in sub)))
    report = "\n".join(lines) + "\n"
    (g / "verify.txt").write_text(report)
    print(report, end="")
    with open(g / "missing.tsv", "w") as f:
        f.write("struct_id\tn_fail\tlast_error\n")
        for sid in missing:
            f.write("{}\t{}\t{}\n".format(sid, len(fails[sid]), (fails[sid][-1][1] if fails[sid] else "")))

    if missing or stray or len_mismatch or perr or len(pm_rows) != len(ps):
        sys.exit("not complete or check failed: no merge")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    with open(args.results_dir / "ale_partners_af3.tsv", "w") as f, \
            gzip.open(args.results_dir / "ale_partners_per_residue.tsv.gz", "wt") as fz:
        f.write("\t".join(OUT_COLS) + "\n")
        fz.write("struct_id\tplddt_per_residue\n")
        for sid, m in target.items():
            task, r = done[sid]
            row = {k: m.get(k, "") for k in OUT_COLS}
            row.update({k: r[k] for k in METRICS + ["bucket", "gpu", "t_total"]})
            row.update({"well_folded": well_folded(r), "task": task})
            f.write("\t".join(str(row[c]) for c in OUT_COLS) + "\n")
            fz.write("{}\t{}\n".format(sid, per_res[sid]))
    with open(args.results_dir / "ale_partner_metrics.tsv", "w") as f:
        f.write("\t".join(PM_COLS) + "\n")
        for row in pm_rows:
            f.write("\t".join(str(row[c]) for c in PM_COLS) + "\n")
    print("merged {:,} folds -> ale_partners_af3.tsv / _per_residue.tsv.gz; {:,} partner rows -> "
          "ale_partner_metrics.tsv".format(len(done), len(pm_rows)))


if __name__ == "__main__":
    main()
