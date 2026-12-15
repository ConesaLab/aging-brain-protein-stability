#!/usr/bin/env python3
"""Verify and merge the Alejandro external-fold GPU results (Part B of
~/docs/act3_features_and_ale_ext_proposal_2026-10-21.md). d06e is the W1 version.

Target = ale_ext/w1_manifest.tsv (d07; 1,823 = 1,500 novel + 323 Alejandro-only partners). No drops (the draw
was made from the b23c eligible set). Results are read from the manifests of ale_ext/gpu/t<k>/ (array d06d,
TAG=ale_ext), never from a marker file. A structure counts as done only if it has an 'ok' row AND its model
(.cif.gz), summary_confidences.json and a per-residue pLDDT line of length n_res exist in the same directory.

Partners: partner_source brain_w1 -> partner_id is a brain struct_id, metrics from results/w1_af3.tsv (must be
FPM with the Alejandro partner's aa_len); ale_fold -> partner_id is an ALE_ partner folded in this run.

HOLD-OUT: the outputs are the external test set. No model-building or tuning script reads them, and this script
prints counts only, never pLDDT / pTM / delta distributions. The label (delta pLDDT <= -10) is applied by the
single evaluation script, not here.

Writes:
  ale_ext/gpu/verify.txt        counts per role / category / task, failures, check results
  ale_ext/gpu/missing.tsv       target not done: struct_id, task, n_fail, last_error, data_json
  ale_ext/gpu/rerun_inputs.txt  data.json paths of missing structures (d03 --inputs)
  only when all done, or with --partial (suffix _partial):
  results/ale_ext_af3.tsv             one row per folded structure (1,823): metadata + AF3 metrics
  results/ale_ext_pairs.tsv           one row per novel structure (1,500): novel + partner metrics, d_plddt,
                                      d_ptm, d_disorder_frac (novel - partner), single_seq flag
  results/ale_ext_per_residue.tsv.gz  struct_id, per-residue pLDDT (top model), folded structures only
"""

import argparse
import csv
import datetime
import gzip
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

csv.field_size_limit(sys.maxsize)

METRICS = ["mean_plddt", "ptm", "disorder_frac", "ranking_score", "fraction_disordered",
           "has_clash", "mean_plddt_atom", "msa_depth", "n_templates"]
OUT_COLS = (["struct_id", "orig_struct_id", "role", "category", "gene_id", "gene_name", "ref_struct_id",
             "partner_id", "partner_source", "aa_len", "n_reads", "n_proteins", "len_bin", "read_bin", "stratum",
             "brain_match_fold"]
            + METRICS + ["well_folded", "bucket", "task", "gpu", "t_total"])
PAIR_METRICS = ["mean_plddt", "ptm", "disorder_frac", "msa_depth", "well_folded"]
PAIR_COLS = (["struct_id", "orig_struct_id", "category", "gene_id", "gene_name", "aa_len", "n_reads",
              "len_bin", "read_bin", "stratum", "brain_match_fold", "partner_id", "partner_source", "partner_aa_len"]
             + PAIR_METRICS + ["partner_" + m for m in PAIR_METRICS]
             + ["d_plddt", "d_ptm", "d_disorder_frac", "single_seq"])


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def well_folded(r):
    try:
        return int(float(r["mean_plddt"]) >= 70 and float(r["ptm"]) >= 0.5)
    except (TypeError, ValueError):
        return ""


def delta(a, b):
    return "{:.4f}".format(float(a) - float(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave_dir", type=Path, default=Path.home() / "af3/ale_ext")
    ap.add_argument("--eligible", type=Path, default=Path.home() / "alejandro_protein/eligible_set.tsv")
    ap.add_argument("--brain_w1", type=Path, default=Path.home() / "af3/results/w1_af3.tsv")
    ap.add_argument("--results_dir", type=Path, default=Path.home() / "af3/results")
    ap.add_argument("--partial", action="store_true", help="merge whatever is done")
    args = ap.parse_args()
    g = args.wave_dir / "gpu"

    man = read(args.wave_dir / "w1_manifest.tsv")
    target = {r["struct_id"]: r for r in man}
    if len(target) != len(man):
        sys.exit("duplicate struct_id in the manifest")
    assign = {r["struct_id"]: r for r in read(g / "tasks" / "task_assign.tsv")}

    dirs = sorted(((p.name[1:], p) for p in g.glob("t[0-9]*") if p.is_dir()), key=lambda x: int(x[0]))

    done = {}                      # sid -> (task, row)
    dup = Counter()
    fails = defaultdict(list)      # sid -> [(task, error)]
    incomplete = Counter()         # ok row but model/per-residue missing
    stray = set()                  # ok result for a struct_id outside the target
    len_mismatch = []              # n_res != manifest aa_len
    per_res = {}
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
                        pr[parts[0]] = parts[1]      # last line wins (rerun after a kill)
        for r in read(mf):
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
            if int(r["n_res"]) != int(target[sid]["aa_len"]):
                len_mismatch.append(sid)
            done[sid] = (task, r)
            per_res[sid] = res

    # Partners: every novel row needs one, from this run or from brain W1.
    novel = [s for s, r in target.items() if r["role"] == "novel"]
    w1 = {r["struct_id"]: r for r in read(args.brain_w1)}
    elig = {r["struct_id"]: r for r in read(args.eligible)}
    partner_err = []
    for sid in novel:
        r = target[sid]
        p_orig = r["ref_struct_id"][4:]               # ALE_<Alejandro FPM struct_id>
        if r["partner_source"] == "brain_w1":
            b = w1.get(r["partner_id"])
            if b is None:
                partner_err.append((sid, "brain partner not in w1_af3.tsv"))
            elif b["category"] != "FPM" or b["aa_len"] != elig[p_orig]["aa_len"]:
                partner_err.append((sid, "brain partner not FPM or aa_len differs"))
        elif r["partner_source"] == "ale_fold":
            if r["partner_id"] != r["ref_struct_id"] or target.get(r["partner_id"], {}).get("role") != "partner":
                partner_err.append((sid, "ale_fold partner not in the manifest as a partner"))
        else:
            partner_err.append((sid, "unknown partner_source"))

    def partner_metrics(sid):
        r = target[sid]
        if r["partner_source"] == "brain_w1":
            return w1.get(r["partner_id"])
        return done[r["partner_id"]][1] if r["partner_id"] in done else None

    missing = [sid for sid in target if sid not in done]
    lines = []
    out = lines.append
    out("Alejandro external fold GPU verify  {}".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M")))
    out("target (ale_ext manifest): {:,}".format(len(target)))
    out("done {:,}  missing {:,}  ({} result dirs)".format(len(done), len(missing), len(dirs)))
    out("")
    out("{:16s} {:>8s} {:>8s} {:>8s}".format("role/category", "target", "done", "missing"))
    for f in (lambda s: target[s]["role"],
              lambda s: target[s]["role"] + "/" + target[s]["category"]):
        tot, dn = Counter(), Counter()
        for sid in target:
            tot[f(sid)] += 1
            dn[f(sid)] += sid in done
        for k in sorted(tot):
            out("{:16s} {:8,} {:8,} {:8,}".format(k, tot[k], dn[k], tot[k] - dn[k]))
    out("")
    out("per task (task_assign.tsv)")
    tot, dn = Counter(), Counter()
    for sid in target:
        t = assign[sid]["task"] if sid in assign else "?"
        tot[t] += 1
        dn[t] += sid in done
    for t in sorted(tot, key=lambda x: int(x) if x.isdigit() else 99):
        flag = "" if dn[t] == tot[t] else "  <- {} missing".format(tot[t] - dn[t])
        out("  {:>5s} {:6,} / {:6,}{}".format(t, dn[t], tot[t], flag))
    out("")
    n_pairs = sum(1 for s in novel if s in done and partner_metrics(s) is not None)
    src = Counter(target[s]["partner_source"] for s in novel)
    out("pairs: novel {:,} (partner brain_w1 {:,}, ale_fold {:,}); complete pairs {:,}".format(
        len(novel), src["brain_w1"], src["ale_fold"], n_pairs))
    out("")
    out("checks")
    out("  struct_id outside the manifest with an ok result: {}{}".format(
        len(stray), "  FAIL " + ",".join(sorted(stray)[:10]) if stray else "  ok"))
    out("  task_assign rows not in the manifest / manifest rows without a task: {} / {}".format(
        len(set(assign) - set(target)), len(set(target) - set(assign))))
    out("  partner checks (brain partner in W1, FPM, same aa_len; ale partner folded here): {}{}".format(
        len(partner_err), "  FAIL" if partner_err else "  ok"))
    for sid, e in partner_err[:10]:
        out("    {}  {}".format(sid, e))
    out("  n_res != manifest aa_len: {}{}".format(
        len(len_mismatch), "  FAIL " + ",".join(len_mismatch[:10]) if len_mismatch else "  ok"))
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
            path = args.wave_dir / "data" / r["af3_name"] / (r["af3_name"] + "_data.json")
            last = fails[sid][-1][1] if fails[sid] else ""
            f.write("{}\t{}\t{}\t{}\t{}\n".format(
                sid, assign[sid]["task"] if sid in assign else "?",
                len(fails[sid]), last.replace("\t", " "), path))
            fr.write("{}\n".format(path))

    if partner_err or len_mismatch:
        sys.exit("check failed: no merge")
    complete = not missing and not stray
    if not (complete or args.partial):
        print("not complete: no merge (use --partial to merge what is done)")
        sys.exit(1)

    for sid, r in target.items():          # manifest and b23c eligible set must agree
        e = elig.get(r["orig_struct_id"])
        if e is None or (e["category_cds"], e["gene_id"], e["aa_len"]) != (r["category"], r["gene_id"], r["aa_len"]):
            sys.exit("metadata mismatch with {} for {}".format(args.eligible, sid))

    sfx = "" if complete else "_partial"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    tsv = args.results_dir / "ale_ext_af3{}.tsv".format(sfx)
    pairs = args.results_dir / "ale_ext_pairs{}.tsv".format(sfx)
    prz = args.results_dir / "ale_ext_per_residue{}.tsv.gz".format(sfx)
    with open(tsv, "w") as f, gzip.open(prz, "wt") as fz:
        f.write("\t".join(OUT_COLS) + "\n")
        fz.write("struct_id\tplddt_per_residue\n")
        for sid in target:
            if sid not in done:
                continue
            task, r = done[sid]
            m, e = target[sid], elig[target[sid]["orig_struct_id"]]
            row = {k: m[k] for k in OUT_COLS if k in m}
            row.update({"gene_name": e["gene_name"], "n_proteins": e["n_proteins"],
                        "well_folded": well_folded(r), "task": task})
            row.update({k: r[k] for k in METRICS + ["bucket", "gpu", "t_total"]})
            f.write("\t".join(str(row[c]) for c in OUT_COLS) + "\n")
            fz.write("{}\t{}\n".format(sid, per_res[sid]))

    n_written = 0
    with open(pairs, "w") as f:
        f.write("\t".join(PAIR_COLS) + "\n")
        for sid in novel:
            p = partner_metrics(sid)
            if sid not in done or p is None:
                continue
            m, r = target[sid], done[sid][1]
            row = {k: m[k] for k in PAIR_COLS if k in m}
            row["gene_name"] = elig[m["orig_struct_id"]]["gene_name"]
            row["partner_aa_len"] = elig[m["ref_struct_id"][4:]]["aa_len"]
            nv = dict(r, well_folded=well_folded(r))
            pv = dict(p, well_folded=well_folded(p))
            for k in PAIR_METRICS:
                row[k], row["partner_" + k] = nv[k], pv[k]
            row["d_plddt"] = delta(nv["mean_plddt"], pv["mean_plddt"])
            row["d_ptm"] = delta(nv["ptm"], pv["ptm"])
            row["d_disorder_frac"] = delta(nv["disorder_frac"], pv["disorder_frac"])
            row["single_seq"] = int(int(nv["msa_depth"]) <= 1 or int(pv["msa_depth"]) <= 1)
            f.write("\t".join(str(row[c]) for c in PAIR_COLS) + "\n")
            n_written += 1
    print("merged {:,} structures -> {}, {}; {:,} pairs -> {}".format(len(done), tsv, prz, n_written, pairs))


if __name__ == "__main__":
    main()
