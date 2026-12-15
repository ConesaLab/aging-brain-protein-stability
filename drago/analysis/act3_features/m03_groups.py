#!/usr/bin/env python3
"""m03 (brain only): homology groups for the CV folds.

MMseqs2 easy-cluster of all brain eligible sequences at 30% identity / 80% coverage (cov-mode 0, both sequences).
Group = connected component of (same gene) U (same cluster), so all structures of a gene and their paralogs share a
fold. Pre-specified: if the largest group holds > 5% of the paired novel structures, re-cluster at 40% identity
(then 50%); the identity actually used is reported.
Outputs: groups.tsv (row_id, cluster, group, min_seq_id), summary_m03.txt.
"""
import subprocess
import tempfile

import pandas as pd

from m_config import DATASET, MMSEQS, OUT

assert DATASET == "brain"
log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


rows = pd.read_csv(OUT / "rows.tsv.gz", sep="\t", usecols=["row_id", "gene_id", "paired"]).set_index("row_id")


def find(par, x):
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x


for ident in (0.3, 0.4, 0.5):
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        pre = f"{tmp}/clu"
        subprocess.run([str(MMSEQS), "easy-cluster", str(OUT / "seqs.fasta"), pre, f"{tmp}/w",
                        "--min-seq-id", str(ident), "-c", "0.8", "--cov-mode", "0", "--threads", "16"],
                       check=True, stdout=subprocess.DEVNULL)
        clu = pd.read_csv(f"{pre}_cluster.tsv", sep="\t", header=None, names=["rep", "member"])
    cl = clu.set_index("member").rep.reindex(rows.index)
    assert cl.notna().all()
    par = {x: x for x in rows.index}
    for key in (rows.gene_id, cl):
        first = {}
        for rid, g in key.items():
            if g in first:
                a, b = find(par, rid), find(par, first[g])
                if a != b:
                    par[a] = b
            else:
                first[g] = rid
    grp = pd.Series({x: find(par, x) for x in rows.index})
    size_p = grp[rows.paired].value_counts()
    top = size_p.iloc[0] / rows.paired.sum()
    log(f"min_seq_id {ident}: clusters {cl.nunique():,}; groups {grp.nunique():,}; "
        f"largest group = {top:.4f} of paired novel ({size_p.iloc[0]:,}); groups with paired novel {len(size_p):,}")
    if top <= 0.05:
        break
else:
    raise SystemExit("largest group > 5% even at 50% identity")
out = pd.DataFrame({"cluster": cl, "group": grp, "min_seq_id": ident})
out.index.name = "row_id"
out.to_csv(OUT / "groups.tsv", sep="\t")
q = size_p.quantile([0.5, 0.9, 0.99]).round(0).to_dict()
log(f"paired novel per group: median {q[0.5]:.0f}, 90% {q[0.9]:.0f}, 99% {q[0.99]:.0f}, max {size_p.max():,}")
log("top 10 groups (paired novel):", size_p.head(10).to_dict())
(OUT / "summary_m03.txt").write_text("\n".join(log_lines) + "\n")
