"""Diagnose the m04 IPM alignment check (ale_ext 0.938 < 0.95; brain 0.9615) by failure mode, both datasets."""
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, "/lustre/home/i2sysbio/iheslenji/analysis/act3_features")
from m04_features import parse_blocks, g2c  # noqa: E402

BASE = "/lustre/home/i2sysbio/iheslenji/analysis/act3_features"


def fasta(p):
    s, n = {}, None
    for ln in open(p):
        if ln.startswith(">"):
            n = ln[1:].split()[0]
            s[n] = []
        else:
            s[n].append(ln.strip())
    return {k: "".join(v) for k, v in s.items()}


out = []
for ds in ["brain", "ale_ext"]:
    rows = pd.read_csv(f"{BASE}/{ds}/rows.tsv.gz", sep="\t", keep_default_na=False, dtype={"partner_id": str})
    rows["paired"] = rows.paired.astype(str) == "True"
    ipm = rows[rows.paired & (rows.category == "IPM")].set_index("row_id")
    seq = fasta(f"{BASE}/{ds}/seqs.fasta")
    blk = pd.read_csv(f"{BASE}/{ds}/aln_blocks.tsv.gz", sep="\t", keep_default_na=False).set_index("row_id")
    for r, x in ipm.iterrows():
        strand, ib = parse_blocks(x.key)
        _, pb = parse_blocks(x.partner_key)
        off = g2c(ib[0][0] if strand == "+" else ib[-1][1], pb, strand)
        b = blk.at[r, "blocks"]
        nl = int(b.split(":")[0].split("-")[0]) if b else None
        q, p = seq[r], seq[x.partner_id]
        hit = p.find(q)
        # IPM 3' end: does its last CDS coordinate sit in the partner CDS and at the partner's end?
        end = g2c(ib[-1][1] if strand == "+" else ib[0][0], pb, strand)
        plen = sum(e - s + 1 for s, e in pb)
        if off is None:
            mode = "start_outside_partner_cds"
        elif off % 3:
            mode = "start_out_of_frame"
        elif off // 3 == nl:
            mode = "ok"
        else:
            mode = "aln_offset_differs"
        out.append(dict(dataset=ds, row_id=r, gene=x.gene_name, subtype=x.protein_subtype, mode=mode,
                        off_aa=None if off is None else off / 3, nterm_lost=nl, q_len=len(q), p_len=len(p),
                        q_is_partner_suffix=p.endswith(q), q_in_partner_at=hit,
                        same_exon_chain_downstream=end is not None and end == plen - 1 - 3,
                        q_end_in_partner=end is not None, n_q_exons=len(ib), n_p_exons=len(pb)))
d = pd.DataFrame(out)
d.to_csv(f"{BASE}/diag/ipm_check_rows.tsv", sep="\t", index=False)
for ds, g in d.groupby("dataset", sort=False):
    print(f"== {ds}: n {len(g)}, ok {100 * (g['mode'] == 'ok').mean():.2f}%")
    print(g["mode"].value_counts().to_string())
    f = g[g["mode"] != "ok"]
    print("failures: IPM seq is an exact suffix of partner:", int(f.q_is_partner_suffix.sum()),
          "| IPM seq found inside partner:", int((f.q_in_partner_at >= 0).sum()),
          "| IPM 3' end inside partner CDS:", int(f.q_end_in_partner.sum()))
    print("ok rows: exact suffix", f"{100 * g[g['mode'] == 'ok'].q_is_partner_suffix.mean():.1f}%")
    print("failure subtypes:", dict(Counter(f.subtype)))
    a = f[f["mode"] == "aln_offset_differs"]
    if len(a):
        print("aln_offset_differs: nterm_lost - off_aa:", dict(Counter((a.nterm_lost - a.off_aa).astype(int))))
    print(f.head(12)[["row_id", "gene", "mode", "off_aa", "nterm_lost", "q_len", "p_len", "q_is_partner_suffix", "q_in_partner_at"]].to_string(index=False))
