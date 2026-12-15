#!/usr/bin/env python3
"""
Axis 1: rule-based productive vs non-productive, from internal features only.

"Internal" means features that do not depend on where the read starts or ends: a premature
terminator relative to the last splice junction, an intron the read has simply not removed,
and a frame that does not survive to the annotated terminator. This is the deliberate design
choice from the 27 July note -- read length has produced a spurious age signal in four
separate analyses, always through the ends, so the headline measure is built from the parts
of a read that 5' truncation cannot reach.

No model and no labels are involved. Every call here is a rule over measured quantities,
which is what makes this stage safe to build before the ground-truth question is settled.

Two guards do the real work, because each corresponds to a way the naive version is wrong:

  INDELS.  p02 measures 5.6 indel events per kb of aligned read, and 44% of reads carry a
  frame-breaking net indel inside the annotated CDS. An indel early in the CDS shifts the
  frame and TD2 then hits a terminator early -- which is indistinguishable, read by read,
  from a genuine PTC. Calling PTCs without this guard would put the false-positive rate near
  44%, swamping any biological effect. So a read whose ORF carries a frame-breaking indel is
  scored `undetermined`, not `non_productive`.

  MISSING TERMINATOR.  A 3'-truncated ORF has no observed stop codon, so the distance from
  the stop to the last junction is undefined. Those reads are `undetermined` too rather than
  being counted as productive by default, which would bias the rate downward exactly where
  coverage is poor.

Three rates come out, ordered by how much they can be trusted:

  retained_intron_rate  needs no CDS, no ORF and no frame -- immune to both guards above and
                        to 5' truncation. The most robust of the three.
  ptc_rate              needs a trustworthy frame and a visible terminator; computed on the
                        evaluable subset only.
  nonproductive_rate    the combined headline measure.

They are reported separately on purpose. If they disagree about age, the disagreement is
itself the result, and collapsing them into one number would hide it.
"""
import argparse
import gzip
import sys
from collections import Counter, defaultdict

NMD_WINDOW = 50      # stop >50 nt upstream of the last junction => NMD candidate
EDGE_MARGIN = 5      # an ORF starting this close to the read edge has an unreliable start

HAS_START = {"complete", "3prime_partial"}
HAS_STOP = {"complete", "5prime_partial"}


def load_orfs(path):
    """read_id -> [(orf_id, type, psauron, aa_len, start0, end0), ...]"""
    orfs = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        fh.readline()
        for line in fh:
            f = line.rstrip("\n").split("\t")
            orfs[f[0]].append((f[1], f[2], float(f[3]), int(f[4]),
                               int(f[5]) - 1, int(f[6]) - 1))
    return orfs


def parse_indels(s):
    if not s:
        return ()
    out = []
    for tok in s.split(","):
        p, d = tok.split(":")
        out.append((int(p), int(d)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--chains", required=True)
    ap.add_argument("--orfs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    args = ap.parse_args()

    orfs = load_orfs(args.orfs)

    cols = ["read_id", "category", "gene_id", "gene_name", "strand_src",
            "orf_id", "orf_type", "orf_anchor", "psauron", "aa_len",
            "orf_start", "orf_end", "net_indel_in_orf", "ref_span_shift",
            "ref_frame_broken", "frame_broken",
            "start_uncertain", "last_jxn", "stop_to_last_jxn",
            "ptc", "retained_intron", "call", "undetermined_reason"]

    n = 0
    calls = Counter()
    reasons = Counter()
    ri_num = ri_den = 0
    ptc_num = ptc_den = 0
    anchors = Counter()
    by_cat = defaultdict(Counter)

    with gzip.open(args.chains, "rt") as fh, gzip.open(args.out, "wt") as out:
        hdr = fh.readline().rstrip("\n").split("\t")
        I = {c: i for i, c in enumerate(hdr)}
        out.write("\t".join(cols) + "\n")

        for line in fh:
            f = line.rstrip("\n").split("\t")
            n += 1
            read_id = f[I["read_id"]]
            cat = f[I["category"]]
            strand_src = f[I["strand_src"]]
            n_ri = int(f[I["n_retained_intron"]])
            ref_cds_s = int(f[I["ref_cds_start_readpos"]])
            ref_cds_e = int(f[I["ref_cds_end_readpos"]])
            ref_cds_len = int(f[I["ref_cds_len"]])
            # Length of retained ref_tx introns inside the CDS (p02, 2026-09-23). Older
            # chain tables lack the column; 0 reproduces the pre-fix behaviour.
            ri_cds = int(f[I["ri_cds_bases"]]) if "ri_cds_bases" in I else 0
            jstr = f[I["jxn_readpos"]]
            jpos = [int(x) for x in jstr.split(",")] if jstr else []
            indels = parse_indels(f[I["indel_readpos"]])

            # --- pick the ORF ---------------------------------------------------------
            # Anchor on the annotated start codon when the read has one, so the ORF being
            # judged is the one the transcript is annotated to make. Only fall back to
            # TD2's own ranking when there is no annotated CDS to anchor to -- the top
            # scoring ORF on a disrupted read is often a different frame entirely.
            cand = orfs.get(read_id)
            orf = None
            anchor = "none"
            if cand:
                if ref_cds_s >= 0:
                    for o in cand:
                        if o[4] == ref_cds_s:
                            orf, anchor = o, "ref_start"
                            break
                if orf is None:
                    orf = max(cand, key=lambda o: (o[2], o[3]))
                    anchor = "top_score"
            anchors[anchor] += 1

            # --- features -------------------------------------------------------------
            frame_broken = False
            net_indel = 0
            start_uncertain = True
            ptc = False
            last_jxn = jpos[-1] if jpos else -1
            stop_gap = ""
            orf_id = orf_type = ""
            psauron = aa_len = orf_s = orf_e = -1

            # Two independent frame checks, because each catches what the other misses.
            #
            # (a) indels inside the ORF TD2 chose. Catches the common case: an indel shifts
            #     the frame, TD2 terminates at the first stop in the shifted frame, and the
            #     indel sits inside the ORF it reports.
            # (b) the read's CDS span against the annotated CDS length. Catches the case
            #     (a) cannot see -- when the frame break makes TD2 abandon the real CDS and
            #     score some other ORF entirely, the offending indel is then OUTSIDE the
            #     reported ORF and (a) is silent. Only available where the read has an
            #     annotated CDS mapped at both ends, but that is most FSM/ISM reads.
            #
            # p02 measured (b) at ~44-47% of reads. That is the honest cost of per-read CDS
            # on this data: fewer than 60% of reads support a frame you can trust. Better to
            # carry that as a stated denominator than to call PTCs on all of them.
            ref_shift = ""
            ref_frame_broken = False
            if ref_cds_s >= 0 and ref_cds_e >= 0 and ref_cds_len > 0:
                # A retained intron inside the CDS lengthens the read-space span by its full
                # length. Without subtracting it, ~2/3 of in-CDS retained-intron reads were
                # read as an indel frame break and dropped as undetermined before the RI rule
                # could call them (fix 2026-09-23).
                ref_shift = (abs(ref_cds_e - ref_cds_s) + 1) - ref_cds_len - ri_cds
                ref_frame_broken = (ref_shift % 3) != 0

            if orf is not None:
                orf_id, orf_type, psauron, aa_len, orf_s, orf_e = orf
                net_indel = sum(d for p, d in indels if orf_s < p <= orf_e)
                frame_broken = ((net_indel % 3) != 0) or ref_frame_broken
                start_uncertain = (orf_type not in HAS_START) or (orf_s <= EDGE_MARGIN)
                if orf_type in HAS_STOP and last_jxn >= 0:
                    # Bases strictly between the last stop-codon base (orf_e) and the
                    # first base after the last junction (last_jxn); was off by one.
                    gap = last_jxn - orf_e - 1
                    stop_gap = gap
                    ptc = gap > NMD_WINDOW

            retained = n_ri > 0

            # --- the call -------------------------------------------------------------
            reason = ""
            if orf is None:
                call, reason = "undetermined", "no_orf"
            elif strand_src == "default":
                # No junction, no ts tag and no overlapping gene: the orientation was a coin
                # flip, so the ORF may be off the antisense strand.
                call, reason = "undetermined", "orientation_unknown"
            elif orf_type not in HAS_STOP:
                call, reason = "undetermined", "no_terminator_observed"
            elif frame_broken:
                call, reason = "undetermined", "indel_frame_break"
            elif ptc or retained:
                call = "non_productive"
            else:
                call = "productive"

            calls[call] += 1
            if reason:
                reasons[reason] += 1
            by_cat[cat][call] += 1

            # Retained intron needs none of the CDS machinery, so it is scored over every
            # read with an assigned gene rather than over the evaluable subset.
            if f[I["gene_id"]]:
                ri_den += 1
                ri_num += retained
            if call in ("productive", "non_productive"):
                ptc_den += 1
                ptc_num += ptc

            out.write("\t".join(map(str, [
                read_id, cat, f[I["gene_id"]], f[I["gene_name"]], strand_src,
                orf_id, orf_type, anchor, psauron, aa_len, orf_s, orf_e,
                net_indel, ref_shift, int(ref_frame_broken), int(frame_broken),
                int(start_uncertain), last_jxn, stop_gap,
                int(ptc), int(retained), call, reason,
            ])) + "\n")

    ev = calls["productive"] + calls["non_productive"]
    np_rate = calls["non_productive"] / ev if ev else 0.0

    with open(args.summary, "w") as sm:
        sm.write("sample\tn_reads\tn_evaluable\tpct_evaluable\tn_productive\tn_nonproductive\t"
                 "nonproductive_rate\tptc_rate\tretained_intron_rate\t"
                 "n_no_orf\tn_no_terminator\tn_indel_frame_break\tn_orientation_unknown\t"
                 "n_anchor_ref_start\tn_anchor_top_score\n")
        sm.write(f"{args.sample}\t{n}\t{ev}\t{100*ev/max(n,1):.2f}\t"
                 f"{calls['productive']}\t{calls['non_productive']}\t"
                 f"{np_rate:.6f}\t{ptc_num/max(ptc_den,1):.6f}\t{ri_num/max(ri_den,1):.6f}\t"
                 f"{reasons['no_orf']}\t{reasons['no_terminator_observed']}\t"
                 f"{reasons['indel_frame_break']}\t{reasons['orientation_unknown']}\t"
                 f"{anchors['ref_start']}\t{anchors['top_score']}\n")

    print(f"""
=== [{args.sample}] axis 1: internal features ===
  reads                      {n:,}
  evaluable                  {ev:,}  ({100*ev/max(n,1):.2f}%)
    productive               {calls['productive']:,}
    non-productive           {calls['non_productive']:,}
  NON-PRODUCTIVE RATE        {100*np_rate:.3f}%

  the three measures, most robust first
    retained_intron_rate     {100*ri_num/max(ri_den,1):.3f}%   (no CDS needed; immune to indels and 5' ends)
    ptc_rate                 {100*ptc_num/max(ptc_den,1):.3f}%   (evaluable subset only)
    nonproductive_rate       {100*np_rate:.3f}%

  undetermined, by cause     {n-ev:,}  ({100*(n-ev)/max(n,1):.2f}%)""", flush=True)
    for r, k in reasons.most_common():
        print(f"    {r:<24} {k:>10,}  {100*k/max(n,1):6.2f}%")
    print(f"\n  ORF anchored on the annotated start codon: {anchors['ref_start']:,} "
          f"({100*anchors['ref_start']/max(n,1):.1f}%), TD2 ranking used for "
          f"{anchors['top_score']:,}")
    print("\n  non-productive rate by chain category")
    for c in ("FSM_chain", "ISM_chain", "NIC", "NNC", "mono_exon"):
        d = by_cat[c]
        e = d["productive"] + d["non_productive"]
        if e:
            print(f"    {c:<12} {100*d['non_productive']/e:6.3f}%   (evaluable {e:,})")
    print(f"\n  -> {args.out}\n  -> {args.summary}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
