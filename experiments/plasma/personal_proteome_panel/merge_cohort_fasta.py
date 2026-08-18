#!/usr/bin/env python
"""Merge per-sample mutated-protein FASTAs into one deduplicated cohort FASTA.

Dedup key is (header id, sequence): the same variant recurring across patients
collapses to a single entry (like the ALPS merged database). The number of
samples carrying each entry is appended to the description as ``n_samples=N``.
"""

import argparse
import glob
import os

from Bio import SeqIO


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", required=True, help="dir of per-sample FASTAs")
    ap.add_argument("--out", required=True, help="merged cohort FASTA")
    ap.add_argument(
        "--pattern",
        default="*_mutated_peptide_sequences.fasta",
        help="glob for per-sample FASTAs to merge (default: the all-variant files)",
    )
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.in_dir, args.pattern)))
    files = [f for f in files if not os.path.samefile(f, args.out)] if os.path.exists(args.out) else files

    records = {}
    order = []
    counts = {}
    for fa in files:
        sample = os.path.basename(fa).split("_mutated_peptide_sequences")[0]
        seen_in_file = set()
        for r in SeqIO.parse(fa, "fasta"):
            key = (r.id, str(r.seq))
            if key not in records:
                records[key] = r
                order.append(key)
                counts[key] = set()
            if key not in seen_in_file:
                counts[key].add(sample)
                seen_in_file.add(key)

    out_records = []
    for key in order:
        r = records[key]
        r.description = f"{r.description} n_samples={len(counts[key])}"
        out_records.append(r)

    n = SeqIO.write(out_records, args.out, "fasta")
    print(f"merged {len(files)} samples -> {n} unique mutated sequences in {args.out}")


if __name__ == "__main__":
    main()
