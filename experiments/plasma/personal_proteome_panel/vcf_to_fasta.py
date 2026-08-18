#!/usr/bin/env python
"""Build mutated-protein FASTAs from a vcf2maf VEP MAF.

Faithful reimplementation of the MoCaSeq lab generator
(``MaxZ/MoCaSeq/repository/vcf_to_fasta.py``) used to produce the existing
cell-line / ALPS ``*_mutated_peptide_sequences.fasta`` databases, with the
minimal changes required to run on the current filesystem and to match the
deployed output format:

1. Reads the vcf2maf MAF skipping its leading ``#version`` comment line.
2. Strips the leading ``>`` from ``fasta_headers.txt`` entries so output
   headers carry a single ``>`` (the in-repo ``fasta_headers.txt`` now has a
   leading ``>``; the original code would otherwise emit ``>>``).
3. ``create_mutation`` is ported from ``MutableSeq``/mixed ops to plain ``str``
   operations -- the indexing and branch order are byte-for-byte identical, but
   it no longer depends on a specific Biopython concatenation behaviour.
4. Adds an on-disk GenBank cache so the NCBI Entrez fetch (RefSeq transcript ->
   record) is done once and shared across all cohort samples, and is resumable.

The variant set, transcript->protein logic, and header construction are
otherwise unchanged from the lab script.

Requires internet (NCBI Entrez) -> run on a login node.
"""

import argparse
import os
import re
import time

import numpy as np
import pandas as pd
from Bio import Entrez, SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# Consequence terms that cannot be turned into a coding change (verbatim from
# the lab script). Everything NOT matching these is kept: missense, frameshift,
# in-frame indels, stop_gained, etc.
PATTERNS_TO_FILTER = [
    "start_lost",
    "5_prime_UTR_premature_start_codon_gain_variant",
    "intron_variant",
    "intergenic_region",
    "intragenic_variant",
    "stop_retained",
    "synonymous_variant",
    "upstream_gene_variant",
    "downstream_gene_variant",
    "3_prime_UTR_variant",
    "5_prime_UTR_variant",
    "splice_donor_variant",
    "splice_acceptor_variant",
    "splice_region_variant",
    "non_coding_transcript_exon_variant",
]

# Population allele-frequency columns emitted by vcf2maf/VEP (1000G global +
# continental, ESP, gnomAD exomes + subpops). Used for the optional tumor-only
# germline filter (--max-pop-af). gnomAD columns are empty with the v96 cache
# here, but the 1000G continental columns are well populated.
POP_AF_COLS = [
    "AF",
    "AFR_AF",
    "AMR_AF",
    "ASN_AF",
    "EAS_AF",
    "EUR_AF",
    "SAS_AF",
    "AA_AF",
    "EA_AF",
    "gnomADe_AF",
    "gnomADe_AFR_AF",
    "gnomADe_AMR_AF",
    "gnomADe_ASJ_AF",
    "gnomADe_EAS_AF",
    "gnomADe_FIN_AF",
    "gnomADe_NFE_AF",
    "gnomADe_OTH_AF",
    "gnomADe_SAS_AF",
    "MAX_AF",
]


def max_population_af(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Row-wise max population allele frequency across all present POP_AF_COLS.

    Multi-allele fields (rare after vcf2maf's allele pick) are reduced to their
    first value; empty/non-numeric entries count as 0.
    """
    present = [c for c in POP_AF_COLS if c in df.columns]
    out = np.zeros(len(df), dtype=float)
    for c in present:
        s = df[c].astype(str).str.split(",").str[0].replace("", np.nan)
        out = np.maximum(out, pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy())
    return out, present


def create_mutation(gene: Seq | str, mutation: str) -> tuple[Seq, int]:  # noqa: C901, PLR0912
    """Apply an HGVS_C nucleotide change to a coding sequence.

    Algorithmically identical to the lab script (same 1-based indexing, same
    del/ins/dup/inv branch order); implemented on ``str`` for Biopython-version
    robustness. Returns ``(Seq, position)``.
    """
    g = str(gene)

    if ">" in mutation:  # simple substitution, e.g. c.123A>G
        match = re.search(r"c.(\d+)([A-Z])>([A-Z])", mutation)
        pos = int(match.group(1))
        ref = match.group(2)
        alt = match.group(3)
        if g[pos - 1] == ref:
            g = g[: pos - 1] + alt + g[pos:]
        return Seq(g), pos

    del_seq = ins_seq = dup_seq = inv_seq = None

    if "_" in mutation:  # spans multiple positions
        match = re.search(r"c.(\d+)_(\d+)", mutation)
        start, stop = int(match.group(1)), int(match.group(2))
    else:  # single position
        match = re.search(r"c.(\d+)", mutation)
        start = stop = int(match.group(1))

    new_sequence = g[:start]

    if "del" in mutation:
        m = re.search(r"del([A-Z]+)", mutation)
        del_seq = m.group(1) if m else ""
    if "ins" in mutation:
        m = re.search(r"ins([A-Z]+)", mutation)
        ins_seq = m.group(1) if m else ""
    if "dup" in mutation:
        m = re.search(r"dup([A-Z]+)", mutation)
        dup_seq = m.group(1) if m else g[start - 1 : stop]
    if "inv" in mutation:
        m = re.search(r"inv([A-Z]+)", mutation)
        inv_seq = m.group(1) if m else ""

    if del_seq is not None and ins_seq is not None:
        new_sequence = new_sequence[: start - 1] + ins_seq + g[stop:]
    elif del_seq is not None:
        new_sequence = new_sequence[: start - 1] + g[stop:]
    elif ins_seq is not None:
        new_sequence = new_sequence + ins_seq + g[start:]
    elif dup_seq is not None:
        new_sequence = new_sequence[: start - 1] + dup_seq + g[start - 1 :]
    elif inv_seq is not None:
        new_sequence = new_sequence[: start - 1] + inv_seq + g[start - 1 :]

    return Seq(new_sequence), start


def load_maf(path: str) -> pd.DataFrame:
    """Read a vcf2maf MAF, skipping the leading ``#version`` comment line."""
    with open(path) as fh:
        first = fh.readline()
    skip = 1 if first.startswith("#") else 0
    return pd.read_csv(path, sep="\t", skiprows=skip, keep_default_na=False, low_memory=False)


def index_fasta_headers(path: str) -> tuple[dict[str, str], dict[str, list[str]], dict[str, list[str]]]:
    """Index a UniProt header file (lines like ``>sp|ACC|NAME ... GN=GENE ...``).

    Returns (by_accession, sp_by_gene, tr_by_gene). The leading ``>`` is kept on
    the stored line (it is stripped when the output header is built).
    """
    by_acc = {}
    sp_by_gene = {}
    tr_by_gene = {}
    gn_re = re.compile(r"GN=(\S+)")
    with open(path) as fh:
        for raw in fh:
            if not raw.startswith(">"):
                continue
            line = raw.rstrip("\n")
            try:
                db, acc, _ = line.split(" ", 1)[0].split("|", 2)
            except ValueError:
                continue
            by_acc[acc] = line
            m = gn_re.search(line)
            if not m:
                continue
            gene = m.group(1)
            if db == ">sp":
                sp_by_gene.setdefault(gene, []).append(line)
            elif db == ">tr":
                tr_by_gene.setdefault(gene, []).append(line)
    return by_acc, sp_by_gene, tr_by_gene


def pick_header(
    protein_id: str,
    gene_name: str,
    by_acc: dict[str, str],
    sp_by_gene: dict[str, list[str]],
    tr_by_gene: dict[str, list[str]],
) -> str | None:
    """Reproduce the lab script's header selection.

    1. exact accession match; else
    2. the unique Swiss-Prot entry for this gene; else
    3. the first TrEMBL entry for this gene.
    """
    if protein_id and protein_id in by_acc:
        return by_acc[protein_id]
    sp = sp_by_gene.get(gene_name, [])
    if len(sp) == 1:
        return sp[0]
    tr = tr_by_gene.get(gene_name, [])
    if tr:
        return tr[0]
    return None


def fetch_records(
    ids: list[str],
    cache_dir: str,
    email: str,
    api_key: str | None = None,
    batch_size: int = 100,
) -> dict[str, SeqRecord]:
    """Fetch GenBank records for RefSeq transcript ids, with an on-disk cache.

    Records are cached one-per-file under ``<cache_dir>/genbank/<id>.gb`` and
    ids already attempted are tracked in ``<cache_dir>/attempted_ids.txt`` so
    reruns and other samples skip work. Returns ``{id: SeqRecord}``.
    """
    Entrez.email = email
    if api_key:
        Entrez.api_key = api_key
    rec_dir = os.path.join(cache_dir, "genbank")
    os.makedirs(rec_dir, exist_ok=True)
    attempted_path = os.path.join(cache_dir, "attempted_ids.txt")

    attempted = set()
    if os.path.exists(attempted_path):
        with open(attempted_path) as af:
            attempted = set(af.read().split())

    unique_ids = list(dict.fromkeys(ids))
    todo = [i for i in unique_ids if i not in attempted]
    delay = 0.11 if api_key else 0.34  # NCBI: 10/s with key, 3/s without

    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        print(f"  fetching {start + 1}-{start + len(batch)} of {len(todo)} new transcripts", flush=True)
        try:
            stream = Entrez.efetch(db="nucleotide", id=",".join(batch), rettype="gb", retmode="text")
            for rec in SeqIO.parse(stream, "gb"):
                SeqIO.write(rec, os.path.join(rec_dir, rec.id + ".gb"), "gb")
            stream.close()
        except Exception as e:  # noqa: BLE001 - log and continue, ids recorded as attempted
            print(f"  fetch error on batch starting {batch[0]}: {e}", flush=True)
            time.sleep(3)
        with open(attempted_path, "a") as fh:
            fh.write("\n".join(batch) + "\n")
        time.sleep(delay)

    records = {}
    for i in unique_ids:
        p = os.path.join(rec_dir, i + ".gb")
        if os.path.exists(p):
            records[i] = SeqIO.read(p, "gb")
    return records


def prepare_variant_table(maf_path: str, max_pop_af: float | None) -> pd.DataFrame:
    """Load the MAF and reduce it to one row per (gene, transcript) carrying the
    coding variants to apply, optionally dropping common (germline) variants.
    """
    vcf = load_maf(maf_path)
    vcf = vcf.sort_values(by=["Hugo_Symbol"])

    if max_pop_af is not None:
        n0 = len(vcf)
        maxaf, used = max_population_af(vcf)
        vcf = vcf[maxaf <= max_pop_af]
        print(
            f"germline filter: kept {len(vcf)}/{n0} variants with pop AF <= {max_pop_af} "
            f"(using {len(used)} AF columns)\n",
            flush=True,
        )

    pattern = "|".join(PATTERNS_TO_FILTER)
    vcf = vcf[~vcf["Consequence"].str.contains(pattern, regex=True)]
    vcf = vcf[~vcf["HGVSc"].astype(str).str.contains("+", regex=False)]
    vcf["HGVSp_Short"] = vcf["HGVSp_Short"].str[2:].str.rstrip("*?")
    vcf = (
        vcf.groupby(["Hugo_Symbol", "RefSeq", "SWISSPROT", "TREMBL"])
        .agg(
            {
                "HGVSc": list,
                "HGVSp": list,
                "HGVSp_Short": list,
                "Consequence": list,
            }
        )
        .reset_index()
    )
    vcf = vcf.rename(
        columns={
            "Hugo_Symbol": "Gene Name",
            "RefSeq": "Gene ID",
            "SWISSPROT": "Swissprot ID",
            "TREMBL": "Trembl ID",
            "HGVSc": "Mut Gene",
            "HGVSp": "Mut Prot",
            "HGVSp_Short": "Mut Prot Short",
            "Consequence": "Mut Type",
        }
    )
    vcf["Gene ID"] = vcf["Gene ID"].str.split(",").str[0]
    return vcf[vcf["Gene ID"] != ""]


def build_mutated_records(
    records: dict[str, SeqRecord],
    vcf: pd.DataFrame,
    by_acc: dict[str, str],
    sp_by_gene: dict[str, list[str]],
    tr_by_gene: dict[str, list[str]],
) -> list[SeqRecord]:
    """Translate each variant transcript into a mutated-protein SeqRecord with a
    UniProt-style header (mutated entries only, as in the lab script).
    """
    fasta_records: list[SeqRecord] = []
    for gene_id, record in records.items():
        current = vcf[vcf["Gene ID"] == gene_id]
        if current.empty:
            continue

        coding_start = None
        gene_seq = None
        for feature in record.features:
            if feature.type == "CDS":
                coding_start = int(feature.location.start)
            elif feature.type == "gene":
                gene_seq = feature.extract(record).seq
        if coding_start is None or gene_seq is None:
            print(f"  no CDS/gene feature for {gene_id} ({record.id}), skipping", flush=True)
            continue
        gene_seq = gene_seq[coding_start:]
        gene_seq = gene_seq[: len(gene_seq) // 3 * 3]

        gene_name = current["Gene Name"].iloc[0]
        protein_id = current["Swissprot ID"].iloc[0] or current["Trembl ID"].iloc[0]
        header = pick_header(protein_id, gene_name, by_acc, sp_by_gene, tr_by_gene)
        if header is None:
            print(f"  {gene_name} could not be matched to a UniProt header, skipping", flush=True)
            continue

        # Parse the chosen UniProt header; drop the leading '>' so SeqIO writes a single '>'.
        parts = header.split(" ", 1)
        name_parts = parts[0].lstrip(">").split("|", 2)  # ['sp', ACC, NAME]
        desc_parts = parts[1].split("OS=", 1)  # [protein desc, 'Homo sapiens OX=...']

        for mut_g, mut_p, mut_ps, _mut_t in zip(
            current["Mut Gene"].iloc[0],
            current["Mut Prot"].iloc[0],
            current["Mut Prot Short"].iloc[0],
            current["Mut Type"].iloc[0],
            strict=False,
        ):
            try:
                mutated_sequence, _pos = create_mutation(gene_seq, mut_g)
                custom_id = f"{name_parts[0]}|{name_parts[1]}_{mut_ps}|{name_parts[2]}"
                custom_description = f"{desc_parts[0]}{mut_p} OS={desc_parts[1]}"
                fasta_records.append(
                    SeqRecord(
                        Seq(str(mutated_sequence.translate(to_stop=True))),
                        id=custom_id,
                        description=custom_description,
                    )
                )
            except Exception as e:  # noqa: BLE001 - mirror lab script: log + skip bad variant
                print(f"  exception on {gene_name} {mut_g}: {e}", flush=True)
    return fasta_records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--inputFile", required=True, help="vcf2maf VEP MAF")
    ap.add_argument("-o", "--outputFile", default="mutated_peptide_sequences.fasta", help="output FASTA")
    ap.add_argument(
        "--headers",
        default="/fs/pool/pool-mann-projects/MaxZ/MoCaSeq/data/fasta_headers.txt",
        help="UniProt fasta header list used by the lab pipeline",
    )
    ap.add_argument("--cache-dir", required=True, help="GenBank cache dir (shared across samples)")
    ap.add_argument("--email", default="philip.hartout@protonmail.com", help="NCBI Entrez email")
    ap.add_argument("--api-key", default=os.environ.get("NCBI_API_KEY"), help="NCBI Entrez API key (optional)")
    ap.add_argument(
        "--max-pop-af",
        type=float,
        default=None,
        help="tumor-only germline filter: drop variants with population AF above this "
        "(e.g. 0.001). Off by default (keep all variants).",
    )
    args = ap.parse_args()

    vcf = prepare_variant_table(args.inputFile, args.max_pop_af)
    gene_ids = vcf["Gene ID"].to_list()
    print(f"\n{len(gene_ids)} relevant entries found in {os.path.basename(args.inputFile)}.\n", flush=True)

    records = fetch_records(gene_ids, args.cache_dir, args.email, args.api_key)
    print(f"\n{len(records)}/{len(set(gene_ids))} transcripts available from cache/NCBI.\n", flush=True)

    by_acc, sp_by_gene, tr_by_gene = index_fasta_headers(args.headers)
    fasta_records = build_mutated_records(records, vcf, by_acc, sp_by_gene, tr_by_gene)

    SeqIO.write(fasta_records, args.outputFile, "fasta")
    print(f"\nWrote {len(fasta_records)} mutated sequences to {args.outputFile}\n", flush=True)


if __name__ == "__main__":
    main()
