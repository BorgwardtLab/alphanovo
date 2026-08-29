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

import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from Bio import Entrez, SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from loguru import logger

app = typer.Typer(add_completion=False)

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


def _coding_change(mutation: str) -> str:
    """Return the coding-DNA portion of an HGVS expression."""
    change = mutation.rsplit(":", 1)[-1]
    if not change.startswith("c."):
        raise ValueError(f"unsupported HGVS coding change: {mutation}")
    return change


def _reference_span(sequence: str, start: int, stop: int, mutation: str) -> str:
    """Return and validate a one-based inclusive HGVS reference span."""
    if start < 1 or stop < start:
        raise ValueError(f"invalid HGVS coordinates in {mutation}")
    if stop > len(sequence):
        raise ValueError(f"HGVS coordinates exceed {len(sequence)} nt in {mutation}")
    return sequence[start - 1 : stop]


def _validate_reference(actual: str, stated: str, mutation: str) -> None:
    """Reject an HGVS expression whose stated reference disagrees with the transcript."""
    if stated and actual != stated:
        raise ValueError(f"HGVS/reference mismatch in {mutation}: expected {stated}, found {actual}")


def create_mutation(gene: Seq | str, mutation: str) -> tuple[Seq, int]:
    """Apply one supported HGVS coding-DNA change and return its one-based start."""
    sequence = str(gene).upper()
    change = _coding_change(mutation)

    substitution = re.fullmatch(r"c\.(\d+)([ACGT])>([ACGT])", change)
    if substitution:
        position = int(substitution.group(1))
        reference = _reference_span(sequence, position, position, mutation)
        _validate_reference(reference, substitution.group(2), mutation)
        return Seq(sequence[: position - 1] + substitution.group(3) + sequence[position:]), position

    match = re.fullmatch(r"c\.(\d+)(?:_(\d+))?del([ACGT]*)ins([ACGT]+)", change)
    if match:
        start = int(match.group(1))
        stop = int(match.group(2) or start)
        reference = _reference_span(sequence, start, stop, mutation)
        _validate_reference(reference, match.group(3), mutation)
        return Seq(sequence[: start - 1] + match.group(4) + sequence[stop:]), start

    match = re.fullmatch(r"c\.(\d+)(?:_(\d+))?del([ACGT]*)", change)
    if match:
        start = int(match.group(1))
        stop = int(match.group(2) or start)
        reference = _reference_span(sequence, start, stop, mutation)
        _validate_reference(reference, match.group(3), mutation)
        return Seq(sequence[: start - 1] + sequence[stop:]), start

    match = re.fullmatch(r"c\.(\d+)_(\d+)ins([ACGT]+)", change)
    if match:
        start = int(match.group(1))
        stop = int(match.group(2))
        _reference_span(sequence, start, stop, mutation)
        if stop != start + 1:
            raise ValueError(f"HGVS insertion coordinates are not adjacent in {mutation}")
        return Seq(sequence[:start] + match.group(3) + sequence[start:]), start

    match = re.fullmatch(r"c\.(\d+)(?:_(\d+))?dup([ACGT]*)", change)
    if match:
        start = int(match.group(1))
        stop = int(match.group(2) or start)
        reference = _reference_span(sequence, start, stop, mutation)
        _validate_reference(reference, match.group(3), mutation)
        return Seq(sequence[:stop] + reference + sequence[stop:]), start

    match = re.fullmatch(r"c\.(\d+)(?:_(\d+))?inv([ACGT]*)", change)
    if match:
        start = int(match.group(1))
        stop = int(match.group(2) or start)
        reference = _reference_span(sequence, start, stop, mutation)
        _validate_reference(reference, match.group(3), mutation)
        inverse = str(Seq(reference).reverse_complement())
        return Seq(sequence[: start - 1] + inverse + sequence[stop:]), start

    raise ValueError(f"unsupported HGVS coding change: {mutation}")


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
        logger.info("fetching {}-{} of {} new transcripts", start + 1, start + len(batch), len(todo))
        try:
            stream = Entrez.efetch(db="nucleotide", id=",".join(batch), rettype="gb", retmode="text")
            for rec in SeqIO.parse(stream, "gb"):
                SeqIO.write(rec, os.path.join(rec_dir, rec.id + ".gb"), "gb")
            stream.close()
        except (OSError, RuntimeError, ValueError) as error:
            logger.exception("fetch error on batch starting {}: {}", batch[0], error)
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
        logger.info(
            "germline filter: kept {}/{} variants with population AF <= {} (using {} AF columns)",
            len(vcf),
            n0,
            max_pop_af,
            len(used),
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
            logger.warning("no CDS/gene feature for {} ({}), skipping", gene_id, record.id)
            continue
        gene_seq = gene_seq[coding_start:]
        gene_seq = gene_seq[: len(gene_seq) // 3 * 3]

        gene_name = current["Gene Name"].iloc[0]
        protein_id = current["Swissprot ID"].iloc[0] or current["Trembl ID"].iloc[0]
        header = pick_header(protein_id, gene_name, by_acc, sp_by_gene, tr_by_gene)
        if header is None:
            logger.warning("{} could not be matched to a UniProt header, skipping", gene_name)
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
            mutated_sequence, _position = create_mutation(gene_seq, mut_g)
            custom_id = f"{name_parts[0]}|{name_parts[1]}_{mut_ps}|{name_parts[2]}"
            custom_description = f"{desc_parts[0]}{mut_p} OS={desc_parts[1]}"
            fasta_records.append(
                SeqRecord(
                    Seq(str(mutated_sequence.translate(to_stop=True))),
                    id=custom_id,
                    description=custom_description,
                )
            )
    return fasta_records


@app.command()
def main(  # noqa: PLR0913
    input_file: Path = typer.Option(..., help="vcf2maf VEP MAF."),
    output_file: Path = typer.Option(Path("mutated_peptide_sequences.fasta"), help="Output FASTA."),
    headers: Path = typer.Option(
        Path("/fs/pool/pool-mann-projects/MaxZ/MoCaSeq/data/fasta_headers.txt"),
        help="UniProt FASTA header list used by the lab pipeline.",
    ),
    cache_dir: Path = typer.Option(..., help="GenBank cache directory shared across samples."),
    email: str = typer.Option("philip.hartout@protonmail.com", help="NCBI Entrez email."),
    api_key: str | None = typer.Option(os.environ.get("NCBI_API_KEY"), help="Optional NCBI Entrez API key."),
    max_pop_af: float | None = typer.Option(
        None,
        help="Drop variants with population allele frequency above this threshold.",
    ),
) -> None:
    """Build a mutated-protein FASTA from a vcf2maf VEP MAF."""
    vcf = prepare_variant_table(str(input_file), max_pop_af)
    gene_ids = vcf["Gene ID"].to_list()
    logger.info("{} relevant entries found in {}", len(gene_ids), input_file.name)

    records = fetch_records(gene_ids, str(cache_dir), email, api_key)
    logger.info("{}/{} transcripts available from cache/NCBI", len(records), len(set(gene_ids)))

    by_acc, sp_by_gene, tr_by_gene = index_fasta_headers(str(headers))
    fasta_records = build_mutated_records(records, vcf, by_acc, sp_by_gene, tr_by_gene)
    SeqIO.write(fasta_records, output_file, "fasta")
    logger.info("wrote {} mutated sequences to {}", len(fasta_records), output_file)


if __name__ == "__main__":
    app()
