"""Build the IG repertoire FASTA that Peptide-PRISM searches through ``-extra``.

Peptide-PRISM searches the genome in six reading frames, so it cannot see an antibody:
V(D)J recombination and somatic hypermutation produce protein that exists only in a
donor's B cells and nowhere in the reference. PRISM's ``-extra`` takes a protein FASTA,
searches it as a fourth track with its own reverse decoys, and labels every hit
``Extra``, which then earns its own (peptide length, Extra) stratum in the mixture-model
FDR. This module turns one donor's IgBLAST AIRR table into that FASTA.

Selection keeps productive IGH/IGK/IGL rearrangements whose amino-acid alignment is
stop-free, then collapses identical sequences: a repertoire is mostly clonal copies, and
PRISM needs each distinct protein only once. ``X`` is kept rather than dropped, because
PRISM matches exactly and an ambiguous residue can only ever fail to match; removing it
would instead splice two unrelated stretches together and invent peptides.
"""

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

app = typer.Typer(add_completion=False)

LOCI = ("IGH", "IGK", "IGL")
PRODUCTIVE = "T"
STOP_CODON = "*"
GAPS = str.maketrans("", "", ".-")
REQUIRED_COLUMNS = ("locus", "productive", "sequence_alignment_aa")
# 64 bits of a SHA-256. A few million distinct sequences put the birthday collision
# probability near 1e-7; write_fasta still fails loud if one ever lands.
ID_HEX = 16
# IgBLAST sample directories are sample_S01..sample_S18 and the plasma runs are
# Ind1..Ind18. Nothing in the read headers carries a donor label -- the libraries share
# one flowcell and were demultiplexed by barcode -- so the pairing is the cohort
# convention inherited from the plasma BCR analysis, the same index identity the WGS
# pairing uses (Ind_i = s_i). Override it in the run manifest if it ever changes.
SAMPLE_PREFIX = "sample_S"


@dataclass(frozen=True)
class Selection:
    """Row disposition for one AIRR table.

    The four exclusion counts and ``kept`` partition ``rows``, so a silent parser change
    shows up as a sum that no longer adds up rather than as a quietly smaller FASTA.

    Attributes
    ----------
    rows : int
        Rearrangement rows read.
    not_productive : int
        ``productive`` was not ``T``.
    other_locus : int
        Locus was blank or not IGH/IGK/IGL.
    empty_alignment : int
        No amino-acid alignment left after removing gap characters.
    stop_codon : int
        Alignment carried a stop codon, so it is not a protein product.
    kept : int
        Rows that survived every filter, counting clonal copies.
    distinct : int
        Distinct sequences written to the FASTA.
    multi_locus : int
        Distinct sequences seen under more than one locus.
    """

    rows: int
    not_productive: int
    other_locus: int
    empty_alignment: int
    stop_codon: int
    kept: int
    distinct: int
    multi_locus: int


def sequence_id(locus: str, sequence: str) -> str:
    """Return the FASTA identifier for one repertoire sequence.

    Derived from the sequence itself so two runs of this script over the same repertoire
    produce byte-identical FASTAs and a hit can be traced back without a side table. The
    charset stays ``[A-Za-z0-9_]``: PRISM turns the identifier into a GEDI chromosome
    name and prefixes decoys with ``REV_``.

    Parameters
    ----------
    locus : str
        IGH, IGK or IGL.
    sequence : str
        Ungapped amino-acid sequence.

    Returns
    -------
    str
        Identifier of the form ``IGH_<16 hex digits>``.

    Example
    -------
    >>> from airr_to_fasta import sequence_id
    >>> sequence_id("IGH", "QVQLVQSGAEVKKPGASVKVSCKAS")
    'IGH_0b0a800c1af13a5b'
    """
    digest = hashlib.sha256(sequence.encode()).hexdigest()
    return f"{locus}_{digest[:ID_HEX]}"


@dataclass
class _Excluded:
    """Running count of the rows each filter removed, in the order they are applied."""

    not_productive: int = 0
    other_locus: int = 0
    empty_alignment: int = 0
    stop_codon: int = 0

    @property
    def total(self) -> int:
        """Rows removed by any filter."""
        return self.not_productive + self.other_locus + self.empty_alignment + self.stop_codon


def _retained(chunk: pd.DataFrame, excluded: _Excluded) -> pd.DataFrame:
    """Return one chunk's surviving locus and ungapped sequence, counting what was dropped.

    Filters run in a fixed order and each counts only what the previous ones left, so the
    exclusion counts partition the chunk instead of overlapping.
    """
    productive = chunk.loc[chunk["productive"] == PRODUCTIVE]
    excluded.not_productive += len(chunk) - len(productive)
    located = productive.loc[productive["locus"].isin(LOCI)]
    excluded.other_locus += len(productive) - len(located)
    sequences = located["sequence_alignment_aa"].str.upper().str.translate(GAPS)
    present = sequences.str.len() > 0
    excluded.empty_alignment += int((~present).sum())
    sequences = sequences.loc[present]
    coding = ~sequences.str.contains(STOP_CODON, regex=False)
    excluded.stop_codon += int((~coding).sum())
    sequences = sequences.loc[coding]
    return pd.DataFrame({"locus": located["locus"].loc[sequences.index], "sequence": sequences})


def read_repertoire(airr: Path, chunk_rows: int = 500_000) -> tuple[dict[str, tuple[str, int]], Selection]:
    """Read one AIRR table and return its distinct productive IG protein sequences.

    Streams in chunks because a full-depth repertoire table runs to tens of gigabytes.

    Parameters
    ----------
    airr : pathlib.Path
        IgBLAST AIRR TSV.
    chunk_rows : int
        Rows per read chunk.

    Returns
    -------
    dict[str, tuple[str, int]]
        Ungapped sequence to its locus and the number of rows carrying it.
    Selection
        Row disposition, for the run record.

    Raises
    ------
    ValueError
        If the table keeps no sequence at all, which means the input or the filter is
        wrong rather than the donor being empty.
    """
    assert chunk_rows > 0, "streaming needs at least one row per chunk"
    entries: dict[str, list] = {}
    conflicted: set[str] = set()
    excluded = _Excluded()
    rows = 0
    reader = pd.read_csv(
        airr, sep="\t", usecols=list(REQUIRED_COLUMNS), dtype=str, na_filter=False, chunksize=chunk_rows
    )
    for chunk in reader:
        rows += len(chunk)
        kept_chunk = _retained(chunk, excluded)
        for locus, sequence in zip(kept_chunk["locus"], kept_chunk["sequence"], strict=True):
            entry = entries.get(sequence)
            if entry is None:
                entries[sequence] = [locus, 1]
                continue
            entry[1] += 1
            if entry[0] != locus:
                conflicted.add(sequence)
                entry[0] = min(entry[0], locus)
    if not entries:
        raise ValueError(f"no productive IGH/IGK/IGL protein sequence in {airr}")
    kept = sum(entry[1] for entry in entries.values())
    assert excluded.total + kept == rows, "row dispositions must partition the input"
    assert len(entries) <= kept, "a distinct sequence needs at least one row"
    return {sequence: (locus, count) for sequence, (locus, count) in entries.items()}, Selection(
        rows=rows,
        not_productive=excluded.not_productive,
        other_locus=excluded.other_locus,
        empty_alignment=excluded.empty_alignment,
        stop_codon=excluded.stop_codon,
        kept=kept,
        distinct=len(entries),
        multi_locus=len(conflicted),
    )


def write_fasta(entries: dict[str, tuple[str, int]], path: Path) -> None:
    """Write repertoire sequences as the protein FASTA PRISM reads with ``-extra``.

    Records are sorted by sequence so the file is reproducible. PRISM's header parser
    splits on the first space, so the identifier stands alone and the copy count rides
    behind it as a comment.

    Parameters
    ----------
    entries : dict[str, tuple[str, int]]
        Ungapped sequence to its locus and copy count.
    path : pathlib.Path
        Destination FASTA.

    Raises
    ------
    ValueError
        If two distinct sequences share a truncated digest.
    """
    seen: dict[str, str] = {}
    with path.open("w") as handle:
        for sequence in sorted(entries):
            locus, count = entries[sequence]
            name = sequence_id(locus, sequence)
            claimed = seen.setdefault(name, sequence)
            if claimed != sequence:
                raise ValueError(f"digest collision on {name}; widen ID_HEX")
            handle.write(f">{name} locus={locus} copies={count}\n{sequence}\n")


def donor_label(sample_dir: str) -> str:
    """Return the plasma donor label for an IgBLAST sample directory.

    Parameters
    ----------
    sample_dir : str
        Directory name such as ``sample_S07``.

    Returns
    -------
    str
        Donor label such as ``Ind7``.

    Raises
    ------
    ValueError
        If the directory does not follow the demultiplexing convention.

    Example
    -------
    >>> from airr_to_fasta import donor_label
    >>> donor_label("sample_S07")
    'Ind7'
    """
    if not sample_dir.startswith(SAMPLE_PREFIX):
        raise ValueError(f"not an IgBLAST sample directory: {sample_dir}")
    index = sample_dir.removeprefix(SAMPLE_PREFIX)
    if not index.isdigit():
        raise ValueError(f"sample directory has no numeric index: {sample_dir}")
    return f"Ind{int(index)}"


def iter_sample_dirs(igblast_dir: Path) -> Iterator[Path]:
    """Yield the IgBLAST sample directories under a cohort root, in donor order."""
    samples = sorted(path for path in igblast_dir.iterdir() if path.is_dir() and path.name.startswith(SAMPLE_PREFIX))
    if not samples:
        raise FileNotFoundError(f"no {SAMPLE_PREFIX}* directories under {igblast_dir}")
    yield from samples


def build_one(airr: Path, out_fasta: Path) -> Selection:
    """Build one donor's repertoire FASTA and its selection record."""
    logger.info("reading {}", airr)
    entries, selection = read_repertoire(airr)
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    write_fasta(entries, out_fasta)
    out_fasta.with_suffix(".selection.json").write_text(json.dumps(asdict(selection), indent=2) + "\n")
    logger.info(
        "{}: {} rows -> {} kept -> {} distinct sequences",
        out_fasta.name,
        selection.rows,
        selection.kept,
        selection.distinct,
    )
    return selection


@app.command("build")
def build_cmd(
    airr: Path = typer.Option(..., help="IgBLAST AIRR TSV for one donor."),
    out: Path = typer.Option(..., help="Destination FASTA."),
) -> None:
    """Build the ``-extra`` repertoire FASTA for one donor."""
    build_one(airr, out)


@app.command("build-cohort")
def build_cohort_cmd(
    igblast_dir: Path = typer.Option(..., help="Directory holding sample_S* IgBLAST outputs."),
    out_dir: Path = typer.Option(..., help="Directory to write <donor>.ig.fasta into."),
) -> None:
    """Build one repertoire FASTA per donor and a manifest pairing donors to files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for sample in iter_sample_dirs(igblast_dir):
        donor = donor_label(sample.name)
        fasta = out_dir / f"{donor}.ig.fasta"
        selection = build_one(sample / "airr.tsv", fasta)
        records.append({"donor": donor, "sample": sample.name, "ig_fasta": str(fasta), **asdict(selection)})
    manifest = out_dir / "ig_fasta_manifest.tsv"
    pd.DataFrame(records).to_csv(manifest, sep="\t", index=False)
    logger.info("wrote {} donor FASTAs and {}", len(records), manifest)


def donor_from_peaks(path: str) -> str:
    """Return the donor a plasma PEAKS CSV belongs to.

    The acquisition file names carry the donor as an ``Ind<n>`` token, e.g.
    ``..._Plasma_DDA_Neat_Ind10_A10_predictions.peaks.csv``.

    Parameters
    ----------
    path : str
        PEAKS CSV path or file name.

    Returns
    -------
    str
        Donor label such as ``Ind10``.

    Raises
    ------
    ValueError
        If the name carries no donor token, or more than one.

    Example
    -------
    >>> from airr_to_fasta import donor_from_peaks
    >>> donor_from_peaks("20260301_KaKo_SA_Plasma_DDA_Neat_Ind10_A10_predictions.peaks.csv")
    'Ind10'
    """
    tokens = set(re.findall(r"Ind\d+", Path(path).name))
    if len(tokens) != 1:
        raise ValueError(f"expected exactly one Ind<n> token in {Path(path).name}, found {sorted(tokens)}")
    return tokens.pop()


@app.command("pair")
def pair_cmd(
    peaks_manifest: Path = typer.Option(..., help="convert-cohort manifest.tsv with a peaks_csv column."),
    fasta_manifest: Path = typer.Option(..., help="ig_fasta_manifest.tsv from build-cohort."),
    out: Path = typer.Option(..., help="Destination manifest for run_prism_ig.sbatch."),
) -> None:
    """Pair each donor's PEAKS CSV with their own repertoire FASTA.

    Fails when a donor has peptides but no repertoire, or a repertoire but no peptides:
    a partially paired cohort searched as if it were complete is the failure that would
    quietly shrink the IG result.
    """
    peaks = pd.read_csv(peaks_manifest, sep="\t")
    fastas = pd.read_csv(fasta_manifest, sep="\t")
    peaks["donor"] = peaks["peaks_csv"].map(donor_from_peaks)
    paired = peaks.merge(fastas[["donor", "ig_fasta"]], on="donor", how="outer", indicator=True)
    unmatched = paired.loc[paired["_merge"] != "both", ["donor", "_merge"]]
    if not unmatched.empty:
        raise ValueError(f"donors present on only one side:\n{unmatched.to_string(index=False)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    paired = paired.sort_values("donor", key=lambda s: s.str.removeprefix("Ind").astype(int), ignore_index=True)
    paired[["donor", "peaks_csv", "ig_fasta"]].to_csv(out, sep="\t", index=False)
    logger.info("paired {} donors into {}", len(paired), out)


if __name__ == "__main__":
    app()
