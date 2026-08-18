"""Split FDR-controlled plasma identifications into shared and donor-private origins.

A DIA-NN search reports peptides at 1% identification FDR, so the remaining question is not
whether a peptide is real but where it came from. A genome search cannot answer that here: on
this cohort it yielded about nine decoy PSMs per donor, too few to fit its own error model,
and none at all for the antibody track, so it is not part of this assignment.

Each donor has two personal databases the rest of the cohort does not share:

- their **antibody repertoire**, from IgBLAST, and
- their **personalized proteome**, one entry per germline missense variant.

A peptide is assigned to the first origin that explains it, canonical first:

1. present in the reference proteome -> ``CDS`` (shared by construction; this also
   absorbs antibody constant regions, which are in the reference and carry no donor
   information);
2. otherwise spanning a variant residue in some donor's personalized proteome ->
   ``CDS_variant``;
3. otherwise present in some donor's repertoire -> ``IG``;
4. otherwise ``unassigned``, meaning no searched database explains it. That is a statement
   about the databases searched, not a claim that the peptide is absent from the genome.

Within the two personal origins, *private* means exactly one donor's database contains
it and *public* means several do. That distinction carries the whole donor-specific
claim, because a peptide in everybody's repertoire is shared germline framework and a
variant carried by half the cohort is a common polymorphism.

The controls are the point, not an afterthought. Because every donor's peptides are
matched against every donor's databases, the rate at which a private peptide is
identified in someone *other* than its owner is measured rather than assumed, and the
paired Neat and SPEC preparations give a within-donor replication check.
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import ahocorasick
import pandas as pd
import typer
from ig_permutation_null import build_automaton, observed_hits, read_repertoire_fasta
from loguru import logger

from alphanovo.utils.mass_equivalent import build_variant_index
from alphanovo.utils.peptides import normalize_peptide_sequence

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Shared and donor-private origins for FDR-controlled plasma identifications."""


Q_VALUE_MAX = 0.01
RUN_PATTERN = re.compile(r"DIA_(?P<prep>Neat|SPEC)_(?P<donor>Ind\d+)_")
# >sp|Q9UK55_T161S|ZPI_HUMAN Protein Z-dependent protease inhibitor p.Thr161Ser ... GN=SERPINA10
VARIANT_HEADER = re.compile(
    r">sp\|(?P<accession>[A-Za-z0-9]+)_(?P<ref>[A-Z])(?P<pos>\d+)(?P<alt>[A-Z*])\|\S+.*?GN=(?P<gene>\S+)"
)
IL = str.maketrans("I", "L")
ORIGINS = ("CDS", "CDS_variant", "IG", "unassigned")


@dataclass(frozen=True)
class Variant:
    """One germline missense variant and the protein carrying it."""

    accession: str
    gene: str
    change: str
    position: int
    sequence: str


def _label_runs(table: pd.DataFrame, q_max: float, run_names: pd.Series) -> pd.DataFrame:
    """Return accepted rows labelled with the donor and preparation of their run."""
    accepted = table.loc[table["Q.Value"] <= q_max].copy()
    labels = run_names.loc[accepted.index].str.extract(RUN_PATTERN)
    accepted = accepted.loc[labels["donor"].notna()]
    return pd.DataFrame(
        {
            "donor": labels.loc[accepted.index, "donor"],
            "prep": labels.loc[accepted.index, "prep"],
            "peptide": accepted["Stripped.Sequence"].astype(str).str.upper().str.translate(IL),
        }
    )


def read_identifications(search_dir: Path, q_max: float = Q_VALUE_MAX) -> pd.DataFrame:
    """Return accepted peptide identifications per donor and preparation.

    DIA-NN writes either one consolidated ``report.parquet`` carrying a ``Run`` column or
    one Parquet per acquisition, depending on version and settings; both layouts appear
    in this project, so both are read. The consolidated report wins when present because
    it is the cross-run reanalysis, which is what ``--reanalyse`` was asked for.

    Sequences are I/L-collapsed, because mass spectrometry cannot separate the two and
    every database scanned here is collapsed the same way.

    Parameters
    ----------
    search_dir : pathlib.Path
        DIA-NN output directory.
    q_max : float
        Inclusive q-value cutoff.

    Returns
    -------
    pandas.DataFrame
        Columns ``donor``, ``prep``, ``peptide``.

    Raises
    ------
    FileNotFoundError
        If the directory holds no recognisable run.
    """
    columns = ["Stripped.Sequence", "Q.Value"]
    consolidated = search_dir / "report.parquet"
    if consolidated.is_file():
        table = pd.read_parquet(consolidated, columns=[*columns, "Run"])
        identifications = _label_runs(table, q_max, table["Run"].astype(str))
    else:
        frames = []
        for parquet in sorted(search_dir.glob("*.raw.parquet")):
            if RUN_PATTERN.search(parquet.name) is None:
                continue
            table = pd.read_parquet(parquet, columns=columns)
            frames.append(_label_runs(table, q_max, pd.Series(parquet.name, index=table.index)))
        if not frames:
            raise FileNotFoundError(f"no DIA report matching {RUN_PATTERN.pattern} under {search_dir}")
        identifications = pd.concat(frames, ignore_index=True)
    identifications = identifications.drop_duplicates(ignore_index=True)
    if identifications.empty:
        raise FileNotFoundError(f"no accepted identifications at q <= {q_max} under {search_dir}")
    return identifications


def read_protein_fasta(path: Path) -> list[str]:
    """Return I/L-collapsed sequences from a protein FASTA."""
    sequences, current = [], []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if current:
                sequences.append("".join(current))
                current = []
        elif line:
            current.append(line.strip().upper())
    if current:
        sequences.append("".join(current))
    assert sequences, f"no sequences in {path}"
    return [sequence.translate(IL) for sequence in sequences]


def read_personal_proteome(path: Path) -> list[Variant]:
    """Return one donor's variant proteins, each with its variant position.

    Parameters
    ----------
    path : pathlib.Path
        ``<sample>_mutated_peptide_sequences.fasta``.

    Returns
    -------
    list[Variant]
        One entry per germline missense variant.
    """
    variants: list[Variant] = []
    header: re.Match[str] | None = None
    current: list[str] = []

    def flush() -> None:
        if header is None or not current:
            return
        variants.append(
            Variant(
                accession=header.group("accession"),
                gene=header.group("gene"),
                change=f"{header.group('ref')}{header.group('pos')}{header.group('alt')}",
                position=int(header.group("pos")),
                sequence="".join(current).translate(IL),
            )
        )

    for line in path.read_text().splitlines():
        if line.startswith(">"):
            flush()
            header, current = VARIANT_HEADER.match(line), []
        elif line and header is not None:
            current.append(line.strip().upper())
    flush()
    assert variants, f"no parseable variant entries in {path}"
    return variants


def build_search_index(peptides: list[str], *, mass_equiv: bool) -> tuple[ahocorasick.Automaton, dict[str, set[str]]]:
    """Return the automaton to scan databases with and the map from hit to peptides.

    Under exact matching each peptide searches for itself. Under mass equivalence it also
    searches for every string one mass-equivalent substitution away, because a database
    entry spelling the same mass differently explains the observation just as well; the
    returned map carries each hit back to the peptides that generated it. Expansion is on
    the query side so the databases stay untouched and one scan serves all three of them.
    """
    index = (
        build_variant_index(peptides, normalize=normalize_peptide_sequence)
        if mass_equiv
        else {peptide: {peptide} for peptide in peptides}
    )
    logger.info("searching {} strings for {} peptides", len(index), len(peptides))
    return build_automaton(sorted(index)), index


def variant_carriers(
    proteomes: dict[str, list[Variant]],
    automaton: ahocorasick.Automaton,
    hit_index: dict[str, set[str]],
) -> dict[str, set[str]]:
    """Return, per peptide, the donors whose personal proteome explains it.

    A peptide explains a variant only when it *spans the variant residue*. Merely
    matching somewhere in a mutated protein is not evidence: the rest of that protein is
    reference sequence and would match everyone. The span is measured on the matched
    string, not on the peptide, because a single-to-double substitution shifts length.
    """
    carriers: dict[str, set[str]] = defaultdict(set)
    for donor, variants in proteomes.items():
        for variant in variants:
            position = variant.position - 1
            for end, hit in automaton.iter(variant.sequence):
                start = end - len(hit) + 1
                if start <= position <= end:
                    for peptide in hit_index[hit]:
                        carriers[peptide].add(donor)
    return dict(carriers)


def assign_origins(
    peptides: list[str],
    canonical: set[str],
    carriers: dict[str, set[str]],
    ig_presence: dict[str, set[str]],
) -> pd.DataFrame:
    """Classify every peptide by origin and by how many donors share it.

    Returns
    -------
    pandas.DataFrame
        Columns ``peptide``, ``origin``, ``n_donors_origin``, ``origin_donors``,
        ``sharing`` (``private``, ``public`` or ``shared_reference``).
    """
    rows = []
    for peptide in peptides:
        if peptide in canonical:
            rows.append(
                {
                    "peptide": peptide,
                    "origin": "CDS",
                    "n_donors_origin": 0,
                    "origin_donors": "",
                    "sharing": "shared_reference",
                }
            )
            continue
        owners = carriers.get(peptide, set())
        origin = "CDS_variant"
        if not owners:
            owners = {donor for donor, present in ig_presence.items() if peptide in present}
            origin = "IG" if owners else "unassigned"
        rows.append(
            {
                "peptide": peptide,
                "origin": origin,
                "n_donors_origin": len(owners),
                "origin_donors": ";".join(sorted(owners, key=lambda d: int(d.removeprefix("Ind")))),
                "sharing": "private" if len(owners) == 1 else ("public" if owners else "none"),
            }
        )
    return pd.DataFrame(rows)


def concordance(origins: pd.DataFrame, identifications: pd.DataFrame) -> pd.DataFrame:
    """Return, for private peptides, whether the donor identifying it is its owner.

    A private peptide identified in exactly one donor is the testable case: the donor who
    sequenced it is independent of the donor whose database holds it, so agreement beyond
    the ``1/n_donors`` chance rate is evidence of donor-specific origin.
    """
    detected = identifications.groupby("peptide")["donor"].agg(lambda s: sorted(set(s), key=lambda d: int(d[3:])))
    private = origins.loc[origins["sharing"] == "private"].copy()
    private["detected_by"] = private["peptide"].map(detected)
    private["n_donors_detected"] = private["detected_by"].str.len()
    private["owner_detected"] = [row.origin_donors in (row.detected_by or []) for row in private.itertuples()]
    private["only_owner"] = [(row.detected_by or []) == [row.origin_donors] for row in private.itertuples()]
    private["detected_by"] = private["detected_by"].map(lambda names: ";".join(names or []))
    return private


def donor_sample(donor: str) -> str:
    """Return the WGS sample id paired with a plasma donor (``Ind7`` -> ``s07``)."""
    return f"s{int(donor.removeprefix('Ind')):02d}"


@app.command("run")
def run_cmd(  # noqa: PLR0913
    search_dir: Path = typer.Option(..., help="DIA-NN output directory with per-run Parquet."),
    reference_fasta: Path = typer.Option(..., help="Canonical reference proteome."),
    ig_manifest: Path = typer.Option(..., help="ig_fasta_manifest.tsv from airr_to_fasta."),
    wgs_fasta_dir: Path = typer.Option(..., help="Directory of <sample>_mutated_peptide_sequences.fasta."),
    out_dir: Path = typer.Option(..., help="Destination directory."),
    q_max: float = typer.Option(Q_VALUE_MAX, help="Run-level q-value cutoff."),
    mass_equiv: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            "--mass-equiv/--exact",
            help="Match peptides to databases through mass-equivalent substitutions, not exact identity.",
        ),
    ] = False,
) -> None:
    """Split accepted identifications into shared and donor-private origins."""
    identifications = read_identifications(search_dir, q_max)
    peptides = sorted(set(identifications["peptide"]))
    donors = sorted(set(identifications["donor"]), key=lambda d: int(d.removeprefix("Ind")))
    logger.info("{} accepted peptides across {} donors", len(peptides), len(donors))
    automaton, hit_index = build_search_index(peptides, mass_equiv=mass_equiv)

    canonical = set()
    for sequence in read_protein_fasta(reference_fasta):
        for _, hit in automaton.iter(sequence):
            canonical.update(hit_index[hit])
    logger.info("{} peptides are in the reference proteome", len(canonical))

    proteomes = {}
    for donor in donors:
        path = wgs_fasta_dir / f"{donor_sample(donor)}_mutated_peptide_sequences.fasta"
        if not path.is_file():
            logger.warning("{}: no personalized proteome at {}; variant origins unavailable", donor, path)
            continue
        proteomes[donor] = read_personal_proteome(path)
    logger.info("personalized proteomes for {}/{} donors", len(proteomes), len(donors))
    carriers = variant_carriers(proteomes, automaton, hit_index)

    ig_presence = {}
    for row in pd.read_csv(ig_manifest, sep="\t").itertuples():
        hits = observed_hits(read_repertoire_fasta(Path(row.ig_fasta)), automaton)
        ig_presence[row.donor] = {peptide for hit in hits for peptide in hit_index[hit]}

    origins = assign_origins(peptides, canonical, carriers, ig_presence)
    private = concordance(origins, identifications)
    paired = replication(identifications)
    out_dir.mkdir(parents=True, exist_ok=True)
    origins.to_csv(out_dir / "peptide_origins.tsv", sep="\t", index=False)
    private.to_csv(out_dir / "private_concordance.tsv", sep="\t", index=False)
    paired.to_csv(out_dir / "prep_replication.tsv", sep="\t", index=False)

    counts = origins.pivot_table(index="origin", columns="sharing", values="peptide", aggfunc="count", fill_value=0)
    counts.to_csv(out_dir / "origin_summary.tsv", sep="\t")
    solo = private.loc[private["n_donors_detected"] == 1]
    chance = 1.0 / len(donors)
    summary = {
        "search_dir": str(search_dir),
        "q_max": q_max,
        "matching": "mass_equivalent" if mass_equiv else "exact",
        "search_strings": len(hit_index),
        "donors": len(donors),
        "accepted_peptides": len(peptides),
        "origins": {origin: int((origins["origin"] == origin).sum()) for origin in ORIGINS},
        "private": {
            origin: int(((origins["origin"] == origin) & (origins["sharing"] == "private")).sum())
            for origin in ("CDS_variant", "IG")
        },
        "public": {
            origin: int(((origins["origin"] == origin) & (origins["sharing"] == "public")).sum())
            for origin in ("CDS_variant", "IG")
        },
        "private_detected_once": len(solo),
        "private_detected_once_in_owner": int(solo["only_owner"].sum()),
        "owner_rate": float(solo["only_owner"].mean()) if len(solo) else float("nan"),
        "chance_rate": chance,
        "median_prep_jaccard": float(paired["jaccard"].median()),
    }
    (out_dir / "personal_origins_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("origins:\n{}", counts.to_string())
    logger.info(
        "{}/{} singly-detected private peptides were seen in their owner ({:.1%} vs {:.1%} chance)",
        summary["private_detected_once_in_owner"],
        summary["private_detected_once"],
        summary["owner_rate"],
        chance,
    )


def replication(identifications: pd.DataFrame) -> pd.DataFrame:
    """Return per-donor agreement between the paired Neat and SPEC preparations."""
    rows = []
    for donor, block in identifications.groupby("donor"):
        neat = set(block.loc[block["prep"] == "Neat", "peptide"])
        spec = set(block.loc[block["prep"] == "SPEC", "peptide"])
        union = neat | spec
        rows.append(
            {
                "donor": donor,
                "neat": len(neat),
                "spec": len(spec),
                "both": len(neat & spec),
                "jaccard": len(neat & spec) / len(union) if union else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "donor", key=lambda s: s.str.removeprefix("Ind").astype(int), ignore_index=True
    )


if __name__ == "__main__":
    app()
