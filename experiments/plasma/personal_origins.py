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

Whether a database *explains* a peptide is the same question the search FASTA answered
when it decided that peptide was novel enough to look for, so it is asked with the same
relation (:mod:`experiments.plasma.fasta_match`): the verbatim spelling, an unresolved
region the entry can fill, and a respelling of equal mass -- a substitution, or a
carbamidomethylated cysteine, which weighs what an extra glycine weighs. Asking a
narrower relation here would report peptides as unexplained that the FASTA extension had
already explained, which is a bookkeeping difference between panels rather than a
finding. A DIA report carries a stripped sequence only, so the unresolved region and the
modified spelling are recovered by joining the accepted peptides back to the predictions
the searched FASTA was built from. ``--exact`` keeps the verbatim spelling alone and is
the control.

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
from fasta_match import MIN_RESOLVED_LENGTH, QuerySet, bag_entries, queries_for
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
IL = str.maketrans("L", "I")
ORIGINS = ("CDS", "CDS_variant", "IG", "unassigned")
MIN_SCORE = 0.9
SEPARATOR = "*"
BAG_SPAN_MAX = 128
MATCHING_LAYERS = ("exact", "anchor_bag", "swap", "carbamidomethyl")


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


def build_automaton(search_strings: list[str]) -> ahocorasick.Automaton:
    """Return an Aho-Corasick automaton over the strings to scan every database for.

    Scanning the databases for the peptides, rather than the peptides for the databases, is what
    makes one pass per database enough: the automaton is built once and each database costs one
    linear scan of its text.

    Parameters
    ----------
    search_strings : list[str]
        Every string a peptide searches for, expansions included.

    Returns
    -------
    ahocorasick.Automaton
        Automaton reporting each string it finds.
    """
    assert search_strings, "an automaton over no string would find nothing"
    automaton = ahocorasick.Automaton()
    for search_string in search_strings:
        automaton.add_word(search_string, search_string)
    automaton.make_automaton()
    return automaton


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


def build_search_index(
    peptides: list[str],
    *,
    modified: dict[str, set[str]],
    mass_equiv: bool,
) -> tuple[ahocorasick.Automaton, dict[str, set[str]]]:
    """Return the automaton to scan databases with and the map from hit to peptides.

    Under exact matching each peptide searches for itself and ``modified`` is left unread, because
    the control has to answer one question only. Under mass equivalence each peptide also searches
    for every string one mass-equivalent substitution away, and for the CG and GC spellings of a
    carbamidomethylated cysteine the prediction it came from carried, since a database entry
    spelling the same mass differently explains the observation just as well. Both expansions
    together are the relation the FASTA extension applied; the first alone is narrower than it.

    The returned map carries each hit back to the peptides that generated it. Expansion is on the
    query side, so the databases stay untouched and one automaton serves all three of them.

    Parameters
    ----------
    peptides : list[str]
        Accepted peptides, distinct and I/L-collapsed.
    modified : dict[str, set[str]]
        Peptide to the modified prediction strings carrying a carbamidomethyl site.
    mass_equiv : bool
        Expand each peptide rather than search for it alone.

    Returns
    -------
    tuple[ahocorasick.Automaton, dict[str, set[str]]]
        Automaton over every search string, and search string to the peptides it explains.
    """
    assert peptides, "an index over no peptide would leave every origin empty"
    assert len(set(peptides)) == len(peptides), "peptides must be distinct before they are expanded"
    index = (
        build_variant_index(peptides, normalize=normalize_peptide_sequence, modified=modified)
        if mass_equiv
        else {peptide: {peptide} for peptide in peptides}
    )
    assert len(index) >= len(peptides), "every peptide searches at least for itself"
    logger.info("searching {} strings for {} peptides", len(index), len(peptides))
    return build_automaton(sorted(index)), index


def reference_presence(
    reference_fasta: Path,
    automaton: ahocorasick.Automaton,
    hit_index: dict[str, set[str]],
    queries: QuerySet,
    *,
    use_bags: bool,
) -> set[str]:
    """Return the accepted peptides the canonical reference proteome explains.

    The proteome is read once into a single separator-joined text that both layers scan. ``*`` is
    not a residue, so neither the automaton nor an anchor-bag pattern can match across a record
    boundary, and the alternative -- one pass per protein -- buys nothing.

    Parameters
    ----------
    reference_fasta : pathlib.Path
        Canonical reference proteome.
    automaton : ahocorasick.Automaton
        Automaton over every search string.
    hit_index : dict[str, set[str]]
        Search string to the peptides it explains.
    queries : QuerySet
        Accepted peptides with their bag patterns.
    use_bags : bool
        Also ask the anchor-bag layer, which explains a peptide whose unresolved region the
        reference can fill. Off under exact matching.

    Returns
    -------
    set[str]
        Peptides taking the ``CDS`` origin.
    """
    assert hit_index, "the reference is scanned for search strings and none were built"
    assert queries.peptides, "no accepted peptide to look for"
    text = SEPARATOR.join(read_protein_fasta(reference_fasta))
    present = {peptide for _, hit in automaton.iter(text) for peptide in hit_index[hit]}
    if use_bags:
        unexplained = queries.restricted_to(queries.peptides - present)
        present |= set(bag_entries(unexplained, {reference_fasta.name: text}))
    assert present <= queries.peptides, "the reference cannot explain a peptide that was never queried"
    return present


def bag_span_max(queries: QuerySet) -> int:
    """Return the widest residue span a queried anchor-bag pattern can occupy.

    Measured on the pattern string, whose brackets and residue names make it longer than the
    stretch it matches, so the answer errs wide. That is the safe direction: a window cut from it
    is larger than it needs to be, never too small to hold a match.

    Parameters
    ----------
    queries : QuerySet
        Peptides with their bag patterns.

    Returns
    -------
    int
        Residue span no queried pattern can exceed.
    """
    assert queries.bags, "a span over no pattern is undefined"
    span = max(len(pattern) for pattern in queries.bags.values())
    assert 0 < span <= BAG_SPAN_MAX, f"the widest queried pattern spans {span}, over the {BAG_SPAN_MAX} cap"
    return span


def variant_windows(variants: list[Variant], span: int) -> dict[str, str]:
    """Return the neighbourhood of each variant residue, keyed by the variant it surrounds.

    The anchor-bag layer reports which entry can spell a peptide, not where in it, so the test the
    exact layer applies to an offset -- a match is evidence only if it covers the variant residue
    -- cannot be applied to its answer. Cutting each entry down to the residues within one pattern
    span of the variant makes that test structural instead: a match covering the variant lies
    wholly inside the window, so no evidence is lost, while a match elsewhere in the protein is out
    of reach. What stays reachable is a match inside the window that stops short of the variant
    residue, and that stretch is reference sequence, which the reference layer claims first.

    Cutting also shrinks what the layer searches from whole proteins to their variant sites, which
    is what keeps one bag search per donor affordable.

    A variant positioned past the end of its own entry, an isoform mismatch upstream, yields no
    window: no match can cover a residue the entry does not carry. The exact layer drops it too.

    Parameters
    ----------
    variants : list[Variant]
        One donor's variant proteins.
    span : int
        Residue span no queried pattern can exceed.

    Returns
    -------
    dict[str, str]
        Window identifier to its residues, one entry per variant whose site its protein carries.
    """
    assert variants, "a donor with no variant protein has no window to cut"
    assert 0 < span <= BAG_SPAN_MAX, f"a window span of {span} is outside 1..{BAG_SPAN_MAX}"
    windows: dict[str, str] = {}
    for index, variant in enumerate(variants):
        site = variant.position - 1
        if site >= len(variant.sequence):
            continue
        windows[f"{variant.accession}_{variant.change}#{index}"] = variant.sequence[
            max(0, site - span + 1) : site + span
        ]
    assert len(windows) <= len(variants), "a variant contributes at most one window"
    assert all(windows.values()), "a window holding no residue explains nothing"
    return windows


def variant_carriers(
    proteomes: dict[str, list[Variant]],
    automaton: ahocorasick.Automaton,
    hit_index: dict[str, set[str]],
    queries: QuerySet,
    *,
    use_bags: bool,
) -> dict[str, set[str]]:
    """Return, per peptide, the donors whose personal proteome explains it.

    A peptide explains a variant only when it *spans the variant residue*. Merely
    matching somewhere in a mutated protein is not evidence: the rest of that protein is
    reference sequence and would match everyone. The span is measured on the matched
    string, not on the peptide, because a single-to-double substitution shifts length.

    The anchor-bag layer is asked per donor against that donor's own variant windows, so it
    attributes at the same granularity as the automaton scan and private stays private.

    Parameters
    ----------
    proteomes : dict[str, list[Variant]]
        Donor to their variant proteins.
    automaton : ahocorasick.Automaton
        Automaton over every search string.
    hit_index : dict[str, set[str]]
        Search string to the peptides it explains.
    queries : QuerySet
        The peptides no higher-precedence origin explains, with their bag patterns.
    use_bags : bool
        Also ask the anchor-bag layer. Off under exact matching.

    Returns
    -------
    dict[str, set[str]]
        Peptide to the donors carrying a variant it spans.
    """
    assert hit_index, "the proteomes are scanned for search strings and none were built"
    assert all(proteomes.values()), "a donor listed with no variant protein cannot be searched"
    span = bag_span_max(queries) if use_bags and queries.bags else 0
    carriers: dict[str, set[str]] = defaultdict(set)
    for donor, variants in proteomes.items():
        for variant in variants:
            position = variant.position - 1
            for end, hit in automaton.iter(variant.sequence):
                start = end - len(hit) + 1
                if start <= position <= end:
                    for peptide in hit_index[hit]:
                        carriers[peptide].add(donor)
        if span:
            windows = variant_windows(variants, span)
            logger.info("{}: {} of {} variants carry their own site", donor, len(windows), len(variants))
            for peptide in bag_entries(queries, windows):
                carriers[peptide].add(donor)
    return dict(carriers)


def ig_presence_by_donor(
    ig_manifest: Path,
    automaton: ahocorasick.Automaton,
    hit_index: dict[str, set[str]],
    queries: QuerySet,
    *,
    use_bags: bool,
) -> dict[str, set[str]]:
    """Return, per donor, the accepted peptides their antibody repertoire explains.

    Each repertoire is packed into one separator-joined buffer, so both layers read the same text
    and the file is decoded once instead of once per layer. The bag layer is asked against one
    donor's repertoire at a time, so a bag hit is that donor's evidence exactly as an exact hit is.

    Parameters
    ----------
    ig_manifest : pathlib.Path
        ``ig_fasta_manifest.tsv`` from ``airr_to_fasta``.
    automaton : ahocorasick.Automaton
        Automaton over every search string.
    hit_index : dict[str, set[str]]
        Search string to the peptides it explains.
    queries : QuerySet
        The peptides no higher-precedence origin explains, with their bag patterns.
    use_bags : bool
        Also ask the anchor-bag layer. Off under exact matching.

    Returns
    -------
    dict[str, set[str]]
        Donor to the peptides their repertoire explains.
    """
    assert hit_index, "the repertoires are scanned for search strings and none were built"
    manifest = pd.read_csv(ig_manifest, sep="\t")
    assert not manifest.empty, f"no repertoire listed in {ig_manifest}"
    assert manifest["donor"].is_unique, f"a donor is listed more than once in {ig_manifest}"
    presence: dict[str, set[str]] = {}
    for row in manifest.itertuples():
        text = SEPARATOR.join(read_protein_fasta(Path(row.ig_fasta)))
        present = {peptide for _, hit in automaton.iter(text) for peptide in hit_index[hit]}
        if use_bags:
            unexplained = queries.restricted_to(queries.peptides - present)
            present |= set(bag_entries(unexplained, {row.donor: text}))
        presence[row.donor] = present
    return presence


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
    predictions_dir: Path = typer.Option(
        ..., help="Directory of the *_predictions.csv the searched FASTA was built from."
    ),
    out_dir: Path = typer.Option(..., help="Destination directory."),
    q_max: float = typer.Option(Q_VALUE_MAX, help="Run-level q-value cutoff."),
    min_score: float = typer.Option(MIN_SCORE, help="Prediction score floor, as the FASTA extension ran it."),
    mass_equiv: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            "--mass-equiv/--exact",
            help="Ask the relation the searched FASTA was built with -- unresolved regions and "
            "equal-mass respellings as well as the verbatim spelling -- instead of exact identity.",
        ),
    ] = False,
) -> None:
    """Split accepted identifications into shared and donor-private origins."""
    identifications = read_identifications(search_dir, q_max)
    accepted = sorted(set(identifications["peptide"]))
    donors = sorted(set(identifications["donor"]), key=lambda d: int(d.removeprefix("Ind")))
    logger.info("{} accepted peptides across {} donors", len(accepted), len(donors))
    # The floor is applied once, here, on the accepted set: every table this command writes and
    # every panel that reads one then describes the same peptides.
    queries = queries_for(set(accepted), predictions_dir, min_score)
    peptides = sorted(queries.peptides)
    identifications = identifications.loc[identifications["peptide"].isin(queries.peptides)]
    logger.info(
        "{} peptides resolve at least {} residues; {} are dropped below the floor",
        len(peptides),
        MIN_RESOLVED_LENGTH,
        len(accepted) - len(peptides),
    )
    automaton, hit_index = build_search_index(peptides, modified=queries.modified, mass_equiv=mass_equiv)

    canonical = reference_presence(reference_fasta, automaton, hit_index, queries, use_bags=mass_equiv)
    logger.info("{} peptides are in the reference proteome", len(canonical))

    proteomes = {}
    for donor in donors:
        path = wgs_fasta_dir / f"{donor_sample(donor)}_mutated_peptide_sequences.fasta"
        if not path.is_file():
            logger.warning("{}: no personalized proteome at {}; variant origins unavailable", donor, path)
            continue
        proteomes[donor] = read_personal_proteome(path)
    logger.info("personalized proteomes for {}/{} donors", len(proteomes), len(donors))
    carriers = variant_carriers(
        proteomes,
        automaton,
        hit_index,
        queries.restricted_to(queries.peptides - canonical),
        use_bags=mass_equiv,
    )

    ig_presence = ig_presence_by_donor(
        ig_manifest,
        automaton,
        hit_index,
        queries.restricted_to(queries.peptides - canonical - set(carriers)),
        use_bags=mass_equiv,
    )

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
        "predictions_dir": str(predictions_dir),
        "q_max": q_max,
        "min_score": min_score,
        "min_resolved_length": MIN_RESOLVED_LENGTH,
        "matching": "mass_equivalent" if mass_equiv else "exact",
        "layers": list(MATCHING_LAYERS) if mass_equiv else [MATCHING_LAYERS[0]],
        "queried_bag_patterns": len(queries.bags),
        "queried_carbamidomethyl": len(queries.modified),
        "search_strings": len(hit_index),
        "donors": len(donors),
        "accepted_peptides": len(accepted),
        "analysed_peptides": len(peptides),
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
