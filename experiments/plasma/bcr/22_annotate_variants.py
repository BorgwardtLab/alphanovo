"""Annotate the recovered germline variants with clinical and population evidence.

``wgs_variant_recovery.py`` reports which germline missense variants a de novo plasma peptide
recovered, but carries no evidence about whether any of them matters clinically: its columns stop
at the protein change, the de novo score and the cohort-internal carriage count. Asking whether a
recovered variant is disease-bearing needs an external annotation, and this stage adds it.

The donor WGS is available only as one mutated-protein FASTA per sample, with no genomic
coordinate, so the lookup is keyed on the UniProt accession plus the substitution. That is not as
direct as it sounds: the donor FASTAs do not number residues the way UniProt does. Measured across
the eight recovered proteins, five agree and three do not -- vitamin D binding protein is 19
residues longer than UniProt P02774, extracellular matrix protein 1 is 27 longer than Q16610, and
insulin-like growth factor binding protein 3 is 6 longer than P17936 -- because each FASTA was
built on whichever transcript the variant caller emitted rather than on the canonical sequence.

Trusting the donor position is therefore worse than useless. Two of the three offset proteins
returned nothing, which merely looked like a novel variant; the third silently matched a real but
unrelated substitution at the same donor-frame position and returned its rsID and frequency. So
every position is re-derived here: the variant residue is reverted, a window around it is located
in the canonical sequence, and the annotation is requested at the position that window lands on.
Both numberings are emitted, because the donor numbering is what the recovery table and the
mutated FASTAs use and the canonical numbering is what every public database uses.

Output is variant-level and deliberately carries no donor column. Two recovered variants are held
by exactly one donor, so a table putting a clinical significance beside a donor identifier would
be an incidental finding attached to an identifiable participant. Carriage is a count over the
cohort, which is what the frequency argument needs and is not re-identifying on its own.

A variant the endpoint does not know is reported with ``annotated=False`` rather than dropped:
absence of an annotation is a result, and silently shortening the table would turn ten variants
into eight without saying so.
"""

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
import wgs_variant_data as wd
from loguru import logger
from plasma_bcr_data import RESULTS_DIR

app = typer.Typer(add_completion=False)

VARIATION_URL = "https://www.ebi.ac.uk/proteins/api/variation/{accession}"
CANONICAL_URL = "https://rest.uniprot.org/uniprotkb/{accession}.fasta"
REQUEST_TIMEOUT_S = 45.0
RETRIES = 3
RETRY_BACKOFF_S = 2.0
# One courtesy pause between accessions. The endpoints are public and unauthenticated and this
# stage makes a couple of dozen calls, so there is no reason to burst them.
REQUEST_SPACING_S = 0.5
# Half-width of the sequence window used to re-derive a position. A 25-mer is unique in a single
# protein with overwhelming probability; the widths after it exist for the rare variant that sits
# too close to a terminus for the first window to be full length.
WINDOW_HALVES = (12, 20, 30)
# Ordered by how directly each source names a phenotype, so the emitted rsid is the one a reader
# can look up rather than whichever cross-reference happened to come first.
RSID_SOURCES = ("dbSNP", "gnomAD", "TOPMed", "ExAC", "1000Genomes", "ESP")


def _get(url: str) -> bytes:
    """Return the body of one GET, retrying a transient network failure.

    Parameters
    ----------
    url : str
        Absolute https URL.

    Returns
    -------
    bytes
        Response body.

    Raises
    ------
    urllib.error.URLError
        If the endpoint cannot be reached after :data:`RETRIES` attempts.
    """
    # S310: every URL comes from a module-level https template filled with a UniProt accession
    # taken from the recovery table, so no caller can steer it at a file: or custom scheme.
    request = urllib.request.Request(url, headers={"Accept": "application/json"})  # noqa: S310
    last: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:  # noqa: S310
                return response.read()
        except (urllib.error.URLError, TimeoutError) as error:
            last = error
            logger.warning(f"{url}: attempt {attempt}/{RETRIES} failed ({error}); retrying")
            time.sleep(RETRY_BACKOFF_S * attempt)
    raise urllib.error.URLError(f"{url}: failed after {RETRIES} attempts: {last}")


def canonical_sequence(accession: str) -> str:
    """Return the UniProt canonical sequence for one accession."""
    return "".join(_get(CANONICAL_URL.format(accession=accession)).decode().splitlines()[1:])


def variation_features(accession: str) -> list[dict]:
    """Return the variation features the EBI Proteins API holds for one accession."""
    return json.loads(_get(VARIATION_URL.format(accession=accession)))["features"]


def canonical_position(mutated: str, position: int, wild: str, canonical: str) -> int:
    """Re-derive a variant's position in the UniProt canonical sequence.

    The donor FASTA and the canonical sequence can differ by a terminal extension, so the donor
    position is mapped by content rather than by arithmetic: the variant residue is reverted to the
    reference and the surrounding window is located in the canonical sequence. A window that
    matches nowhere, or in more than one place, is an error rather than a guess.

    Parameters
    ----------
    mutated : str
        Donor mutated-protein sequence, carrying the variant residue at ``position``.
    position : int
        1-based position of the variant residue in ``mutated``.
    wild : str
        Reference residue.
    canonical : str
        UniProt canonical sequence.

    Returns
    -------
    int
        1-based position of the same residue in ``canonical``.

    Raises
    ------
    ValueError
        If no window is uniquely locatable, or the canonical residue is not ``wild``.

    Example
    -------
    >>> from importlib import import_module
    >>> mod = import_module("22_annotate_variants")
    >>> mod.canonical_position("XXXABCDEFGHI", 8, "C", "ABCDEFGHI")
    5
    """
    reverted = mutated[: position - 1] + wild + mutated[position:]
    for half in WINDOW_HALVES:
        start = max(position - 1 - half, 0)
        window = reverted[start : position + half]
        first = canonical.find(window)
        if first == -1 or canonical.find(window, first + 1) != -1:
            continue
        mapped = first + (position - 1 - start) + 1
        if canonical[mapped - 1] != wild:
            raise ValueError(f"mapped to {mapped} but canonical carries {canonical[mapped - 1]}, not {wild}")
        return mapped
    raise ValueError(f"no unique window around donor position {position}")


def mutated_sequences(wanted: set[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """Return the donor mutated-protein sequence for each ``(accession, change)`` asked for.

    Any donor carrying a variant holds the same mutated protein for it, so the scan stops as soon
    as every wanted variant has been seen rather than parsing all 18 FASTAs.
    """
    found: dict[tuple[str, str], str] = {}
    for sample in wd.samples():
        for variant in wd.parse_mutated_proteins(sample):
            key = (variant.acc, variant.change)
            if key in wanted and key not in found:
                found[key] = variant.seq
        if len(found) == len(wanted):
            return found
    missing = sorted(wanted - found.keys())
    raise ValueError(f"no donor FASTA carries {missing}")


def _rsid(feature: dict) -> str:
    """Return the dbSNP identifier of one variation feature, preferring the most citable source."""
    xrefs = {xref["name"]: xref["id"] for xref in feature.get("xrefs", [])}
    return next((xrefs[source] for source in RSID_SOURCES if source in xrefs), "")


def _prediction(feature: dict, algorithm: str) -> str:
    """Return ``"<call> (<score>)"`` for one pathogenicity predictor, or empty when absent."""
    for prediction in feature.get("predictions", []):
        if prediction["predAlgorithmNameType"] == algorithm:
            return f"{prediction['predictionValType']} ({prediction['score']})"
    return ""


def _frequency(feature: dict) -> str:
    """Return the largest reported population allele frequency, as ``"<af> (<source>)"``."""
    reported = [
        (population["frequency"], population.get("source", "?"))
        for population in feature.get("populationFrequencies", [])
        if population.get("frequency") is not None
    ]
    if not reported:
        return ""
    frequency, source = max(reported)
    return f"{frequency:.4g} ({source})"


def _match(features: list[dict], position: int, wild: str, alternative: str) -> dict | None:
    """Return the variation feature for one substitution, or ``None`` when unknown."""
    return next(
        (
            feature
            for feature in features
            if feature.get("type") == "VARIANT"
            and feature.get("begin") == str(position)
            and feature.get("wildType") == wild
            and feature.get("alternativeSequence") == alternative
        ),
        None,
    )


def _joined(feature: dict, block: str, field: str) -> str:
    """Return the distinct ``field`` values of one feature block, sorted and semicolon-joined."""
    return "; ".join(sorted({entry[field] for entry in feature.get(block, [])}))


def _annotation(feature: dict | None) -> dict[str, str]:
    """Return the annotation columns for one variant, all empty when the endpoint knows nothing.

    Key order is the emitted TSV column order.

    Note that ``gene_disease_associations`` is named for what the endpoint's ``association`` block
    actually holds: phenotypes tied to the *protein*, not a verdict on this substitution. A benign
    variant in von Willebrand factor still carries von Willebrand disease in that field.
    """
    columns = (
        "rsid",
        "genomic_location",
        "clinical_significance",
        "gene_disease_associations",
        "polyphen",
        "sift",
        "population_frequency",
    )
    if feature is None:
        return dict.fromkeys(columns, "")
    return {
        "rsid": _rsid(feature),
        "genomic_location": "; ".join(feature.get("genomicLocation", [])),
        "clinical_significance": _joined(feature, "clinicalSignificances", "type"),
        "gene_disease_associations": _joined(feature, "association", "name"),
        "polyphen": _prediction(feature, "PolyPhen"),
        "sift": _prediction(feature, "SIFT"),
        "population_frequency": _frequency(feature),
    }


@app.command()
def annotate(
    recovered: Annotated[
        Path, typer.Option(help="recovered_variants.tsv written by wgs_variant_recovery.")
    ] = RESULTS_DIR / "21_wgs_variants" / "recovered_variants.tsv",
    # Not RESULTS_DIR/22_... like the sibling stages: that tree lives outside the repository, and a
    # clinical annotation keyed to two single-donor variants is not something to write there by
    # default. Pass --out-dir to put it beside the other stages deliberately.
    out_dir: Annotated[Path, typer.Option(help="Destination directory.")] = Path("runs/plasma/variant_annotation"),
) -> None:
    """Attach clinical significance, population frequency and predictions to each variant."""
    table = pd.read_csv(recovered, sep="\t")
    variants = (
        table.groupby(["gene", "accession", "change"], as_index=False)
        .agg(records=("peptide", "size"), cohort_carriage=("cohort_freq", "min"))
        .sort_values(["cohort_carriage", "gene"])
    )
    accessions = sorted(variants["accession"].unique())
    logger.info(f"{len(variants)} distinct variants across {len(accessions)} proteins")

    sequences = mutated_sequences(set(zip(variants["accession"], variants["change"], strict=True)))
    # All donors carry the same mutated protein for a given variant, so one length per accession.
    donor_lengths = {accession: len(seq) for (accession, _), seq in sequences.items()}
    canonical: dict[str, str] = {}
    features: dict[str, list[dict]] = {}
    for accession in accessions:
        canonical[accession] = canonical_sequence(accession)
        features[accession] = variation_features(accession)
        donor_length = donor_lengths[accession]
        logger.info(
            f"{accession}: {len(features[accession])} known features | "
            f"donor {donor_length} aa vs canonical {len(canonical[accession])} aa "
            f"(offset {donor_length - len(canonical[accession]):+d})"
        )
        time.sleep(REQUEST_SPACING_S)

    rows = []
    for record in variants.itertuples(index=False):
        wild, alternative = record.change[0], record.change[-1]
        donor_position = int(record.change[1:-1])
        position = canonical_position(
            sequences[(record.accession, record.change)], donor_position, wild, canonical[record.accession]
        )
        feature = _match(features[record.accession], position, wild, alternative)
        rows.append(
            {
                "gene": record.gene,
                "accession": record.accession,
                "donor_change": record.change,
                "canonical_change": f"{wild}{position}{alternative}",
                "position_offset": donor_position - position,
                "cohort_carriage": record.cohort_carriage,
                "peptide_records": record.records,
                "annotated": feature is not None,
                **_annotation(feature),
            }
        )

    annotated = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / "variant_clinical_annotation.tsv"
    annotated.to_csv(destination, sep="\t", index=False)

    remapped = annotated.loc[annotated["position_offset"] != 0]
    unknown = annotated.loc[~annotated["annotated"], "canonical_change"].tolist()
    flagged = annotated.loc[annotated["clinical_significance"].str.len() > 0]
    logger.info(f"wrote {destination} ({len(annotated)} variants)")
    logger.info(f"positions re-derived away from the donor frame: {len(remapped)} of {len(annotated)}")
    logger.info(f"unknown to the endpoint: {unknown or 'none'}")
    logger.info(f"carrying any ClinVar significance: {len(flagged)}")
    typer.echo(
        annotated[
            [
                "gene",
                "donor_change",
                "canonical_change",
                "cohort_carriage",
                "annotated",
                "rsid",
                "clinical_significance",
                "population_frequency",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    app()
