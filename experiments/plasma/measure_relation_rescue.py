"""Measure what the model change and the matching relation each rescue, separately.

Two things changed at once. The predictions moved to the joint-bidirectional checkpoint, and the
matching relation the plasma stages ask was widened to the one ``alphanovo.cli.extend_fasta``
applies: exact, then anchor-bag, then mass-equivalent by swap table and by the
carbamidomethyl-to-CG/GC spellings. Attributing a change in the origin strata to the wrong one of
those would send the next round of work at the wrong thing, so this measures them apart.

The universe is the prediction set itself, not a DIA search, because that isolates the relation from
every downstream filter. Layers are applied in the extension's own precedence order and each is
counted only on the peptides the earlier layers left, so the columns sum to the explained total and
no peptide is counted twice.

CDS is the reference proteome. IG is each donor's own repertoire, restricted to the peptides the
reference does not already explain, which is the precedence ``personal_origins`` uses -- a peptide
the reference spells is canonical there whatever a repertoire also says.
"""

import time
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

from alphanovo.cli.extend_fasta import _find_mass_equivalent_matches, _perform_anchor_bag_search
from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.fasta_match import QuerySet, load_donor_queries
from experiments.plasma.unknown_pool import read_repertoire

app = typer.Typer(add_completion=False)

DONORS_EXPECTED = 18


def layered_counts(queries: QuerySet, reference: dict[str, str]) -> dict[str, int]:
    """Count how many peptides each layer of the relation is the first to explain.

    Parameters
    ----------
    queries : QuerySet
        Peptides with their bag patterns and carbamidomethyl spellings.
    reference : dict[str, str]
        Database to search, as ``{identifier: sequence}``.

    Returns
    -------
    dict[str, int]
        Peptides queried, the first-explaining count per layer, and the unexplained remainder.
    """
    assert queries.peptides, "an empty query set explains nothing and measures nothing"
    assert reference, "an empty reference would report every peptide as unexplained"

    not_found, _, _ = peptide_search(queries.peptides, reference, normalizer=normalize_peptide_sequence)
    exact = len(queries.peptides) - len(not_found)

    by_bags, unsearchable, _ = _perform_anchor_bag_search(not_found, queries.bags, reference)
    remaining = not_found - by_bags - unsearchable

    by_swaps = _find_mass_equivalent_matches(remaining, reference, peptide_to_modified=None)
    by_both = _find_mass_equivalent_matches(remaining, reference, peptide_to_modified=queries.modified)
    assert by_swaps <= by_both, "adding the carbamidomethyl spellings cannot lose a swap-table hit"

    counts = {
        "queried": len(queries.peptides),
        "exact": exact,
        "bags": len(by_bags),
        "swaps": len(by_swaps),
        "carbamidomethyl": len(by_both - by_swaps),
        "unsearchable_bag": len(unsearchable),
    }
    counts["explained"] = counts["exact"] + counts["bags"] + len(by_both)
    counts["unexplained"] = counts["queried"] - counts["explained"]
    assert counts["unexplained"] >= 0, "explained more peptides than were queried"
    return counts


@app.command()
def run(  # noqa: PLR0913
    old_predictions: Annotated[Path, typer.Option(help="Prediction directory of the superseded model.")],
    new_predictions: Annotated[Path, typer.Option(help="Prediction directory of the current model.")],
    reference_fasta: Annotated[Path, typer.Option(help="Canonical reference proteome.")],
    ig_manifest: Annotated[Path, typer.Option(help="TSV of donor to repertoire FASTA.")],
    out_tsv: Annotated[Path, typer.Option(help="Destination for the per-donor table.")],
    min_score: Annotated[float, typer.Option(help="Prediction score floor.")] = 0.9,
    min_length: Annotated[int, typer.Option(help="Peptide length floor.")] = 7,
) -> None:
    """Write per-donor CDS and IG rescue counts for both models, layer by layer."""
    configure_logging()
    reference = parse_fasta(str(reference_fasta))
    logger.info("reference: {:,} entries", len(reference))

    models = {"old": old_predictions, "new": new_predictions}
    queries = {label: load_donor_queries(path, min_score, min_length) for label, path in models.items()}
    for label, per_donor in queries.items():
        assert len(per_donor) == DONORS_EXPECTED, f"{label} has {len(per_donor)} donors, expected {DONORS_EXPECTED}"

    manifest = pd.read_csv(ig_manifest, sep="\t")
    assert len(manifest) == DONORS_EXPECTED, f"manifest has {len(manifest)} donors"

    rows: list[dict[str, object]] = []
    for record in manifest.itertuples():
        donor = str(record.donor)
        started = time.monotonic()
        repertoire = read_repertoire(Path(record.ig_fasta))
        for label, per_donor in queries.items():
            own = per_donor[donor]
            cds = layered_counts(own, reference)
            # The reference wins the peptide before a repertoire is consulted, so the IG measurement
            # is over what the reference left, not over the whole donor.
            explained_by_reference = own.peptides - set(
                peptide_search(own.peptides, reference, normalizer=normalize_peptide_sequence)[0]
            )
            residual = own.restricted_to(own.peptides - explained_by_reference)
            ig = layered_counts(residual, repertoire)
            rows.append({"donor": donor, "model": label, **{f"cds_{k}": v for k, v in cds.items()}})
            rows[-1].update({f"ig_{k}": v for k, v in ig.items()})
        del repertoire
        logger.info("{} done in {:.0f}s", donor, time.monotonic() - started)

    table = pd.DataFrame(rows)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_tsv, sep="\t", index=False)

    totals = table.groupby("model").sum(numeric_only=True)
    logger.info("per-model totals:\n{}", totals.to_string())
    for family in ("cds", "ig"):
        old_new = totals.loc[["old", "new"], f"{family}_explained"]
        widened = totals.loc["new", f"{family}_bags"] + totals.loc["new", f"{family}_carbamidomethyl"]
        logger.info(
            "{}: explained {:,} -> {:,}; of the new total the two widened layers are first to explain {:,}",
            family.upper(),
            int(old_new["old"]),
            int(old_new["new"]),
            int(widened),
        )
    logger.info("wrote {}", out_tsv)


if __name__ == "__main__":
    app()
