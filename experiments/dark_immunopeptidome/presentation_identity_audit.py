"""Resolve exact versus mass-compatible EpiScan/MS identities using the native relation."""

import json
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from experiments.dark_immunopeptidome.screening_audit import input_receipt, normalized, reject_source_output

app = typer.Typer()
MAX_SUBSTITUTIONS = 2


def matching_assignments(sequence: str, targets: set[str], swaps: dict[str, tuple[str, ...]]) -> dict[str, int]:
    """Return all compatible assignments and their minimum native substitution depth."""
    query = normalized(sequence)
    reached = {query: 0} if query in targets else {}
    frontier = {query}
    visited = {query}
    for depth in range(1, MAX_SUBSTITUTIONS + 1):
        variants = set().union(*(generate_variants(variant, swaps) for variant in frontier))
        frontier = variants - visited
        visited.update(frontier)
        for match in frontier & targets:
            reached[match] = depth
        if not frontier:
            break
    assert set(reached).issubset(targets)
    assert all(depth <= MAX_SUBSTITUTIONS for depth in reached.values())
    return reached


def identity_tables(screen: pd.DataFrame, detections: pd.DataFrame, swaps: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preserve screen positivity and distinguish I/L identity from other compatible matches."""
    population = detections[detections.population == "Noncanonical"].copy()
    population["normalized"] = population.peptide.map(normalized)
    if population.normalized.duplicated().any():
        raise ValueError("Duplicate normalized peptide in the DIA analysis population")
    target_metadata = population.set_index("normalized").to_dict("index")
    targets = set(target_metadata)
    summaries, crosswalk = [], []
    for row in screen.to_dict("records"):
        if not row["in_noncanonical"]:
            raise ValueError("Input screen contains a sequence outside the published matched subset")
        matches = matching_assignments(row["peptide"], targets, swaps)
        if not matches:
            raise ValueError(f"Native matching cannot reproduce screened inclusion: {row['peptide']}")
        identity = "I/L-identical" if normalized(row["peptide"]) in matches else "isobaric-only"
        summaries.append(
            {
                "screened_peptide": row["peptide"],
                "rank": row["rank"],
                "positive": row["is_binder"],
                "identity": identity,
                "compatible_assignments": len(matches),
            }
        )
        for match, depth in sorted(matches.items()):
            crosswalk.append(
                {
                    "screened_peptide": row["peptide"],
                    "positive": row["is_binder"],
                    "DIA_assignment": match,
                    "substitution_depth": depth,
                    "origin": target_metadata[match]["origin"],
                    "source_category": target_metadata[match]["category"],
                }
            )
    return pd.DataFrame(summaries), pd.DataFrame(crosswalk)


def export_identities(screen_path: Path, detections_path: Path, output: Path) -> dict:
    """Export a hash-bound crosswalk for the existing assay subset without changing positivity."""
    inputs = [screen_path, detections_path]
    reject_source_output(output, inputs)
    screen = pd.read_csv(screen_path)
    detections = pd.read_csv(detections_path)
    summaries, crosswalk = identity_tables(screen, detections, build_swap_table())
    summary = {
        "unit": "screened sequences; assay positivity is inherited unchanged from the published screen",
        "matching": "native I/L normalization and up to two mass-equivalent substitution rounds",
        "all_screened": summaries.identity.value_counts().to_dict(),
        "positive_screened": summaries.loc[summaries.positive, "identity"].value_counts().to_dict(),
        "screened_sequences": len(summaries),
        "positive_sequences": int(summaries.positive.sum()),
        "crosswalk_rows": len(crosswalk),
        "inputs": [input_receipt(path) for path in inputs],
        "mass_matching_source": input_receipt(Path(generate_variants.__code__.co_filename)),
        "limitation": "I/L-identical is sequence agreement under MS equivalence, not proof of endogenous translation",
    }
    output.mkdir(parents=True, exist_ok=True)
    summaries.to_csv(output / "screened_identity.csv", index=False)
    crosswalk.to_csv(output / "screened_to_DIA_crosswalk.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


@app.command()
def main(
    screen: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    detections: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option(file_okay=False)],
) -> None:
    """Audit the existing screen with the same published matching and assay rules."""
    export_identities(screen, detections, output)


if __name__ == "__main__":
    app()
