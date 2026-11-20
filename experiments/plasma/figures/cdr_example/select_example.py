"""Select an illustration from accepted Direct IG hits.

This prepares evidence only: it never extracts, smooths, resamples or renders data.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import typer

app = typer.Typer(add_completion=False)
HIT_KEY = ["Run", "Precursor.Id"]
EVIDENCE_FILES = (
    "dia_evidence_receipt.json",
    "dia_fragments.csv",
    "dia_targets.csv",
    "dia_xic.csv",
    "selected_evidence.json",
    "dia_spectrum_receipt.json",
    "dia_spectrum.csv",
    "dia_scan.csv",
    "dia_annotation_grid.csv",
)


def _xic_statistics(directory: Path) -> dict:
    extraction = json.loads((directory / "dia_evidence_receipt.json").read_text())
    xic = pd.read_csv(directory / "dia_xic.csv", float_precision="round_trip")
    values = xic.drop(columns="rt_min").to_numpy()
    start = extraction["parameters"]["rt_start_min"]
    stop = extraction["parameters"]["rt_stop_min"]
    if not xic.rt_min.between(start, stop).all():
        raise ValueError("Original XIC lies outside the retained peak bounds")
    if not np.isfinite(values).all() or (values < 0).any() or values.max() <= 0:
        raise ValueError("Original XIC contains invalid intensities")
    apex_counts = np.bincount(values.argmax(axis=0), minlength=len(xic))
    summed = values.sum(axis=1)
    return {
        "scans": len(xic),
        "fragments": values.shape[1],
        "fragments_at_modal_apex": int(apex_counts.max()),
        "modal_apex_rt_min": float(xic.rt_min.iloc[apex_counts.argmax()]),
        "summed_apex_rt_min": float(xic.rt_min.iloc[summed.argmax()]),
        "summed_trace_relative_to_apex": (summed / summed.max()).tolist(),
    }


def load_direct_population(directory: Path) -> tuple[pd.DataFrame, dict]:
    """Load every accepted Direct IG observation and its population manifest."""
    hits = pd.read_csv(directory / "accepted_hits.tsv.gz", sep="\t", float_precision="round_trip")
    manifest = json.loads((directory / "manifest.json").read_text())
    return hits.loc[hits.provenance.eq("airr")], manifest


def summarize_pep(direct: pd.DataFrame, pep: float | None = None) -> dict:
    """Count accepted Direct IG hits below and equal to a PEP.

    Parameters
    ----------
    direct : pandas.DataFrame
        All accepted Direct IG observations, including repeated peptides.
    pep : float, optional
        PEP of the selected observation. Defaults to the population median.

    Returns
    -------
    dict
        The median PEP, population size and counts below and at the specified PEP.
    """
    if direct.empty:
        raise ValueError("No accepted Direct IG observations")
    median = float(direct.PEP.median())
    value = median if pep is None else pep
    return {
        "direct_hit_count": len(direct),
        "median_pep": median,
        "lower_pep_hits": int(direct.PEP.lt(value).sum()),
        "equal_pep_hits": int(direct.PEP.eq(value).sum()),
    }


def match_report_hits(report: pd.DataFrame, identities: pd.DataFrame) -> pd.DataFrame:
    """Look up exact run/precursor observations and check their recorded fields.

    Parameters
    ----------
    report : pandas.DataFrame
        Report observations, one per run and precursor.
    identities : pandas.DataFrame
        Requested run/precursor keys, literal peptide and, when known, exact PEP.

    Returns
    -------
    pandas.DataFrame
        Complete matching report rows in the requested order.
    """
    requested = identities.set_index(HIT_KEY, verify_integrity=True)
    matched = report.set_index(HIT_KEY, verify_integrity=True).reindex(requested.index)
    if not matched[requested.columns].eq(requested).fillna(value=False).all().all():
        raise ValueError("Selected observations must identify exact accepted Direct IG report hits")
    return matched.reset_index()


def _example_statistics(direct: pd.DataFrame, example: dict) -> dict:
    identity = {
        "Run": example["dia_run"],
        "Precursor.Id": example["dia_sequence"] + str(example["dia_charge"]),
        "Stripped.Sequence": example["peptide"],
    }
    selected = match_report_hits(direct, pd.DataFrame([identity])).iloc[0]
    pep = float(selected.PEP)
    rank = summarize_pep(direct, pep)
    count, lower, equal = rank["direct_hit_count"], rank["lower_pep_hits"], rank["equal_pep_hits"]
    return {
        **rank,
        "selected_identity": {**identity, "PEP": pep},
        "selected_pep": pep,
        "at_exact_median": pep == rank["median_pep"],
        "percentile_tie_interval": [100 * lower / count, 100 * (lower + equal) / count],
    }


def validate_example_selection(pep_directory: Path, example: dict) -> dict:
    """Summarize the selected accepted Direct IG hit's factual PEP percentile."""
    direct, population = load_direct_population(pep_directory)
    statistics = _example_statistics(direct, example)
    if statistics["selected_pep"] != example["dia_pep"]:
        raise ValueError("Selected example PEP differs from its accepted Direct IG report hit")
    return {**statistics, "acceptance_policy": population["acceptance_policy"]}


@app.command()
def main(
    source_dir: Path = typer.Option(..., exists=True, file_okay=False),
    distribution_dir: Path = typer.Option(..., exists=True, file_okay=False),
    output_dir: Path = typer.Option(..., file_okay=False),
) -> None:
    """Select an existing exact-median Direct IG hit and retain its measured evidence."""
    direct, manifest = load_direct_population(distribution_dir)
    [example] = json.loads((source_dir / "examples.json").read_text())
    example_id = example["id"]
    statistics = _example_statistics(direct, example)
    if not statistics["at_exact_median"]:
        raise ValueError("Selected Direct IG hit must equal the exact accepted-hit median PEP")
    directory = source_dir / example_id
    xic_observation = _xic_statistics(directory)
    destination = output_dir / example_id
    destination.mkdir(parents=True, exist_ok=True)
    for name in EVIDENCE_FILES:
        shutil.copy2(directory / name, destination / name)
    (output_dir / "examples.json").write_text(
        json.dumps([{**example, "dia_pep": statistics["selected_pep"]}], indent=2) + "\n"
    )
    summary = {
        "kind": "canonical_fig4_selected_evidence",
        "source_dir": str(source_dir.resolve()),
        "distribution_dir": str(distribution_dir.resolve()),
        "population": "Every canonical accepted Direct IG DIA report hit; no peptide aggregation",
        "acceptance_policy": manifest["acceptance_policy"],
        **statistics,
        "selection": "Exact median Direct IG hit with supported own-donor CDR coordinates",
        "regions": example["regions"],
        "peptide_start": example["peptide_start"],
        "peptide_end": example["peptide_end"],
        "xic_observation": xic_observation,
        "outputs": ["examples.json", *(f"{example_id}/{name}" for name in EVIDENCE_FILES)],
    }
    (output_dir / "selection_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"selected": example_id, **statistics}))


if __name__ == "__main__":
    app()
