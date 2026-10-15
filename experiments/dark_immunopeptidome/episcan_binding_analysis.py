"""Export EpiScan presentation evidence alongside continuous HLA prediction ranks."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import typer
from loguru import logger
from scipy.stats import spearmanr

app = typer.Typer()
ASSAY_THRESHOLD = 0.3
MAX_SCREENED = 10_000
MAX_DETECTIONS = 100_000
WELL_CELL_LINES = {
    "C7": "NF90-8",
    "C8": "NF90-8",
    "C9": "S462",
    "C10": "S462",
    "C11": "ST88-14",
    "C12": "ST88-14",
    "D1": "ST88-3",
    "D2": "ST88-3",
}


def file_record(path: Path) -> dict:
    """Identify a source file by its resolved location and content digest."""
    assert path.is_file(), path
    assert not path.is_dir(), path
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def read_sources(input_dir: Path, predictions: Path) -> dict[str, pd.DataFrame]:
    """Read the frozen screen, sequence correspondence and prediction inputs."""
    names = {
        "screen": "screen_reidentified.csv",
        "identity": "screened_identity.csv",
        "crosswalk": "screened_to_DIA_crosswalk.csv",
        "detections": "mpnst_detections.csv",
    }
    tables = {name: pd.read_csv(input_dir / filename) for name, filename in names.items()}
    tables["predictions"] = pd.read_csv(predictions)
    screen = tables["screen"]
    assert 0 < len(screen) <= MAX_SCREENED
    assert screen["peptide"].is_unique
    assert 0 < len(tables["detections"]) <= MAX_DETECTIONS
    assert screen["is_binder"].dtype == bool
    assert screen["is_binder"].equals(screen["weighted_log2fc"].gt(ASSAY_THRESHOLD))
    means = (screen["replicate_1"] + screen["replicate_2"]) / 2
    assert np.allclose(means, screen["weighted_log2fc"], rtol=0, atol=1e-12)
    assert np.isfinite(screen[["replicate_1", "replicate_2", "weighted_log2fc"]]).all().all()
    return tables


def join_predictions(screen: pd.DataFrame, predictions: pd.DataFrame, identity: pd.DataFrame) -> pd.DataFrame:
    """Require complete one-to-one prediction coverage without sequence normalization."""
    assert screen["peptide"].is_unique
    assert predictions["peptide"].is_unique
    assert identity["screened_peptide"].is_unique
    assert set(screen["peptide"]) == set(predictions["peptide"])
    assert set(screen["peptide"]) == set(identity["screened_peptide"])
    assert not predictions.empty
    assert predictions["allele"].str.replace("*", "", regex=False).eq("HLA-A02:01").all()
    assert np.isfinite(predictions[["score_el", "rank_el_percent"]]).all().all()
    assert predictions["rank_el_percent"].between(0, 100, inclusive="both").all()
    result = screen.merge(predictions, on="peptide", how="left", validate="one_to_one")
    result = result.merge(
        identity,
        left_on="peptide",
        right_on="screened_peptide",
        how="left",
        validate="one_to_one",
        suffixes=("", "_identity"),
    )
    assert len(result) == len(screen)
    assert result["positive"].dtype == bool
    assert result["positive"].equals(result["is_binder"])
    assert result["identity"].isin(["I/L-identical", "isobaric-only"]).all()
    return result


def annotate_correspondence(crosswalk: pd.DataFrame, detections: pd.DataFrame) -> pd.DataFrame:
    """Attach source-cell detections to each existing compatible DIA assignment."""
    assert not crosswalk.empty
    assert crosswalk[["screened_peptide", "DIA_assignment"]].notna().all().all()
    accepted = detections.loc[detections["population"].eq("Noncanonical")].copy()
    assert not accepted.empty
    accepted["normalized"] = accepted["peptide"].str.replace("L", "I", regex=False)
    cells: dict[str, set[str]] = {}
    for row in accepted.to_dict(orient="records"):
        found = {cell for well, cell in WELL_CELL_LINES.items() if row[well]}
        assert found, row["peptide"]
        cells.setdefault(row["normalized"], set()).update(found)
    result = crosswalk.copy()
    normalized = result["DIA_assignment"].str.replace("L", "I", regex=False)
    assert set(normalized).issubset(cells)
    result["source_cell_lines"] = normalized.map(lambda peptide: ";".join(sorted(cells[peptide])))
    assert len(result) == len(crosswalk)
    return result


def peptide_table(joined: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Export one screened sequence with all compatible MS assignments retained."""
    assert joined["peptide"].is_unique
    assert set(joined["peptide"]) == set(crosswalk["screened_peptide"])
    groups = crosswalk.groupby("screened_peptide", sort=False)
    mapped: dict[str, dict] = {}
    for peptide, group in groups:
        cell_names = set(";".join(group["source_cell_lines"]).split(";"))
        mapped[peptide] = {
            "DIA_assignments": ";".join(sorted(set(group["DIA_assignment"]))),
            "minimum_substitution_depth": int(group["substitution_depth"].min()),
            "source_categories": ";".join(sorted(set(group["source_category"].fillna("")))),
            "source_cell_lines": ";".join(sorted(cell_names)),
            "compatible_assignments": len(group),
        }
    columns = [
        "peptide",
        "length",
        "rank",
        "replicate_1",
        "replicate_2",
        "weighted_log2fc",
        "positive",
        "identity",
        "allele",
        "score_el",
        "rank_el_percent",
    ]
    result = (
        joined[columns]
        .rename(
            columns={
                "peptide": "screened_peptide",
                "rank": "screen_rank",
                "weighted_log2fc": "mean_weighted_log2fc",
                "positive": "positive_response",
                "identity": "sequence_correspondence",
            }
        )
        .copy()
    )
    mapped_frame = pd.DataFrame.from_dict(mapped, orient="index")
    result = result.merge(mapped_frame, left_on="screened_peptide", right_index=True, how="left", validate="one_to_one")
    assert len(result) == len(joined)
    assert result["compatible_assignments"].sum() == len(crosswalk)
    exact = result["sequence_correspondence"].eq("I/L-identical")
    assert result.loc[exact, "minimum_substitution_depth"].eq(0).all()
    assert result.loc[~exact, "minimum_substitution_depth"].gt(0).all()
    return result.sort_values("screen_rank", ignore_index=True)


def summaries(peptides: pd.DataFrame, *, include_spearman: bool) -> dict:
    """Summarize raw EL percentile ranks using the inherited assay groups."""
    assert not peptides.empty
    assert peptides["positive_response"].dtype == bool
    rows = []
    categories = ["all", "I/L-identical", "isobaric-only"]
    for category in categories:
        selected = peptides if category == "all" else peptides.loc[peptides["sequence_correspondence"].eq(category)]
        assert not selected.empty
        for response in (False, True):
            group = selected.loc[selected["positive_response"].eq(response)]
            assert not group.empty
            rows.append(
                {
                    "sequence_correspondence": category,
                    "positive_response": response,
                    "n": len(group),
                    "median_rank_el_percent": float(group["rank_el_percent"].median()),
                    "median_mean_weighted_log2fc": float(group["mean_weighted_log2fc"].median()),
                }
            )
    result = {
        "screened_sequences": len(peptides),
        "positive_responses": int(peptides["positive_response"].sum()),
        "positivity_rule": "original mean weighted log2FC > 0.3",
        "prediction": "NetMHCpan 4.2, HLA-A02:01, presentation mode; EL percentile rank",
        "rank_filter": None,
        "groups": rows,
        "spearman_included": include_spearman,
    }
    if include_spearman:
        statistic = spearmanr(
            peptides["rank_el_percent"], peptides["mean_weighted_log2fc"], alternative="two-sided", nan_policy="raise"
        )
        assert np.isfinite(statistic.statistic)
        assert np.isfinite(statistic.pvalue)
        result["spearman"] = {
            "n": len(peptides),
            "rho": float(statistic.statistic),
            "pvalue_two_sided": float(statistic.pvalue),
            "variables": ["raw rank_el_percent", "mean_weighted_log2fc"],
            "scope": "descriptive association; no binding cutoff or identification-accuracy estimate",
        }
    return result


def write_exports(peptides: pd.DataFrame, crosswalk: pd.DataFrame, summary: dict, output_dir: Path) -> None:
    """Write flat evidence tables and a plain workbook with the same measurements."""
    assert output_dir.is_dir()
    assert not peptides.empty
    group_summary = pd.DataFrame(summary["groups"])
    peptides.to_csv(output_dir / "screened_peptides.tsv", sep="\t", index=False)
    crosswalk.to_csv(output_dir / "screened_to_DIA.tsv", sep="\t", index=False)
    group_summary.to_csv(output_dir / "group_summary.tsv", sep="\t", index=False)
    with pd.ExcelWriter(output_dir / "episcan_binding.xlsx", engine="openpyxl") as writer:
        peptides.to_excel(writer, sheet_name="screened_peptides", index=False)
        crosswalk.to_excel(writer, sheet_name="MS_correspondence", index=False)
        group_summary.to_excel(writer, sheet_name="descriptive_summary", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


@app.command()
def main(
    *,
    run_root: Path = typer.Option(..., exists=True, file_okay=False),
    include_spearman: bool = typer.Option(default=False),
) -> None:
    """Join the fixed presentation screen to complete continuous rank predictions."""
    root = run_root.resolve()
    input_dir = root / "inputs"
    predictions = root / "binding_predictions.csv"
    output_dir = root / "analysis"
    assert input_dir.is_dir()
    assert predictions.is_file()
    assert output_dir.resolve() != input_dir.resolve()
    output_dir.mkdir(exist_ok=False)
    tables = read_sources(input_dir, predictions)
    joined = join_predictions(tables["screen"], tables["predictions"], tables["identity"])
    crosswalk = annotate_correspondence(tables["crosswalk"], tables["detections"])
    peptides = peptide_table(joined, crosswalk)
    summary = summaries(peptides, include_spearman=include_spearman)
    write_exports(peptides, crosswalk, summary, output_dir)
    sources = [
        input_dir / name
        for name in (
            "screen_reidentified.csv",
            "screened_identity.csv",
            "screened_to_DIA_crosswalk.csv",
            "mpnst_detections.csv",
        )
    ]
    receipt = {
        "inputs": [file_record(path) for path in [*sources, predictions]],
        "producer": file_record(Path(__file__)),
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "outputs": [
            file_record(output_dir / name)
            for name in (
                "screened_peptides.tsv",
                "screened_to_DIA.tsv",
                "group_summary.tsv",
                "summary.json",
                "episcan_binding.xlsx",
            )
        ],
        "limitations": "Predictions and responses do not estimate assay sensitivity, identify other presenting alleles, establish endogenous translation or resolve isobaric alternatives.",
    }
    (output_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Exported {} screened peptides and {} compatible MS pairs", len(peptides), len(crosswalk))


if __name__ == "__main__":
    app()
