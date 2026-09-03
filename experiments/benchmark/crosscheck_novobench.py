"""NovoBench cross-check comparator.

Reports how far our numbers sit from NovoBench's published ones. NovoBench values never enter the
master table; this only produces a divergence report.

Three things about this comparison are easy to get wrong, so they are enforced rather than
documented:

**The scope is required, not defaulted.** NovoBench Table 2 is one yeast fold of the *original*
nine-species benchmark. Averaging our numbers over every cell and species and comparing that to a
single-fold number compares two different things, so ``dataset`` and ``species`` are mandatory
keyword arguments and the reference rows carry their own scope for cross-checking.

**A flag means "differs", not "wrong".** Our closest cell, ``nine_v1_leaked``, is the raw per-run
deposit (2,813,190 spectra); NovoBench's fold is the Casanovo-preprocessed release (~1.5M PSMs,
27,142 test spectra). Two π-HelixNovo arms measured ~12.5pp above the authors' own published values
on that cell, consistently across arms, which is a population difference rather than a scoring one.
So this is a sanity band, not a tolerance check, and the default band is wide enough to say so.

**NovoBench's "peptide-level precision" is our peptide recall.** It is ``N_match_p / N_all_p`` over
all spectra, so its denominator is the spectrum count, not the prediction count. Mapping it onto our
``pep_precision`` would compare different denominators and read low.

The metric names here are the post-gating ones. The confidence gate was removed, which deleted the
``_ungated`` duplicates; ``test/mass_precision_recall_batched_*`` now carries what
``test/mass_precision_recall_batched_ungated_*`` used to. Older artifacts in ``$BENCH/metrics`` still
use the old names, so :func:`normalize_metric_names` maps them forward rather than dropping those
rows silently.
"""

import json
import re
from pathlib import Path

import pandas as pd

from experiments.benchmark.score import SCORING_SCHEMA_VERSION, metrics_provenance_path

#: Reference values shipped beside the benchmark config.
DEFAULT_REFERENCE = Path(__file__).with_name("config") / "novobench_reference.csv"

#: The gate-era duplicates, mapped onto the names that carry their meaning now. An aggregation that
#: knows only one generation drops whole arms without saying so.
LEGACY_METRIC_ALIASES = {
    "test/mass_precision_recall_batched_ungated_aa_prec": "test/mass_precision_recall_batched_aa_prec",
    "test/mass_precision_recall_batched_ungated_aa_recall": "test/mass_precision_recall_batched_aa_recall",
    "test/mass_precision_recall_batched_ungated_pep_recall": "test/mass_precision_recall_batched_pep_recall",
    "test/mass_precision_recall_batched_ungated_pep_precision": "test/mass_precision_recall_batched_pep_precision",
    "test/mass_precision_recall_ungated_aa_prec": "test/mass_precision_recall_aa_prec",
    "test/mass_precision_recall_ungated_aa_recall": "test/mass_precision_recall_aa_recall",
    "test/mass_precision_recall_ungated_pep_recall": "test/mass_precision_recall_pep_recall",
    "test/mass_precision_recall_ungated_pep_precision": "test/mass_precision_recall_pep_precision",
}

#: Wide enough that it does not fire on the known population offset. NovoBench's fold and our raw
#: deposit differ by ~12.5pp on this cell, so a narrow band would flag every row and mean nothing.
DEFAULT_BAND = 0.15

#: Numbers in these artifacts carry at least three different reprs: bare (`0.8535`), torch
#: (`tensor(0.8535)`) and numpy (`np.float64(4.16e-05)`, `np.float32(0.938)`). Unwrapping by name
#: means the next writer's repr breaks the parser again, so instead the number is matched directly
#: and any surrounding constructor ignored. A parser that knows one repr drops whole arms silently.
_NUMBER = r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|-?nan|-?inf"
_ENTRY = re.compile(rf"'(?P<key>[^']+)':\s*(?:[A-Za-z_][\w.]*\()?\s*(?P<value>{_NUMBER})")
_SCALAR = re.compile(rf"^(?:[A-Za-z_][\w.]*\()?\s*(?P<value>{_NUMBER})\s*\)?$")


def load_scope_from_metrics(metrics_dir: Path, dataset: str) -> pd.DataFrame:
    """Read every model's metrics artifact for one cell into the long master-table format.

    The published artifacts are wide -- one row per species, one column per metric, with the
    precision/recall metrics stored as dicts -- and exist in two schema generations. This flattens
    both into ``["model", "dataset", "species", "metric", "value"]`` so a scope can be compared
    without waiting on a master-table rebuild.

    Parameters
    ----------
    metrics_dir : Path
        Directory holding ``<Model>_<cell>.csv`` artifacts.
    dataset : str
        Cell whose artifacts to read.

    Returns
    -------
    pd.DataFrame
        Long-format rows, with gate-era metric names already mapped forward.
    """
    rows: list[dict[str, object]] = []
    for path in sorted(metrics_dir.glob(f"*_{dataset}.csv")):
        model = path.name[: -len(f"_{dataset}.csv")]
        sidecar = metrics_provenance_path(path)
        if not sidecar.is_file():
            raise FileNotFoundError(f"missing metrics provenance for cross-check artifact: {sidecar}")
        provenance = json.loads(sidecar.read_text())
        if provenance.get("scoring_schema_version") != SCORING_SCHEMA_VERSION:
            raise ValueError(
                f"stale scoring schema for cross-check artifact {path}: "
                f"{provenance.get('scoring_schema_version')!r} != {SCORING_SCHEMA_VERSION!r}"
            )
        frame = pd.read_csv(path)
        for _, record in frame.iterrows():
            species = str(record["species"])
            for column, cell in record.items():
                if column == "species" or not isinstance(cell, str | float | int):
                    continue
                text = str(cell)
                if text.startswith("{"):
                    # A dict of sub-metrics: flatten to `<column>_<key>`, matching master-table names.
                    rows.extend(
                        {
                            "model": model,
                            "dataset": dataset,
                            "species": species,
                            "metric": f"{column}_{match['key']}",
                            "value": float(match["value"]),
                        }
                        for match in _ENTRY.finditer(text)
                    )
                    continue
                scalar = _SCALAR.match(text.strip())
                if scalar is None:
                    continue
                rows.append(
                    {
                        "model": model,
                        "dataset": dataset,
                        "species": species,
                        "metric": str(column),
                        "value": float(scalar["value"]),
                    }
                )
    return normalize_metric_names(pd.DataFrame(rows))


def normalize_metric_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Map gate-era metric names onto their current equivalents.

    Parameters
    ----------
    frame : pd.DataFrame
        Long-format frame carrying a ``metric`` column.

    Returns
    -------
    pd.DataFrame
        Copy whose ``metric`` values use the post-gating names.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.benchmark.crosscheck_novobench import normalize_metric_names
    >>> frame = pd.DataFrame({"metric": ["test/mass_precision_recall_batched_ungated_pep_recall"]})
    >>> normalize_metric_names(frame)["metric"].tolist()
    ['test/mass_precision_recall_batched_pep_recall']
    """
    out = frame.copy()
    out["metric"] = out["metric"].replace(LEGACY_METRIC_ALIASES)
    return out


def compare_to_novobench(
    master_table: pd.DataFrame,
    reference_csv: str | Path = DEFAULT_REFERENCE,
    *,
    dataset: str,
    species: str,
    band: float = DEFAULT_BAND,
) -> pd.DataFrame:
    """Compare one scope of our results against NovoBench's published numbers.

    Parameters
    ----------
    master_table : pd.DataFrame
        Long-format table with columns ``["model", "dataset", "species", "metric", "value"]``.
    reference_csv : str or Path, optional
        Reference CSV with columns ``["model", "metric", "value"]`` and optionally
        ``["dataset", "species"]``. When the scope columns are present, rows outside the requested
        scope are rejected rather than silently compared.
    dataset : str
        Cell to compare, e.g. ``"nine_v1_leaked"``. Required: see the module docstring.
    species : str
        Species within that cell, e.g. ``"saccharomyces_cerevisiae"``. Required.
    band : float, optional
        Absolute divergence above which a row is flagged as differing.

    Returns
    -------
    pd.DataFrame
        One row per ``(model, metric)`` present in both sources, with columns
        ``["model", "metric", "ours", "novobench", "delta", "flag"]``.

    Raises
    ------
    ValueError
        If the reference lacks the required columns, if its scope columns disagree with the
        requested scope, or if the requested scope selects no rows from ``master_table``.
    """
    reference = pd.read_csv(reference_csv)
    missing = {"model", "metric", "value"} - set(reference.columns)
    if missing:
        raise ValueError(f"reference_csv is missing columns: {sorted(missing)}")

    for column, wanted in (("dataset", dataset), ("species", species)):
        if column in reference.columns:
            offending = sorted(set(reference[column]) - {wanted})
            if offending:
                raise ValueError(
                    f"reference_csv {column} {offending} does not match the requested {column} "
                    f"{wanted!r}; the reference is scoped and cannot be compared against another scope"
                )

    scoped = master_table[(master_table["dataset"] == dataset) & (master_table["species"] == species)]
    if scoped.empty:
        available = sorted(set(map(tuple, master_table[["dataset", "species"]].to_numpy())))
        raise ValueError(f"master_table has no rows for dataset={dataset!r} species={species!r}; have {available}")

    ours = (
        normalize_metric_names(scoped)
        .groupby(["model", "metric"], sort=False)["value"]
        .mean()
        .reset_index()
        .rename(columns={"value": "ours"})
    )
    theirs = (
        normalize_metric_names(reference)
        .groupby(["model", "metric"], sort=False)["value"]
        .mean()
        .reset_index()
        .rename(columns={"value": "novobench"})
    )

    merged = ours.merge(theirs, on=["model", "metric"], how="inner")
    merged["delta"] = (merged["ours"] - merged["novobench"]).abs()
    merged["flag"] = merged["delta"] > band
    return merged[["model", "metric", "ours", "novobench", "delta", "flag"]].reset_index(drop=True)
