"""Describe no-floor bag-search outcomes by spectrum-resolved peptide positions.

This experiment consumes the deterministic no-floor pattern table and the completed real and
shuffled microbial catalogue searches. It reports distinct-pattern hit rates. It is not an
FDR estimate, threshold optimization, or held-out validation.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from experiments.metaproteomics_explorations import file_relations
from experiments.metaproteomics_explorations.cli import (
    DEFAULT_OUTPUT_ROOT,
    _bag_arm_provenance,
    _bag_dir,
    _bag_pattern_genomes,
    _file_identity,
    _frozen_file_identities,
    _manifest_file,
    _pattern_digest,
    _sha256,
    _validate_file_identity,
    _write_json_atomic,
)
from experiments.metaproteomics_explorations.manuscript import BODY_PT, EXPERIMENT_RCPARAMS

plt.switch_backend("Agg")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"

app = typer.Typer(add_completion=False, help=__doc__)

OPERATING_POINT = "#4c78a8"
OTHER_BIN = "#b9c2cc"
REAL_CATALOGUE = "#4c78a8"
SHUFFLED_CATALOGUE = "#e45756"
BAG_LOCATIONS = ("n_terminal", "c_terminal", "internal", "whole_peptide")
BAG_LABELS = ("N-terminal", "C-terminal", "Internal", "Whole peptide")

PROVENANCE_NAME = "RESOLVED_FLOOR_PROVENANCE.json"
PROVENANCE_SCHEMA = "resolved_floor_provenance/v1"
TABLE_OUTPUT_NAMES = (
    "resolved_floor_evidence.csv",
    "resolved_floor_thresholds.csv",
    "bag_position_distribution.csv",
)
FIGURE_OUTPUT_NAMES = (
    "resolved_floor_evidence.png",
    "bag_position_distribution.png",
)
LEGEND_OUTPUT_NAMES = (
    "resolved_floor_legend.pdf",
    "resolved_floor_legend.svg",
    "resolved_floor_legend.png",
)
OUTPUT_NAMES = TABLE_OUTPUT_NAMES + FIGURE_OUTPUT_NAMES + LEGEND_OUTPUT_NAMES
IDENTITY_FIELDS = frozenset({"path", "size", "mtime_ns", "sha256"})


def _producer_digest() -> str:
    """Identify the code that defines and validates this retained evidence."""
    return _sha256(Path(__file__))


def _pattern_source_provenance(output_root: Path) -> dict:
    """Capture the validated no-floor manifest, its nested inputs, and its tables."""
    _pattern_digest(output_root)
    manifest_path = _bag_dir(output_root) / "pattern_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    return {
        "manifest_identity": _file_identity(manifest_path),
        "manifest": manifest,
        "patterns_identity": _file_identity(_manifest_file(output_root, manifest["patterns_path"])),
        "table_identity": _file_identity(_manifest_file(output_root, manifest["table_path"])),
    }


def _bag_completion_graph_from_validated(output_root: Path, tag: str) -> dict:
    """Capture completion payloads after the arm's outputs have been validated."""
    graph = _bag_arm_provenance(output_root, tag)
    for shard in graph["shards"]:
        completion_path = Path(str(shard["completion"]["path"]))
        shard["validated_completion"] = json.loads(completion_path.read_text())
    return graph


def _bag_completion_graph(output_root: Path, tag: str) -> dict:
    """Validate and capture one complete bag-search arm."""
    _bag_pattern_genomes(output_root, tag)
    return _bag_completion_graph_from_validated(output_root, tag)


@contextmanager
def _staged_replacement(path: Path) -> Iterator[Path]:
    """Publish one output after its private temporary file closes successfully."""
    with TemporaryDirectory(prefix="metaproteomics-resolved-floor-") as directory:
        temporary = Path(directory) / path.name
        yield temporary
        file_relations._publish(temporary, path)


def _write_csv_atomic(table: pd.DataFrame, path: Path) -> None:
    with _staged_replacement(path) as temporary:
        table.to_csv(temporary, index=False)


def _save_figure_atomic(
    figure: Figure,
    path: Path,
    *,
    dpi: int,
    bbox_inches: str | None = None,
    pad_inches: float | None = None,
) -> None:
    with _staged_replacement(path) as temporary:
        figure.savefig(
            temporary,
            format=path.suffix.lstrip("."),
            dpi=dpi,
            bbox_inches=bbox_inches,
            pad_inches=pad_inches,
        )


def _validate_provenance_declarations(path: Path, provenance: dict) -> None:
    if provenance.get("schema") != PROVENANCE_SCHEMA:
        raise ValueError(f"unsupported resolved-floor provenance schema in {path}")
    if provenance.get("producer_digest") != _producer_digest():
        raise ValueError(f"{path}: producer code changed")
    parameters = provenance.get("parameters")
    if not isinstance(parameters, dict):
        raise TypeError(f"{path}: floor/tag parameters must be an object")
    if not isinstance(parameters.get("floor"), int) or parameters["floor"] < 0:
        raise ValueError(f"{path}: invalid resolved-position floor")
    tag_names = ("tag", "decoy_tag")
    if not all(isinstance(parameters.get(name), str) and parameters[name] for name in tag_names):
        raise ValueError(f"{path}: invalid bag-arm tags")
    outputs = provenance.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != set(OUTPUT_NAMES):
        raise ValueError(f"{path}: incomplete resolved-floor output family")
    malformed = any(not isinstance(identity, dict) or set(identity) != IDENTITY_FIELDS for identity in outputs.values())
    if malformed:
        raise ValueError(f"{path}: malformed resolved-floor output identity")


def validate_resolved_floor_provenance(output_root: Path) -> dict:
    """Validate retained evidence against its producer, nested inputs, and complete outputs."""
    path = output_root / "summary" / PROVENANCE_NAME
    if not path.is_file():
        raise FileNotFoundError(f"missing resolved-floor provenance: {path}; rerun resolved-floor-evidence")
    provenance = json.loads(path.read_text())
    if not isinstance(provenance, dict):
        raise TypeError(f"{path}: provenance root must be an object")
    _validate_provenance_declarations(path, provenance)
    for identity in _frozen_file_identities(provenance):
        _validate_file_identity(identity, "resolved-floor provenance")
    current_pattern_source = _pattern_source_provenance(output_root)
    if provenance.get("pattern_source") != current_pattern_source:
        raise ValueError(f"{path}: stale no-floor pattern source")
    parameters = provenance["parameters"]
    current_arms = {
        "target": _bag_completion_graph(output_root, parameters["tag"]),
        "decoy": _bag_completion_graph(output_root, parameters["decoy_tag"]),
    }
    if provenance.get("bag_arms") != current_arms:
        raise ValueError(f"{path}: stale or mixed bag-arm completion graph")
    return provenance


def _load_pattern_table(path: Path) -> pd.DataFrame:
    """Load the already-validated no-floor pattern population."""
    table = pd.read_csv(path)
    required = {
        "pattern",
        "normalized_peptides",
        "normalized_peptide_count",
        "resolved_position_count",
        "run_occurrence_count",
        "bag_count",
        "bag_location_categories",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if table["pattern"].duplicated().any():
        raise ValueError(f"{path}: pattern rows must be unique")
    return table


def _evidence_table(
    patterns: pd.DataFrame,
    target: set[str],
    decoy: set[str],
    report_through: int = 0,
) -> pd.DataFrame:
    """Count distinct offered and hit patterns in every resolved-position bin."""
    pattern = patterns["pattern"].astype(str)
    offered = set(pattern)
    unknown_target = target - offered
    unknown_decoy = decoy - offered
    if unknown_target or unknown_decoy:
        raise ValueError(
            "catalogue hit outputs contain patterns absent from the no-floor manifest: "
            f"target={sorted(unknown_target)[:3]}, decoy={sorted(unknown_decoy)[:3]}"
        )
    maximum_observed = int(patterns["resolved_position_count"].max()) if len(patterns) else 0
    bins = pd.RangeIndex(max(maximum_observed, report_through) + 1)
    # Every count below is over distinct patterns, so a pattern repeated inside its bin must
    # not inflate that bin: one row per (bin, pattern) pair, then one sum per bin.
    distinct = pd.DataFrame(
        {
            "resolved_position_count": patterns["resolved_position_count"].astype(int),
            "pattern": pattern,
        }
    ).drop_duplicates()
    distinct["offered_patterns"] = 1
    distinct["real_catalogue_hit_patterns"] = distinct["pattern"].isin(target).astype(int)
    distinct["shuffled_catalogue_hit_patterns"] = distinct["pattern"].isin(decoy).astype(int)
    counts = (
        distinct.drop(columns="pattern").groupby("resolved_position_count", sort=True).sum().reindex(bins, fill_value=0)
    )
    denominator = counts["offered_patterns"]
    real_hits = counts["real_catalogue_hit_patterns"]
    shuffled_hits = counts["shuffled_catalogue_hit_patterns"]
    return pd.DataFrame(
        {
            "resolved_position_count": bins,
            "offered_patterns": denominator.to_numpy(),
            "real_catalogue_hit_patterns": real_hits.to_numpy(),
            "real_catalogue_hit_rate": (real_hits / denominator).where(denominator.gt(0)).to_numpy(),
            "shuffled_catalogue_hit_patterns": shuffled_hits.to_numpy(),
            "shuffled_catalogue_hit_rate": (shuffled_hits / denominator).where(denominator.gt(0)).to_numpy(),
            "descriptive_decoy_to_target_ratio": (shuffled_hits / real_hits).where(real_hits.gt(0)).to_numpy(),
            "denominator": "distinct patterns",
        }
    )


def _threshold_table(evidence: pd.DataFrame) -> pd.DataFrame:
    """Aggregate each row over patterns at or above the candidate minimum."""
    counts = evidence[
        [
            "offered_patterns",
            "real_catalogue_hit_patterns",
            "shuffled_catalogue_hit_patterns",
        ]
    ]
    cumulative = counts.iloc[::-1].cumsum().iloc[::-1]
    offered = cumulative["offered_patterns"]
    real_hits = cumulative["real_catalogue_hit_patterns"]
    shuffled_hits = cumulative["shuffled_catalogue_hit_patterns"]
    return pd.DataFrame(
        {
            "minimum_resolved_positions": evidence["resolved_position_count"],
            **{column: cumulative[column].to_numpy() for column in cumulative},
            "real_catalogue_hit_rate": (real_hits / offered).where(offered.gt(0)).to_numpy(),
            "shuffled_catalogue_hit_rate": (shuffled_hits / offered).where(offered.gt(0)).to_numpy(),
            "descriptive_decoy_to_target_ratio": (shuffled_hits / real_hits).where(real_hits.gt(0)).to_numpy(),
            "denominator": "distinct patterns at or above the minimum",
        }
    )


def _bag_position_table(patterns: pd.DataFrame) -> pd.DataFrame:
    """Count bag occurrences; a pattern can contribute more than one observation."""
    counts = dict.fromkeys(BAG_LOCATIONS, 0)
    for row in patterns.itertuples(index=False):
        locations = json.loads(row.bag_location_categories)
        if len(locations) != int(row.bag_count):
            raise ValueError(f"bag_count disagrees with bag_location_categories for {row.pattern}")
        for location in locations:
            if location not in counts:
                raise ValueError(f"unknown bag location {location!r} for {row.pattern}")
            counts[location] += 1
    total = sum(counts.values())
    return pd.DataFrame(
        {
            "location": BAG_LOCATIONS,
            "bag_occurrences": [counts[location] for location in BAG_LOCATIONS],
            "share": [counts[location] / total if total else float("nan") for location in BAG_LOCATIONS],
            "denominator_bag_occurrences": total,
            "counting_unit": ("ambiguity bag occurrences across distinct offered patterns"),
            "note": "one peptide can contribute multiple bags",
        }
    )


def _draw_floor_panel(table: pd.DataFrame, floor: int, path: Path) -> None:
    """Draw cumulative distinct-pattern hit rates for each candidate minimum."""
    changes = table["offered_patterns"].ne(table["offered_patterns"].shift(-1, fill_value=0))
    minimum_observed = int(table.loc[changes, "minimum_resolved_positions"].iloc[0])
    drawn = table.loc[table["minimum_resolved_positions"].between(minimum_observed, floor + 6)]
    x = drawn["minimum_resolved_positions"].to_numpy(dtype=float)
    target_rate = 100.0 * drawn["real_catalogue_hit_rate"].to_numpy()
    decoy_rate = 100.0 * drawn["shuffled_catalogue_hit_rate"].to_numpy()
    figure, axis = plt.subplots(figsize=(6.5, 3.6))
    axis.plot(x, target_rate, color=REAL_CATALOGUE, marker="o", label="Real catalogue")
    axis.plot(x, decoy_rate, color=SHUFFLED_CATALOGUE, marker="o", label="Shuffled catalogue")
    selected = drawn.loc[drawn["minimum_resolved_positions"].eq(floor)]
    if len(selected) != 1:
        raise ValueError(f"operating point {floor} is absent from the no-floor evidence")
    row = selected.iloc[0]
    axis.axvline(floor, color="#222222", linewidth=1, linestyle="--")
    axis.text(
        floor + 0.2,
        max(target_rate.max(), decoy_rate.max()) * 0.92,
        (
            f"current minimum {floor}\n"
            f"real {row['real_catalogue_hit_rate']:.2%}\n"
            f"shuffled {row['shuffled_catalogue_hit_rate']:.3%}\n"
            f"n={int(row['offered_patterns']):,}"
        ),
        ha="left",
        va="top",
        fontsize=BODY_PT,
    )
    axis.set_xlabel("Minimum spectrum-resolved positions")
    axis.set_ylabel("Hit patterns / offered patterns (%)")
    axis.set_title("No-floor residual bag-pattern search")
    axis.set_xticks(x)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    _save_figure_atomic(figure, path, dpi=300)
    plt.close(figure)


def _draw_bag_panel(table: pd.DataFrame, path: Path) -> None:
    """Draw shares over bag occurrences, including zero-count location categories."""
    figure, axis = plt.subplots(figsize=(4.6, 3.4))
    shares = 100.0 * table["share"].fillna(0).to_numpy()
    bars = axis.bar(
        BAG_LABELS,
        shares,
        color=[OPERATING_POINT, "#72b7b2", "#f2cf5b", OTHER_BIN],
    )
    for bar, count in zip(bars, table["bag_occurrences"], strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=BODY_PT,
        )
    axis.set_ylabel("Share of ambiguity bags (%)")
    axis.set_title("Ambiguity-bag positions\nOne peptide can contribute multiple bags")
    axis.tick_params(axis="x", rotation=20)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    _save_figure_atomic(figure, path, dpi=300)
    plt.close(figure)


def _draw_legend(summary: Path) -> None:
    """Export the floor-panel key as a standalone vector and raster family."""
    handles = [
        Line2D([], [], color=REAL_CATALOGUE, marker="o", label="Real catalogue"),
        Line2D([], [], color=SHUFFLED_CATALOGUE, marker="o", label="Shuffled catalogue"),
    ]
    figure = plt.figure(figsize=(4.6, 0.45))
    figure.legend(handles=handles, loc="center", frameon=False, ncol=len(handles), fontsize=BODY_PT)
    for name in LEGEND_OUTPUT_NAMES:
        _save_figure_atomic(figure, summary / name, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


@app.command()
def main(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    floor: int = 9,
    tag: str = "bag",
    decoy_tag: str = "bag_decoy",
) -> None:
    """Write and atomically provenance-bind descriptive tables, panels, and legend."""
    if floor < 0:
        raise ValueError("floor must be non-negative")
    if not tag or not decoy_tag or tag == decoy_tag:
        raise ValueError("target and decoy tags must be non-empty and distinct")
    summary = output_root / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    provenance_path = summary / PROVENANCE_NAME
    provenance_path.unlink(missing_ok=True)

    pattern_source = _pattern_source_provenance(output_root)
    patterns = _load_pattern_table(Path(str(pattern_source["table_identity"]["path"])))
    target = _bag_pattern_genomes(output_root, tag)
    decoy = _bag_pattern_genomes(output_root, decoy_tag)
    if target.attrs["input_pattern_digest"] != decoy.attrs["input_pattern_digest"]:
        raise ValueError("target and decoy arms consumed different no-floor pattern digests")
    bag_arms = {
        "target": _bag_completion_graph_from_validated(output_root, tag),
        "decoy": _bag_completion_graph_from_validated(output_root, decoy_tag),
    }

    evidence = _evidence_table(
        patterns,
        set(target["pattern"]),
        set(decoy["pattern"]),
        report_through=floor,
    )
    bag_positions = _bag_position_table(patterns)
    thresholds = _threshold_table(evidence)
    _write_csv_atomic(evidence, summary / TABLE_OUTPUT_NAMES[0])
    _write_csv_atomic(thresholds, summary / TABLE_OUTPUT_NAMES[1])
    _write_csv_atomic(bag_positions, summary / TABLE_OUTPUT_NAMES[2])
    with mpl.rc_context(EXPERIMENT_RCPARAMS):
        _draw_floor_panel(thresholds, floor, summary / FIGURE_OUTPUT_NAMES[0])
        _draw_bag_panel(bag_positions, summary / FIGURE_OUTPUT_NAMES[1])
        _draw_legend(summary)

    if pattern_source != _pattern_source_provenance(output_root):
        raise ValueError("no-floor pattern source changed while resolved-floor evidence was generated")
    current_arms = {
        "target": _bag_completion_graph(output_root, tag),
        "decoy": _bag_completion_graph(output_root, decoy_tag),
    }
    if bag_arms != current_arms:
        raise ValueError("bag-arm completions changed while resolved-floor evidence was generated")
    provenance = {
        "schema": PROVENANCE_SCHEMA,
        "producer_digest": _producer_digest(),
        "pattern_source": pattern_source,
        "bag_arms": bag_arms,
        "parameters": {"floor": floor, "tag": tag, "decoy_tag": decoy_tag},
        "outputs": {name: _file_identity(summary / name) for name in OUTPUT_NAMES},
    }
    _write_json_atomic(provenance_path, provenance)
    for name in (*OUTPUT_NAMES, PROVENANCE_NAME):
        logger.info(f"Wrote {summary / name}")


if __name__ == "__main__":
    app()
