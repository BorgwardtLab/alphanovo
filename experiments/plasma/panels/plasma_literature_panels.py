"""Render literature-grounded analyses for the paired plasma cohort.

The panels adapt analyses from Boutz et al. (doi:10.1021/ac4037679),
Schwenk et al. (doi:10.1021/acs.jproteome.7b00467), Zhang et al.
(doi:10.1021/acs.jproteome.9b00607), and Noble et al.
(doi:10.1038/s41467-024-49731-x). They read frozen outputs without
reclassifying peptides; every input path can be repointed after an upstream rerun.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, set_panel_title, stylize
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    CONFIRMED_COLOR,
    DARK_TRUNK_COLOR,
    DEFAULT_OUT_DIR,
    GRID_COLOR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    MUTED_TEXT_COLOR,
    TEXT_COLOR,
    TICK_LABEL_SIZE,
    TITLE_SIZE,
    VARIANT_COLOR,
    X_LABEL_SIZE,
    Y_LABEL_SIZE,
)
from experiments.plasma.panels.plasma_panel_data import DEFAULT_BCR_RESULTS_DIR, DEFAULT_DATA_ROOT, DONORS, N_DONORS
from experiments.plasma.panels.plasma_sample_panels import PREPARATIONS, _sample_peptide_sets

mpl.use("Agg")

app = typer.Typer(add_completion=False)

NULL_TYPES = ("decoy", "repertoire")
NULL_LABELS = {"decoy": "Peptide scramble", "repertoire": "Repertoire scramble"}
CONFIRMATION_FIELDS = ("confirmed", "confirmed_neat", "confirmed_spec")
CONFIRMATION_LABELS = {
    "confirmed": "Either preparation",
    "confirmed_neat": "Neat",
    "confirmed_spec": "SPEC",
}
CONFIRMATION_COLORS = {
    "confirmed": CONFIRMED_COLOR,
    "confirmed_neat": IG_PUBLIC_COLOR,
    "confirmed_spec": IG_PRIVATE_COLOR,
}
ORIGIN_STRATA = ("Reference CDS", "IG public", "IG private", "CDS variant", "Unassigned")
# The frozen cohort only pairs CDS with shared_reference and unassigned with none, so those
# pairs are named rather than accepting any sharing value: a future private-CDS row must fail
# instead of being folded silently into reference peptides. CDS_variant keeps both sharing
# values because the whole stratum is 13 public plus 2 private peptides, too few to draw apart.
ORIGIN_STRATUM_BY_SOURCE = {
    ("CDS", "shared_reference"): "Reference CDS",
    ("CDS_variant", "public"): "CDS variant",
    ("CDS_variant", "private"): "CDS variant",
    ("IG", "public"): "IG public",
    ("IG", "private"): "IG private",
    ("unassigned", "none"): "Unassigned",
}
ORIGIN_COLORS = {
    "Reference CDS": CANONICAL_COLOR,
    "IG public": IG_PUBLIC_COLOR,
    "IG private": IG_PRIVATE_COLOR,
    "CDS variant": VARIANT_COLOR,
    "Unassigned": DARK_TRUNK_COLOR,
}
ORIGIN_TICK_LABELS = ("Reference\nCDS", "IG\npublic", "IG\nprivate", "CDS\nvariant", "Unassigned")
PREPARATION_CLASSES = ("neat_only", "both", "spec_only")
PREPARATION_LABELS = {"neat_only": "Neat only", "both": "Both", "spec_only": "SPEC only"}
PREPARATION_COLORS = {"neat_only": DARK_TRUNK_COLOR, "both": IG_PUBLIC_COLOR, "spec_only": IG_PRIVATE_COLOR}
PANEL_FORMATS = ("pdf", "png", "svg", "html")
N_COVERAGE_POINTS = 100
N_BOOTSTRAPS = 10_000
N_RAREFACTION_PERMUTATIONS = 10_000
RANDOM_SEED = 20_260_817

FONT_SMALL = plot_settings.font_sizes["small"]
LINE_SMALL = plot_settings.linewidths["small"]
LINE_MEDIUM = plot_settings.linewidths["medium"]


@dataclass(frozen=True)
class ConfirmationCurve:
    """Donor-macro DIA confirmation rates over AlphaNovo score coverage."""

    coverage: np.ndarray
    rates: dict[str, np.ndarray]
    lower: np.ndarray
    upper: np.ndarray
    base_rate: float
    n_candidates: int


@dataclass(frozen=True)
class RarefactionCurve:
    """Origin-stratified peptide discovery over randomized donor order."""

    donors: np.ndarray
    median: dict[str, np.ndarray]
    lower: dict[str, np.ndarray]
    upper: dict[str, np.ndarray]
    terminal: dict[str, int]
    marginal_at_end: dict[str, float]
    n_permutations: int


def _require_columns(table: pd.DataFrame, columns: set[str], path: Path) -> None:
    missing = columns - set(table.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")


def _load_confirmation_candidates(data_root: Path) -> pd.DataFrame:
    """Load appended AlphaNovo candidates with paired-DIA confirmation labels."""
    columns = {
        "donor",
        "peptide",
        "prediction_score_max",
        "bagged",
        "appended_to_extended_fasta",
        *CONFIRMATION_FIELDS,
    }
    frames = []
    for donor in DONORS:
        path = data_root / donor / "peptide_confirmations.tsv"
        table = pd.read_csv(path, sep="\t")
        _require_columns(table, columns, path)
        if set(table["donor"]) != {donor}:
            raise ValueError(f"{path} contains donor labels other than {donor}")
        frames.append(table.loc[:, sorted(columns)])

    candidates = pd.concat(frames, ignore_index=True)
    for column in ("bagged", "appended_to_extended_fasta", *CONFIRMATION_FIELDS):
        if not pd.api.types.is_bool_dtype(candidates[column]):
            raise ValueError(f"confirmation field {column} must be boolean")
    if not candidates["confirmed"].equals(candidates["confirmed_neat"] | candidates["confirmed_spec"]):
        raise ValueError("confirmed must equal confirmed_neat OR confirmed_spec")
    candidates = candidates.loc[candidates["appended_to_extended_fasta"]].copy()
    if candidates.empty or candidates["donor"].nunique() != N_DONORS:
        raise ValueError(f"confirmation tables do not contain appended candidates for all {N_DONORS} donors")
    if candidates.duplicated(["donor", "peptide"]).any():
        raise ValueError("confirmation tables contain duplicate donor-peptide candidates")
    if not candidates["prediction_score_max"].between(0, 1).all():
        raise ValueError("prediction_score_max must lie in [0, 1]")
    return candidates


def _bootstrap_macro_curve(donor_rates: np.ndarray, n_bootstraps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap donors while bounding peak memory independently of draw count."""
    if n_bootstraps < 1:
        raise ValueError("n_bootstraps must be positive")
    rng = np.random.default_rng(seed)
    means = np.empty((n_bootstraps, donor_rates.shape[1]), dtype=float)
    chunk_size = 500
    for start in range(0, n_bootstraps, chunk_size):
        stop = min(start + chunk_size, n_bootstraps)
        donor_indices = rng.integers(0, donor_rates.shape[0], size=(stop - start, donor_rates.shape[0]))
        means[start:stop] = donor_rates[donor_indices].mean(axis=1)
    lower, upper = np.quantile(means, (0.025, 0.975), axis=0)
    return lower, upper


def _confirmation_curve(
    candidates: pd.DataFrame,
    *,
    n_bootstraps: int = N_BOOTSTRAPS,
    seed: int = RANDOM_SEED,
) -> ConfirmationCurve:
    """Rank candidates within donors; peptide order makes exact score ties deterministic."""
    coverage = np.linspace(0.01, 1.0, N_COVERAGE_POINTS)
    donor_rates = np.empty((N_DONORS, len(CONFIRMATION_FIELDS), len(coverage)), dtype=float)
    for donor_index, donor in enumerate(DONORS):
        block = candidates.loc[candidates["donor"] == donor].sort_values(
            ["prediction_score_max", "peptide"], ascending=[False, True], kind="stable"
        )
        if block.empty:
            raise ValueError(f"confirmation candidates are empty for {donor}")
        kept = np.ceil(coverage * len(block)).astype(int)
        indices = kept - 1
        for field_index, field in enumerate(CONFIRMATION_FIELDS):
            cumulative = block[field].to_numpy(dtype=np.int64).cumsum()
            donor_rates[donor_index, field_index] = cumulative[indices] / kept

    rates = {field: donor_rates[:, field_index].mean(axis=0) for field_index, field in enumerate(CONFIRMATION_FIELDS)}
    lower, upper = _bootstrap_macro_curve(donor_rates[:, 0], n_bootstraps, seed)
    return ConfirmationCurve(
        coverage=coverage,
        rates=rates,
        lower=lower,
        upper=upper,
        base_rate=float(donor_rates[:, 0, -1].mean()),
        n_candidates=len(candidates),
    )


def _draw_confirmation_curve(curve: ConfirmationCurve) -> Figure:
    """Draw independent DIA confirmation against AlphaNovo score coverage."""
    fig, axm = create_figure(figsize=("0.5", "0.25"))
    ax = axm.next()
    coverage_percent = 100 * curve.coverage
    ax.fill_between(
        coverage_percent,
        100 * curve.lower,
        100 * curve.upper,
        color=CONFIRMATION_COLORS["confirmed"],
        alpha=0.14,
        linewidth=0,
    )
    for field in CONFIRMATION_FIELDS:
        ax.plot(
            coverage_percent,
            100 * curve.rates[field],
            color=CONFIRMATION_COLORS[field],
            linewidth=LINE_MEDIUM if field == "confirmed" else LINE_SMALL,
            label=CONFIRMATION_LABELS[field],
        )
    ax.axhline(100 * curve.base_rate, color=CANONICAL_COLOR, linewidth=LINE_SMALL, linestyle=(0, (3, 2)))
    ax.text(
        2,
        100 * curve.base_rate - 1.2,
        f"all appended {100 * curve.base_rate:.1f}%",
        ha="left",
        va="top",
        fontsize=FONT_SMALL,
        color=MUTED_TEXT_COLOR,
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Appended candidates retained by score (%)", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Confirmed in paired DIA (%)", fontsize=Y_LABEL_SIZE)
    set_panel_title(fig, ax, "AlphaNovo confidence ranks DIA support", fontsize=TITLE_SIZE)
    ax.legend(
        frameon=False, fontsize=FONT_SMALL, loc="upper right", borderaxespad=0.2, handlelength=1.2, labelspacing=0.2
    )
    ax.grid(color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


def _load_origin_inputs(
    data_root: Path,
) -> tuple[dict[tuple[str, str], frozenset[str]], pd.DataFrame]:
    """Load accepted sample peptide sets and their one-to-one origin labels."""
    sample_sets = _sample_peptide_sets(data_root)
    path = data_root / "personal_origins" / "peptide_origins.tsv"
    origins = pd.read_csv(path, sep="\t", usecols=["peptide", "origin", "sharing"])
    if origins.empty or origins["peptide"].duplicated().any():
        raise ValueError(f"{path} must contain one unique row per accepted peptide")
    sources = list(zip(origins["origin"].astype(str), origins["sharing"].astype(str), strict=True))
    unsupported = sorted(set(sources) - set(ORIGIN_STRATUM_BY_SOURCE))
    if unsupported:
        raise ValueError(f"{path} contains unsupported origin/sharing pairs: {unsupported}")
    origins["stratum"] = [ORIGIN_STRATUM_BY_SOURCE[source] for source in sources]
    if set(origins["stratum"]) != set(ORIGIN_STRATA):
        raise ValueError(f"{path} does not contain all required origin strata")
    accepted = set().union(*sample_sets.values())
    if accepted != set(origins["peptide"]):
        raise ValueError(f"{path} peptide population does not equal the accepted DIA union")
    return sample_sets, origins


def _origin_rarefaction(
    sample_sets: dict[tuple[str, str], frozenset[str]],
    origins: pd.DataFrame,
    *,
    n_permutations: int = N_RAREFACTION_PERMUTATIONS,
    seed: int = RANDOM_SEED,
) -> RarefactionCurve:
    """Randomize donor order and count cumulative distinct peptides by origin."""
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    mask_by_peptide: dict[str, int] = {}
    for donor_index, donor in enumerate(DONORS):
        donor_peptides = set().union(*(sample_sets[(donor, preparation)] for preparation in PREPARATIONS))
        donor_bit = 1 << donor_index
        for peptide in donor_peptides:
            mask_by_peptide[peptide] = mask_by_peptide.get(peptide, 0) | donor_bit

    masks = {
        stratum: np.asarray(
            [mask_by_peptide[peptide] for peptide in origins.loc[origins["stratum"] == stratum, "peptide"]],
            dtype=np.uint32,
        )
        for stratum in ORIGIN_STRATA
    }
    if any(len(values) == 0 for values in masks.values()):
        raise ValueError("every origin stratum must contain at least one accepted peptide")

    rng = np.random.default_rng(seed)
    draws = np.empty((n_permutations, len(ORIGIN_STRATA), N_DONORS), dtype=np.int32)
    for draw in range(n_permutations):
        cumulative_mask = 0
        for donor_count, donor_index in enumerate(rng.permutation(N_DONORS)):
            cumulative_mask |= 1 << int(donor_index)
            for stratum_index, stratum in enumerate(ORIGIN_STRATA):
                draws[draw, stratum_index, donor_count] = np.count_nonzero(masks[stratum] & cumulative_mask)

    lower, median, upper = np.quantile(draws, (0.025, 0.5, 0.975), axis=0)
    return RarefactionCurve(
        donors=np.arange(1, N_DONORS + 1),
        median={stratum: median[index] for index, stratum in enumerate(ORIGIN_STRATA)},
        lower={stratum: lower[index] for index, stratum in enumerate(ORIGIN_STRATA)},
        upper={stratum: upper[index] for index, stratum in enumerate(ORIGIN_STRATA)},
        terminal={stratum: len(masks[stratum]) for stratum in ORIGIN_STRATA},
        marginal_at_end={
            stratum: float(np.median(draws[:, index, -1] - draws[:, index, -2]))
            for index, stratum in enumerate(ORIGIN_STRATA)
        },
        n_permutations=n_permutations,
    )


def _draw_origin_rarefaction(curve: RarefactionCurve) -> Figure:
    """Draw cumulative peptide discovery over randomized donor order."""
    fig, axm = create_figure(figsize=("0.5", "0.33"))
    ax = axm.next()
    for stratum in ORIGIN_STRATA:
        color = ORIGIN_COLORS[stratum]
        ax.fill_between(curve.donors, curve.lower[stratum], curve.upper[stratum], color=color, alpha=0.11, linewidth=0)
        ax.plot(
            curve.donors,
            curve.median[stratum],
            color=color,
            linewidth=LINE_MEDIUM,
            label=f"{stratum} ({curve.terminal[stratum]:,})",
        )
    ax.set_yscale("log")
    ax.set_xlim(1, N_DONORS)
    ax.set_xticks((1, 6, 12, 18))
    ax.set_xlabel("Donors accumulated in random order", fontsize=X_LABEL_SIZE)
    ax.set_ylabel("Cumulative distinct peptides", fontsize=Y_LABEL_SIZE)
    set_panel_title(fig, ax, "Peptide discovery by molecular origin", pad_pt=28, fontsize=TITLE_SIZE)
    ax.legend(
        frameon=False,
        fontsize=FONT_SMALL,
        ncols=3,
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        borderaxespad=0,
        handlelength=1.2,
        labelspacing=0.2,
        columnspacing=0.8,
    )
    ax.grid(color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


def _preparation_complementarity(
    sample_sets: dict[tuple[str, str], frozenset[str]],
    origins: pd.DataFrame,
) -> pd.DataFrame:
    """Compute donor-macro Neat/SPEC overlap fractions for every origin."""
    peptides_by_stratum = {
        stratum: set(origins.loc[origins["stratum"] == stratum, "peptide"]) for stratum in ORIGIN_STRATA
    }
    rows = []
    for donor in DONORS:
        neat = set(sample_sets[(donor, "Neat")])
        spec = set(sample_sets[(donor, "SPEC")])
        for stratum in ORIGIN_STRATA:
            neat_stratum = neat & peptides_by_stratum[stratum]
            spec_stratum = spec & peptides_by_stratum[stratum]
            union = neat_stratum | spec_stratum
            if not union:
                raise ValueError(f"{donor} has no accepted {stratum} peptide in either preparation")
            rows.append(
                {
                    "donor": donor,
                    "stratum": stratum,
                    "neat_only": len(neat_stratum - spec_stratum),
                    "both": len(neat_stratum & spec_stratum),
                    "spec_only": len(spec_stratum - neat_stratum),
                    "union": len(union),
                }
            )
    table = pd.DataFrame(rows)
    for category in PREPARATION_CLASSES:
        table[f"{category}_fraction"] = table[category] / table["union"]
    return table


def _draw_preparation_complementarity(table: pd.DataFrame) -> Figure:
    """Draw mean within-donor Neat/SPEC overlap by peptide origin."""
    summary = table.groupby("stratum", observed=True).agg(
        donor_pairs=("union", "sum"),
        **{category: (f"{category}_fraction", "mean") for category in PREPARATION_CLASSES},
    )
    summary = summary.reindex(ORIGIN_STRATA)
    if summary.isna().any().any():
        raise ValueError("preparation complementarity is missing an origin stratum")

    fig, axm = create_figure(figsize=("0.5", "0.33"))
    ax = axm.next()
    x = np.arange(len(ORIGIN_STRATA))
    bottom = np.zeros(len(ORIGIN_STRATA), dtype=float)
    for category in PREPARATION_CLASSES:
        values = 100 * summary[category].to_numpy(dtype=float)
        ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.72,
            color=PREPARATION_COLORS[category],
            linewidth=0,
            label=PREPARATION_LABELS[category],
        )
        for x_position, value, base in zip(x, values, bottom, strict=True):
            if value >= 8:
                ax.text(
                    x_position,
                    base + value / 2,
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=FONT_SMALL,
                    color="white" if category != "both" else TEXT_COLOR,
                )
        bottom += values
    for x_position, count in zip(x, summary["donor_pairs"], strict=True):
        ax.text(
            x_position,
            101.5,
            f"n={int(count):,}",
            ha="center",
            va="bottom",
            fontsize=FONT_SMALL,
            color=MUTED_TEXT_COLOR,
        )

    ax.set_xticks(x, ORIGIN_TICK_LABELS)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Mean within-donor union (%)", fontsize=Y_LABEL_SIZE)
    ax.yaxis.set_major_formatter(PercentFormatter())
    set_panel_title(fig, ax, "Neat/SPEC complementarity by origin", pad_pt=18, fontsize=TITLE_SIZE)
    ax.legend(
        frameon=False,
        fontsize=FONT_SMALL,
        ncols=3,
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        borderaxespad=0,
        handlelength=1.2,
        columnspacing=0.8,
    )
    ax.grid(axis="y", color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


def _validate_null_block(
    null_type: str,
    draws: pd.DataFrame,
    summary_row: pd.Series,
    draws_path: Path,
    summary_path: Path,
) -> None:
    """Verify one stored null summary against its individual draws."""
    n_shuffles_value = float(summary_row["n_shuffles"])
    observed_value = float(summary_row["observed"])
    if (
        not np.isfinite([n_shuffles_value, observed_value]).all()
        or not n_shuffles_value.is_integer()
        or not observed_value.is_integer()
        or n_shuffles_value < 1
        or observed_value < 1
    ):
        raise ValueError(f"{summary_path} contains invalid null dimensions")

    n_shuffles = int(n_shuffles_value)
    observed = int(observed_value)
    block = draws.loc[draws["null_type"] == null_type]
    draw_ids = pd.to_numeric(block["draw"], errors="coerce").to_numpy(dtype=float)
    counts = pd.to_numeric(block["count"], errors="coerce").to_numpy(dtype=float)
    if (
        len(block) != n_shuffles
        or not np.isfinite(draw_ids).all()
        or not np.equal(draw_ids, np.floor(draw_ids)).all()
        or not np.array_equal(np.sort(draw_ids.astype(int)), np.arange(n_shuffles))
    ):
        raise ValueError(f"{draws_path} must contain draws 0 through {n_shuffles - 1} once for {null_type}")
    if not np.isfinite(counts).all() or not np.equal(counts, np.floor(counts)).all() or (counts < 0).any():
        raise ValueError(f"{draws_path} contains invalid counts for {null_type}")

    expected = {
        "null_mean": (float(counts.mean()), 0.005),
        "null_sd": (float(counts.std(ddof=1)) if n_shuffles > 1 else 0.0, 0.005),
        "null_min": (float(counts.min()), 0),
        "null_max": (float(counts.max()), 0),
        "empirical_fdr": (float(counts.mean()) / observed, 0.00005),
        "p_value": ((int((counts >= observed).sum()) + 1) / (n_shuffles + 1), 0.00005),
    }
    for field, (expected_value, tolerance) in expected.items():
        value = float(summary_row[field])
        if not np.isfinite(value) or not np.isclose(value, expected_value, rtol=0, atol=tolerance):
            raise ValueError(f"{summary_path} {field} does not match {draws_path} for {null_type}")


def _load_null_models(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the two full-candidate empirical BCR null distributions."""
    null_dir = results_dir / "13_matching_null_len9"
    draws_path = null_dir / "null_draws.tsv"
    summary_path = null_dir / "null_summary.tsv"
    draws = pd.read_csv(draws_path, sep="\t")
    summary = pd.read_csv(summary_path, sep="\t")
    _require_columns(draws, {"null_type", "draw", "count"}, draws_path)
    _require_columns(
        summary,
        {
            "null_type",
            "n_shuffles",
            "observed",
            "null_mean",
            "null_sd",
            "null_min",
            "null_max",
            "empirical_fdr",
            "p_value",
        },
        summary_path,
    )

    if (
        len(summary) != len(NULL_TYPES)
        or summary["null_type"].duplicated().any()
        or set(summary["null_type"]) != set(NULL_TYPES)
        or set(draws["null_type"]) != set(NULL_TYPES)
    ):
        raise ValueError(f"null outputs must contain exactly one row and one or more draws for each of {NULL_TYPES}")
    observed_values = pd.to_numeric(summary["observed"], errors="coerce").to_numpy(dtype=float)
    if (
        not np.isfinite(observed_values).all()
        or not np.equal(observed_values, np.floor(observed_values)).all()
        or len(np.unique(observed_values)) != 1
        or observed_values[0] <= 0
    ):
        raise ValueError(f"{summary_path} must define one positive integral observed count")
    for null_type in NULL_TYPES:
        row = summary.loc[summary["null_type"] == null_type].iloc[0]
        _validate_null_block(null_type, draws, row, draws_path, summary_path)

    summary = summary.set_index("null_type").loc[list(NULL_TYPES)].reset_index()
    draws = draws.assign(null_type=pd.Categorical(draws["null_type"], NULL_TYPES, ordered=True)).sort_values(
        ["null_type", "draw"], ignore_index=True
    )
    return draws, summary


def _draw_null_models(draws: pd.DataFrame, summary: pd.DataFrame) -> Figure:
    """Contrast peptide- and repertoire-scramble specificity nulls."""
    fig, axm = create_figure(figsize=("0.5", "0.25"))
    ax = axm.next()
    colors = {"decoy": CANONICAL_COLOR, "repertoire": IG_PUBLIC_COLOR}

    for y_position, null_type in enumerate(NULL_TYPES):
        values = draws.loc[draws["null_type"] == null_type, "count"].to_numpy(dtype=float)
        offsets = 0.14 * np.sin(np.arange(len(values), dtype=float) * 2.399963)
        ax.scatter(
            values,
            y_position + offsets,
            s=plot_settings.marker_sizes["small"],
            color=colors[null_type],
            alpha=0.55,
            linewidths=0,
            rasterized=False,
            zorder=2,
        )
        row = summary.loc[summary["null_type"] == null_type].iloc[0]
        ax.scatter(
            [float(row["null_mean"])],
            [y_position],
            s=plot_settings.marker_sizes["large"],
            color=TEXT_COLOR,
            edgecolors="white",
            linewidths=LINE_SMALL,
            zorder=3,
        )
        ax.text(
            0.50,
            y_position - 0.25,
            f"mean {float(row['null_mean']):.2g} · FDR {100 * float(row['empirical_fdr']):.1f}%",
            transform=ax.get_yaxis_transform(),
            fontsize=FONT_SMALL,
            color=MUTED_TEXT_COLOR,
            va="center",
        )

    observed = int(summary["observed"].iloc[0])
    ax.axvline(observed, color=IG_PRIVATE_COLOR, linewidth=LINE_MEDIUM, zorder=1)
    ax.text(
        observed - 4,
        -0.43,
        f"observed {observed:,}",
        ha="right",
        va="bottom",
        fontsize=FONT_SMALL,
        color=IG_PRIVATE_COLOR,
    )
    ax.set_yticks(range(len(NULL_TYPES)), [NULL_LABELS[null_type] for null_type in NULL_TYPES])
    ax.set_ylim(len(NULL_TYPES) - 0.5, -0.5)
    ax.set_xlim(-0.035 * observed, observed * 1.06)
    ax.set_xlabel("Donor-specific pairs under the null", fontsize=X_LABEL_SIZE)
    set_panel_title(fig, ax, "Null model changes estimated specificity", fontsize=TITLE_SIZE)
    ax.grid(axis="x", color=GRID_COLOR)
    stylize(ax)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    return fig


@app.command()
def run(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Finalized paired plasma cohort directory."),
    results_dir: Path = typer.Option(DEFAULT_BCR_RESULTS_DIR, help="Canonical DIA-confirmed BCR result directory."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Standalone panel output directory."),
    n_bootstraps: int = typer.Option(N_BOOTSTRAPS, min=1, help="Donor bootstrap draws for score calibration."),
    n_rarefaction_permutations: int = typer.Option(
        N_RAREFACTION_PERMUTATIONS,
        min=1,
        help="Random donor orders for origin rarefaction.",
    ),
) -> None:
    """Render four literature-grounded plasma analysis panels.

    Parameters
    ----------
    data_root : pathlib.Path
        Paired plasma cohort containing confirmation, DIA, and origin tables.
    results_dir : pathlib.Path
        Plasma BCR result directory containing empirical null tables.
    out_dir : pathlib.Path
        Destination for PDF, PNG, SVG, and self-contained HTML panels.
    n_bootstraps : int
        Donor bootstrap draws used for the confirmation confidence band.
    n_rarefaction_permutations : int
        Random donor orders used for rarefaction intervals.
    """
    candidates = _load_confirmation_candidates(data_root)
    confirmation = _confirmation_curve(candidates, n_bootstraps=n_bootstraps, seed=RANDOM_SEED)
    sample_sets, origins = _load_origin_inputs(data_root)
    rarefaction = _origin_rarefaction(
        sample_sets,
        origins,
        n_permutations=n_rarefaction_permutations,
        seed=RANDOM_SEED,
    )
    complementarity = _preparation_complementarity(sample_sets, origins)
    null_draws, null_summary = _load_null_models(results_dir)

    save_panel(
        _draw_confirmation_curve(confirmation),
        out_dir,
        "plasma_alphanovo_confirmation_curve",
        formats=PANEL_FORMATS,
    )
    save_panel(
        _draw_origin_rarefaction(rarefaction),
        out_dir,
        "plasma_origin_rarefaction",
        formats=PANEL_FORMATS,
    )
    save_panel(
        _draw_preparation_complementarity(complementarity),
        out_dir,
        "plasma_origin_prep_complementarity",
        formats=PANEL_FORMATS,
    )
    save_panel(
        _draw_null_models(null_draws, null_summary),
        out_dir,
        "plasma_bcr_null_model_comparison",
        formats=PANEL_FORMATS,
    )
    logger.info(
        "Calibration candidates {:,}; accepted origins {:,}; null observed {:,}",
        confirmation.n_candidates,
        len(origins),
        int(null_summary["observed"].iloc[0]),
    )
    logger.info(
        "Median eighteenth-donor addition: {}",
        "; ".join(f"{stratum} {rarefaction.marginal_at_end[stratum]:,.0f}" for stratum in ORIGIN_STRATA),
    )


if __name__ == "__main__":
    app()
