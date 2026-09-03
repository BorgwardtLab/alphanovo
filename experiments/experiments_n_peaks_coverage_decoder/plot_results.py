from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from pyprojroot import here

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, label_axes, save_figure

STATIC_FORMATS = ("pdf", "png")
SETTING_OPACITIES = (1.0, 0.76, 0.54, 0.38)
METRIC_LABELS = {
    "pep_recall": "Peptide recall",
    "test_acc": "Accuracy",
    "test_editdist": "Edit distance",
    "test_f1": "F1 score",
    "test_jaccard": "Jaccard index",
    "test_jaccardcount": "Jaccard count",
    "test_pep_acc": "Peptide accuracy",
    "test_precision": "Precision",
    "test_recall": "Recall",
}


def _model_label(model: str) -> str:
    if model == "ours":
        return "AlphaNovo"
    if model == "default_casanovo":
        return "Casanovo"
    return model


def _setting_label(row: pd.Series) -> str:
    peaks = f"{float(row['n_peaks']):g}"
    coverage = f"{float(row['coverage']) * 100:g}%"
    return f"{row['display_model']} · {peaks} · {coverage}"


def _metric_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric.replace("_", " ").capitalize())


def _save_static_bundle(fig: plt.Figure, stem: str, output_dir: Path) -> None:
    for extension in STATIC_FORMATS:
        save_figure(fig, f"{stem}.{extension}", str(output_dir), dpi=300)


def load_default_casanovo_results() -> pd.DataFrame:
    return pd.read_csv(
        here() / "logs" / "nine_species_results" / "encoder_decoder" / "default_metrics_casanovo_results.csv",
        index_col=0,
    )


def load_results_table(results_path: Path, default_results: pd.DataFrame | None = None) -> pd.DataFrame:
    """Assemble AlphaNovo peak-coverage runs and the Casanovo baseline.

    Parameters
    ----------
    results_path : Path
        Directory containing ``encoder_decoder_<peaks>_<coverage>.csv`` runs.
    default_results : pd.DataFrame, optional
        Casanovo baseline table. When omitted, load the historical default
        results path.

    Returns
    -------
    pd.DataFrame
        Long-form plotting table with one row per species, setting, and metric.

    Raises
    ------
    ValueError
        If no AlphaNovo run files are present or the baseline lacks species.
    """
    frames = []
    for file in sorted(results_path.glob("encoder_decoder_*.csv")):
        parts = file.stem.split("_", maxsplit=3)
        if len(parts) != 4:
            raise ValueError(f"Cannot parse peak-count and coverage from {file.name}")
        df = pd.read_csv(file)
        df["coverage"] = parts[3]
        df["n_peaks"] = parts[2]
        frames.append(df)
    if not frames:
        raise ValueError(f"No encoder-decoder result files found in {results_path}")

    results = pd.concat(frames, ignore_index=True)
    results = results.drop(columns=["timestamp", "test_loss_epoch", "Unnamed: 0"], errors="ignore")
    results["model"] = "ours"
    results = pd.melt(
        results,
        id_vars=["species", "coverage", "n_peaks", "model"],
        var_name="metric",
        value_name="value",
    )
    results["metric"] = results["metric"].str.replace("_epoch", "", regex=False)

    default = (load_default_casanovo_results() if default_results is None else default_results).copy()
    if "species" not in default:
        if default.index.name != "species":
            raise ValueError("Default Casanovo results must contain a species column or species index")
        default = default.reset_index()
    else:
        default = default.reset_index(drop=True)
    default["species"] = default["species"].str.replace("-", "_", regex=False)
    common_species = set(default["species"])
    default["coverage"] = 0.0
    default["n_peaks"] = 150
    default["model"] = "default_casanovo"
    default = pd.melt(
        default,
        id_vars=["species", "coverage", "n_peaks", "model"],
        var_name="metric",
        value_name="value",
    )
    default["metric"] = default["metric"].str.replace("_epoch", "", regex=False)
    return pd.concat([results, default], ignore_index=True).loc[lambda frame: frame["species"].isin(common_species)]


def make_plot(dfs: pd.DataFrame, output_dir: Path | None = None) -> None:
    """Plot peak-count and coverage results for each metric.

    Parameters
    ----------
    dfs : pd.DataFrame
        Long-form results with species, coverage, peak count, model, metric,
        and value columns.
    output_dir : Path, optional
        Destination directory. Defaults to the experiment's existing figure
        directory under ``logs/nine_species_results``.
    """
    output_dir = output_dir or here() / "logs" / "nine_species_results" / "figures"
    plot_data = dfs.copy()
    plot_data["display_model"] = plot_data["model"].map(_model_label)
    plot_data["species_label"] = plot_data["species"].str.replace("_", " ", regex=False)
    plot_data["settings"] = plot_data.apply(_setting_label, axis=1)
    settings_order = plot_data["settings"].drop_duplicates().tolist()
    settings_to_model = plot_data.set_index("settings")["display_model"].to_dict()
    opacity_by_setting = {}
    for _, model_settings in (
        plot_data[["display_model", "settings"]].drop_duplicates().groupby("display_model", sort=False)
    ):
        for index, setting in enumerate(model_settings["settings"]):
            opacity_by_setting[setting] = SETTING_OPACITIES[index]
    palette = {
        setting: (*BASELINE_COLORS[model][:3], opacity_by_setting[setting])
        for setting, model in settings_to_model.items()
    }

    for metric in sorted(plot_data["metric"].unique()):
        fig, axm = create_figure(figsize=("1", "0.75"))
        ax = axm.next()
        bars = sns.barplot(
            data=plot_data[plot_data["metric"] == metric],
            x="species_label",
            y="value",
            hue="settings",
            errorbar=None,
            palette=palette,
            hue_order=settings_order,
            saturation=1,
            width=0.8,
            ax=ax,
        )

        for container, _setting in zip(bars.containers, settings_order, strict=True):
            for patch in container.patches:
                patch.set_edgecolor("none")
                patch.set_linewidth(0)
                patch.set_linestyle("solid")
                patch.set_hatch(None)
            bars.bar_label(
                container,
                fmt="%.3f",
                padding=1,
                fontsize=plot_settings.font_sizes["small"],
                rotation=90,
                label_type="edge",
            )

        ax.tick_params(axis="x", labelrotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
            label.set_fontstyle("italic")
        ax.margins(y=0.15)
        _, ylim_top = ax.get_ylim()
        ax.set_ylim(bottom=0, top=ylim_top)
        metric_label = _metric_label(str(metric))
        label_axes(
            ax,
            xlabel="Species",
            ylabel=metric_label,
            title=f"{metric_label} by species",
        )

        ax.get_legend().remove()
        fig.legend(
            handles=[
                Patch(
                    facecolor=palette[setting],
                    edgecolor="none",
                    linewidth=0,
                    linestyle="solid",
                    label=setting,
                )
                for setting in settings_order
            ],
            loc="outside upper center",
            ncol=min(2, len(settings_order)),
            frameon=False,
            fontsize=plot_settings.legend["font_size"],
            title="Model · peaks · coverage",
            title_fontsize=plot_settings.legend["title_size"],
        )
        fig.canvas.draw()
        fig.set_layout_engine(None)
        _save_static_bundle(fig, f"nine_species_coverage_n_peaks_{metric}", output_dir)
        plt.close(fig)


def main() -> None:
    results_path = here() / "logs" / "nine_species_results" / "encoder_decoder"
    make_plot(load_results_table(results_path))


if __name__ == "__main__":
    main()
