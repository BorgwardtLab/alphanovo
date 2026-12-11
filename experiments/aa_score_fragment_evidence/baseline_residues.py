"""Per-residue scores of other de novo models on the same spectra, labelled the same way as AlphaNovo's.

The benchmark suite keeps each model's native predictions, whose per-residue scores its formatted predictions drop.
The models ran on the original labelled inputs, so a native prediction names its spectrum by the spectrum's
position in the original input (``source_input_position``); the references carry that position and the formatted
predictions' ``input_entry_id``. The formatted predictions give the residue masses (``pred_masses``), with the
modifications of each residue, an N-terminal one on the first residue. Where a model scores an N-terminal
modification apart from the first residue, the two scores are multiplied, as Casanovo does itself.

Every model's first prediction is labelled against the same reference peptides with the head's residue matching
(``novor_matched_residues`` with the head's label tolerances); AlphaNovo's first candidates are labelled again in the
same way from their residue masses. Only spectra that every model predicts and that have a reference are kept.

Writes ``baseline_residues.parquet`` next to the residue table: one row per model and residue, with ``score``, the
model's probability that the residue is right (the head's ``aa_score`` and the decoder's token probability for
AlphaNovo).
"""

import ast
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.modification import MOD_MASS
from loguru import logger
from scipy.stats import mannwhitneyu

from alphanovo.model.confidence_head import ConfidenceHeadLabelConfig
from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import INK, MUTED
from alphanovo.utils.figures.figure import create_figure, stylize
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.metrics import novor_matched_residues
from alphanovo.utils.prediction_speclib_writer import SPECTRUM_IDENTITY
from experiments.aa_score_fragment_evidence.figure_helpers import FULL_WIDTH_IN, load_tables, reliability, save
from experiments.aa_score_fragment_evidence.residue_table import (
    DEFAULT_CONFIG,
    inference_config,
    load_config,
    spectra_output_dir,
    spectrum_paths,
    stored_positions,
)

# Native per-residue scores: file extension, column of the spectrum position, pattern that extracts it, column of
# the scores, whether the scores are natural-log probabilities, and whether they run C to N. AdaNovo and ModaNovo
# decode from the C-terminus and write their scores in decoding order, not in the N-to-C order of the peptide they
# write; ModaNovo's N-terminal modification score is last in decoding order. Both, built on Casanovo 4, average
# each residue's score with the peptide score before writing it.
NATIVE_FORMATS: dict[str, dict[str, Any]] = {
    "Casanovo": {"ext": "mztab", "id": "spectra_ref", "pattern": r"index=(\d+)$", "scores": "opt_global_aa_scores"},
    "AdaNovo": {
        "ext": "mztab",
        "id": "spectra_ref",
        "pattern": r"index=(\d+)$",
        "scores": "opt_ms_run[1]_aa_scores",
        "c_to_n": True,
    },
    "ModaNovo": {
        "ext": "mztab",
        "id": "opt_title",
        "pattern": r"^Index=(\d+),",
        "scores": "opt_ms_run[1]_aa_scores",
        "c_to_n": True,
    },
    "ContraNovo": {"ext": "csv", "id": "spectrum_id", "pattern": r"^Index=(\d+),", "scores": "aa_scores"},
    "InstaNovo": {"ext": "csv", "id": "scan_number", "pattern": r"^(\d+)$", "scores": "token_log_probs", "log": True},
}
CONFIDENT_SCORE = 0.99
CONFIDENT_SHARE = 0.4


def read_mztab(path: Path) -> pd.DataFrame:
    """PSM rows of an mzTab file."""
    header, rows = None, []
    with path.open() as stream:
        for line in stream:
            fields = line.rstrip("\n").split("\t")
            if fields[0] == "PSH":
                header = fields[1:]
            elif fields[0] == "PSM":
                rows.append(fields[1:])
    if header is None:
        raise ValueError(f"{path} has no PSH line.")
    return pd.DataFrame(rows, columns=header)


def parse_scores(value: str, *, log: bool) -> np.ndarray:
    """Per-residue scores of one native row: comma-separated probabilities or a list of log-probabilities."""
    if log:
        return np.exp(np.asarray(ast.literal_eval(value), dtype=float))
    return np.asarray([float(item) for item in value.split(",")], dtype=float)


def native_scores(path: Path, model: str) -> pd.DataFrame:
    """``source_input_position`` and the per-residue ``scores`` of every native prediction of ``model`` in ``path``."""
    spec = NATIVE_FORMATS[model]
    frame = read_mztab(path) if spec["ext"] == "mztab" else pd.read_csv(path, low_memory=False)
    frame = frame[frame[spec["scores"]].notna() & (frame[spec["scores"]].astype(str) != "null")]
    entry = frame[spec["id"]].astype(str).str.extract(spec["pattern"], expand=False)
    if entry.isna().any():
        raise ValueError(f"{path}: {int(entry.isna().sum())} identifiers do not match {spec['pattern']!r}.")
    scores = [parse_scores(str(value), log=spec.get("log", False)) for value in frame[spec["scores"]]]
    if spec.get("c_to_n", False):
        scores = [values[::-1] for values in scores]
    table = pd.DataFrame({"source_input_position": entry.astype(np.int64).to_numpy(), "scores": scores})
    if table["source_input_position"].duplicated().any():
        raise ValueError(f"{path}: several predictions for one spectrum.")
    return table


def align_scores(scores: np.ndarray, n_residues: int, *, n_terminal: bool) -> np.ndarray | None:
    """Scores of ``n_residues`` residues, None if they do not fit.

    A prediction with an N-terminal modification may carry one more score, the modification's, which is multiplied
    into the first residue's.
    """
    if len(scores) == n_residues:
        return scores
    if n_terminal and len(scores) == n_residues + 1:
        return np.concatenate(([scores[0] * scores[1]], scores[2:]))
    return None


def peptide_masses(sequence: str, mods: str, mod_sites: str) -> np.ndarray:
    """Residue masses of an alphabase peptide, with terminal modifications on the terminal residues."""
    masses = np.array([AA_ASCII_MASS[ord(residue)] for residue in sequence], dtype=float)
    if isinstance(mods, str) and mods:  # unmodified peptides have no mods, empty or missing
        for mod, site in zip(mods.split(";"), str(mod_sites).split(";"), strict=True):
            position = int(site)
            masses[0 if position == 0 else len(sequence) - 1 if position == -1 else position - 1] += MOD_MASS[mod]
    return masses


def label(
    predicted: np.ndarray, reference: np.ndarray, label_config: ConfidenceHeadLabelConfig
) -> tuple[np.ndarray, bool]:
    """Whether each predicted residue matches the reference, and whether the whole prediction does."""
    matched = novor_matched_residues(
        list(reference),
        list(predicted),
        label_config.cumulative_mass_tolerance_da,
        label_config.residue_mass_tolerance_da,
    )
    return matched, len(predicted) == len(reference) and bool(matched.all())


def residue_rows(
    model: str, predictions: pd.DataFrame, references: pd.Series, label_config: ConfidenceHeadLabelConfig
) -> pd.DataFrame:
    """One row per residue of ``predictions`` (``SPECTRUM_IDENTITY``, ``masses``, ``scores``) with its labels."""
    frames = []
    for identity, masses, scores in zip(
        predictions[SPECTRUM_IDENTITY].itertuples(index=False),
        predictions["masses"],
        predictions["scores"],
        strict=True,
    ):
        matched, correct = label(masses, references.loc[tuple(identity)], label_config)
        frames.append(
            pd.DataFrame(
                {
                    "model": model,
                    "source_file": identity[0],
                    "spec_idx": identity[1],
                    "residue_index": np.arange(1, len(masses) + 1),
                    "n_residues": len(masses),
                    "score": scores,
                    "residue_correct": matched,
                    "candidate_correct": correct,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def residue_auc(scores: np.ndarray, right: np.ndarray) -> float:
    """Probability that a right residue scores above a wrong one, ties counting half."""
    return float(mannwhitneyu(scores[right], scores[~right]).statistic / (right.sum() * (~right).sum()))


def orientation_auc(rows: pd.DataFrame) -> tuple[float, float]:
    """AUC of right against wrong residues with the scores as read and with every prediction's scores reversed."""
    reversed_scores = rows.groupby(["source_file", "spec_idx"])["score"].transform(
        lambda values: values[::-1].to_numpy()
    )
    right = rows["residue_correct"].to_numpy()
    return residue_auc(rows["score"].to_numpy(), right), residue_auc(reversed_scores.to_numpy(), right)


def check_orientation(table: pd.DataFrame) -> None:
    """Fail if reversing any model's scores separates its right from its wrong residues better than as read."""
    misordered = []
    for model, rows in table.groupby("model"):
        aligned, reversed_ = orientation_auc(rows)
        logger.info("{}: residue AUC {:.3f} as read, {:.3f} with scores reversed.", model, aligned, reversed_)
        if reversed_ > aligned:
            misordered.append(model)
    if misordered:
        raise ValueError(
            f"Reversed scores separate right from wrong residues better for {misordered}; check the order."
        )


def model_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per model: residue AUC; for wrong predictions with right and wrong residues, how often the lowest score
    falls on a wrong residue against the wrong share of their residues; and confident mistakes, as the error among
    and the share of wrong residues at or above ``CONFIDENT_SCORE``, and the error among the ``CONFIDENT_SHARE``
    most confident residues, which compares models whose scores saturate at different levels."""
    rows = []
    for model, residues in table.groupby("model", sort=False):
        right = residues["residue_correct"].to_numpy()
        scores = residues["score"].to_numpy()
        mixed = residues[~residues["candidate_correct"]]
        mixed = mixed[mixed.groupby(["spectra", *SPECTRUM_IDENTITY])["residue_correct"].transform("nunique") == 2]
        grouped = mixed.groupby(["spectra", *SPECTRUM_IDENTITY])
        lowest = mixed.loc[grouped["score"].idxmin(), "residue_correct"]
        confident = scores >= CONFIDENT_SCORE
        most_confident = np.argsort(-scores, kind="stable")[: int(CONFIDENT_SHARE * len(scores))]
        rows.append(
            {
                "model": model,
                "residues": len(residues),
                "auc": residue_auc(scores, right),
                "mixed_predictions": grouped.ngroups,
                "lowest_wrong": float((~lowest).mean()),
                "random_wrong": float(1 - grouped["residue_correct"].mean().mean()),
                "confident_share": float(confident.mean()),
                "confident_error": float((~right[confident]).mean()),
                "wrong_share_confident": float((confident & ~right).sum() / (~right).sum()),
                "most_confident_error": float((~right[most_confident]).mean()),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def model_style(model: str) -> dict[str, Any]:
    """Colour of a model's marks; AlphaNovo's decoder probability is AlphaNovo's colour, hatched or dashed."""
    if model == "AlphaNovo decoder":
        return {"color": BASELINE_COLORS["AlphaNovo"], "hatch": "////", "linestyle": "--", "label": "ANU"}
    label = "AN" if model == "AlphaNovo" else model
    return {"color": BASELINE_COLORS[model], "hatch": None, "linestyle": "-", "label": label}


def plot_baseline_residues(table: pd.DataFrame, figure_dir: Path) -> None:
    """Residue AUC, localisation of errors and calibration of every model's per-residue scores."""
    summary = model_summary(table)
    models = summary.index.tolist()
    fig, axes = create_figure(1, 3, figsize=(FULL_WIDTH_IN, 2.3))
    positions = np.arange(len(models))
    for ax, column, ylabel in (
        (axes[0, 0], "auc", "residue AUC, right against wrong"),
        (axes[0, 1], "lowest_wrong", "lowest score on a wrong residue"),
    ):
        for position, model in zip(positions, models, strict=True):
            style = model_style(model)
            ax.bar(
                position,
                summary.loc[model, column],
                color="white" if style["hatch"] else style["color"],
                edgecolor=style["color"],
                hatch=style["hatch"],
            )
        ax.set_xticks(positions, [model_style(model)["label"] for model in models], rotation=45, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.5 if column == "auc" else 0, 1)
        stylize(ax)
    axes[0, 1].scatter(
        positions, summary["random_wrong"], color=INK, marker="_", s=60, label="random residue", zorder=3
    )
    axes[0, 1].legend(frameon=False, fontsize=4.5)
    ax = axes[0, 2]
    curves = []
    for model, residues in table.groupby("model", sort=False):
        style = model_style(model)
        curve = reliability(residues["score"].to_numpy(), residues["residue_correct"].to_numpy())
        ax.plot(
            curve["score"], curve["observed"], color=style["color"], linestyle=style["linestyle"], label=style["label"]
        )
        curves.append(curve.assign(model=model))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.5)
    ax.set_xlabel("mean residue score")
    ax.set_ylabel("fraction of residues right")
    ax.legend(frameon=False, fontsize=4.5)
    stylize(ax)
    summary.to_csv(figure_dir / "baseline_residues.csv")
    pd.concat(curves).to_csv(figure_dir / "baseline_reliability.csv")
    logger.info(
        "Per-residue scores of {:,} common spectra:\n{}",
        table.groupby(["spectra", *SPECTRUM_IDENTITY]).ngroups,
        summary,
    )
    save(fig, figure_dir, "baseline_residues")


app = typer.Typer(add_completion=False)


@app.command()
def main(
    name: Annotated[str, typer.Argument(help="Spectra named in the configuration, with their residue table.")],
    config_path: Annotated[Path, typer.Option("--config", help="Experiment configuration.")] = DEFAULT_CONFIG,
) -> None:
    """Join the native per-residue scores of the configured models to the spectra NAME and label them."""
    config = load_config(config_path)
    output_dir = spectra_output_dir(config, name)
    configure_logging(output_dir / "baseline_residues.log")
    baselines = config["baselines"]
    label_config = ConfidenceHeadLabelConfig.from_mapping(
        inference_config(Path(config["checkpoint"]), config["decode_overrides"]).confidence_head.labels
    )
    input_file = config["spectra"][name]["references_input_file"]
    stem = Path(input_file).stem

    references = pd.read_parquet(config["references"])
    references = references[references["input_file"] == input_file]
    located = references.merge(
        stored_positions(spectrum_paths(config, name)),
        on=["source_file", "source_input_position"],
        validate="one_to_one",
        suffixes=("_reference", ""),
    )
    located["input_entry_id"] = located["input_entry_id"].astype(np.int64)
    reference_masses = pd.Series(
        [
            peptide_masses(sequence, mods, str(sites))
            for sequence, mods, sites in located[["sequence", "mods", "mod_sites"]].itertuples(index=False)
        ],
        index=pd.MultiIndex.from_frame(located[SPECTRUM_IDENTITY]),
    )

    frames = []
    for model in baselines["models"]:
        formatted = pd.read_parquet(baselines["formatted"].format(model=model, species=stem.lower(), stem=stem))
        formatted["input_entry_id"] = formatted["input_entry_id"].astype(np.int64)
        native = native_scores(
            Path(baselines["native"].format(model=model, stem=stem, ext=NATIVE_FORMATS[model]["ext"])), model
        )
        sites = formatted["prediction_mod_sites"].astype(str).str.split(";")
        formatted["n_terminal"] = sites.map(lambda values: "0" in values)
        joined = (
            formatted[["input_entry_id", "peptide", "pred_masses", "n_terminal"]]
            .merge(
                located[["input_entry_id", "source_input_position", *SPECTRUM_IDENTITY]],
                on="input_entry_id",
                validate="one_to_one",
            )
            .merge(native, on="source_input_position", validate="one_to_one")
        )
        joined["masses"] = joined["pred_masses"].map(np.asarray)
        extra = joined["scores"].map(len).to_numpy() - joined["masses"].map(len).to_numpy()
        joined["scores"] = [
            align_scores(scores, len(masses), n_terminal=n_terminal)
            for scores, masses, n_terminal in zip(joined["scores"], joined["masses"], joined["n_terminal"], strict=True)
        ]
        mismatched = joined["scores"].isna()
        logger.info(
            "{}: {:,} formatted, {:,} native, {:,} labelled; scores beyond the residue count: {}.",
            model,
            len(formatted),
            len(native),
            len(joined),
            pd.Series(extra).value_counts().to_dict(),
        )
        if mismatched.mean() > 0.01:
            examples = joined.loc[mismatched, ["peptide", "pred_masses"]].head(3).to_dict("records")
            raise ValueError(f"{model}: {mismatched.mean():.1%} of predictions have a score count off, e.g. {examples}")
        frames.append(residue_rows(model, joined[~mismatched], reference_masses, label_config))

    candidates = pd.read_parquet(
        output_dir / "candidates.parquet",
        columns=[*SPECTRUM_IDENTITY, "beam_rank", "sequence", "mods", "mod_sites"],
        filters=[("beam_rank", "==", 0)],
    )
    residues = load_tables(output_dir.parent, [name], all_candidates=False).sort_values(
        [*SPECTRUM_IDENTITY, "residue_index"]
    )
    alphanovo = candidates.assign(
        masses=[
            peptide_masses(sequence, mods, str(sites))
            for sequence, mods, sites in candidates[["sequence", "mods", "mod_sites"]].itertuples(index=False)
        ]
    )
    alphanovo = alphanovo[
        pd.MultiIndex.from_frame(alphanovo[SPECTRUM_IDENTITY]).isin(reference_masses.index)
    ].reset_index(drop=True)
    grouped = residues.groupby(SPECTRUM_IDENTITY, sort=False)
    for model, column in (("AlphaNovo", "aa_score"), ("AlphaNovo decoder", "decoder_probability")):
        scores = grouped[column].apply(lambda values: values.to_numpy())
        alphanovo["scores"] = scores.reindex(pd.MultiIndex.from_frame(alphanovo[SPECTRUM_IDENTITY])).to_numpy()
        frames.append(residue_rows(model, alphanovo, reference_masses, label_config))

    table = pd.concat(frames, ignore_index=True)
    spectra = table.groupby(SPECTRUM_IDENTITY)["model"].nunique()
    common = spectra.index[spectra == table["model"].nunique()]
    table = table[pd.MultiIndex.from_frame(table[SPECTRUM_IDENTITY]).isin(common)].reset_index(drop=True)
    check_orientation(table)
    logger.info("{:,} spectra common to {} models.", len(common), table["model"].nunique())
    table.to_parquet(output_dir / "baseline_residues.parquet", index=False)
    logger.info("Wrote {} ({:,} rows).", output_dir / "baseline_residues.parquet", len(table))


if __name__ == "__main__":
    app()
