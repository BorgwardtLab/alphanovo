"""Aggregate completed UHGP locus and observation evidence without counting loci as peptides."""

import hashlib
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer
from loguru import logger
from matplotlib.figure import Figure
from PIL import Image

from alphanovo.utils.figures.defaults import plot_settings
from experiments.metaproteomics_explorations.manuscript import manuscript_style
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(no_args_is_help=True)
MECHANISMS = ("local_substitution", "local_indel", "terminal_missing")
LABELS = {
    "local_substitution": "Local substitutions",
    "local_indel": "Insertion/deletion differences",
    "terminal_missing": "Terminal truncation/missing region",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _record(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _save(fig: plt.Figure, stem: Path) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    for artist in fig.get_children():
        if artist is fig.patch or not artist.get_visible():
            continue
        bounds = artist.get_tightbbox(renderer)
        if bounds is not None and (
            bounds.x0 < -0.5 or bounds.y0 < -0.5 or bounds.x1 > canvas.width + 0.5 or bounds.y1 > canvas.height + 0.5
        ):
            raise ValueError(f"Artwork overflows authored canvas: {stem}")
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=plot_settings.resolution["dpi"], bbox_inches=None, pad_inches=0)
    with Image.open(stem.with_suffix(".png")) as image:
        pixels = np.asarray(image.convert("RGB"))
        y, x = np.where(np.min(pixels, axis=2) < 235)
        _require(bool(len(x)), "Empty artwork")
        fill = {
            "width": float((x.max() - x.min() + 1) / image.width),
            "height": float((y.max() - y.min() + 1) / image.height),
        }
    if min(fill.values()) < 0.92:
        raise ValueError(f"Artwork ink fill below required floor: {stem}: {fill}")
    plt.close(fig)
    return fill


def _table_panel(title: str, rows: list[tuple[str, str]], stem: Path) -> dict:
    size = plot_settings.font_sizes["medium"]
    with manuscript_style():
        fig = plt.figure(figsize=(1, 1), dpi=plot_settings.resolution["dpi"])
        probe = fig.text(0, 0, title, fontsize=size, weight="bold")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        title_width = probe.get_window_extent(renderer).width
        probe.set_weight("normal")
        probe.set_text("Hg")
        line_height = probe.get_window_extent(renderer).height
        left_width = right_width = 0
        for label, value in rows:
            probe.set_text(label)
            left_width = max(left_width, probe.get_window_extent(renderer).width)
            probe.set_text(value)
            right_width = max(right_width, probe.get_window_extent(renderer).width)
        probe.remove()
        pad = line_height / 5
        required = max(title_width, left_width + right_width + line_height) + 2 * pad
        widths = sorted(set(plot_settings.preset_sizes.values()))
        width_mm = next((value for value in widths if value / 25.4 * fig.dpi >= required), None)
        _require(width_mm is not None, "Table exceeds maximum publication width")
        width = width_mm / 25.4 * fig.dpi
        step = line_height * 1.45
        vertical_pad = plot_settings.linewidths["small"] * fig.dpi / 72
        height = np.ceil(line_height + step * len(rows) + 2 * vertical_pad)
        fig.set_size_inches(width / fig.dpi, height / fig.dpi)
        fig.text(pad / width, 1 - vertical_pad / height, title, va="top", fontsize=size, weight="bold")
        for index, (label, value) in enumerate(rows, 1):
            y = 1 - (vertical_pad + index * step) / height
            fig.text(pad / width, y, label, va="top", fontsize=size)
            fig.text(1 - pad / width, y, value, va="top", ha="right", fontsize=size)
        return _save(fig, stem)


def _alignment_panel(example: dict, pair: pd.Series, locus: pd.Series, stem: Path) -> dict:
    size = plot_settings.font_sizes["medium"]
    start = max(0, int(locus.alignment_start0) - 5)
    end = min(len(pair.member_alignment), int(locus.alignment_end0) + 5)
    member = pair.member_alignment[start:end]
    representative = pair.representative_alignment[start:end]
    with manuscript_style():
        fig = plt.figure(figsize=(1, 1), dpi=plot_settings.resolution["dpi"])
        probe = fig.text(0, 0, "W", fontsize=size)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        box = probe.get_window_extent(renderer)
        cell, line = box.width * 1.15, box.height
        labels = ("UHGP-100 member", "UHGP-90 representative")
        probe.set_text(labels[1])
        label_width = probe.get_window_extent(renderer).width + cell
        title = f"{example['norm']} · {example['classification'].replace('_', ' ')}"
        probe.set_text(title)
        required = max(label_width + len(member) * cell, probe.get_window_extent(renderer).width)
        probe.remove()
        pad = line / 10
        width_mm = next(
            value
            for value in sorted(set(plot_settings.preset_sizes.values()))
            if value / 25.4 * fig.dpi >= required + 2 * pad
        )
        width = width_mm / 25.4 * fig.dpi
        height = 4 * line + 2 * pad
        fig.set_size_inches(width / fig.dpi, height / fig.dpi)
        fig.text(pad / width, 1 - pad / height, title, va="top", fontsize=size)
        x0 = (width - pad - len(member) * cell) / width
        for row, (label, sequence) in enumerate(zip(labels, (member, representative), strict=True)):
            y = 1 - (pad + (1.5 + row * 1.5) * line) / height
            fig.text(pad / width, y, label, va="top", fontsize=size)
            for column, residue in enumerate(sequence):
                in_peptide = int(locus.alignment_start0) <= start + column < int(locus.alignment_end0)
                fig.text(
                    x0 + (column + 0.5) * cell / width,
                    y,
                    residue,
                    va="top",
                    ha="center",
                    fontsize=size,
                    weight="bold" if in_peptide else "normal",
                )
        return _save(fig, stem)


def _place_ion_labels(fig: Figure, axes: np.ndarray, annotations: list) -> None:
    renderer = fig.canvas.get_renderer()
    gap = plot_settings.linewidths["large"] * fig.dpi / 72
    for ax in axes:
        for side in ("upper", "lower"):
            labels = sorted(
                (
                    (artist, anchor)
                    for owner, artist, anchor, direction in annotations
                    if owner is ax and direction == side
                ),
                key=lambda item: (item[0].get_position()[0], item[0].get_text()),
            )
            if not labels:
                continue
            widths = np.asarray([artist.get_window_extent(renderer).width for artist, _ in labels])
            original = np.asarray([artist.get_position()[0] for artist, _ in labels])
            pixels = np.asarray(
                [ax.transData.transform((x, anchor))[0] for x, (_, anchor) in zip(original, labels, strict=True)]
            )
            left, right = ax.bbox.x0 + gap, ax.bbox.x1 - gap
            _require(
                not widths.sum() + gap * (len(labels) - 1) > right - left,
                "Spectral ion labels exceed measured panel width",
            )
            centers = np.clip(pixels, left + widths / 2, right - widths / 2)
            for index in range(1, len(labels)):
                centers[index] = max(centers[index], centers[index - 1] + (widths[index - 1] + widths[index]) / 2 + gap)
            centers[-1] = min(centers[-1], right - widths[-1] / 2)
            for index in range(len(labels) - 2, -1, -1):
                centers[index] = min(centers[index], centers[index + 1] - (widths[index] + widths[index + 1]) / 2 - gap)
            for index, (artist, anchor) in enumerate(labels):
                x = ax.transData.inverted().transform((centers[index], ax.bbox.y0))[0]
                artist.set_position((x, anchor))
                if abs(centers[index] - pixels[index]) > 0.5:
                    ax.plot(
                        [original[index], x],
                        [anchor - (3 if side == "upper" else -3), anchor],
                        color="black" if side == "upper" else "0.4",
                        linewidth=plot_settings.linewidths["small"],
                        scalex=False,
                        scaley=False,
                    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes:
        boxes = [artist.get_window_extent(renderer) for owner, artist, _, _ in annotations if owner is ax]
        _require(
            not any((box.overlaps(other) for index, box in enumerate(boxes) for other in boxes[index + 1 :])),
            "Spectral ion labels overlap after measured placement",
        )


def _observed_panel_ions(
    *, cuts: set[int], intensity: np.ndarray, ions: list[dict], peaks: np.ndarray, row_index: int
) -> tuple:
    labelled, unobserved = [], []
    for ion in ions:
        relevant = ion["cut0"] in cuts if row_index == 0 else ion["relevant_to_difference"]
        if not relevant:
            continue
        observed_mz = ion["observed_mz"]
        if observed_mz is None:
            unobserved.append(ion)
            continue
        positions = np.flatnonzero(peaks == observed_mz)
        _require(bool(len(positions)), "Package annotation does not point to a measured peak")
        position = int(positions[np.argmax(intensity[positions])])
        labelled.append((float(intensity[position]), position, ion))
    return labelled, unobserved


def _label_observed_panel_ions(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    annotations: list[tuple],
    ax: plt.Axes,
    displayed_exclusions: list[dict],
    excluding: dict,
    labelled: list[tuple],
    peaks: np.ndarray,
    row_index: int,
    size: float,
) -> None:
    displayed = set()
    for height, position, ion in labelled:
        ion_id = (ion["ion_type"], ion["ion_number"])
        if ion_id in displayed:
            continue
        displayed.add(ion_id)
        if len(displayed) > 6:
            break
        evidence_key = (*ion_id, ion["observed_mz"])
        if row_index == 0 and evidence_key in excluding:
            displayed_exclusions.append(excluding[evidence_key])
        ax.vlines(peaks[position], 0, height, color="black", linewidth=plot_settings.linewidths["large"])
        artist = ax.text(
            peaks[position],
            height + 3,
            f"{ion['ion_type']}:{ion['ion_number']}",
            rotation=90,
            fontsize=size,
            va="bottom",
            ha="center",
        )
        annotations.append((ax, artist, height + 3, "upper"))


def _label_unobserved_panel_ions(
    *, annotations: list[tuple], ax: plt.Axes, row_index: int, size: float, unobserved: list[dict]
) -> None:
    if row_index == 1:
        for ion in sorted(unobserved, key=lambda row: (row["mz"], row["ion_type"]))[:6]:
            ax.vlines(
                ion["mz"],
                -25,
                0,
                color="0.4",
                linestyles="dashed",
                linewidth=plot_settings.linewidths["medium"],
            )
            artist = ax.text(
                ion["mz"],
                -28,
                f"{ion['ion_type']}:{ion['ion_number']}",
                rotation=90,
                fontsize=size,
                va="top",
                ha="center",
            )
            annotations.append((ax, artist, -28, "lower"))


def _displayed_reference_form(*, example: dict) -> tuple:
    forms = sorted(
        example["reference_forms"],
        key=lambda form: (
            not form["searchable"],
            not form["precursor_compatible"],
            form["sequence"],
            form["mods"],
            form["mod_sites"],
        ),
    )
    chosen = forms[0] if forms else None
    excluding = {}
    if chosen is not None:
        for evidence in example["local_distinguishing_ions"]:
            if (evidence["mods"], evidence["mod_sites"]) == (chosen["mods"], chosen["mod_sites"]):
                for ion in evidence["ions"]:
                    excluding[(ion["ion_type"], ion["ion_number"], ion["observed_mz"])] = ion
    return forms, chosen, excluding


def _fit_spectrum_labels(*, annotations: list[tuple], axes: np.ndarray, fig: Figure, title_artists: list) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    required = (
        max(
            title.get_window_extent(renderer).width + ax.bbox.x0 + fig.bbox.width - ax.bbox.x1
            for ax, title in zip(axes, title_artists, strict=True)
        )
        + plot_settings.linewidths["large"] * fig.dpi / 72
    )
    width_mm = next(
        (value for value in sorted(set(plot_settings.preset_sizes.values())) if value / 25.4 * fig.dpi >= required),
        None,
    )
    _require(width_mm is not None, "Spectral titles exceed maximum publication width")
    fig.set_size_inches(width_mm / 25.4, fig.get_figheight())
    for _ in range(4):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in axes:
            lower, upper = ax.get_ylim()
            for owner, artist, anchor, side in annotations:
                if owner is not ax:
                    continue
                box = artist.get_window_extent(renderer)
                fraction = (box.height + plot_settings.linewidths["large"] * fig.dpi / 72) / ax.bbox.height
                _require(not fraction >= 0.5, "Spectral ion label requires a taller measured panel")
                if side == "upper":
                    upper = max(upper, lower + (anchor - lower) / (1 - fraction))
                else:
                    lower = min(lower, (anchor - fraction * upper) / (1 - fraction))
            ax.set_ylim(lower, upper)


def _spectrum_panel(example: dict, stem: Path) -> dict:
    forms, chosen, excluding = _displayed_reference_form(example=example)
    displayed_exclusions = []
    peaks = np.asarray(example["peak_mz"])
    intensity = np.asarray(example["peak_intensity"])
    _require(len(peaks) and (not intensity.max() <= 0), "Selected spectral example lacks measured nonzero peaks")
    intensity = intensity / intensity.max() * 100
    cuts = set(example["distinguishing_cuts0"])
    size = plot_settings.font_sizes["small"]
    with manuscript_style():
        fig, axes = plt.subplots(
            2,
            1,
            sharex=True,
            figsize=(plot_settings.preset_sizes["0.75"] / 25.4, 52 / 25.4),
            dpi=plot_settings.resolution["dpi"],
            layout="constrained",
        )
        reference_title = "Representative: aligned peptide interval absent"
        if chosen is not None:
            context = "searchable" if chosen["searchable"] else "aligned-region context only"
            reference_title = (
                f"Representative ({context}): {chosen['sequence']} ({chosen['mods'] or 'fixed chemistry only'})"
            )
        titles = (
            f"Accepted: {example['source_sequence']} ({example['source_mods'] or 'fixed chemistry only'})",
            reference_title,
        )
        annotations = []
        title_artists = []
        reference_ions = chosen["ions"] if chosen is not None else []
        for row_index, (ax, ions, title) in enumerate(
            zip(axes, (example["source_ions"], reference_ions), titles, strict=True)
        ):
            ax.vlines(peaks, 0, intensity, color="0.75", linewidth=plot_settings.linewidths["small"])
            labelled, unobserved = _observed_panel_ions(
                cuts=cuts, intensity=intensity, ions=ions, peaks=peaks, row_index=row_index
            )
            labelled.sort(
                key=lambda row: (
                    (row[2]["ion_type"], row[2]["ion_number"], row[2]["observed_mz"]) not in excluding
                    if row_index == 0
                    else False,
                    -row[0],
                )
            )
            _label_observed_panel_ions(
                annotations=annotations,
                ax=ax,
                displayed_exclusions=displayed_exclusions,
                excluding=excluding,
                labelled=labelled,
                peaks=peaks,
                row_index=row_index,
                size=size,
            )
            _label_unobserved_panel_ions(
                annotations=annotations, ax=ax, row_index=row_index, size=size, unobserved=unobserved
            )
            title_artists.append(ax.set_title(title, fontsize=size, loc="left"))
            ax.set_ylabel("Intensity\n(% maximum)", fontsize=size)
            ax.set_ylim(-30 if row_index and unobserved else 0, 110)
            ax.set_yticks([0, 100])
            ax.tick_params(labelsize=size, width=plot_settings.linewidths["small"])
            for spine in ax.spines.values():
                spine.set_linewidth(plot_settings.linewidths["small"])
        axes[-1].set_xlabel("m/z", fontsize=plot_settings.axes["label_size"])
        _fit_spectrum_labels(annotations=annotations, axes=axes, fig=fig, title_artists=title_artists)
        _place_ion_labels(fig, axes, annotations)
        result = _save(fig, stem)
        result["displayed_reference_form"] = (
            {
                key: chosen[key]
                for key in ("sequence", "mods", "mod_sites", "precursor_compatible", "searchable", "digestion_reason")
            }
            if chosen is not None
            else None
        )
        result["allowed_reference_forms_assessed"] = len(forms)
        result["displayed_excluding_ions"] = displayed_exclusions
        return result


def _examples(root: Path, output: Path, figures: Path, loci: pd.DataFrame) -> dict:
    examples = _load(root / "spectra/examples.json")["examples"]
    pairs = pd.DataFrame()
    if examples:
        pairs = pd.read_parquet(
            root / "alignments/pairs.parquet",
            filters=[("pair_id", "in", [example["pair_id"] for example in examples])],
        ).set_index("pair_id", verify_integrity=True)
    by_locus = loci.set_index("locus_id", verify_integrity=True)
    records, artwork, seen = [], {}, set()
    for number, example in enumerate(examples, 1):
        _require(
            example["norm"] not in seen and (not number > 3),
            "Example selection violates the predeclared distinct-peptide limit",
        )
        seen.add(example["norm"])
        pair = pairs.loc[example["pair_id"]]
        locus = by_locus.loc[example["locus_id"]]
        _require(
            locus.interpretable and locus.verified_omission and (locus.norm == example["norm"]),
            "Selected example lacks a verified, interpretable omitted locus",
        )
        stem = f"example_{number}"
        artwork[f"{stem}_alignment"] = _alignment_panel(example, pair, locus, figures / f"{stem}_alignment")
        artwork[f"{stem}_spectrum"] = _spectrum_panel(example, figures / f"{stem}_spectrum")
        ion_rows = []
        for ion in artwork[f"{stem}_spectrum"]["displayed_excluding_ions"]:
            reference_mz = ion["reference_nearest_mz"]
            reference_text = "no same-series/charge ion" if reference_mz is None else f"{reference_mz:.4f}"
            ion_rows.append(
                (
                    f"{ion['ion_type']}:{ion['ion_number']}",
                    f"{ion['observed_mz']:.4f} / {reference_text}",
                )
            )
        if ion_rows:
            artwork[f"{stem}_ions"] = _table_panel(
                "Excluding local ions: observed / nearest reference m/z",
                ion_rows,
                figures / f"{stem}_ions",
            )
        records.append(
            {
                key: example[key]
                for key in (
                    "norm",
                    "observation_id",
                    "run",
                    "scan",
                    "pair_id",
                    "locus_id",
                    "classification",
                    "local_status",
                    "distinguishes_reference",
                    "global_status",
                    "package_global_status",
                    "source_sequence",
                    "source_mods",
                    "source_mod_sites",
                    "precursor_mz",
                    "charge",
                )
            }
            | {
                "protein_id": locus.protein_id,
                "representative_id": locus.representative_id,
                "member_start0": int(locus.start0),
                "member_end0": int(locus.end0),
                "representative_start0": None
                if pd.isna(locus.representative_start0)
                else int(locus.representative_start0),
                "representative_end0": None if pd.isna(locus.representative_end0) else int(locus.representative_end0),
                "artifact_stem": stem,
            }
        )
    pd.DataFrame(
        records,
        columns=[
            "norm",
            "observation_id",
            "run",
            "scan",
            "pair_id",
            "locus_id",
            "classification",
            "local_status",
            "distinguishes_reference",
            "global_status",
            "package_global_status",
            "source_sequence",
            "source_mods",
            "source_mod_sites",
            "precursor_mz",
            "charge",
            "protein_id",
            "representative_id",
            "member_start0",
            "member_end0",
            "representative_start0",
            "representative_end0",
            "artifact_stem",
        ],
    ).to_csv(output / "examples.csv", index=False)
    _record(
        output / "EXAMPLE_SELECTION.json",
        {
            "criteria": _load(root / "EXAMPLE_CRITERIA.json"),
            "selected": records,
            "verified_loci_by_mechanism": {
                flag: int((loci[flag] & loci.verified_omission).sum()) for flag in MECHANISMS
            },
            "mechanisms_without_selected_example": sorted(
                set(MECHANISMS) - {example["classification"] for example in examples}
            ),
            "boundary": "No unlinked or unverified fallback examples are substituted.",
        },
    )
    artwork["example_legend"] = _table_panel(
        "Alignment and paired spectral key",
        [
            ("Bold residues", "Peptide-bearing interval"),
            ("Plain residues", "Five-column flanking context"),
            ("Alignment alphabet", "Literal source spelling; I/L treated as equivalent"),
            ("Grey spectrum peaks", "Measured spectrum"),
            ("Black labelled peaks", "Observed ions at distinguishing cuts"),
            ("Dashed baseline ticks", "Expected local ions not observed"),
            ("Display form", "One stated form; all allowed forms assessed"),
        ],
        figures / "example_legend",
    )
    return artwork


def _any_by_norm(table: pd.DataFrame, flag: str, index: pd.Index) -> pd.Series:
    return table.groupby("norm")[flag].any().reindex(index, fill_value=False).astype(bool)


def _summarize_peptide_evidence(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    actual_owners: dict,
    local: pd.DataFrame,
    loci: pd.DataFrame,
    observations: pd.DataFrame,
    output: Path,
    peptides: pd.DataFrame,
) -> None:
    peptides["locus_count"] = loci.groupby("norm").size().reindex(peptides.index, fill_value=0)
    peptides["valid_cluster_link"] = _any_by_norm(loci, "valid_link", peptides.index)
    _require(
        not (loci.verified_omission & ~loci.direct_member_assignment).any(),
        "Indirect UHGP100 membership cannot certify a UHGP90 locus omission",
    )
    peptides["direct_member_assignment"] = _any_by_norm(loci, "direct_member_assignment", peptides.index)
    for flag in MECHANISMS:
        loci[flag] &= loci.verified_omission
    for flag in ("interpretable", "verified_omission", *MECHANISMS):
        peptides[f"any_{flag}"] = _any_by_norm(loci, flag, peptides.index)
        peptides[f"all_{flag}"] = (
            loci.groupby("norm")[flag].all().reindex(peptides.index, fill_value=False).astype(bool)
        )
    package_positive = observations.witnesses.map(lambda value: bool(json.loads(value)))
    _require(
        not (
            observations.status.eq("complete_hit") & ~package_positive
            | observations.status.eq("complete_no_hit") & package_positive
        ).any(),
        "Package completion status contradicts retained witnesses",
    )
    observations["package_reference_compatible"] = package_positive
    chemical_positive = observations.chemical_witnesses.map(lambda value: bool(json.loads(value)))
    _require(
        bool(observations.chemical_reference_compatible.eq(chemical_positive).all()),
        "Chemical compatibility flags contradict retained witnesses",
    )
    observations["reference_compatible"] = observations.package_reference_compatible | chemical_positive
    observations["screen_incomplete"] = (
        ~observations.status.isin(["complete_hit", "complete_no_hit"]) | ~observations.chemical_domain_exhausted
    )
    peptides["reference_compatible"] = _any_by_norm(observations, "reference_compatible", peptides.index)
    peptides["incomplete_screening"] = _any_by_norm(observations, "screen_incomplete", peptides.index)
    peptides["no_spectrum_compatible_baseline"] = ~peptides.reference_compatible & ~peptides.incomplete_screening
    peptides["package_reference_compatible"] = _any_by_norm(
        observations, "package_reference_compatible", peptides.index
    )
    peptides["chemical_reference_compatible"] = _any_by_norm(
        observations, "chemical_reference_compatible", peptides.index
    )
    peptides["chemical_only_reference_explanation"] = (
        peptides.chemical_reference_compatible & ~peptides.package_reference_compatible
    )
    for flag in ("modification_mediated", "unmodified_equivalence", "modified_form_explanation"):
        observations[flag] &= observations.reference_compatible
        peptides[flag] = _any_by_norm(observations, flag, peptides.index)
    _require(
        not local.duplicated(["observation_id", "locus_id"]).any(), "Duplicated local observation/locus assessment"
    )
    _require(
        not any(actual_owners.get(row.observation_id) != row.norm for row in local.itertuples()),
        "Local assessment borrowed another peptide's observation",
    )
    local_verified = local.merge(
        loci[["norm", "locus_id", "verified_omission"]],
        on=["norm", "locus_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    _require(
        bool(local_verified["_merge"].eq("both").all()), "Local spectral evidence refers to an unassessed protein locus"
    )
    local_verified["distinguishing_verified_locus"] = (
        local_verified.distinguishes_reference & local_verified.verified_omission
    )
    peptides["distinguishing_verified_locus"] = _any_by_norm(
        local_verified, "distinguishing_verified_locus", peptides.index
    )
    peptides["strongest_claim"] = peptides.distinguishing_verified_locus & peptides.no_spectrum_compatible_baseline
    peptides["spectrally_ambiguous_or_insufficient"] = (
        ~peptides.distinguishing_verified_locus & ~peptides.reference_compatible
    )
    peptides.reset_index().to_parquet(output / "peptides.parquet", index=False)
    observations.to_parquet(output / "observations.parquet", index=False)


def _write_summary_tables(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    alignment: dict,
    exact: pd.DataFrame,
    figures: Path,
    loci: pd.DataFrame,
    observations: pd.DataFrame,
    output: Path,
    peptides: pd.DataFrame,
    population: pd.DataFrame,
    root: Path,
    spectral: dict,
) -> tuple:
    an_plus = int(population.accepted_an_plus.sum())
    appended = len(exact)
    support = int(exact.exact_uhgp100_supported.sum())
    denominator = len(peptides)
    flow = []

    def add(label: str, count: int, total: int, domain: str) -> None:
        flow.append(
            {
                "stage": label,
                "peptides": int(count),
                "denominator": int(total),
                "denominator_population": domain,
                "fraction": float(count / total) if total else None,
            }
        )

    add("Accepted AN+ (PSM-derived)", an_plus, an_plus, "accepted AN+ distinct normalized peptides")
    add("Appended-assigned AN+", appended, an_plus, "accepted AN+ distinct normalized peptides")
    add("Exact UHGP-100 support", support, appended, "accepted appended-assigned AN+ peptides")
    add(
        "Exact full-baseline absence (eligible)",
        denominator,
        support,
        "exact UHGP100-supported appended-assigned AN+ peptides",
    )
    for label, flag in [
        ("Valid cluster link", "valid_cluster_link"),
        ("Interpretable locus (at least one)", "any_interpretable"),
        ("Verified omission (at least one)", "any_verified_omission"),
        ("Locally distinguishing verified locus", "distinguishing_verified_locus"),
        ("Strongest supported subset", "strongest_claim"),
        ("Reference-compatible explanation", "reference_compatible"),
        ("Modification-mediated explanation", "modification_mediated"),
        ("Unmodified peptidoform explanation", "unmodified_equivalence"),
        ("Ambiguous/insufficient local spectrum", "spectrally_ambiguous_or_insufficient"),
        ("Incomplete screening", "incomplete_screening"),
        ("AN+-exclusive (separate annotation)", "an_plus_exclusive"),
    ]:
        add(label, peptides[flag].sum(), denominator, "all eligible mechanism-analysis peptides, including unresolved")
    flow_table = pd.DataFrame(flow)
    flow_table.to_csv(output / "population_flow.csv", index=False)
    mechanism_rows = []
    mechanism_rows.extend(
        {
            "mechanism": flag,
            "at_least_one_locus": int(peptides[f"any_{flag}"].sum()),
            "all_assessed_loci": int(peptides[f"all_{flag}"].sum()),
            "denominator": denominator,
            "denominator_population": "all eligible peptides; classes overlap",
        }
        for flag in MECHANISMS
    )
    pd.DataFrame(mechanism_rows).to_csv(output / "mechanisms.csv", index=False)
    flags = [f"any_{flag}" for flag in MECHANISMS]
    overlaps = peptides.groupby(flags, dropna=False).size().rename("peptides").reset_index()
    overlaps["denominator"] = denominator
    overlaps.to_csv(output / "overlapping_memberships.csv", index=False)
    proof = {}
    rows = [(row.stage, f"{row.peptides:,} / {row.denominator:,}") for row in flow_table.itertuples()]
    proof["population_flow"] = _table_panel(
        "Population flow: distinct normalized peptides / stated parent", rows, figures / "population_flow"
    )
    rows = [(LABELS[row["mechanism"]], f"{row['at_least_one_locus']:,} / {denominator:,}") for row in mechanism_rows]
    proof["mechanisms"] = _table_panel(
        "Mechanisms overlap; at least one locus / all eligible peptides", rows, figures / "mechanisms"
    )
    proof.update(_examples(root, output, figures, loci))
    _record(output / "ARTWORK.json", proof)
    counts = {row["stage"]: row["peptides"] for row in flow}
    _record(
        output / "COUNTS.json",
        {
            "population_flow": counts,
            "eligible_denominator": denominator,
            "observation_assessments": len(observations),
            "locus_assessments": len(loci),
            "mechanism_memberships_overlap": True,
            "source_completions": {"alignment": alignment, "spectral": spectral},
        },
    )
    return an_plus, appended, support, denominator, counts, proof


@app.command()
def run(root: Path = typer.Option(...)) -> None:
    """Join completed evidence, emit denominator-bound tables and publication panels.

    Parameters
    ----------
    root : Path
        Isolated analysis root with completed population, mapping, linkage,
        alignment and observation-local spectral stages.
    """
    _require("SLURM_JOB_ID" in os.environ, "Population aggregation requires a SLURM allocation", error=RuntimeError)
    mapping = _load(root / "mapping/COMPLETE.json")
    alignment = _load(root / "alignments/COMPLETE.json")
    spectral = _load(root / "spectra/COMPLETE.json")
    linkage = _load(root / "linkage/extracted/COMPLETE.json")
    join_audit = _load(root / "linkage/direct_lookup_audit.json")
    _require(mapping["complete"] is True, "Cannot report incomplete exact mapping as absence")
    _require(
        alignment["status"] == "complete" and spectral["complete"] is True,
        "Alignment and spectral assessment stages have not completed",
    )
    population_complete = _load(root / "population/COMPLETE.json")
    input_bytes = (root / "population/INPUTS.json").read_bytes()
    _require(
        population_complete["complete"] is True
        and hashlib.sha256(input_bytes).hexdigest() == population_complete["inputs"]["sha256"],
        "Population input records are not bound to completed acceptance",
    )
    inputs = json.loads(input_bytes)
    _require(
        mapping["baseline"]["reference"]["sha256"] == inputs["references"]["baseline"]["sha256"]
        and mapping["population"]["sha256"] == population_complete["outputs"]["peptides.parquet"]["sha256"],
        "Exact absence does not bind the frozen population and searched baseline",
    )
    output = root / "summary"
    output.mkdir(exist_ok=False)
    figures = output / "figures"
    figures.mkdir()
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "report.log")
    population = pd.read_parquet(root / "population/peptides.parquet")
    peptides = pd.read_parquet(root / "mapping/eligible.parquet").set_index("norm", verify_integrity=True)
    exact = pd.read_parquet(root / "mapping/peptides.parquet")
    loci = pd.read_parquet(
        root / "alignments/loci.parquet",
        columns=[
            "norm",
            "locus_id",
            "protein_id",
            "representative_id",
            "pair_id",
            "start0",
            "end0",
            "alignment_start0",
            "alignment_end0",
            "representative_start0",
            "representative_end0",
            "valid_link",
            "direct_member_assignment",
            "interpretable",
            "verified_omission",
            *MECHANISMS,
        ],
    )
    observations = pd.read_parquet(root / "spectra/observations.parquet")
    local = pd.read_parquet(root / "spectra/local.parquet")
    eligible = set(peptides.index)
    _require(
        set(observations.norm) <= eligible and set(loci.norm) <= eligible and (set(local.norm) <= eligible),
        "Evidence escaped the declared eligible population",
    )
    expected_owners = {}
    for batch in pq.ParquetFile(root / "population/observations.parquet").iter_batches(
        columns=["observation_id", "norm", "arm", "accepted"]
    ):
        table = batch.to_pandas()
        accepted = table.loc[table.norm.isin(eligible) & table.arm.eq("AN+") & table.accepted]
        expected_owners.update(zip(accepted.observation_id, accepted.norm, strict=True))
    actual_owners = dict(zip(observations.observation_id, observations.norm, strict=True))
    _require(
        not observations.observation_id.duplicated().any()
        and actual_owners == expected_owners
        and (set(observations.norm) == eligible),
        "Spectral assessment lost, duplicated or borrowed accepted observations",
    )
    _summarize_peptide_evidence(
        actual_owners=actual_owners, local=local, loci=loci, observations=observations, output=output, peptides=peptides
    )
    an_plus, appended, support, denominator, _counts, proof = _write_summary_tables(
        alignment=alignment,
        exact=exact,
        figures=figures,
        loci=loci,
        observations=observations,
        output=output,
        peptides=peptides,
        population=population,
        root=root,
        spectral=spectral,
    )
    text = f"""# UHGP-90 clustering-mechanism analysis\n\n## Population and acceptance\n\nThe frozen paired pooled searches contain {int(population.accepted_an_minus.sum()):,} AN− and {an_plus:,} AN+ distinct I/L-normalized sequences derived from accepted target PSMs. These are not independently peptide-report-filtered identifications. Separately filtered peptide-report membership is retained as an observation annotation. The augmented search used its actual pre-final-depth-two candidate FASTA. No new spectral searches or AlphaNovo inference were performed.\n\n## Exact mapping and mechanism denominator\n\nOf {appended:,} appended-assigned AN+ peptides, {support:,} have exact normalized UHGP-100 support. {denominator:,} are also absent from the entire searched target baseline, including human and contaminants, and define the eligible denominator. Exact scans retain all protein coordinates and do not treat historical spectrum-constrained negatives as exact absence.\n\n## Linked comparisons and spectral evidence\n\n{int(peptides.valid_cluster_link.sum()):,}/{denominator:,} eligible peptides have an authoritative cluster link. {int(peptides.any_interpretable.sum()):,}/{denominator:,} have at least one interpretable locus; {int(peptides.any_verified_omission.sum()):,}/{denominator:,} have a verified representative-selection omission at one or more loci. There are {len(loci):,} locus comparisons, not peptide discoveries. Mechanism classes overlap, and unresolved loci remain in the denominator.\n\n{int(peptides.reference_compatible.sum()):,}/{denominator:,} have a spectrum-compatible baseline explanation; {int(peptides.incomplete_screening.sum()):,}/{denominator:,} retain incomplete screening. {int(peptides.distinguishing_verified_locus.sum()):,}/{denominator:,} have observation-local distinguishing evidence at a verified omitted locus. The strongest subset additionally requires completed screening of every accepted observation without a compatible baseline explanation: {int(peptides.strongest_claim.sum()):,}/{denominator:,}. AN+-exclusive membership is separate: {int(peptides.an_plus_exclusive.sum()):,}/{denominator:,}.\n\n## Claim boundary\n\nThese catalogue-supported sequence differences are not matched-metagenome validation, sample-specific strain or mutation calls, novel proteins, or universally controlled error among appended additions. Alignments establish differences, not evolutionary direction. Exact omission and absence of a spectrum-compatible baseline explanation remain separate results.\n\n## Audit trail\n\n`population_flow.csv` names every fraction denominator; `peptides.parquet` contains one row per eligible peptide; `mechanisms.csv` distinguishes support at one or all assessed loci; `overlapping_memberships.csv` records the joint membership combinations. Upstream population, exact witnesses, authoritative membership links, full alignments and observation-local spectral tables retain the evidence. Selection criteria were declared in `EXAMPLE_CRITERIA.json` before results.\n"""  # noqa: RUF001 -- mathematical minus in the AN condition label
    text += (
        "\n## Chemical versus rewrite-domain coverage\n\n"
        "Package rewrite witnesses and full frozen-chemistry witnesses are retained separately. "
        "The latter require an allowed reference peptidoform, its precursor/isotope compatibility, "
        "and all observation-owned package fragment constraints, without requiring its bare backbone "
        "to be reachable through the unmodified rewrite graph. Thus oxidation or terminal-modification "
        "mass bridges cannot silently become negative evidence. Either kind of positive witness vetoes "
        "the strongest absence claim; incomplete chemical enumeration also vetoes it. "
        f"{int(peptides.chemical_only_reference_explanation.sum()):,}/{denominator:,} eligible peptides "
        "have a chemical explanation without a retained package-rewrite explanation.\n"
    )
    text += (
        "\n## Release-authoritative membership and attribution\n\n"
        "Both local catalogue archives and actual FASTAs were bound to the official UHGP v2.0.2 release. "
        f"The original-member join retains {linkage['counts']['distinct_protein_representative_links']:,} "
        f"links for {linkage['counts']['queried_uhgp100_proteins']:,} peptide-bearing UHGP100 proteins, "
        f"including {join_audit['links_found_only_via_other_original_members']:,} links that a direct "
        "self-member lookup would miss. All selected representatives were verified by literal full-protein "
        "identity in the actual searched baseline. "
        "Indirect links are retained as context, not silently promoted to membership of the peptide-bearing "
        "protein itself. The [published clustering method](https://www.nature.com/articles/s41587-020-0603-3) "
        "uses 80% shorter-sequence coverage even at 100% identity; full-protein identity cannot be inferred "
        "from a UHGP100 cluster label. Verified omissions and named mechanism counts therefore require "
        "the peptide-bearing protein's own original-member assignment to the compared UHGP90 representative. "
        "Indirect unresolved comparisons remain in all-loci denominators.\n"
    )
    (output / "REPORT.md").write_text(text)
    _record(
        output / "COMPLETE.json",
        {
            "complete": True,
            "eligible_peptides": denominator,
            "peptide_counts_not_locus_counts": True,
            "all_expected_observations_accounted": True,
            "artwork": proof,
        },
    )
    logger.info(
        "Reported {} eligible peptides, {} loci and {} accepted observations", denominator, len(loci), len(observations)
    )


if __name__ == "__main__":
    app()
