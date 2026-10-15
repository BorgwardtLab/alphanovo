"""Render spectrum-constrained Figure 5 into the sole shared publication."""

import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from defusedxml import ElementTree
from PIL import Image

from experiments.metaproteomics_explorations import figures
from experiments.metaproteomics_explorations.artifact_paths import FIGURE_SUMMARY, OUTPUT_ROOT
from outputs import anchor_mapping_runner as runner
from outputs.anchor_figure_catalogue import build_catalogue_presence
from outputs.anchor_figure_data import build_figure_data
from outputs.anchor_mapping_inputs import load_manifest

app = typer.Typer(add_completion=False)
REPO = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = Path("/fs/pool/pool-mann-projects/Lebedev/metaproteomics/uhgp_root")
DEFAULT_BASELINE = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_isobaric_20260918/summary")
DEFAULT_SUMMARY = FIGURE_SUMMARY
DATA_NAMES = ("fig5_peptide_lca.parquet", "fig5_species_contributions.csv", "fig5_species_contributions_by_run.csv")
RETIRED_NAMES = {"fig5_supported_rows.parquet", "fig5_attribution_controls.csv", "fig5_attribution_tiers.csv"}
RASTER_STEMS = (
    "fig5",
    "fig5_taxonomy_legend",
    "species_by_sample_nbt",
    "species_by_sample_dots_nbt",
    "species_by_sample_legend",
)


def check_layout(layout: dict, *, check_producers: bool = True) -> None:
    """Validate bound artifacts; historical renderers need not equal the current code."""
    for record in (
        layout["source_figure_provenance"],
        *layout["inputs"].values(),
        *layout["outputs"].values(),
    ):
        runner.check_identity(record, digest=True)
    if "baseline_layout" in layout:
        runner.check_identity(layout["baseline_layout"], digest=True)
    if check_producers:
        for record in layout["producers"].values():
            runner.check_identity(record, digest=True)


def artwork_checks(summary: Path) -> dict:
    measurements = {}
    for stem in RASTER_STEMS:
        with Image.open(summary / f"{stem}.png") as image:
            dpi = image.info["dpi"]
            width_mm, height_mm = image.width / dpi[0] * 25.4, image.height / dpi[1] * 25.4
            rgba = np.asarray(image.convert("RGBA"))
            ys, xs = np.nonzero((rgba[:, :, :3].min(axis=2) < 245) & (rgba[:, :, 3] > 0))
            if not len(xs):
                raise ValueError(f"Empty figure artifact: {stem}")
            fill = (
                (int(xs.max()) - int(xs.min()) + 1) / image.width,
                (int(ys.max()) - int(ys.min()) + 1) / image.height,
            )
            if abs(dpi[0] - 300) > 0.1 or abs(dpi[1] - 300) > 0.1:
                raise ValueError(f"Publication raster is not 300 dpi: {stem}")
            if width_mm > 183.1 or height_mm > 170.1 or min(fill) < 0.92:
                raise ValueError(f"Artwork bounds/fill failed for {stem}: {width_mm=}, {height_mm=}, {fill=}")
        svg = ElementTree.parse(summary / f"{stem}.svg").getroot()
        texts = list(svg.iter("{http://www.w3.org/2000/svg}text"))
        if not texts:
            raise ValueError(f"Vector text is not editable: {stem}")
        font_sizes = []
        for text in texts:
            match = re.search(r"(?:font-size:|font:[^;]*?)\s*(\d+(?:\.\d+)?)px", text.attrib.get("style", ""))
            if match:
                font_sizes.append(float(match[1]))
        if not font_sizes or min(font_sizes) < 5 or max(font_sizes) > 7:
            raise ValueError(f"Vector text outside the 5-7 pt artwork band: {stem}, {sorted(set(font_sizes))}")
        measurements[stem] = {
            "width_mm": width_mm,
            "height_mm": height_mm,
            "dpi": dpi,
            "ink_bbox_fill": fill,
            "editable_text_elements": len(texts),
            "font_sizes_pt": sorted(set(font_sizes)),
        }
    return measurements


def _source_layout(source_summary: Path, summary: Path) -> tuple[dict, dict]:
    baseline_path = source_summary / "FIGURE_LAYOUT_PROVENANCE.json"
    baseline_identity = runner.identity(baseline_path)
    layout = runner.read_json(baseline_path)
    check_layout(layout, check_producers=False)
    template_records = (
        layout["source_figure_provenance"],
        *layout["inputs"].values(),
        *layout["outputs"].values(),
    )
    if any(Path(record["path"]).resolve().is_relative_to(summary) for record in template_records):
        raise ValueError("The immutable template must not bind replaceable canonical figure files")
    return layout, baseline_identity


@dataclass(frozen=True)
class _FigureDataContext:
    mapping: Path
    baseline_mapping: Path
    original_root: Path
    work: Path
    threads: int
    reuse_data: bool
    state_path: Path
    state: dict


def _load_figure_data(context: _FigureDataContext) -> tuple[dict, dict, dict, Path, dict]:
    mapping, baseline_mapping = context.mapping, context.baseline_mapping
    original_root, work, threads = context.original_root, context.work, context.threads
    reuse_data, state_path, state = context.reuse_data, context.state_path, context.state
    data_directory = work / "data"
    preparation = runner.checked_preparation(mapping)
    cohort_inputs = load_manifest(Path(preparation["input_manifest"]["path"]))
    evidence = Path(preparation["population_census"]["path"])
    if reuse_data:
        catalogue = runner.read_json(work / "catalogue/CATALOGUE.json")
        data = runner.read_json(data_directory / "DATA.json")
        if not catalogue["execution_complete"] or not data["execution_complete"]:
            raise ValueError("A redraw requires completed catalogue and figure-data manifests")
        runner.check_identity(data["inputs"]["catalogue"]["manifest"], digest=True)
        for record in (*catalogue["outputs"].values(), *data["outputs"].values()):
            runner.check_identity(record, digest=True)
        reduction_identity = runner.identity(mapping / "reduction.json")
        if catalogue["inputs"]["reduction"] != reduction_identity or data["inputs"]["reduction"] != reduction_identity:
            raise ValueError("Cached figure data belongs to another reduction")
    else:
        catalogue = build_catalogue_presence(mapping, original_root, work / "catalogue", threads=threads)
        state["phase"] = "figure_data"
        runner.write_json(state_path, state)
        data = build_figure_data(
            mapping, work / "catalogue", evidence, data_directory, baseline_mapping=baseline_mapping
        )
    if data["schema"] != "anchor_figure_data/v2" or data["population"] != preparation["population"]:
        raise ValueError("Figure rendering requires the full AN+ identification data contract")
    if data["inputs"]["evidence"] != preparation["population_census"]:
        raise ValueError("Figure data belongs to a different AN+ census")
    baseline = runner.read_json(data_directory / "BASELINE.json")
    if baseline["inputs"]["preparation"] != runner.identity(baseline_mapping / "preparation.json"):
        raise ValueError("Figure data uses a different independent AN\u2212 baseline")
    return preparation, catalogue, data, evidence, cohort_inputs


def _render_tables(
    data_directory: Path, cohort_inputs: dict, evidence: Path, layout: dict, data: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lca = pd.read_parquet(data_directory / "fig5_peptide_lca.parquet")
    queries = pd.read_parquet(cohort_inputs["queries"]["path"], columns=["norm"])
    if len(lca) != cohort_inputs["population"]["peptide_count"] or set(lca["norm"]) != set(queries["norm"]):
        raise ValueError("Figure data changed the frozen AN+ peptide population")
    specificity = figures._taxonomy_specificity_summary(lca)
    assigned_counts = {
        row.deepest_lca_rank: int(row.assigned_peptides)
        for row in specificity.itertuples(index=False)
        if row.deepest_lca_rank != "unresolved"
    }
    if assigned_counts != data["rank_resolution_totals"]:
        raise ValueError("Rendered named-rank counts disagree with the completed figure data")
    pm = pd.read_parquet(evidence, columns=["sample", "norm"])
    assignments = figures._read_search_assignments(Path(layout["inputs"]["fig5_search_assignments_uhgp90.csv"]["path"]))
    per_sample = pd.read_parquet(data_directory / "peptides_by_run.parquet")
    return lca, specificity, pm, assignments, per_sample


def _copy_render_inputs(summary: Path, data_directory: Path, layout: dict, pm: pd.DataFrame) -> None:
    (summary / "FIGURE_LAYOUT_PROVENANCE.json").unlink(missing_ok=True)
    for name in RETIRED_NAMES:
        (summary / name).unlink(missing_ok=True)
    for name, record in layout["outputs"].items():
        if name not in RETIRED_NAMES:
            shutil.copy2(record["path"], summary / name)
    pm.to_parquet(summary / figures.ANPLUS_IDENTIFICATIONS_NAME, index=False)
    for name in DATA_NAMES:
        shutil.copy2(data_directory / name, summary / name)


def _render_species_panels(per_sample: pd.DataFrame, root: figures.TaxonNode, summary: Path) -> None:
    species_data = figures._species_by_sample_matrix(per_sample)
    figures._species_by_sample(per_sample, root, summary / "species_by_sample.png", species_data=species_data)
    figures._species_dotplot(per_sample, root, summary / "species_by_sample_dots.png", species_data=species_data)
    figures._species_by_sample_legend(per_sample, summary / "species_by_sample_legend", species_data=species_data)


def _layout_inputs(layout: dict, summary: Path, mapping: Path, work: Path, preparation: dict) -> dict:
    data_directory = work / "data"
    inputs = {key: value for key, value in layout["inputs"].items() if key not in RETIRED_NAMES}
    inputs["evidence_by_run.parquet"] = preparation["population_census"]
    inputs[figures.ANPLUS_IDENTIFICATIONS_NAME] = runner.identity(summary / figures.ANPLUS_IDENTIFICATIONS_NAME)
    inputs["anplus_cohort"] = preparation["input_manifest"]
    inputs["anminus_comparison"] = runner.identity(data_directory / "BASELINE.json")
    inputs["fig5_peptide_lca.parquet"] = runner.identity(summary / "fig5_peptide_lca.parquet")
    inputs["anchor_reduction"] = runner.identity(mapping / "reduction.json")
    inputs["anchor_preparation"] = runner.identity(mapping / "preparation.json")
    inputs["anchor_catalogue_exclusion"] = runner.identity(work / "catalogue/CATALOGUE.json")
    inputs["anchor_figure_data"] = runner.identity(data_directory / "DATA.json")
    return inputs


def _layout_producers() -> dict:
    producer_paths = {
        Path(path).resolve()
        for path in (
            __file__,
            build_catalogue_presence.__code__.co_filename,
            build_figure_data.__code__.co_filename,
            runner.__file__,
            load_manifest.__code__.co_filename,
            figures.__file__,
            figures.figure_foods.__file__,
            figures.figure_sources.__file__,
            figures.species_contribution.__file__,
        )
    }
    return {str(path.relative_to(REPO)): runner.identity(path) for path in producer_paths}


@app.command()
def main(  # noqa: PLR0913 -- explicit Typer options preserve the public CLI
    mapping: Path = typer.Option(OUTPUT_ROOT / "anchor_mapping_anplus/reduction_nvme"),
    baseline_mapping: Path = typer.Option(OUTPUT_ROOT / "anchor_mapping_full/reduction_nvme"),
    original_root: Path = typer.Option(DEFAULT_SOURCE),
    source_summary: Path = typer.Option(DEFAULT_BASELINE),
    summary: Path = typer.Option(DEFAULT_SUMMARY),
    work: Path = typer.Option(OUTPUT_ROOT / "anchor_mapping_anplus/figure_update"),
    threads: int = typer.Option(8, min=1),
    *,
    reuse_data: bool = typer.Option(
        default=False, help="Validate and reuse completed catalogue/data manifests for a redraw."
    ),
) -> None:
    """Render canonical Figure 5 from an immutable, separate historical template.

    The template and original external inputs remain read-only. Panels b-f use
    unique AN+ identifications; AN\u2212 is an independent comparison, not the AN+ cohort.
    """
    job_id = os.environ["SLURM_JOB_ID"]
    mapping, baseline_mapping, original_root, source_summary, summary, work = (
        path.resolve() for path in (mapping, baseline_mapping, original_root, source_summary, summary, work)
    )
    if summary != FIGURE_SUMMARY.resolve() or summary in (source_summary, original_root / "summary"):
        raise ValueError("Render only the canonical shared figure, using a separate immutable template")
    if work == summary or work.is_relative_to(summary) or summary.is_relative_to(work):
        raise ValueError("Figure work and canonical summary directories must be disjoint")
    runner.log_to(work, "figure")
    layout, baseline_identity = _source_layout(source_summary, summary)
    state_path = work / "FIGURE_UPDATE.json"
    state = {
        "complete": False,
        "job_id": job_id,
        "summary": str(summary),
        "mapping": str(mapping),
        "source_summary": str(source_summary),
        "phase": "catalogue_exclusion",
        "template_unchanged": True,
    }
    runner.write_json(state_path, state)
    started = time.perf_counter()
    data_directory = work / "data"
    preparation, catalogue, data, evidence, cohort_inputs = _load_figure_data(
        _FigureDataContext(mapping, baseline_mapping, original_root, work, threads, reuse_data, state_path, state)
    )
    lca, specificity, pm, assignments, per_sample = _render_tables(
        data_directory, cohort_inputs, evidence, layout, data
    )
    runner.check_identity(baseline_identity, digest=True)
    check_layout(layout, check_producers=False)
    summary.mkdir(parents=True, exist_ok=True)
    state["phase"] = "rendering"
    runner.write_json(state_path, state)
    try:
        _copy_render_inputs(summary, data_directory, layout, pm)
        root = figures._draw_composite(pm, assignments, lca, summary)
        _render_species_panels(per_sample, root, summary)
        specificity.to_csv(summary / "fig5_taxonomic_resolution.csv", index=False)
        measurements = artwork_checks(summary)
        output_names = {
            path.name for path in summary.iterdir() if path.is_file() and path.name != "FIGURE_LAYOUT_PROVENANCE.json"
        }
        inputs = _layout_inputs(layout, summary, mapping, work, preparation)
        producers = _layout_producers()
        provenance = {
            "schema": "metaproteomics_figure_layout/v2",
            "operation": "Render unique AN+ peptide counts in b-f, with common-LCA biological sources and explicit viral rank/placement accounting. AN\u2212 remains an independent identification and species-support comparison.",
            "scientific_model": runner.MODEL,
            "population": preparation["population"],
            "source_figure_provenance": layout["source_figure_provenance"],
            "baseline_layout": baseline_identity,
            "inputs": inputs,
            "producers": producers,
            "outputs": {name: runner.identity(summary / name) for name in sorted(output_names)},
            "mapping_completion": runner.read_json(mapping / "reduction.json"),
            "catalogue_completion": catalogue,
            "figure_data_completion": data,
            "artwork_measurements": measurements,
            "semantics": "All unique AN+ peptides remain in the d-f denominator, including incomplete and no-hit outcomes. Panel b compares unique AN\u2212 and AN+ identifications. Panel c uses within-run AN+ peptide sets. Panel d partitions the cohort by completed all-hit-LCA biological source, including viruses and unresolved ancestry, not reference-hit precedence. Panel e reports all/viral unique counts at each explicit named rank; rows overlap and missing ancestors are not invented. Panel f retains a named viral lineage under capping and reports viral peptides without a named phylum as unplaced. Catalogue-only/appended bars are a disjoint count partition; all AN+ owners contribute taxonomy. AN-only species use independently reduced AN\u2212 PSM outcomes. Catalogue absence requires complete same-model human/cRAP exclusion. This is conditional compatibility, not new spectral identification or species-level FDR.",
        }
        layout_path = summary / "FIGURE_LAYOUT_PROVENANCE.json"
        runner.write_json(layout_path, provenance)
        check_layout(provenance)
        runner.check_identity(baseline_identity, digest=True)
        check_layout(layout, check_producers=False)
        state.update(
            complete=True,
            phase="complete",
            elapsed_seconds=time.perf_counter() - started,
            provenance=runner.identity(layout_path),
            artwork_measurements=measurements,
        )
        runner.write_json(state_path, state)
        print(f"Updated canonical Figure 5: {summary}; immutable template unchanged: {source_summary}", flush=True)
    except BaseException as error:
        (summary / "FIGURE_LAYOUT_PROVENANCE.json").unlink(missing_ok=True)
        state.update(phase="failed", error=f"{type(error).__name__}: {error}")
        runner.write_json(state_path, state)
        raise


if __name__ == "__main__":
    app()
