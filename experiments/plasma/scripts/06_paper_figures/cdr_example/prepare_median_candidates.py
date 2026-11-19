"""Select the paper illustration from exact-median Direct IG observations.

The accepted-hit population determines the median before donor, chemistry or
context checks. Exact ties are linked to their own-donor AIRR reads and selected
DDA rows through canonical parent ownership. Outputs retain every tie and all
source associations, including those unsupported by the current extraction chain.

Run from the repository root::

    uv run --no-sync python experiments/plasma/scripts/06_paper_figures/cdr_example/prepare_median_candidates.py \
        --config-path output/plasma/analysis_config.yaml \
        --output-dir output/plasma/analysis/figure_inputs/median_candidates
"""

import csv
import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import typer
from build_cdr_evidence import residue_differences
from omegaconf import OmegaConf
from pyprojroot import find_root
from pyprojroot.criterion import has_file
from select_example import HIT_KEY, load_direct_population, match_report_hits, summarize_pep

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import build_mass_equivalent_variant_map
from alphanovo.utils.peptides import normalize_peptide_sequence

sys.path.extend(
    str(
        find_root(has_file("pyproject.toml"), start=Path(__file__).resolve().parent)
        / "experiments/plasma/scripts"
        / stage
    )
    for stage in ("03_airr_references", "04_peptide_provenance")
)

import build_framework_pairs
from airr_inputs import _donor_from_path, donor_from_run
from peptide_projection import project_peptide_evidence
from resolved_query_evidence import _load_links

app = typer.Typer(add_completion=False)
REPORT_COLUMNS = [
    "Run",
    "Precursor.Id",
    "Stripped.Sequence",
    "Modified.Sequence",
    "Precursor.Charge",
    "Precursor.Mz",
    "PEP",
    "Q.Value",
    "Global.Q.Value",
    "RT",
    "RT.Start",
    "RT.Stop",
]
PREDICTION_COLUMNS = [
    "raw_name",
    "spec_idx",
    "beam_rank",
    "chosen_direction",
    "prec_charge",
    "score",
    "peptide_prediction",
    "peptide_prediction_detokenized_unmodified",
    "peptide_prediction_detokenized",
    "sequence_with_bags",
]
CANDIDATE_COLUMNS = [
    *REPORT_COLUMNS,
    "workflow",
    "individual",
    "peptide_current",
    "peptide_original",
    "prediction_csv",
    "raw_name",
    "spec_idx",
    "beam_rank",
    "chosen_direction",
    "prec_charge",
    "score",
    "peptide_prediction",
    "modified_prediction",
    "sequence_with_bags",
    "linked_parent",
    "linked_original",
    "projection_count",
    "projection_methods",
    "spectrum_hdf",
    "source_fasta",
    "sequence_field",
    "accession",
    "airr_records_path",
    "sequence_id",
    "airr_witness_sequence_id",
    "locus",
    "v_call",
    "parent_sequence",
    "matched_spelling",
    "match_layer",
    "match_pattern",
    "current_to_airr_method",
    "peptide_start",
    "peptide_end",
    "region_spans",
    "consensus_region",
    "cdr_overlap",
    "framework_overlap",
    "region_context_status",
    "report_path",
    "extraction_eligible",
    "eligibility_reasons",
]


def region_spans(record: dict, path: Path) -> list[dict] | None:
    """Reconstruct annotated AIRR regions with empty regions retained.

    Parameters
    ----------
    record : dict
        Original AIRR read with aligned sequence and FWR/CDR amino-acid fields.
    path : pathlib.Path
        Records path used in normalization errors.

    Returns
    -------
    list of dict or None
        Zero-based half-open spans, or None when annotations do not reconstruct the alignment.
    """
    columns = ("sequence_alignment_aa", *build_framework_pairs.REGION_COLUMNS)
    values = {
        column: build_framework_pairs._normalize_amino_acid(record[column], column=column, path=path)
        for column in columns
    }
    if not values["sequence_alignment_aa"] or "".join(values[column] for column in columns[1:]) != values[columns[0]]:
        return None
    spans, offset = [], 0
    for column in columns[1:]:
        end = offset + len(values[column])
        spans.append({"region": column.removesuffix("_aa"), "start": offset, "end": end})
        offset = end
    return spans


def _owned_prediction(row: dict, path: Path, peptide: str, ownership: tuple[str, str], substitutions: int) -> dict:
    parent, original = ownership
    modified = row["peptide_prediction_detokenized"]
    variants = build_mass_equivalent_variant_map(
        [original], {original: [modified]}, max_substitutions=substitutions, include_exact=True
    )
    pattern = normalize_peptide_sequence(row["sequence_with_bags"])
    result = project_peptide_evidence(
        peptide,
        parent,
        original,
        [pattern] if "[" in pattern else [],
        variants,
        max_substitutions=substitutions,
        modified_predictions=[modified],
    )
    return {
        **{
            key: row[key]
            for key in (
                "raw_name",
                "spec_idx",
                "beam_rank",
                "chosen_direction",
                "prec_charge",
                "score",
                "peptide_prediction",
                "sequence_with_bags",
            )
        },
        "prediction_csv": str(path),
        "peptide_original": row["peptide_prediction_detokenized_unmodified"],
        "modified_prediction": modified,
        "linked_parent": parent,
        "linked_original": original,
        "projection_count": len(result.projections),
        "projection_methods": json.dumps(sorted({item.method for item in result.projections})),
    }


def prediction_owners(
    paths: list[Path], links: dict, requested: set[tuple[str, str]], substitutions: int
) -> dict[tuple[str, str], list[dict]]:
    """Join selected DDA rows to their canonical parents within the observed donor.

    Parameters
    ----------
    paths : list of pathlib.Path
        Selected per-acquisition prediction CSVs consumed by canonical projection.
    links : dict
        Literal peptide to parent to normalized full-original ownership mapping.
    requested : set of tuple
        Requested (donor, literal peptide) observations.
    substitutions : int
        Existing canonical mass-substitution budget.

    Returns
    -------
    dict
        All selected original rows linked to each requested donor/peptide.
    """
    by_original = defaultdict(list)
    for peptide, parents in links.items():
        for parent, originals in parents.items():
            for original in originals:
                by_original[original].append((peptide, parent))
    owners = defaultdict(list)
    for path in paths:
        for frame in pd.read_csv(path, usecols=PREDICTION_COLUMNS, keep_default_na=False, chunksize=100_000):
            normalized = frame.peptide_prediction_detokenized_unmodified.map(normalize_peptide_sequence)
            for row in frame.loc[normalized.isin(by_original)].to_dict("records"):
                original = normalize_peptide_sequence(row["peptide_prediction_detokenized_unmodified"])
                donor = donor_from_run(row["raw_name"])
                for peptide, parent in by_original[original]:
                    if (donor, peptide) in requested:
                        owners[donor, peptide].append(
                            _owned_prediction(row, path, peptide, (parent, original), substitutions)
                        )
    return dict(owners)


def _airr_context(witness: dict, record: dict, path: Path) -> dict:
    start, stop = int(witness["start"]), int(witness["stop"])
    sequence = record["sequence"]
    if not 0 <= start < stop <= len(sequence) or sequence[start:stop] != witness["matched_sequence"]:
        raise ValueError(f"AIRR witness does not reconstruct its own read span: {path}: {record['sequence_id']}")
    spans = region_spans(record, path) if witness["sequence_field"] == "sequence_alignment_aa" else None
    overlaps = {span["region"]: max(0, min(stop, span["end"]) - max(start, span["start"])) for span in spans or []}
    cdrs = {name: count for name, count in overlaps.items() if name.startswith("cdr") and count}
    return {
        "source_fasta": witness["source_fasta"],
        "sequence_field": witness["sequence_field"],
        "accession": witness["accession"],
        "airr_records_path": str(path),
        "sequence_id": record["sequence_id"],
        "airr_witness_sequence_id": witness["sequence_id"],
        "locus": record["locus"],
        "v_call": record["v_call"],
        "parent_sequence": sequence,
        "matched_spelling": sequence[start:stop],
        "match_layer": witness["method"],
        "match_pattern": witness["pattern"],
        "current_to_airr_method": witness["method"],
        "peptide_start": start,
        "peptide_end": stop,
        "region_spans": json.dumps(spans or []),
        "consensus_region": max(cdrs, key=cdrs.get) if cdrs else "",
        "cdr_overlap": sum(cdrs.values()),
        "framework_overlap": sum(v for k, v in overlaps.items() if k.startswith("fwr")),
        "region_context_status": "complete" if spans is not None else "unavailable_aligned_region_context",
    }


def _source_contexts(records_path: Path, by_accession: dict) -> Iterator[tuple[str, dict]]:
    record_columns = [
        "name",
        "sequence",
        "sequence_id",
        "locus",
        "v_call",
        "sequence_alignment_aa",
        *build_framework_pairs.REGION_COLUMNS,
    ]
    found = set()
    for batch in pq.ParquetFile(records_path).iter_batches(batch_size=32768, columns=record_columns):
        records = batch.to_pandas()
        for record in records.loc[records.name.isin(by_accession)].to_dict("records"):
            found.add(record["name"])
            for witness in by_accession[record["name"]]:
                yield witness["peptide"], _airr_context(witness, record, records_path)
    if missing := by_accession.keys() - found:
        raise ValueError(f"AIRR witnesses lack original source reads in {records_path}: {sorted(missing)}")


def airr_contexts(matching_dir: Path, requested: set[tuple[str, str]]) -> Iterator[tuple[str, str, dict]]:
    """Stream own-donor AIRR read contexts through accession-to-record-name joins.

    Parameters
    ----------
    matching_dir : pathlib.Path
        Completed full AIRR matching directory containing witness files.
    requested : set of tuple
        Requested (donor, literal peptide) observations.

    Yields
    ------
    tuple
        Donor, peptide and original-read context; witness hashes never replace read IDs.
    """
    for donor in sorted({donor for donor, _ in requested}):
        peptides = {peptide for candidate_donor, peptide in requested if candidate_donor == donor}
        for field in ("sequence_alignment_aa", "sequence_aa"):
            groups = defaultdict(lambda: defaultdict(list))
            path = matching_dir / "witnesses" / f"{donor}.{field}.tsv.gz"
            for frame in pd.read_csv(path, sep="\t", keep_default_na=False, chunksize=100_000):
                selected = frame.loc[
                    frame.workflow.eq("uniprot")
                    & frame.airr_donor.eq(donor)
                    & frame.sequence_field.eq(field)
                    & frame.peptide.isin(peptides)
                ]
                for witness in selected.to_dict("records"):
                    if _donor_from_path(Path(witness["source_fasta"])) != donor:
                        raise ValueError("AIRR witness source belongs to another donor")
                    groups[Path(witness["source_fasta"]).with_suffix(".records.parquet")][witness["accession"]].append(
                        witness
                    )
            for records_path, by_accession in groups.items():
                for peptide, context in _source_contexts(records_path, by_accession):
                    yield donor, peptide, context


def _complete_hits(ties: pd.DataFrame, report: Path) -> pd.DataFrame:
    if ties.empty:
        return pd.DataFrame(columns=[*REPORT_COLUMNS, "donor"])
    rows = pq.read_table(
        report,
        columns=REPORT_COLUMNS,
        filters=[
            ("Run", "in", ties.Run.unique().tolist()),
            ("Precursor.Id", "in", ties["Precursor.Id"].unique().tolist()),
        ],
    ).to_pandas()
    joined = match_report_hits(rows, ties[[*HIT_KEY, "Stripped.Sequence", "PEP"]])
    return joined[REPORT_COLUMNS].assign(donor=joined.Run.map(donor_from_run))


def _precursor_reasons(hit: dict) -> list[str]:
    reasons = []
    if hit["Modified.Sequence"] != hit["Stripped.Sequence"]:
        reasons.append("modified_precursor_not_supported")
    if int(hit["Precursor.Charge"]) < 2:
        reasons.append("precursor_charge_below_two")
    sequence = hit["Stripped.Sequence"]
    if not 2 <= len(sequence) <= 100 or not set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY"):
        reasons.append("unsupported_fragment_sequence")
    return reasons


def _eligibility(hit: dict, context: dict, owner: dict) -> list[str]:
    reasons = _precursor_reasons(hit)
    sequence = hit["Stripped.Sequence"]
    if normalize_peptide_sequence(sequence) != normalize_peptide_sequence(context["matched_spelling"]):
        reasons.append("nonliteral_airr_alignment")
    if context["region_context_status"] != "complete":
        reasons.append("unavailable_aligned_region_context")
    if not owner["projection_count"]:
        reasons.append("no_row_owned_projection")
    return reasons


def discover(config_path: Path, output_dir: Path) -> dict:
    """Write all exact ties and their source associations without selecting an example.

    Parameters
    ----------
    config_path : pathlib.Path
        Fresh figure configuration identifying report, PEP, canonical and AIRR inputs.
    output_dir : pathlib.Path
        New ignored output directory.

    Returns
    -------
    dict
        Population and association counts, with source paths and eligibility scope.
    """
    config = OmegaConf.load(config_path)
    direct, population = load_direct_population(Path(config.figure4_layout.pep_distribution_dir))
    summary = summarize_pep(direct)
    ties = direct.loc[direct.PEP.eq(summary["median_pep"])]
    report = Path(config.figure4.extended_report)
    hits = _complete_hits(ties, report)
    requested = set(zip(hits.donor, hits["Stripped.Sequence"], strict=True))
    canonical = Path(config.projection.output_dir)
    owners = {}
    if requested:
        manifest = json.loads((canonical / "01_provenance_manifest.json").read_text())
        links = _load_links(canonical / "01_peptide_mapping_evidence.tsv", {p for _, p in requested})
        paths = sorted(Path(manifest["prediction_dir"]).glob(manifest["prediction_pattern"]))
        if not paths:
            raise ValueError("Canonical selected prediction inputs are missing")
        owners = prediction_owners(paths, links, requested, manifest["mass_equiv_max_substitutions"])
    output_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(output_dir / "discovery.log")
    by_observation = defaultdict(list)
    for hit in hits.to_dict("records"):
        by_observation[hit["donor"], hit["Stripped.Sequence"]].append(hit)
    association_counts, eligible_counts, contexts = defaultdict(int), defaultdict(int), defaultdict(int)
    with (output_dir / "median_candidates.tsv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=CANDIDATE_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for donor, peptide, context in airr_contexts(Path(config.figure4.ig_input_dir), requested):
            contexts[donor, peptide] += 1
            for hit in by_observation[donor, peptide]:
                for owner in owners.get((donor, peptide), ()):
                    reasons = _eligibility(hit, context, owner)
                    key = hit["Run"], hit["Precursor.Id"]
                    association_counts[key] += 1
                    eligible_counts[key] += not reasons
                    writer.writerow(
                        {
                            **{column: hit[column] for column in REPORT_COLUMNS},
                            **owner,
                            **context,
                            "workflow": "uniprot",
                            "individual": int(donor[3:]),
                            "peptide_current": peptide,
                            "spectrum_hdf": str(
                                Path(config.mass_spectrometry.dda.hdf_directory) / (owner["raw_name"] + ".hdf")
                            ),
                            "report_path": str(report),
                            "extraction_eligible": not reasons,
                            "eligibility_reasons": json.dumps(reasons),
                        }
                    )
    hits["source_associations"] = [
        association_counts[run, precursor] for run, precursor in zip(hits.Run, hits["Precursor.Id"], strict=True)
    ]
    hits["eligible_associations"] = [
        eligible_counts[run, precursor] for run, precursor in zip(hits.Run, hits["Precursor.Id"], strict=True)
    ]
    hits["extraction_eligible"] = hits.eligible_associations.gt(0)
    hits["precursor_reasons"] = [json.dumps(_precursor_reasons(hit)) for hit in hits.to_dict("records")]
    hits["source_reasons"] = [
        json.dumps(
            [
                *(["no_own_donor_airr_read"] if not contexts[donor, peptide] else []),
                *(["no_same_donor_selected_prediction"] if not owners.get((donor, peptide)) else []),
            ]
        )
        for donor, peptide in zip(hits.donor, hits["Stripped.Sequence"], strict=True)
    ]
    hits.to_csv(output_dir / "median_hits.tsv", sep="\t", index=False)
    summary.update(
        status="candidates_discovered" if len(hits) else "no_exact_median_hit",
        source_associations=sum(association_counts.values()),
        eligible_associations=sum(eligible_counts.values()),
        report=str(report),
        config_path=str(config_path),
        acceptance_policy=population["acceptance_policy"],
        eligibility_scope="Current unmodified, charge >=2, literal/I-L aligned-region extraction inputs; library fragments and measured spectra not yet assessed",
        inventory="All exact-median Direct IG observations before donor, chemistry and context checks",
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _write_selected_source(directory: Path, config_path: Path) -> str:
    inventory = pd.read_csv(
        directory / "median_candidates.tsv", sep="\t", keep_default_na=False, float_precision="round_trip"
    )
    aligned = inventory.loc[
        inventory.region_context_status.eq("complete")
        & inventory.cdr_overlap.gt(0)
        & inventory.sequence_field.eq("sequence_alignment_aa")
        & inventory.projection_count.gt(0)
    ]
    order = [
        "Run",
        "Precursor.Id",
        "sequence_id",
        "raw_name",
        "spec_idx",
        "beam_rank",
        "chosen_direction",
        "linked_original",
    ]
    for row in aligned.sort_values(order).to_dict("records"):
        if set(json.loads(row["eligibility_reasons"])) - {"nonliteral_airr_alignment"}:
            continue
        try:
            residue_differences(
                {
                    "alignment_sequence": row["parent_sequence"],
                    "peptide_start": int(row["peptide_start"]),
                    "peptide_end": int(row["peptide_end"]),
                    "dia_sequence": row["Modified.Sequence"],
                    "matched_spelling": row["matched_spelling"],
                    "match_layer": row["match_layer"],
                }
            )
        except ValueError:
            continue
        candidate = directory / "selected_candidate.tsv"
        pd.DataFrame([row]).to_csv(candidate, sep="\t", index=False)
        (directory / "library_peptides.txt").write_text(row["Stripped.Sequence"] + "\n")
        config = OmegaConf.load(config_path)
        settings = {
            "candidates": str(candidate.resolve()),
            "library": str((directory / "library.tsv").resolve()),
            "matching_dir": str(config.figure4.ig_input_dir),
            "raw_dir": str(config.mass_spectrometry.dia.directory),
            "tolerance_ppm": 30,
            "max_fragment_error_ppm": 5,
        }
        (directory / "extraction_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        return f"Ind{row['individual']}_{row['peptide_original']}"
    raise ValueError("No exact-median Direct IG observation has a supported own-donor CDR alignment")


@app.command()
def main(
    config_path: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = typer.Option(Path("output/plasma/median_candidates"), file_okay=False),
) -> None:
    """Discover source-backed illustration candidates from a completed fresh analysis."""
    summary = discover(config_path, output_dir)
    summary["example_id"] = _write_selected_source(output_dir, config_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
