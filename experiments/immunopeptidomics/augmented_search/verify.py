"""Audit all 91 per-run FragPipe search-confirmation outputs."""

import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/search_confirmation"
)
BUNDLE_ROOT = ROOT.parent
TASKS = ROOT / "tasks.tsv"
SOURCE_MANIFEST = BUNDLE_ROOT / "manifest.tsv"
SUMMARY_COLUMNS = [
    "line",
    "hla_class",
    "rawbase",
    "prediction_rows",
    "length_eligible_prediction_rows",
    "psm_rows",
    "source_prediction_psm_rows",
    "source_prediction_literal_psm_rows",
    "source_prediction_unique_peptides",
    "source_prediction_synthetic_primary_psm_rows",
    "synthetic_primary_psm_rows",
    "synthetic_primary_unique_peptides",
    "peptide_rows",
    "ion_rows",
    "max_psm_qvalue",
    "psm_sha256",
    "peptide_sha256",
    "ion_sha256",
]
IDENTIFIED_SPECTRUM_COLUMNS = [
    "line",
    "hla_class",
    "rawbase",
    "spectrum",
    "spec_idx",
    "charge",
    "prediction_score",
    "qvalue",
    "literal_match",
    "synthetic_fasta_primary",
]
REQUIRED_PSM_COLUMNS = {
    "Spectrum",
    "Peptide",
    "Qvalue",
    "Is Decoy",
    "Protein",
    "Protein ID",
}
REQUIRED_PREDICTION_COLUMNS = {
    "spec_idx",
    "beam_rank",
    "peptide_prediction_detokenized_unmodified",
    "score",
}
REQUIRED_FRAGGER_PARAMS = {
    "database_name": None,
    "digest_min_length": "8",
    "digest_max_length": "25",
    "num_enzyme_termini": "0",
    "precursor_mass_lower": "-6",
    "precursor_mass_upper": "6",
    "fragment_mass_tolerance": "20",
    "isotope_error": "0/1",
    "output_format": "pepXML_pin",
}
HASH_CHUNK_BYTES = 16 * 1024 * 1024


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one materialized file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(HASH_CHUNK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    """Publish UTF-8 text atomically beside its destination."""
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_tasks() -> list[dict[str, str]]:
    """Load the contiguous one-based task manifest."""
    with TASKS.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 91 or [row["line"] for row in rows] != [str(i) for i in range(1, 92)]:
        raise ValueError("tasks.tsv is not the expected contiguous 91-row manifest")
    return rows


def load_source_manifest() -> dict[str, Path]:
    """Map every audited run to the predictions made for its source spectra."""
    with SOURCE_MANIFEST.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 91 or [row["line"] for row in rows] != [str(i) for i in range(1, 92)]:
        raise ValueError("source manifest is not the expected contiguous 91-row manifest")
    paths = {row["rawbase"]: Path(row["prediction_csv"]) for row in rows}
    if len(paths) != len(rows):
        raise ValueError("source manifest contains duplicate rawbase values")
    return paths


def load_predictions(path: Path) -> dict[int, tuple[str, str]]:
    """Load one top-beam AlphaNovo prediction per source spectrum."""
    predictions: dict[int, tuple[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_PREDICTION_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"prediction table lacks required columns {sorted(missing)}: {path}")
        for row in reader:
            if int(row["beam_rank"]) != 0:
                raise ValueError(f"prediction table contains a non-top-beam row: {path}")
            spec_idx = int(row["spec_idx"])
            if spec_idx in predictions:
                raise ValueError(f"prediction table contains duplicate spec_idx {spec_idx}: {path}")
            predictions[spec_idx] = (
                row["peptide_prediction_detokenized_unmodified"],
                row["score"],
            )
    return predictions


def normalize_il(sequence: str) -> str:
    """Normalize isobaric leucine and isoleucine for sequence comparison."""
    return sequence.replace("L", "I")


def spectrum_spec_idx(spectrum: str, rawbase: str) -> int:
    """Extract and validate the raw scan index encoded by a FragPipe spectrum ID."""
    prefix = f"{rawbase}."
    if not spectrum.startswith(prefix):
        raise ValueError(f"spectrum {spectrum!r} does not belong to run {rawbase!r}")
    parts = spectrum.removeprefix(prefix).split(".")
    if len(parts) != 3 or parts[0] != parts[1] or not all(part.isdigit() for part in parts):
        raise ValueError(f"unexpected FragPipe spectrum identifier: {spectrum!r}")
    return int(parts[0])


def count_table_rows(path: Path) -> int:
    """Count data rows in a tabular output while preserving an empty-table result."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        if next(reader, None) is None:
            raise ValueError(f"table has no header: {path}")
        return sum(1 for _ in reader)


def load_fragger_params(path: Path, expected_database: str) -> None:
    """Validate the effective MSFragger settings that control this search."""
    params: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        params[key.strip()] = value.split("#", 1)[0].strip()
    expected = dict(REQUIRED_FRAGGER_PARAMS)
    expected["database_name"] = expected_database
    mismatches = {
        key: {"expected": value, "actual": params.get(key)}
        for key, value in expected.items()
        if params.get(key) != value
    }
    if mismatches:
        raise ValueError(f"effective MSFragger settings disagree in {path}: {mismatches}")


def summarize_psms(
    path: Path,
    task: dict[str, str],
    prediction_path: Path,
) -> tuple[dict[str, int | float], list[dict[str, str]]]:
    """Validate target PSMs and identify exact same-spectrum AlphaNovo predictions."""
    predictions = load_predictions(prediction_path)
    synthetic_rows = 0
    synthetic_peptides: set[str] = set()
    source_prediction_rows = 0
    source_prediction_literal_rows = 0
    source_prediction_synthetic_rows = 0
    source_prediction_peptides: set[str] = set()
    match_rows: list[dict[str, str]] = []
    max_qvalue = 0.0
    psm_rows = 0
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = REQUIRED_PSM_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"PSM table lacks required columns {sorted(missing)}: {path}")
        for row in reader:
            psm_rows += 1
            if row["Is Decoy"].lower() != "false":
                raise ValueError(f"final PSM table contains a decoy row: {path}")
            qvalue = float(row["Qvalue"])
            if qvalue > 0.010000000001:
                raise ValueError(f"final PSM q-value exceeds 1%: {qvalue} in {path}")
            max_qvalue = max(max_qvalue, qvalue)
            synthetic_primary = "alphanovo_" in row["Protein"] or "alphanovo_" in row["Protein ID"]
            if synthetic_primary:
                synthetic_rows += 1
                synthetic_peptides.add(normalize_il(row["Peptide"]))

            spec_idx = spectrum_spec_idx(row["Spectrum"], task["rawbase"])
            prediction = predictions.get(spec_idx)
            if prediction is None:
                continue
            prediction_sequence, prediction_score = prediction
            if normalize_il(prediction_sequence) != normalize_il(row["Peptide"]):
                continue
            literal_match = prediction_sequence == row["Peptide"]
            source_prediction_rows += 1
            source_prediction_literal_rows += int(literal_match)
            source_prediction_synthetic_rows += int(synthetic_primary)
            source_prediction_peptides.add(normalize_il(row["Peptide"]))
            match_rows.append(
                {
                    "line": task["line"],
                    "hla_class": task["hla_class"],
                    "rawbase": task["rawbase"],
                    "spectrum": row["Spectrum"],
                    "spec_idx": str(spec_idx),
                    "charge": row["Spectrum"].rsplit(".", maxsplit=1)[1],
                    "prediction_score": prediction_score,
                    "qvalue": row["Qvalue"],
                    "literal_match": str(literal_match).lower(),
                    "synthetic_fasta_primary": str(synthetic_primary).lower(),
                }
            )
    stats: dict[str, int | float] = {
        "prediction_rows": len(predictions),
        "length_eligible_prediction_rows": sum(
            sequence.isalpha() and sequence.isupper() and 8 <= len(sequence) <= 25
            for sequence, _ in predictions.values()
        ),
        "psm_rows": psm_rows,
        "source_prediction_psm_rows": source_prediction_rows,
        "source_prediction_literal_psm_rows": source_prediction_literal_rows,
        "source_prediction_unique_peptides": len(source_prediction_peptides),
        "source_prediction_synthetic_primary_psm_rows": source_prediction_synthetic_rows,
        "synthetic_primary_psm_rows": synthetic_rows,
        "synthetic_primary_unique_peptides": len(synthetic_peptides),
        "max_psm_qvalue": max_qvalue,
    }
    return stats, match_rows


def summarize_task(
    task: dict[str, str],
    prediction_path: Path,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Validate and summarize one completed per-run result."""
    output_dir = Path(task["output_dir"])
    experiment = task["rawbase"].replace("-", "_")
    result_dir = output_dir / experiment
    psm_path = result_dir / "psm.tsv"
    peptide_path = result_dir / "peptide.tsv"
    ion_path = result_dir / "ion.tsv"
    for path in (psm_path, peptide_path, ion_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"required completed output is absent or empty: {path}")
    load_fragger_params(output_dir / "fragger.params", task["decoy_fasta"])
    psm_stats, match_rows = summarize_psms(psm_path, task, prediction_path)
    summary = {
        "line": task["line"],
        "hla_class": task["hla_class"],
        "rawbase": task["rawbase"],
        "prediction_rows": str(psm_stats["prediction_rows"]),
        "length_eligible_prediction_rows": str(psm_stats["length_eligible_prediction_rows"]),
        "psm_rows": str(psm_stats["psm_rows"]),
        "source_prediction_psm_rows": str(psm_stats["source_prediction_psm_rows"]),
        "source_prediction_literal_psm_rows": str(psm_stats["source_prediction_literal_psm_rows"]),
        "source_prediction_unique_peptides": str(psm_stats["source_prediction_unique_peptides"]),
        "source_prediction_synthetic_primary_psm_rows": str(psm_stats["source_prediction_synthetic_primary_psm_rows"]),
        "synthetic_primary_psm_rows": str(psm_stats["synthetic_primary_psm_rows"]),
        "synthetic_primary_unique_peptides": str(psm_stats["synthetic_primary_unique_peptides"]),
        "peptide_rows": str(count_table_rows(peptide_path)),
        "ion_rows": str(count_table_rows(ion_path)),
        "max_psm_qvalue": f"{psm_stats['max_psm_qvalue']:.12g}",
        "psm_sha256": sha256_file(psm_path),
        "peptide_sha256": sha256_file(peptide_path),
        "ion_sha256": sha256_file(ion_path),
    }
    return summary, match_rows


def main() -> None:
    """Validate all outputs and publish atomic per-run and aggregate audits."""
    tasks = load_tasks()
    prediction_paths = load_source_manifest()
    if set(prediction_paths) != {task["rawbase"] for task in tasks}:
        raise ValueError("search task and source-prediction manifests describe different runs")
    task_results = [summarize_task(task, prediction_paths[task["rawbase"]]) for task in tasks]
    summaries = [result[0] for result in task_results]
    matches = [match for result in task_results for match in result[1]]
    classes = Counter(summary["hla_class"] for summary in summaries)
    summed_columns = (
        "prediction_rows",
        "length_eligible_prediction_rows",
        "psm_rows",
        "source_prediction_psm_rows",
        "source_prediction_literal_psm_rows",
        "source_prediction_synthetic_primary_psm_rows",
        "synthetic_primary_psm_rows",
        "peptide_rows",
        "ion_rows",
    )
    totals = {key: sum(int(summary[key]) for summary in summaries) for key in summed_columns}
    totals["identified_spectra"] = totals["source_prediction_psm_rows"]
    totals["source_prediction_psm_rate_of_length_eligible"] = (
        totals["source_prediction_psm_rows"] / totals["length_eligible_prediction_rows"]
    )
    totals["source_prediction_psm_rate_of_all"] = totals["source_prediction_psm_rows"] / totals["prediction_rows"]
    by_hla_class = {
        hla_class: {
            key: sum(int(summary[key]) for summary in summaries if summary["hla_class"] == hla_class)
            for key in summed_columns
        }
        for hla_class in sorted(classes)
    }
    for class_totals in by_hla_class.values():
        class_totals["source_prediction_psm_rate_of_length_eligible"] = (
            class_totals["source_prediction_psm_rows"] / class_totals["length_eligible_prediction_rows"]
        )
        class_totals["source_prediction_psm_rate_of_all"] = (
            class_totals["source_prediction_psm_rows"] / class_totals["prediction_rows"]
        )

    summary_lines = ["\t".join(SUMMARY_COLUMNS)]
    summary_lines.extend("\t".join(summary[column] for column in SUMMARY_COLUMNS) for summary in summaries)
    write_text_atomic(ROOT / "results_summary.tsv", "\n".join(summary_lines) + "\n")
    spectrum_lines = ["\t".join(IDENTIFIED_SPECTRUM_COLUMNS)]
    spectrum_lines.extend("\t".join(match[column] for column in IDENTIFIED_SPECTRUM_COLUMNS) for match in matches)
    write_text_atomic(ROOT / "identified_spectra.tsv", "\n".join(spectrum_lines) + "\n")
    audit: dict[str, Any] = {
        "status": "complete",
        "runs_expected": 91,
        "runs_complete": len(summaries),
        "runs_by_class": dict(classes),
        "tasks_sha256": sha256_file(TASKS),
        "source_manifest_sha256": sha256_file(SOURCE_MANIFEST),
        "tool_manifest_sha256": sha256_file(ROOT / "tools" / "search-tool.sha256"),
        "totals": totals,
        "by_hla_class": by_hla_class,
        "identified_spectra_file": "identified_spectra.tsv",
        "confirmation_definition": (
            "A final target PSM at global 1% PSM FDR matching the AlphaNovo top-beam "
            "assignment for that same raw scan after I/L normalization."
        ),
        "length_eligible_prediction_definition": (
            "An uppercase AlphaNovo sequence 8-25 residues long, matching the effective "
            "MSFragger nonspecific digest bounds; this does not assert exact FASTA representation."
        ),
        "interpretation_limit": (
            "AlphaNovo candidates were generated from the same spectra being searched. "
            "The results are search confirmations, not independently controlled discoveries."
        ),
    }
    write_text_atomic(ROOT / "results_audit.json", json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
