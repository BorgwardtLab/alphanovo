"""Prepare one audited FragPipe search task per PXD006939 extended FASTA."""

import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

BUNDLE_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta")
SEARCH_ROOT = BUNDLE_ROOT / "search_confirmation"
SOURCE_MANIFEST = BUNDLE_ROOT / "manifest.tsv"
SOURCE_AUDIT = BUNDLE_ROOT / "audit.json"
WORKFLOW_TEMPLATE = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/searches/workflows/chong2018_repro_fdr01.workflow"
)
WORKFLOW_SHA256 = "2c5a2d2266837d2b07b5b35370e3af85ab278105263be45630406a9f883b9550"
CONTAINER_SOURCE = "docker://fcyucn/fragpipe@sha256:1cebb59deb448a433f8faf90380cb0051f3eca60d55b8c2627d5d929e8688ebe"
FRAGPIPE_TOOLS = Path("/fs/pool/pool-mann-projects/Lebedev/tools/fragpipe-23.1/tools")
SEARCH_TOOL_MANIFEST = SEARCH_ROOT / "tools" / "search-tool.sha256"
EXPECTED_RUNS_BY_CLASS = {"hla1": 51, "hla2": 40}
HASH_CHUNK_BYTES = 16 * 1024 * 1024
SOURCE_COLUMNS = [
    "line",
    "hla_class",
    "rawbase",
    "prediction_csv",
    "source_hdf",
    "raw_file",
    "reference_fasta",
    "output_fasta",
    "summary_json",
]
TASK_COLUMNS = [
    "line",
    "hla_class",
    "rawbase",
    "raw_file",
    "raw_bytes",
    "target_fasta",
    "target_sha256",
    "target_bytes",
    "target_records",
    "appended_records",
    "decoy_fasta",
    "workflow",
    "fp_manifest",
    "output_dir",
]


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 of one file using a size-bounded read loop."""
    size_bytes = path.stat().st_size
    chunk_count = (size_bytes + HASH_CHUNK_BYTES - 1) // HASH_CHUNK_BYTES
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for _ in range(chunk_count):
            block = handle.read(HASH_CHUNK_BYTES)
            if not block:
                raise ValueError(f"{path} ended before its observed size")
            digest.update(block)
        if handle.read(1):
            raise ValueError(f"{path} grew while it was hashed")
    return digest.hexdigest()


def _load_json_object(path: Path) -> dict[str, Any]:
    """Load one JSON object and reject every other top-level shape."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return payload


def _write_text_atomic(path: Path, text: str) -> None:
    """Publish UTF-8 text atomically beside its destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _read_source_rows() -> list[dict[str, str]]:
    """Read the audited bundle manifest with exact schema and numbering."""
    with SOURCE_MANIFEST.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != SOURCE_COLUMNS:
            raise ValueError(f"unexpected source manifest columns: {reader.fieldnames}")
        rows = list(reader)
    expected_lines = [str(index) for index in range(1, len(rows) + 1)]
    if [row["line"] for row in rows] != expected_lines:
        raise ValueError("source manifest lines are not contiguous and one-based")
    rawbases = [row["rawbase"] for row in rows]
    if len(rawbases) != len(set(rawbases)):
        raise ValueError("source manifest contains duplicate rawbase values")
    return rows


def _validate_audit(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Validate the completed aggregate audit against the source manifest."""
    audit = _load_json_object(SOURCE_AUDIT)
    expected_runs = sum(EXPECTED_RUNS_BY_CLASS.values())
    if audit.get("status") != "complete" or audit.get("errors") != []:
        raise ValueError("extended FASTA audit is not complete")
    for key in ("runs_expected", "runs_manifest", "runs_complete"):
        if int(audit[key]) != expected_runs:
            raise ValueError(f"audit {key} is not {expected_runs}")
    if audit.get("runs_by_class") != EXPECTED_RUNS_BY_CLASS:
        raise ValueError("audit class counts disagree with the required 51/40 split")
    if len(rows) != expected_runs:
        raise ValueError(f"manifest contains {len(rows)} rows; expected {expected_runs}")
    return audit


def _validate_workflow() -> str:
    """Pin and validate the exact Chong-2018 reproduction workflow."""
    if _sha256_file(WORKFLOW_TEMPLATE) != WORKFLOW_SHA256:
        raise ValueError("reproduction workflow digest changed")
    text = WORKFLOW_TEMPLATE.read_text(encoding="utf-8")
    required = {
        "database.decoy-tag=rev_",
        "ionquant.run-ionquant=false",
        "msbooster.run-msbooster=true",
        "msfragger.digest_min_length=8",
        "msfragger.digest_max_length=25",
        "msfragger.misc.fragger.precursor-charge-lo=1",
        "msfragger.misc.fragger.precursor-charge-hi=5",
        "msfragger.num_enzyme_termini=0",
        "msfragger.misc.slice-db=8",
        "percolator.run-percolator=true",
        "phi-report.filter=--sequential --prot 1 --pepxml 0.01 --ion 0.01 --psm 0.01",
    }
    lines = set(text.splitlines())
    missing = sorted(required - lines)
    if missing:
        raise ValueError(f"reproduction workflow lacks required settings: {missing}")
    if sum(line.startswith("database.db-path=") for line in lines) != 1:
        raise ValueError("reproduction workflow must contain exactly one database.db-path")
    return text


def _validate_source_row(row: dict[str, str]) -> tuple[dict[str, Any], Path, Path]:
    """Authenticate one manifest row against its summary and materialized files."""
    raw_file = Path(row["raw_file"])
    target_fasta = Path(row["output_fasta"])
    summary_path = Path(row["summary_json"])
    for path in (raw_file, target_fasta, summary_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if raw_file.stem != row["rawbase"]:
        raise ValueError(f"rawbase/raw path mismatch on line {row['line']}")
    summary = _load_json_object(summary_path)
    if summary.get("status") != "complete":
        raise ValueError(f"incomplete FASTA summary on line {row['line']}")
    if summary.get("rawbase") != row["rawbase"] or summary.get("hla_class") != row["hla_class"]:
        raise ValueError(f"FASTA summary identity mismatch on line {row['line']}")
    output = summary.get("output")
    if not isinstance(output, dict) or not Path(str(output.get("path"))).samefile(target_fasta):
        raise ValueError(f"FASTA summary output mismatch on line {row['line']}")
    if int(output["bytes"]) != target_fasta.stat().st_size:
        raise ValueError(f"FASTA size mismatch on line {row['line']}")
    if _sha256_file(target_fasta) != output["sha256"]:
        raise ValueError(f"FASTA digest mismatch on line {row['line']}")
    return summary, raw_file, target_fasta


def _render_workflow(template: str, decoy_fasta: Path) -> str:
    """Replace only the pinned workflow's database path."""
    lines = template.splitlines()
    indexes = [index for index, line in enumerate(lines) if line.startswith("database.db-path=")]
    if len(indexes) != 1:
        raise ValueError("workflow database replacement is not singular")
    lines[indexes[0]] = f"database.db-path={decoy_fasta}"
    return "\n".join(lines) + "\n"


def _build_task(row: dict[str, str], template: str) -> tuple[dict[str, str], dict[str, int]]:
    """Validate one source row and materialize its per-run search inputs."""
    summary, raw_file, target_fasta = _validate_source_row(row)
    output = summary["output"]
    stem = f"{int(row['line']):03d}_{row['rawbase']}"
    decoy_fasta = SEARCH_ROOT / "db" / stem / "database.fas"
    workflow = SEARCH_ROOT / "workflows" / f"{stem}.workflow"
    fp_manifest = SEARCH_ROOT / "manifests" / f"{stem}.fp-manifest"
    output_dir = SEARCH_ROOT / "out" / stem
    _write_text_atomic(workflow, _render_workflow(template, decoy_fasta))
    _write_text_atomic(fp_manifest, f"{raw_file}\t{row['rawbase']}\t\tDDA\n")
    task = {
        "line": row["line"],
        "hla_class": row["hla_class"],
        "rawbase": row["rawbase"],
        "raw_file": str(raw_file),
        "raw_bytes": str(raw_file.stat().st_size),
        "target_fasta": str(target_fasta),
        "target_sha256": str(output["sha256"]),
        "target_bytes": str(output["bytes"]),
        "target_records": str(output["records"]),
        "appended_records": str(output["appended_records"]),
        "decoy_fasta": str(decoy_fasta),
        "workflow": str(workflow),
        "fp_manifest": str(fp_manifest),
        "output_dir": str(output_dir),
    }
    totals = {"bytes": int(output["bytes"]), "records": int(output["records"])}
    return task, totals


def main() -> None:
    """Validate the bundle and publish the exact 91-task search manifest."""
    rows = _read_source_rows()
    audit = _validate_audit(rows)
    template = _validate_workflow()
    tasks: list[dict[str, str]] = []
    totals = Counter[str]()
    classes = Counter(row["hla_class"] for row in rows)
    for row in rows:
        task, row_totals = _build_task(row, template)
        tasks.append(task)
        totals.update(row_totals)
    if dict(classes) != EXPECTED_RUNS_BY_CLASS:
        raise ValueError(f"manifest class counts disagree: {dict(classes)}")
    if totals["bytes"] != int(audit["output_bytes"]):
        raise ValueError("validated FASTA bytes disagree with audit.json")
    if totals["records"] != int(audit["output_records"]):
        raise ValueError("validated FASTA records disagree with audit.json")
    lines = ["\t".join(TASK_COLUMNS)]
    lines.extend("\t".join(task[column] for column in TASK_COLUMNS) for task in tasks)
    _write_text_atomic(SEARCH_ROOT / "tasks.tsv", "\n".join(lines) + "\n")
    provenance = {
        "status": "prepared",
        "tasks": len(tasks),
        "runs_by_class": EXPECTED_RUNS_BY_CLASS,
        "source_manifest": str(SOURCE_MANIFEST),
        "source_manifest_sha256": _sha256_file(SOURCE_MANIFEST),
        "source_audit": str(SOURCE_AUDIT),
        "source_audit_sha256": _sha256_file(SOURCE_AUDIT),
        "workflow_template": str(WORKFLOW_TEMPLATE),
        "workflow_sha256": WORKFLOW_SHA256,
        "container_source": CONTAINER_SOURCE,
        "fragpipe_tools": str(FRAGPIPE_TOOLS),
        "search_tool_manifest": str(SEARCH_TOOL_MANIFEST),
        "search_tool_manifest_sha256": _sha256_file(SEARCH_TOOL_MANIFEST),
        "interpretation_limit": (
            "Each FASTA was selected from AlphaNovo predictions on the same raw file being searched; "
            "target-decoy FDR does not remove this data-dependent candidate-selection bias."
        ),
    }
    _write_text_atomic(SEARCH_ROOT / "provenance.json", json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"tasks": len(tasks), "classes": dict(classes), "totals": dict(totals)}))


if __name__ == "__main__":
    main()
