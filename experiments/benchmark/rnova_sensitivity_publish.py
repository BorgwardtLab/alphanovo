"""Publish a linked all-75 pooled RNoVA sensitivity bundle, never a primary endpoint."""

import json
import math
import os
import shlex
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd
import typer

from experiments.benchmark import export_psm, rnova_cache
from experiments.benchmark.artifacts import file_identity
from experiments.benchmark.registry import load_datasets, load_models
from experiments.benchmark.rnova_pool_scatter import (
    _check_prediction_products,
    _check_scattered_rows,
    _validate_pool_manifest,
)
from experiments.benchmark.score import (
    HEADLINE_METRICS,
    _flatten_metric,
    metrics_artifact_status,
    metrics_provenance_path,
)
from experiments.benchmark.validate_cells import validate_native_method_limitation

app = typer.Typer(add_completion=False, help=__doc__)
POLICY = {
    "primary_replacement": False,
    "missing_primary_metrics": "unavailable_not_zero",
    "pooled_endpoint": "separate_sensitivity",
    "fdr_metrics": "excluded",
}
STAGES = ("pool", "pin", "decode", "scatter", "score")


def _read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


class _Evidence:
    """One publication's readable input inventory."""

    def __init__(self) -> None:
        self.identities: dict[Path, dict] = {}
        self.companions: set[Path] = set()

    def add(self, path: Path, *, companion: bool = False) -> dict:
        path = path.resolve(strict=True)
        if path not in self.identities:
            self.identities[path] = file_identity(path)
        if companion:
            self.companions.add(path)
        return self.identities[path]

    def require(self, record: dict) -> Path:
        path = Path(record["path"])
        self.add(path)
        return path

    def identities_in(self, value: object) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("path"), str):
                path = Path(value["path"])
                if path.is_file():
                    self.add(path)
            else:
                for child in value.values():
                    self.identities_in(child)
        elif isinstance(value, list):
            for child in value:
                self.identities_in(child)

    def document(self, path: Path) -> dict:
        self.add(path, companion=True)
        value = _read(path)
        self.identities_in(value)
        return value


def _same_path(value: str, expected: Path) -> None:
    if Path(value).resolve(strict=True) != expected.resolve(strict=True):
        raise ValueError(f"evidence path does not identify {expected}: {value}")


def _no_fdr(names: object) -> None:
    if any("fdr" in str(name).lower() for name in names):
        raise ValueError("FDR metrics are not publishable for this sensitivity endpoint")


def _metrics(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    _no_fdr(frame.columns)
    rows = []
    for record in frame.to_dict("records"):
        row = {"stratum": record.pop("species")}
        for metric, value in record.items():
            row.update(_flatten_metric(metric, value))
        _no_fdr(row)
        rows.append(row)
    result = pd.DataFrame(rows).set_index("stratum")
    if result.index.has_duplicates:
        raise ValueError(f"duplicate metric strata: {path}")
    return result


def _scoring(root: Path, evidence: _Evidence) -> tuple[Path, dict]:
    config = root / "config"
    for name in ("models.yaml", "datasets.yaml"):
        evidence.add(config / name, companion=True)
    model = load_models(config / "models.yaml")["RNoVA"]
    cell = load_datasets(config / "datasets.yaml")["ptm_holdout"]
    benchmark = root / "benchmark"
    predictions = benchmark / "predictions/RNoVA/ptm_holdout"
    metrics = benchmark / "metrics/RNoVA_ptm_holdout.csv"
    valid, detail = metrics_artifact_status(metrics, model, cell, predictions)
    if not valid:
        raise ValueError(detail)
    valid, detail = export_psm.psm_artifact_status(benchmark, model, cell, predictions)
    if not valid:
        raise ValueError(detail)
    provenance = _read(metrics_provenance_path(metrics))
    _no_fdr(provenance["scoring_metric_names"])
    for key, root_key in (
        ("prediction_files", "prediction_root"),
        ("target_hdfs", "target_hdf_root"),
        ("target_mgfs", "target_mgf_root"),
    ):
        for item in provenance[key]:
            evidence.add(Path(provenance[root_key]) / item["path"])
    evidence.identities_in(provenance["reference_repair_inputs"])
    for path in (
        metrics,
        metrics_provenance_path(metrics),
        export_psm.psm_status_path(benchmark, "RNoVA", "ptm_holdout"),
    ):
        evidence.add(path, companion=True)
    psm = export_psm.psm_path(benchmark, "RNoVA", "ptm_holdout")
    evidence.add(psm)
    _no_fdr(pd.read_csv(psm, nrows=0).columns)
    return metrics, provenance


def _native(pooled: Path, evidence: _Evidence) -> tuple[dict, dict, list[Path]]:  # noqa: C901, PLR0912 - reconcile the complete native stage evidence chain
    stages = {stage: evidence.document(pooled / f"{stage}_verification.json") for stage in STAGES}
    plans: dict[Path, dict] = {}
    pending = [Path(value.get("plan", value.get("score_plan"))["path"]) for value in stages.values()]
    while pending:
        path = pending.pop().resolve()
        if path in plans:
            continue
        plan = evidence.document(path)
        plans[path] = plan
        pending.extend(Path(plan[key]["path"]) for key in ("supersedes", "native_plan") if key in plan)
    native = plans[Path(stages["decode"]["plan"]["path"])]
    score = plans[Path(stages["score"]["score_plan"]["path"])]
    if (
        stages["scatter"]["plan"]["path"] != stages["decode"]["plan"]["path"]
        or score["native_plan"]["path"] != stages["decode"]["plan"]["path"]
    ):
        raise ValueError("pooled decode/scatter/score plans disagree")
    if stages["pool"]["plan"]["path"] != stages["pin"]["plan"]["path"]:
        raise ValueError("pooled discovery and pin plans disagree")
    if (
        native["native_policy"]["final_peptide_fdr"] is not None
        or native["native_policy"]["empirical_fdr_publication"] is not False
        or score["policy"]["primary_replacement"] is not False
        or score["policy"]["final_peptide_fdr"] is not None
    ):
        raise ValueError("native/scoring plans do not preserve the separate non-FDR endpoint")
    for document, key, path in (
        (stages["decode"], "pin", pooled / "pin_verification.json"),
        (stages["score"], "scatter", pooled / "scatter_verification.json"),
        (stages["pool"], "manifest", pooled / "pool/manifest.json"),
        (stages["pin"], "pool", pooled / "pool/manifest.json"),
        (stages["pin"], "candidate", pooled / "pin/pin/candidate.txt"),
        (stages["pin"], "pin_manifest", pooled / "pin/pin/manifest.json"),
        (stages["decode"], "predictions", pooled / "decode/predictions.csv"),
        (stages["decode"], "prediction_manifest", pooled / "decode/predictions.csv.manifest.json"),
        (stages["scatter"], "manifest", pooled / "predictions/RNoVA/ptm_holdout/manifest.json"),
    ):
        _same_path(document[key]["path"], path)
    source = Path(native["source"]["root"])
    runtime = source / "experiments/benchmark/envs/rnova/runtime_manifest.json"
    runner = source / "experiments/benchmark/envs/rnova/run_isolated_pinned.sh"
    packed = source / "experiments/benchmark/rnova_packed.py"
    curated = Path(native["curated_root"])
    pool = _validate_pool_manifest(pooled / "pool", curated)
    cache = _check_prediction_products(
        pooled / "pool/discovery_pool.mgf",
        pooled / "decode/predictions.csv",
        pooled / "decode/predictions.csv.manifest.json",
        pooled / "pin/pin/candidate.txt",
        pooled / "pin/pin/manifest.json",
        runtime,
        packed,
        runner,
    )
    for name in ("manifest.json", "candidate.txt", "candidate_evidence.json"):
        evidence.add(pooled / "pin/pin" / name, companion=True)
    evidence.add(pooled / "pin/pin/filled_peptides.csv")
    evidence.add(runtime, companion=True)
    evidence.add(pooled / "decode/predictions.csv.manifest.json", companion=True)
    evidence.add(pooled / "pool/manifest.json", companion=True)
    for name in pool["inputs"]:
        evidence.add(curated / name)
    for name in pool["outputs"]:
        evidence.add(pooled / "pool" / name)
    scatter_path = pooled / "predictions/RNoVA/ptm_holdout/manifest.json"
    evidence.add(scatter_path, companion=True)
    scatter = _read(scatter_path)
    if scatter["schema_version"] != 1 or scatter["policy"] != {
        "candidate_scope": "pooled_discovery_transfer",
        "prediction_rows": "complete_raw_stage_five",
        "fdr_filter": "none",
    }:
        raise ValueError("unexpected pooled scatter policy")
    for key, path in {
        "pool_manifest": pooled / "pool/manifest.json",
        "pooled_prediction": pooled / "decode/predictions.csv",
        "prediction_manifest": pooled / "decode/predictions.csv.manifest.json",
        "candidate": pooled / "pin/pin/candidate.txt",
        "pin_manifest": pooled / "pin/pin/manifest.json",
    }.items():
        if key in scatter["sources"]:
            _same_path(scatter["sources"][key], path)
    _same_path(scatter["sources"]["curated_root"], curated)
    producers = [Path(item["path"]) for plan in plans.values() for item in plan["producers"]]
    _check_scattered_rows(
        pooled / "pool",
        pooled / "decode/predictions.csv",
        curated,
        scatter_path.parent,
    )
    if stages["scatter"]["counts"] != scatter["counts"] or cache["artifact"]["rows"] != pool["effective_inputs"]:
        raise ValueError("native stage counts disagree")
    return native, scatter, producers


def _comparison(  # noqa: C901, PLR0912, PLR0915 - reconcile independent endpoint evidence and every comparison row
    pooled: Path, primary: Path, plan: dict, evidence: _Evidence
) -> tuple[pd.DataFrame, list[dict]]:
    if plan["schema_version"] != 1 or plan["policy"] != {
        "pooled_endpoint": "separate_sensitivity",
        "primary_replacement": False,
        "missing_primary": "unavailable_not_zero",
        "fdr_metrics": "excluded",
    }:
        raise ValueError("invalid comparison plan policy")
    _same_path(plan["primary_product_plan"]["path"], primary / "plan.json")
    _same_path(plan["pooled_score"]["path"], pooled / "score_verification.json")
    _same_path(plan["inputs"]["primary_inventory"], primary / "inventory.json")
    evidence.add(primary / "inventory.json", companion=True)
    inventory = _read(primary / "inventory.json")
    primary_plan = _read(primary / "plan.json")
    if primary_plan["schema_version"] not in {7, 8}:
        raise ValueError("unsupported primary product schema")
    for key in ("native_selection", "native_limitations"):
        _same_path(inventory[key]["path"], Path(primary_plan[key]["path"]))
    if inventory["prediction_bindings"] != primary_plan["prediction_bindings"]:
        raise ValueError("primary prediction assignments differ from the declared product generation")
    evidence.identities_in(inventory["native_selection"])
    limitations_path = evidence.require(inventory["native_limitations"])
    limitations = evidence.document(limitations_path)
    if limitations["native_selection"]["path"] != inventory["native_selection"]["path"]:
        raise ValueError("method limitations belong to another native selection")
    primary_metrics, primary_provenance = _scoring(primary, evidence)
    pooled_metrics, pooled_provenance = _scoring(pooled / "scoring", evidence)
    for key, path in (("primary_metrics", primary_metrics), ("pooled_metrics", pooled_metrics)):
        value = plan["inputs"][key]
        _same_path(value["path"] if isinstance(value, dict) else value, path)
    manifest = evidence.require(plan["inputs"]["ptm_manifest"])
    evidence.add(manifest, companion=True)
    population = pd.read_csv(manifest)
    if not population["built"].isin([True, False]).all():
        raise ValueError("invalid built-strata flags")
    population = population[population["built"]].sort_values("stratum")
    strata = set(population["stratum"])
    if len(population) != 75 or len(strata) != 75:
        raise ValueError("expected the complete all-75 built-strata inventory")
    tasks = [
        row
        for row in inventory["tasks"]
        if (row["wave"], row["model"], row["cell"]) == ("benchmark-full", "RNoVA", "ptm_holdout")
    ]
    statuses = {row["run"]: row["status"] for row in tasks}
    if len(tasks) != 75 or set(statuses) != strata:
        raise ValueError("primary inventory does not cover exactly all 75 strata")
    declared = {(item["plan"]["path"], item["task_index"]): item for item in limitations["entries"]}
    limited = {
        (row["plan"], row["task_index"]): row["method_limitation"]
        for row in tasks
        if row["status"] == "native_method_limited"
    }
    if set(limited) != set(declared):
        raise ValueError("primary unavailable rows differ from the exact declared limitation set")
    evidence.identities_in(tasks)
    predictions = []
    for row in tasks:
        prediction = Path(row["output"])
        if row["status"] == "available":
            predictions.append(prediction)
            if not prediction.is_file():
                raise FileNotFoundError(f"available primary task has no prediction output: {prediction}")
        elif row["status"] == "native_method_limited":
            limitation = validate_native_method_limitation(row["method_limitation"])
            if limitation["plan"]["path"] != row["plan"] or limitation["task_index"] != row["task_index"]:
                raise ValueError("method limitation identifies another primary task")
            evidence.identities_in(limitation)
            if prediction.exists():
                raise ValueError("unavailable primary task has prediction evidence")
        else:
            raise ValueError(f"unpublishable primary outcome: {row['run']}: {row['status']}")
    available = {row["run"] for row in tasks if row["status"] == "available"}
    primary_frame, pooled_frame = _metrics(primary_metrics), _metrics(pooled_metrics)
    if set(primary_frame.index) != available or set(pooled_frame.index) != strata:
        raise ValueError("metric availability differs from exact native inventory")
    for provenance, expected in ((primary_provenance, available), (pooled_provenance, strata)):
        if {Path(item["path"]).stem for item in provenance["prediction_files"]} != expected:
            raise ValueError("scoring prediction inventory does not match endpoint availability")
    for provenance, expected_paths in (
        (primary_provenance, {path.resolve() for path in predictions}),
        (pooled_provenance, {(pooled / "predictions/RNoVA/ptm_holdout" / f"{key}.csv").resolve() for key in strata}),
    ):
        actual_paths = {
            (Path(provenance["prediction_root"]) / item["path"]).resolve() for item in provenance["prediction_files"]
        }
        if actual_paths != expected_paths:
            raise ValueError("scoring did not consume the declared endpoint's native predictions")
    comparison = Path(plan["output"]).resolve(strict=True)
    sidecar = evidence.document(comparison.with_suffix(".json"))
    expected_inputs = [
        primary_metrics,
        metrics_provenance_path(primary_metrics),
        pooled_metrics,
        metrics_provenance_path(pooled_metrics),
        primary / "inventory.json",
        manifest,
    ]
    if sidecar["schema_version"] != 1 or sidecar["policy"] != POLICY or sidecar["rows"] != 75:
        raise ValueError("invalid comparison sidecar policy or row count")
    if [item["path"] for item in sidecar["inputs"]] != [str(path.resolve()) for path in expected_inputs]:
        raise ValueError("comparison does not identify the declared endpoint inputs")
    _same_path(sidecar["output"]["path"], comparison)
    metrics = {key: value for key, value in HEADLINE_METRICS.items() if key != "fdr_recall"}
    expected = []
    for record in population.to_dict("records"):
        stratum = record["stratum"]
        row = {
            "stratum": stratum,
            "modification": record["modification"],
            "n_spectra": int(record["psms_emitted"]),
            "primary_status": statuses[stratum],
            "pooled_status": "available",
            "primary_protocol": "independent_per_stratum_discovery",
            "pooled_protocol": "all_strata_pooled_discovery_transfer",
        }
        for short, metric in metrics.items():
            p = float(primary_frame.loc[stratum, metric]) if stratum in available else float("nan")
            s = float(pooled_frame.loc[stratum, metric])
            if not math.isfinite(s) or (stratum in available and not math.isfinite(p)):
                raise ValueError("available native endpoint has nonfinite metrics")
            row.update({f"primary_{short}": p, f"pooled_{short}": s, f"pooled_minus_primary_{short}": s - p})
        expected.append(row)
    observed = pd.read_csv(comparison)
    _no_fdr(observed.columns)
    pd.testing.assert_frame_equal(observed, pd.DataFrame(expected), check_dtype=False, rtol=1e-12, atol=1e-14)
    evidence.add(comparison, companion=True)
    return population, tasks


@app.command()
def publish(  # noqa: C901, PLR0915 - one atomic publication with explicit regeneration recipes
    pooled_root: Path = typer.Option(..., "--pooled-root"),
    primary_product_root: Path = typer.Option(..., "--primary-product-root"),
    comparison_plan: Path = typer.Option(..., "--comparison-plan"),
    out_dir: Path = typer.Option(..., "--out-dir"),
) -> None:
    """Publish the separately labeled pooled sensitivity and its evidence.

    Parameters
    ----------
    pooled_root : Path
        Completed pooled campaign with immutable native and scoring proofs.
    primary_product_root : Path
        Independently addressed primary product generation.
    comparison_plan : Path
        Frozen comparison plan binding this primary generation to pooled scores.
    out_dir : Path
        Fresh destination for the linked publication and reproduction bundle.
    """
    if os.path.lexists(out_dir):
        raise FileExistsError(f"fresh output directory required: {out_dir}")
    pooled, primary = pooled_root.resolve(strict=True), primary_product_root.resolve(strict=True)
    comparison_plan = comparison_plan.resolve(strict=True)
    out_dir = out_dir.absolute()
    evidence = _Evidence()
    plan = evidence.document(comparison_plan)
    native, scatter, producers = _native(pooled, evidence)
    population, tasks = _comparison(pooled, primary, plan, evidence)
    _same_path(
        plan["inputs"]["ptm_manifest"]["path"],
        Path(native["curated_root"]) / "manifest.csv",
    )
    strata = set(population["stratum"])
    if set(scatter["outputs"]) != {f"{stratum}.csv" for stratum in strata} or set(scatter["per_stratum"]) != strata:
        raise ValueError("scatter does not cover the complete built population")
    counts = population.set_index("stratum")["psms_emitted"].astype(int).to_dict()
    if any(scatter["per_stratum"][key]["rows"] != count for key, count in counts.items()):
        raise ValueError("scatter per-stratum denominators differ from the built population")
    psm_path = pooled / "scoring/benchmark/psm/RNoVA_ptm_holdout.csv"
    psm = pd.read_csv(psm_path, usecols=["species", "spectrum_id"])
    if psm.groupby("species").size().to_dict() != counts or psm.duplicated(["species", "spectrum_id"]).any():
        raise ValueError("pooled PSM population has missing/duplicate spectrum identities")
    score_stage = _read(pooled / "score_verification.json")
    for key, path in (
        ("metrics", pooled / "scoring/benchmark/metrics/RNoVA_ptm_holdout.csv"),
        ("metrics_provenance", pooled / "scoring/benchmark/metrics/RNoVA_ptm_holdout.csv.provenance.json"),
        ("psm", psm_path),
        ("psm_status", psm_path.with_suffix(".status.json")),
    ):
        _same_path(score_stage[key]["path"], path)
    if score_stage["metric_strata"] != 75 or score_stage["psm_rows"] != len(psm):
        raise ValueError("pooled score verification denominator mismatch")
    preparation = evidence.document(pooled / "scoring/preparation.json")
    _same_path(preparation["scatter_manifest"]["path"], pooled / "predictions/RNoVA/ptm_holdout/manifest.json")
    producers.extend(Path(item["path"]) for item in plan["producers"])
    producers.extend([Path(__file__).resolve(), Path(rnova_cache.__file__).resolve()])
    producers.extend(
        Path(__file__).with_name(name)
        for name in (
            "artifacts.py",
            "rnova_pool_scatter.py",
            "rnova_discovery_pool.py",
            "score.py",
            "export_psm.py",
            "registry.py",
            "validate_cells.py",
        )
    )
    for path in producers:
        evidence.add(path, companion=True)
    copies = {
        "pooled_vs_primary.csv": Path(plan["output"]).resolve(strict=True),
        "pooled_metrics.csv": pooled / "scoring/benchmark/metrics/RNoVA_ptm_holdout.csv",
        "primary_metrics.csv": primary / "benchmark/metrics/RNoVA_ptm_holdout.csv",
    }
    targets = [out_dir / name for name in (*copies, "evidence.zip", "producer_map.json")]
    required_inputs = [evidence.identities[path] for path in sorted(evidence.identities)]
    out_dir.mkdir(parents=True, exist_ok=False)
    artifacts = []
    for name, path in copies.items():
        target = out_dir / name
        shutil.copyfile(path, target)
        artifacts.append({"relative_path": name, "source": evidence.add(path), "published": file_identity(target)})
    companions = []
    with zipfile.ZipFile(out_dir / "evidence.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, path in enumerate(sorted(evidence.companions)):
            # Keep large source inventories/native plans linked rather than duplicating them.
            if evidence.add(path)["size"] > 2_000_000:
                continue
            member = f"{index:04d}/{path.name}"
            archive.write(path, member)
            companions.append({"member": member, "source": evidence.add(path)})
    source = Path(native["source"]["root"])
    primary_source = Path(_read(primary / "plan.json")["source"])
    compare = pooled / "producers/compare.py"
    score_producer = pooled / "producers/score-v2.py"
    runtime = source / "experiments/benchmark/envs/rnova/runtime_manifest.json"
    runner = source / "experiments/benchmark/envs/rnova/run_isolated_pinned.sh"
    regenerate = [
        {
            "stage": "pool",
            "cwd": str(source),
            "argv": [
                sys.executable,
                "-B",
                "-m",
                "experiments.benchmark.rnova_discovery_pool",
                native["curated_root"],
                str(out_dir / "regenerated-pool"),
            ],
        },
        {
            "stage": "pin",
            "cwd": str(source),
            "requires": ["allocated compatible GPU and native Pixi runtime"],
            "argv": [
                "/fs/home/hartout/.pixi/bin/pixi",
                "run",
                "--frozen",
                "--no-install",
                "--manifest-path",
                str(source / "experiments/benchmark/envs/pixi.toml"),
                "--environment",
                "rnova",
                "bash",
                str(runner),
                "pin",
                str(pooled / "pool/discovery_pool.mgf"),
                str(out_dir / "regenerated-pin"),
            ],
        },
        {
            "stage": "decode",
            "cwd": str(source),
            "requires": ["allocated L40S GPU", "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID", "NVIDIA MPS"],
            "argv": [
                "bash",
                str(pooled / "producers/packed-l40-v3.sbatch"),
                str(source),
                str(pooled / "pool/discovery_pool.mgf"),
                str(pooled / "pin/pin"),
                str(out_dir / "regenerated-decode"),
            ],
        },
        {
            "stage": "scatter",
            "cwd": str(source),
            "argv": [
                sys.executable,
                "-B",
                "-m",
                "experiments.benchmark.rnova_pool_scatter",
                str(pooled / "pool"),
                str(pooled / "decode/predictions.csv"),
                str(pooled / "decode/predictions.csv.manifest.json"),
                str(pooled / "pin/pin/candidate.txt"),
                str(pooled / "pin/pin/manifest.json"),
                str(runtime),
                str(source / "experiments/benchmark/rnova_packed.py"),
                str(runner),
                native["curated_root"],
                str(out_dir / "regenerated-scatter"),
            ],
        },
        {
            "stage": "pooled_score",
            "cwd": str(source),
            "argv": [
                sys.executable,
                "-B",
                str(score_producer),
                str(source),
                native["curated_root"],
                str(pooled / "predictions/RNoVA/ptm_holdout"),
                str(out_dir / "regenerated-scoring"),
                "--workers",
                "8",
            ],
        },
        {
            "stage": "comparison",
            "cwd": str(primary_source),
            "argv": [
                sys.executable,
                "-B",
                str(compare),
                str(copies["primary_metrics.csv"]),
                str(copies["pooled_metrics.csv"]),
                str(primary / "inventory.json"),
                str(Path(native["curated_root"]) / "manifest.csv"),
                str(out_dir / "regenerated-comparison.csv"),
            ],
        },
        {
            "stage": "publication",
            "cwd": str(Path(__file__).resolve().parents[2]),
            "argv": [
                sys.executable,
                "-m",
                "experiments.benchmark.rnova_sensitivity_publish",
                "--pooled-root",
                str(pooled),
                "--primary-product-root",
                str(primary),
                "--comparison-plan",
                str(comparison_plan),
                "--out-dir",
                str(out_dir.with_name(out_dir.name + "-reproduced")),
            ],
        },
    ]
    for item in regenerate:
        item["environment"] = {"PYTHONPATH": item["cwd"], "PYTHONDONTWRITEBYTECODE": "1"}
        item["shell"] = (
            f"cd {shlex.quote(item['cwd'])} && env "
            + shlex.join([f"{key}={value}" for key, value in item["environment"].items()])
            + " "
            + shlex.join(item["argv"])
        )
    payload = {
        "schema_version": 1,
        "bundle_kind": "linked reproduction bundle; external inputs required",
        "endpoint": "all-75 pooled RNoVA discovery sensitivity",
        "policy": POLICY,
        "pooled_root": str(pooled),
        "primary_product_root": str(primary),
        "comparison_plan": evidence.add(comparison_plan),
        "rows": 75,
        "primary_unavailable": [row for row in tasks if row["status"] != "available"],
        "artifacts": artifacts,
        "evidence_archive": file_identity(out_dir / "evidence.zip"),
        "companions": companions,
        "producers": [evidence.identities[path.resolve()] for path in sorted(set(producers))],
        "required_inputs": required_inputs,
        "regeneration_contract": "Each command regenerates its named stage into a fresh destination using the recorded upstream paths; native GPU reruns need not be bitwise identical. No command submits a job or recreates historical verification documents.",
        "limitations": [
            "Pooled product records retain paths and row counts, not runtime or checkpoint attestations.",
            "Stage documents retain declared plans and outcomes, not authenticated scheduler attestations.",
            "Internal native discovery filter evidence is retained only as provenance; no final-peptide or empirical FDR metric is published.",
            "This linked bundle requires the original paths and external raw/checkpoint/runtime inputs; it is not a self-contained native rerun environment.",
            "No held-out, prospective, training-independence, calibration-selection or biological-validation claim is made; Figure 2 is unchanged.",
        ],
    }
    (out_dir / "producer_map.json").write_text(json.dumps(payload, indent=2) + "\n")
    incomplete = next((target for target in targets if not target.is_file() or target.stat().st_size == 0), None)
    if incomplete is not None:
        raise ValueError(f"publication output is missing or empty: {incomplete}")
    typer.echo(out_dir / "producer_map.json")


if __name__ == "__main__":
    app()
