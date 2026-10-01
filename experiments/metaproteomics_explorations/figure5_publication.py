"""Publish Figure 5 validation artwork from independently owned generations."""

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from experiments.metaproteomics_explorations import figure5_pipeline as pipeline
from experiments.metaproteomics_explorations import figure5_search_results as results
from scripts.dda_search import peptide_inputs

app = typer.Typer(add_completion=False, no_args_is_help=True)
PLAN_SCHEMA = "figure5_scoped_validation_publication/v1"
PREREQUISITE_SCHEMA = "figure5_scoped_validation_registrations/v1"
STAGE = "validation-publication"
MODULE = "experiments.metaproteomics_explorations.figure5_publication"
RELATIVE = "experiments/metaproteomics_explorations/figure5_publication.py"
REPORTS = {"reinjection": "results/report/COMPLETE.json", "pooled": "summary/COMPLETE.json"}
REQUIRED_PRODUCERS = {
    RELATIVE,
    "experiments/metaproteomics_explorations/figure5_pipeline.py",
    "experiments/metaproteomics_explorations/figure5_search_results.py",
    "experiments/metaproteomics_explorations/figure5_artwork.py",
}
ARTWORK_RESOURCES = pipeline.Resources(4, 32, 2)


@dataclass(frozen=True)
class ReleasedScope:
    """Original parent, completed fan-out receipt and owned validation root.

    Parameters
    ----------
    parent : pathlib.Path
        Exact coordinator plan named by the released child's parent binding.
    receipt : pathlib.Path
        Complete FANOUT_QUEUED.json binding the released plan and job receipt.
    root : pathlib.Path
        Original scientific validation workspace, including its final report.
    """

    parent: Path
    receipt: Path
    root: Path


@dataclass(frozen=True)
class PublicationPaths:
    """New producer manifest, joined summary, plan and artwork destination.

    Parameters
    ----------
    source_manifest : pathlib.Path
        Complete SOURCE.json containing this module and the artwork producer.
    joined_summary : pathlib.Path
        Existing independent-scope reporting summary under the pooled generation.
    plan : pathlib.Path
        Unused PLAN.json beside SOURCE.json in a new provenance generation.
    output : pathlib.Path
        New artwork directory beneath the selected pooled generation.
    resources : figure5_pipeline.Resources, optional
        Explicit physical CPU, memory and wall-clock allocation for rendering.
    """

    source_manifest: Path
    joined_summary: Path
    plan: Path
    output: Path
    resources: pipeline.Resources = ARTWORK_RESOURCES


def _source(identity: dict, *, publication: bool = False) -> dict:
    pipeline._validate_identity(identity)
    manifest = pipeline._read(Path(identity["path"]))
    if manifest["status"] != "complete":
        raise ValueError("Publication requires a complete frozen source manifest")
    root = Path(manifest["source"]).resolve(strict=True)
    seen = set()
    for row in manifest["files"]:
        relative = row["relative"]
        path = (root / relative).resolve(strict=True)
        if relative in seen or not path.is_relative_to(root) or path != Path(row["snapshot"]["path"]).resolve():
            raise ValueError("Frozen publication source has ambiguous or foreign files")
        seen.add(relative)
        pipeline._validate_identity(row["snapshot"])
    required = REQUIRED_PRODUCERS if publication else {"experiments/metaproteomics_explorations/figure5_artwork.py"}
    if not required <= seen:
        raise ValueError("Frozen publication source omits required producers")
    return manifest


def _registration(scope: str, released: ReleasedScope) -> dict:
    registration = pipeline._validation_registration(released.parent, released.receipt, scope)
    _source(registration["source_manifest"])
    root = released.root.resolve(strict=True)
    run_root = Path(registration["run_root"]).resolve(strict=True)
    if root == run_root or not root.is_relative_to(run_root):
        raise ValueError("Validation root must belong to its registered original generation")
    child = pipeline._read(Path(registration["plan"]["path"]))
    report = next(row for row in child["stages"] if row["name"] == registration["report_stage"])
    declared = {Path(name).resolve() for name in report["certificates"]}
    expected = {root / REPORTS[scope], root / "execution" / registration["report_stage"] / "COMPLETE.json"}
    if not declared & expected:
        raise ValueError("Validation root does not own the registered final report stage")
    return {
        "parent": pipeline._identity(released.parent),
        "receipt": pipeline._identity(released.receipt),
        "root": str(root),
        "registration": registration,
    }


def _revalidate_registration(scope: str, value: dict) -> dict:
    for key in ("parent", "receipt"):
        pipeline._validate_identity(value[key])
    actual = _registration(
        scope,
        ReleasedScope(Path(value["parent"]["path"]), Path(value["receipt"]["path"]), Path(value["root"])),
    )
    if actual != value:
        raise ValueError("Publication registration changed its original scope ownership")
    return actual["registration"]


def _joined_summary(identity: dict, registrations: dict, checks: results._JoinChecks) -> Path:
    path = checks.validate(identity, "publication joined summary")
    summary = results._load(path)
    if (
        summary["schema"] != results.RESULTS_SCHEMA
        or summary["status"] != "complete"
        or summary["scope"] != "all"
        or summary["execution"] != "independent_scope_join"
        or summary["scientific_recomputation"] is not False
        or summary["policy"] != results.POLICY
    ):
        raise ValueError("Publication requires the complete independent-scope joined summary")
    if set(summary["inputs"]["preparations"]) != set(REPORTS) or set(summary["inputs"]["source_aggregates"]) != set(
        REPORTS
    ):
        raise ValueError("Joined summary must retain both original scientific populations")
    producers = results._producers()
    results._join_producers(summary["producers"], producers, checks)
    scopes = {}
    for scope, value in registrations.items():
        root = Path(value["registration"]["run_root"]).resolve(strict=True)
        prepared = peptide_inputs.file_identity(root / "PREPARED.json")
        if summary["inputs"]["preparations"][scope] != prepared:
            raise ValueError("Joined summary relabels a registered scientific preparation")
        aggregate = summary["inputs"]["source_aggregates"][scope]
        checks.validate(aggregate, f"publication {scope} aggregate")
        if not Path(aggregate["path"]).resolve().is_relative_to(root / "reporting"):
            raise ValueError("Joined aggregate belongs to another registered generation")
        scopes[scope] = results._join_scope(Path(aggregate["path"]).parent, scope, checks, producers)
        if scopes[scope].completed["inputs"]["prepared"] != prepared:
            raise ValueError("Joined aggregate has another scientific preparation")
    results._join_scientific_preparations(scopes["reinjection"].prepared, scopes["pooled"].prepared, checks)
    outputs = {key: row for scope in scopes.values() for key, row in scope.completed["outputs"].items()}
    reports = {
        key: row for scope in scopes.values() for key, row in scope.completed["inputs"]["search_reports"].items()
    }
    if summary["outputs"] != outputs or summary["inputs"]["search_reports"] != reports:
        raise ValueError("Joined summary changed the original report or table identities")
    root = Path(registrations["pooled"]["registration"]["run_root"]).resolve()
    if (
        summary["inputs"]["prepared"] != summary["inputs"]["preparations"]["pooled"]
        or summary["qualification"] != scopes["pooled"].prepared["qualification"]
        or not path.resolve().is_relative_to(root / "reporting")
    ):
        raise ValueError("Publication summary must belong to the selected pooled preparation")
    return root


def _native_report(scope: str, value: dict, checks: results._JoinChecks) -> dict:
    registration = value["registration"]
    certificate = Path(registration["certificate"])
    pipeline._registered_report_certificate(certificate, registration, registration["source_manifest"])
    record = pipeline._read(certificate)
    expected = Path(value["root"]) / REPORTS[scope]
    identity = None
    for output in record["outputs"]:
        path = Path(output["path"])
        if path.resolve() == expected.resolve():
            identity = peptide_inputs.file_identity(path)
        else:
            helper = pipeline._read(path)
            for native in helper["native"].values():
                if Path(native["identity"]["path"]).resolve() == expected.resolve():
                    identity = native["identity"]
    if identity is None:
        raise ValueError("Registered report did not certify its owned scientific report")
    checks.validate(identity, f"publication {scope} scientific report")
    pipeline._result_certificate(expected)
    tables = {}
    if scope == "reinjection":
        report = pipeline._read(expected)
        required = {"observations.parquet", "candidate_recovery.parquet", "peptides.parquet"}
        if not required <= set(report["outputs"]):
            raise ValueError("Reinjection report omits its complete scientific tables")
        tables = dict(report["outputs"])
        tables["per_fold.csv"] = report["fold_summary"]
        tables["preflight"] = report["preflight"]
    else:
        paths = {
            "peptides.parquet": "summary/peptides.parquet",
            "population_flow.csv": "summary/population_flow.csv",
            "examples": "spectra/examples.json",
            "pairs": "alignments/pairs.parquet",
            "loci": "alignments/loci.parquet",
        }
        tables = {
            name: peptide_inputs.file_identity(Path(value["root"]) / relative) for name, relative in paths.items()
        }
    root = Path(value["root"]).resolve()
    for name, table in tables.items():
        if not checks.validate(table, f"publication {scope} {name}").resolve().is_relative_to(root):
            raise ValueError("Scientific report table escaped its original validation scope")
    return {"certificate": pipeline._identity(certificate), "scientific_report": identity, "tables": tables}


def prepare_publication(reinjection: ReleasedScope, pooled: ReleasedScope, publication: PublicationPaths) -> Path:
    """Create an immutable publication DAG retaining both producer generations.

    Parameters
    ----------
    reinjection, pooled : ReleasedScope
        Original parent plans, complete fan-out receipts and validation roots.
        Final reports may still be queued; their exact job IDs become dependencies.
    publication : PublicationPaths
        New producer manifest, existing joined reporting summary, unused plan path
        and new artwork output beneath the selected pooled generation.

    Returns
    -------
    pathlib.Path
        Immutable plan ready for ``figure5_pipeline.submit_plan``.
    """
    registrations = {
        "reinjection": _registration("reinjection", reinjection),
        "pooled": _registration("pooled", pooled),
    }
    manifest = pipeline._identity(publication.source_manifest)
    _source(manifest, publication=True)
    checks = results._JoinChecks({})
    summary = peptide_inputs.file_identity(publication.joined_summary)
    root = _joined_summary(summary, registrations, checks)
    plan, output = publication.plan.resolve(), publication.output.resolve()
    if publication.source_manifest.parent.resolve() != plan.parent or not plan.parent.is_relative_to(
        pipeline._run_provenance(root)
    ):
        raise ValueError("Publication SOURCE and PLAN must share a new provenance generation")
    if not output.is_relative_to(root / "artwork") or output.exists():
        raise ValueError("Publication artwork must use a new destination in the selected pooled generation")
    dependencies, certificates = {}, {}
    for scope, value in registrations.items():
        registration = value["registration"]
        certificate = Path(registration["certificate"])
        if certificate.exists():
            _native_report(scope, value, checks)
        name = f"validation-{scope}"
        dependencies[name] = None if certificate.exists() else registration["job_id"]
        certificates[name] = str(certificate)
    stage = pipeline.Stage(
        STAGE,
        ("-m", MODULE, "render", "--plan", str(plan)),
        tuple(sorted(dependencies)),
        publication.resources,
        (str(plan.parent / "stages" / STAGE / "PUBLICATION.json"), str(output / "COMPLETE.json")),
        ("pypdf==6.19.0",),
    )
    configuration = {
        "schema": PLAN_SCHEMA,
        "status": "complete",
        "run_root": str(root),
        "source_manifest": manifest,
        "scoped_registrations": {"schema": PREREQUISITE_SCHEMA, "scopes": registrations},
        "joined_summary": summary,
        "output": str(output),
        "placement": asdict(pipeline.Placement(pipeline.PARTITION, ())),
        "external_dependencies": dependencies,
        "external_certificates": certificates,
        "stages": [asdict(stage)],
        "logs": str(pipeline.SHARED_ROOT.resolve() / "logs" / root.name / plan.parent.name),
    }
    pipeline._write_new(plan, configuration)
    plan.chmod(0o444)
    return plan


def _execution(plan: Path, configuration: dict) -> dict:
    if configuration["schema"] != PLAN_SCHEMA or configuration["status"] != "complete":
        raise ValueError("Unknown or incomplete scoped publication plan")
    submitted = pipeline._read(plan.parent / "SUBMITTED.json")
    if submitted["status"] != "submitted" or submitted["plan"] != pipeline._identity(plan):
        raise ValueError("Publication is not bound to its complete submitted plan")
    if submitted["jobs"][STAGE]["job_id"] != os.environ["SLURM_JOB_ID"] or os.environ["FIGURE5_STAGE"] != STAGE:
        raise ValueError("Publication must run in its own submitted stage allocation")
    stages = configuration["stages"]
    if (
        len(stages) != 1
        or stages[0]["name"] != STAGE
        or stages[0]["argv"] != ["-m", MODULE, "render", "--plan", str(plan)]
    ):
        raise ValueError("Publication plan must invoke its dedicated scoped report gate")
    source = _source(configuration["source_manifest"], publication=True)
    root = Path(source["source"]).resolve()
    if Path.cwd().resolve() != root or Path(__file__).resolve() != root / RELATIVE:
        raise ValueError("Publication producer must execute from its bound frozen snapshot")
    return source


def _artwork_outputs(output: Path, reports: dict, source: dict, checks: results._JoinChecks) -> None:
    artwork = pipeline._read(output / "COMPLETE.json")
    pipeline._result_certificate(output / "COMPLETE.json")
    if (
        artwork["inputs"]["reinjection"] != reports["reinjection"]["scientific_report"]
        or artwork["inputs"]["clustering"] != reports["pooled"]["scientific_report"]
    ):
        raise ValueError("Rendered artwork used different registered scientific reports")
    producer = Path(source["source"]) / "experiments/metaproteomics_explorations/figure5_artwork.py"
    if artwork["producer"] != peptide_inputs.file_identity(producer):
        raise ValueError("Rendered artwork used another publication producer")
    for outputs in (artwork["outputs"], artwork["fresh_data"]):
        if not outputs:
            raise ValueError("Rendered artwork omitted its completed outputs or scientific data")
        for value in outputs.values():
            if not checks.validate(value, "publication artwork output").resolve().is_relative_to(output.resolve()):
                raise ValueError("Rendered artwork output belongs to another publication")


def render_publication(plan: Path) -> Path:
    """Validate each original scope before rendering one producer-bound bundle.

    Parameters
    ----------
    plan : pathlib.Path
        Submitted immutable scoped publication plan, executed by its own stage.

    Returns
    -------
    pathlib.Path
        Publication certificate binding the reports, consumed tables and artwork.
    """
    plan = plan.resolve(strict=True)
    identity = pipeline._identity(plan)
    configuration = pipeline._read(plan)
    source = _execution(plan, configuration)
    scoped = configuration["scoped_registrations"]
    if scoped["schema"] != PREREQUISITE_SCHEMA or set(scoped["scopes"]) != set(REPORTS):
        raise ValueError("Publication requires separately registered reinjection and pooled scopes")
    registrations = scoped["scopes"]
    for scope, value in registrations.items():
        _revalidate_registration(scope, value)
    checks = results._JoinChecks({})
    root = _joined_summary(configuration["joined_summary"], registrations, checks)
    if str(root) != configuration["run_root"]:
        raise ValueError("Publication run differs from the joined pooled preparation")
    reports = {scope: _native_report(scope, value, checks) for scope, value in registrations.items()}
    output = Path(configuration["output"])
    if not output.resolve().is_relative_to(root / "artwork") or output.exists():
        raise ValueError("Publication artwork destination is not new or belongs to another generation")
    logger.info("Rendering validation from separately certified original producer generations")
    arguments = [
        sys.executable,
        "-m",
        "experiments.metaproteomics_explorations.figure5_artwork",
        "render-validation",
        "--run-root",
        str(root),
        "--reinjection-root",
        registrations["reinjection"]["root"],
        "--clustering-root",
        registrations["pooled"]["root"],
        "--output",
        str(output),
        "--producer-root",
        str(Path(source["source"]) / "figure5_assets"),
    ]
    pipeline._execute(arguments, capture=False, cwd=Path(source["source"]))
    _artwork_outputs(output, reports, source, checks)
    for path, value in list(checks.identities.items()):
        checks.validate(value, f"publication unchanged input {path}", digest=path in checks.digests)
    for scope, value in registrations.items():
        _revalidate_registration(scope, value)
    _source(configuration["source_manifest"], publication=True)
    pipeline._validate_identity(identity)
    destination = plan.parent / "stages" / STAGE / "PUBLICATION.json"
    pipeline._write_new(
        destination,
        {
            "schema": PLAN_SCHEMA,
            "status": "complete",
            "plan": identity,
            "source_manifest": configuration["source_manifest"],
            "producer": peptide_inputs.file_identity(Path(__file__)),
            "scoped_registrations": scoped,
            "joined_summary": configuration["joined_summary"],
            "reports": reports,
            "artwork": peptide_inputs.file_identity(output / "COMPLETE.json"),
            "scientific_recomputation": False,
            "scientific_scope": "publication only; original coverage states remain authoritative",
        },
    )
    destination.chmod(0o444)
    return destination


@app.command("prepare")
def prepare_cli(  # noqa: PLR0913 -- explicit original ownership and publication paths at the CLI boundary
    reinjection_parent: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    reinjection_receipt: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    reinjection_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    pooled_parent: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    pooled_receipt: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    clustering_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    source_manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    joined_summary: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    plan: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Prepare an immutable plan after both scope fan-outs have been submitted."""
    typer.echo(
        prepare_publication(
            ReleasedScope(reinjection_parent, reinjection_receipt, reinjection_root),
            ReleasedScope(pooled_parent, pooled_receipt, clustering_root),
            PublicationPaths(source_manifest, joined_summary, plan, output),
        )
    )


@app.command("render")
def render_cli(plan: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Run the original-scope report gate inside the submitted frozen producer."""
    typer.echo(render_publication(plan))


if __name__ == "__main__":
    app()
