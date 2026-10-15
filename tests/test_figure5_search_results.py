"""Fresh intact report acceptance, chemistry, source ownership and reductions."""

import csv
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from alphanovo.cli import dda_search
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import figure5_search_results as results
from experiments.metaproteomics_explorations import reinjection_screen as screen
from scripts.dda_search import native_hits, peptide_inputs

PARENT = "MPEPTIDEKPEPTIDEK"
AN = "a|alphanovo_1"
PSM_FIELDS = (
    "Spectrum",
    "Peptide",
    "Modified Peptide",
    "Charge",
    "Protein",
    "Mapped Proteins",
    "Probability",
    "Assigned Modifications",
    "Calculated Peptide Mass",
    "Calibrated Observed Mass",
    "Observed M/Z",
    "Retention",
    "Protein Start",
)
PEPTIDE_FIELDS = ("Peptide", "Protein", "Mapped Proteins", "Assigned Modifications", "Probability")
ION_FIELDS = ("Peptide Sequence", "Modified Sequence", "Charge", "Protein", "Mapped Proteins", "Probability")


def _tsv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _json(path, value):
    path.write_text(json.dumps(value))


def _psm(sequence="PEPTIDEK", scan=1, protein="reference", mapped="", assigned="", modified="", charge=2):
    return {
        "Spectrum": f"run.{scan:05}.{scan:05}.{charge}",
        "Peptide": sequence,
        "Modified Peptide": modified,
        "Charge": str(charge),
        "Protein": protein,
        "Mapped Proteins": mapped,
        "Assigned Modifications": assigned,
        "Probability": "0.99",
        "Calculated Peptide Mass": "927.4549",
        "Calibrated Observed Mass": "927.4549",
        "Observed M/Z": "464.7347",
        "Retention": "1200.25",
        "Protein Start": "3",
    }


def _peptide(sequence="PEPTIDEK", protein="reference", mapped="", assigned=""):
    return {
        "Peptide": sequence,
        "Protein": protein,
        "Mapped Proteins": mapped,
        "Assigned Modifications": assigned,
        "Probability": "0.99",
    }


def _ion(row):
    return {
        "Peptide Sequence": row["Peptide"],
        "Modified Sequence": row["Modified Peptide"],
        "Charge": row["Charge"],
        "Protein": row["Protein"],
        "Mapped Proteins": row["Mapped Proteins"],
        "Probability": "0.99",
    }


def _reports(stage, psms, peptides=None, ions=None):
    _tsv(stage / "psm.tsv", PSM_FIELDS, psms)
    _tsv(
        stage / "peptide.tsv",
        PEPTIDE_FIELDS,
        peptides
        if peptides is not None
        else [
            _peptide(row["Peptide"], row["Protein"], row["Mapped Proteins"], row["Assigned Modifications"])
            for row in psms
        ],
    )
    _tsv(stage / "ion.tsv", ION_FIELDS, ions if ions is not None else [_ion(row) for row in psms])


def _workflow(database):
    fields = dda_search.WORKFLOW_REQUIREMENTS | {
        "database.db-path": str(database),
        "msfragger.misc.slice-db": "1",
        "msfragger.table.fix-mods": "0.0,X,true,-1; 0.0,C-Term Protein,true,-1; 57.02146,C (cysteine),true,-1",
        "msfragger.table.var-mods": "15.9949,M,true,3; 42.0106,[^,true,1",
        "phi-report.filter": "--psm 0.01 --ion 0.01 --pep 0.01",
        "msfragger.run-msfragger": "true",
    }
    return fields, "\n".join(f"{key}={value}" for key, value in fields.items()) + "\n"


def _native_forms(java, adapter, parameters, output, *, source_specific=True):
    assert java.is_file()
    assert adapter.is_file()
    assert source_specific
    database = Path(peptide_inputs._parameters(parameters)["database_name"])
    records = []
    protein = ""
    for line in database.read_text().splitlines():
        if line.startswith(">"):
            protein = line[1:].split()[0]
            continue
        assert line.startswith("XK")
        sequence = line[2:]
        sites_list = ((), (1,)) if sequence.startswith("M") else ((),)
        for sites in sites_list:
            form = screen.ReferenceForm(
                protein, sequence, ";".join(screen.OXIDATION for _ in sites), ";".join(map(str, sites))
            )
            records.append(
                {
                    "sequence": sequence,
                    "acetyl": False,
                    "oxidation_sites": sites,
                    "neutral_mass": screen.form_neutral_mass(form),
                    "occurrences": [
                        {"protein_id": protein, "start0": 2, "end0": len(sequence) + 2, "protein_nterm": False}
                    ],
                }
            )
    output.write_text("".join(json.dumps(record) + "\n" for record in records))
    return output


def _search_fixture(root, name, java):
    stage = root / "searches" / name
    stage.mkdir(parents=True)
    source = root / f"{name}.faa"
    augmented = not name.endswith("standard")
    source.write_text(
        ">reference description\nMMPEPTIDEKPEPTIDEK\n>rev_reference\nKEDITPEPKEDITPEPMM\n"
        + (f">{AN} samples=discovery\n{PARENT}\n>rev_{AN}\n{PARENT[::-1]}\n" if augmented else "")
    )
    config_path = root / f"{name}.yaml"
    OmegaConf.save(OmegaConf.create({"paths": {"output_dir": str(stage)}}), config_path)
    database = peptide_inputs.prepare_database(source, stage / "database/target_decoy.faa")
    settings, workflow = _workflow(source)
    workflow_path = stage / "frozen.workflow"
    workflow_path.write_text(workflow.replace(str(source), database["path"]))
    original = root / f"{name}.params"
    original.write_text(
        Path("tests/test_data/msfragger_intact.params")
        .read_text()
        .replace("database_name =\n", f"database_name = {source}\n")
    )
    executed = stage / "fragger.params"
    executed.write_text(original.read_text().replace(str(source), database["path"]))
    adapter = stage / "adapter.jar"
    adapter.write_bytes(b"fixture searched adapter")
    tools = stage / "tools"
    tools.mkdir()
    (tools / "MSFragger-4.1.jar").symlink_to(adapter)
    command = ["fragpipe", "--config-tools-folder", str(tools)]
    manifest = stage / "search.fp-manifest"
    manifest.write_text("/searched/private/run.mzML\tstool\t\tDDA\n")
    native_proof = stage / "native-proof.json"
    _json(native_proof, {"status": "complete", "engine_index_reused": True, "native_readback_identical": True})
    proof = {"adapter": peptide_inputs.file_identity(adapter), "proofs": [peptide_inputs.file_identity(native_proof)]}
    _json(stage / "intact_index_proofs.json", proof)
    bindings = {
        "target_decoy_fasta": peptide_inputs.file_identity(source),
        "java": peptide_inputs.file_identity(java),
        "adapter_source": peptide_inputs.file_identity(peptide_inputs.ADAPTER_SOURCE),
        "adapter_entrypoint_source": peptide_inputs.file_identity(peptide_inputs.FRAGPIPE_ENTRYPOINT),
        "peptide_input_source": peptide_inputs.file_identity(Path(peptide_inputs.__file__)),
    }
    outputs = {
        "search_database": database,
        "adapter": peptide_inputs.file_identity(adapter),
        "parameters": peptide_inputs.file_identity(executed),
        "workflow": peptide_inputs.file_identity(workflow_path),
        "search_manifest": peptide_inputs.file_identity(manifest),
        "intact_index_proofs": peptide_inputs.file_identity(stage / "intact_index_proofs.json"),
    }
    completed = {"status": "complete", "inputs": bindings, "outputs": outputs, "command": command}
    _json(stage / "COMPLETE.json", completed)
    _json(
        stage / "LAUNCH.json", {"inputs": bindings, "command": command, "search_manifest": outputs["search_manifest"]}
    )
    _reports(stage, [_psm(PARENT, protein=AN)] if augmented else [_psm()])
    return {
        "name": name,
        "runs": 1,
        "run_stems": ["run"],
        "config": peptide_inputs.file_identity(config_path),
        "database": bindings["target_decoy_fasta"],
        "native_parameters": peptide_inputs.file_identity(original),
        "frozen_inputs": bindings,
        "settings": settings,
        "originals": {"target_decoy": bindings["target_decoy_fasta"]},
    }


@pytest.fixture
def generation(tmp_path, monkeypatch):
    root = tmp_path / "generation"
    root.mkdir()
    java = root / "java"
    java.write_text("fixture Java executable")
    rows = [_search_fixture(root, name, java) for name in results.EXPECTED_SEARCHES]
    prepared = {
        "schema": "fig5_intact_search_preparation/v1",
        "status": "complete",
        "searches": rows,
        "qualification": ["historical screening; no recertified absence"],
    }
    _json(root / "PREPARED.json", prepared)
    profile = root / "PROFILE.json"
    _json(profile, {"status": "complete", "production_memory_gate_passed": True})
    for row in rows:
        stage = root / "searches" / row["name"]
        complete = results._load(stage / "COMPLETE.json")
        _json(
            stage / "MATCHED_COMPLETE.json",
            {
                "status": "complete",
                "name": row["name"],
                "runs": row["runs"],
                "qualification": prepared["qualification"],
                "preparation": peptide_inputs.file_identity(root / "PREPARED.json"),
                "full_shard_profile": peptide_inputs.file_identity(profile),
                "search": peptide_inputs.file_identity(stage / "COMPLETE.json"),
                "matched_native_settings": {
                    "original": row["native_parameters"],
                    "executed": complete["outputs"]["parameters"],
                    "equal_except": ["database_name", "num_threads"],
                },
            },
        )

    def collect(stage, *, adapter, parameters, database, parts):
        assert parts == 1
        assert adapter == peptide_inputs.file_identity(stage / "adapter.jar")
        assert peptide_inputs._parameters(parameters)["database_name"] == database["path"]
        proof_path = stage / "native-proof.json"
        proof = results._load(proof_path)
        if proof != {"status": "complete", "engine_index_reused": True, "native_readback_identical": True}:
            raise ValueError("fixture native reuse proof failed")
        return [peptide_inputs.file_identity(proof_path)]

    monkeypatch.setattr(peptide_inputs, "collect_index_proofs", collect)
    monkeypatch.setattr(peptide_inputs, "native_forms", _native_forms)
    return SimpleNamespace(root=root, prepared=prepared, stage=lambda name: root / "searches" / name)


def test_reinjection_literal_intersection_precedes_normalization(generation):
    name = "crossfit_A_standard"
    stage = generation.stage(name)
    psms = [
        _psm("PEPTIDEK", 1),
        _psm("PEPTLDEK", 2),
        _psm("PEPTIDEK", 3, charge=3),
        _psm("PEPTIDEK", 4, modified="PEP[+1]TIDEK"),
    ]
    _reports(stage, psms, peptides=[_peptide("PEPTIDEK")], ions=[_ion(psms[0]), _ion(psms[1])])
    complete = results._load(results.prepare_search(generation.root, name))
    accepted = pd.read_parquet(complete["outputs"]["accepted"]["path"])
    assert accepted.scan.tolist() == [1]
    assert accepted.normalized_sequence.tolist() == ["PEPTIDEK"]
    assert complete["counts"]["excluded_decoy_or_literal_intersection"] == 3
    assert json.loads(accepted.iloc[0].psm_raw)["Probability"] == "0.99"
    assert accepted.iloc[0].retention == 1200.25


def test_pooled_acceptance_and_whole_parent_localized_form_audit(generation):
    name = "pooled_augmented"
    psms = [
        _psm("PEPTIDEK", 1, mapped=AN),
        _psm(PARENT, 2, protein=AN),
        _psm(PARENT, 3, protein=AN, assigned="1M(15.9949)", modified="M[147]PEPTIDEKPEPTIDEK"),
        _psm(PARENT, 4, protein=AN, assigned="N-term(42.0106)", modified="n[43]MPEPTIDEKPEPTIDEK"),
        _psm("PEPTIDEK", 5, protein=AN),
        _psm("PEPTIDEK", 6, protein="unknown"),
    ]
    _reports(generation.stage(name), psms, peptides=[_peptide(PARENT, AN)], ions=[])
    complete = results._load(results.prepare_search(generation.root, name))
    frame = pd.read_parquet(complete["outputs"]["accepted"]["path"])
    assert frame.scan.tolist() == [1, 2, 3, 4, 5, 6]
    assert frame.appended_assignment.tolist() == [False, True, True, False, False, False]
    assert frame.primary_reference_assignment.tolist() == [True, False, False, False, False, False]
    assert frame.primary_unresolved_assignment.tolist() == [False, False, False, True, True, True]
    assert not frame.ion_report_member.any()
    assert json.loads(frame.iloc[0].rejected_appended_protein_ids) == [AN]
    assert complete["counts"]["rejected_an_assignments"] == 3
    products = pd.read_parquet(complete["outputs"]["searchable_products"]["path"])
    assert products.sequence.tolist() == [normalize_peptide_sequence(PARENT)]
    assert json.loads(products.iloc[0].native_oxidation_sites) == [[], [1]]
    assert complete["native_inventory_counts"]["retained_decoys"] == 1


@pytest.mark.parametrize("change", ["scientific_settings", "source_database", "native_reuse", "certificate", "launch"])
def test_changed_actual_search_or_proofs_fail_before_publication(generation, change):
    stage = generation.stage("crossfit_A_augmented")
    if change == "scientific_settings":
        path = stage / "fragger.params"
        path.write_text(path.read_text().replace("allowed_missed_cleavage_1 = 2", "allowed_missed_cleavage_1 = 1"))
    elif change == "source_database":
        path = generation.root / "crossfit_A_augmented.faa"
        path.write_text(path.read_text().replace(PARENT, "APEPTIDEKPEPTIDEK"))
    elif change == "native_reuse":
        _json(
            stage / "native-proof.json",
            {"status": "complete", "engine_index_reused": False, "native_readback_identical": True},
        )
    elif change == "certificate":
        value = results._load(stage / "MATCHED_COMPLETE.json")
        value["runs"] = 2
        _json(stage / "MATCHED_COMPLETE.json", value)
    else:
        value = results._load(stage / "LAUNCH.json")
        value["command"] = ["another-engine"]
        _json(stage / "LAUNCH.json", value)
    with pytest.raises((ValueError, KeyError)):
        results.prepare_search(generation.root, "crossfit_A_augmented")
    assert not (generation.root / "reporting/searches/crossfit_A_augmented/COMPLETE.json").exists()


def _reuse_original(generation, name):
    stage = generation.stage(name)
    original = generation.root / "original_native" / name
    original.parent.mkdir()
    stage.rename(original)
    completed = results._load(original / "COMPLETE.json")
    for label, identity in completed["outputs"].items():
        path = Path(identity["path"])
        moved = original / path.relative_to(stage)
        if label in {"workflow", "parameters"}:
            moved.write_text(moved.read_text().replace(str(stage), str(original)))
        completed["outputs"][label] = peptide_inputs.file_identity(moved)
    selected = original / "tools/MSFragger-4.1.jar"
    selected.unlink()
    selected.symlink_to(original / "adapter.jar")
    proof = results._load(original / "intact_index_proofs.json")
    proof["adapter"] = completed["outputs"]["adapter"]
    proof["proofs"] = [peptide_inputs.file_identity(original / "native-proof.json")]
    _json(original / "intact_index_proofs.json", proof)
    completed["outputs"]["intact_index_proofs"] = peptide_inputs.file_identity(original / "intact_index_proofs.json")
    frozen = generation.root / f"{name}.workflow"
    row = next(row for row in generation.prepared["searches"] if row["name"] == name)
    frozen.write_text("\n".join(f"{key}={value}" for key, value in row["settings"].items()) + "\n")
    acquisition = generation.root / "original_acquisitions/run.mzML"
    acquisition.parent.mkdir()
    acquisition.write_text("<mzML>original complete raw population</mzML>")
    manifest = generation.root / f"{name}.fp-manifest"
    manifest.write_text(f"{acquisition}\tstool\t\tDDA\n")
    completed["inputs"].update(
        {
            "fragpipe_workflow": peptide_inputs.file_identity(frozen),
            "fragpipe_manifest": peptide_inputs.file_identity(manifest),
            "acquisition_0": peptide_inputs.file_identity(acquisition),
        }
    )
    fragpipe_binary = generation.root / "fragpipe"
    fragpipe_binary.write_text("fixture original FragPipe executable\n")
    completed["inputs"]["fragpipe"] = peptide_inputs.file_identity(fragpipe_binary)
    completed["command"] = [
        "fragpipe",
        "--config-tools-folder",
        str(original / "tools"),
        "--workflow",
        completed["outputs"]["workflow"]["path"],
        "--manifest",
        completed["outputs"]["search_manifest"]["path"],
        "--workdir",
        str(original),
    ]
    _json(original / "COMPLETE.json", completed)
    _json(original / "LAUNCH.json", {"inputs": completed["inputs"], "command": completed["command"]})
    return original, completed, row


def _reuse_raw_population(stage, original):
    old_directory, new_directory = original / "stool", stage / "stool"
    old_directory.mkdir()
    new_directory.mkdir()
    item, files = {"run": "run", "experiment": "stool"}, {"run": "run"}
    for kind, suffix in (("pin", ".pin"), ("pepxml", ".pepXML")):
        source, target = old_directory / ("run" + suffix), new_directory / ("run" + suffix)
        contents = "native scoring rows before corrected ownership\n"
        source.write_text(contents)
        shutil.copyfile(source, target)
        before = peptide_inputs.file_identity(target)
        target.write_text("native scoring rows with corrected ownership\n")
        item[kind] = {
            "original": peptide_inputs.file_identity(source),
            "private_input": before,
            "corrected": peptide_inputs.file_identity(target),
        }
        counts = (
            {"rows": 2, "pepxml_joined_rows": 1, "pepxml_unjoined_rows": 1}
            if kind == "pin"
            else {"hits": 1, "pin_joined_hits": 1, "pin_unjoined_hits": 0}
        )
        files[kind] = {
            "input": before,
            "output": item[kind]["corrected"],
            "counts": counts,
            "score_fingerprint": hashlib.sha256(b"unchanged native scoring and chemical forms").hexdigest(),
        }
    return [item], [files]


def _reuse_outputs(stage, old, row):
    database = stage / "database/target_decoy.faa"
    database.parent.mkdir()
    database.symlink_to(old["outputs"]["search_database"]["path"])
    parameters = stage / "fragger.params"
    original_parameters = Path(old["outputs"]["parameters"]["path"])
    parameter_changes = native_hits._rewrite_fields(
        original_parameters, parameters, {"database_name": str(database), "num_threads": "2"}
    )
    workflow = stage / "search.workflow"
    source_workflow = Path(old["inputs"]["fragpipe_workflow"]["path"])
    workflow_changes = native_hits._rewrite_fields(
        source_workflow, workflow, {"database.db-path": str(database), "msfragger.run-msfragger": "false"}
    )
    adapter = stage / "adapter.jar"
    adapter.write_bytes(b"new offered-form inventory adapter")
    manifest = stage / "search.fp-manifest"
    raw = stage / "retired_execution_inputs/run.mzML"
    raw.parent.mkdir()
    shutil.copyfile(old["inputs"]["acquisition_0"]["path"], raw)
    private_raw = peptide_inputs.file_identity(raw)
    manifest.write_text(f"{raw}\tstool\t\tDDA\n")
    raw.unlink()
    forms = stage / "native_assignment_inventory.jsonl"
    forms.write_text(json.dumps({"protein": AN, "form": [PARENT, [], False]}) + "\n")
    outputs = {
        "search_database": old["outputs"]["search_database"],
        "parameters": peptide_inputs.file_identity(parameters),
        "workflow": peptide_inputs.file_identity(workflow),
        "adapter": peptide_inputs.file_identity(adapter),
        "search_manifest": peptide_inputs.file_identity(manifest),
        "assignment_inventory": peptide_inputs.file_identity(forms),
    }
    return outputs, {"parameters": parameter_changes, "workflow": workflow_changes}, {"acquisition_0": private_raw}


def _reuse_assignment_audit(stage, inputs, outputs, files):
    audit = {
        "schema": "dda_native_assignments/v1",
        "status": "complete",
        "rows_dropped": 0,
        "inputs": {
            "parameters": outputs["parameters"],
            "adapter": outputs["adapter"],
            "database": outputs["search_database"],
            "producer": inputs["protein_assignment_source"],
            "peptide_inputs_producer": inputs["peptide_input_source"],
            "assignment_files_producer": inputs["assignment_files_producer"],
            "file_relations_producer": inputs["file_relations_producer"],
            "java": inputs["java"],
        },
        "files": files,
        "label_counts": {"before": {"1": 2}, "after": {"1": 1, "-1": 1}},
        "inventory": {"offered_forms": outputs["assignment_inventory"]},
        "rejected_owners": {"AN": 1},
    }
    _json(stage / "NATIVE_ASSIGNMENTS.json", audit)
    return audit


def _seal_reuse_generation(generation, row, completed):
    row["frozen_inputs"] = completed["inputs"]
    _json(generation.root / "PREPARED.json", generation.prepared)
    for current in generation.prepared["searches"]:
        path = generation.stage(current["name"]) / "MATCHED_COMPLETE.json"
        matched = results._load(path)
        matched["preparation"] = peptide_inputs.file_identity(generation.root / "PREPARED.json")
        if current["name"] == row["name"]:
            matched["search"] = peptide_inputs.file_identity(generation.stage(row["name"]) / "COMPLETE.json")
            matched["matched_native_settings"]["executed"] = completed["outputs"]["parameters"]
        _json(path, matched)


@pytest.fixture
def reuse_generation(generation):
    name = "crossfit_A_augmented"
    original, old, row = _reuse_original(generation, name)
    stage = generation.stage(name)
    stage.mkdir()
    census, files = _reuse_raw_population(stage, original)
    outputs, changes, execution_inputs = _reuse_outputs(stage, old, row)
    case = SimpleNamespace(
        generation=generation,
        root=generation.root,
        name=name,
        stage=stage,
        original=original,
        old=old,
        row=row,
        census=census,
        files=files,
        outputs=outputs,
        changes=changes,
        execution_inputs=execution_inputs,
    )
    _reuse_native_certificate(case)
    _reuse_confidence_certificate(case)
    shutil.copyfile(original / "MATCHED_COMPLETE.json", stage / "MATCHED_COMPLETE.json")
    _seal_reuse_generation(generation, row, case.completed)
    return case


def _reuse_native_certificate(case):
    stage, original, old, outputs = case.stage, case.original, case.old, case.outputs
    producers = native_hits._producer_bindings()
    original_records = {
        "original_complete": peptide_inputs.file_identity(original / "COMPLETE.json"),
        "original_launch": peptide_inputs.file_identity(original / "LAUNCH.json"),
        "original_index_proofs": old["outputs"]["intact_index_proofs"],
    }
    inputs = old["inputs"] | original_records | producers
    case.audit = _reuse_assignment_audit(stage, inputs, outputs, case.files)
    case.inputs = inputs
    outputs["assignment_proof"] = peptide_inputs.file_identity(stage / "NATIVE_ASSIGNMENTS.json")
    case.reuse = {
        "schema": native_hits.SCHEMA,
        "status": "prepared",
        "execution": native_hits.EXECUTION,
        "scoring_recomputed": False,
        "scientific_workflow_unchanged": True,
        "rows_dropped": 0,
        "inputs": original_records,
        "original_search_inputs": old["inputs"],
        "original_search_outputs": old["outputs"],
        "producers": producers,
        "outputs": dict(outputs),
        "execution_changes": case.changes,
        "native_hit_population": case.census,
        "acquisition_count": 1,
    }
    _json(stage / "REUSED_NATIVE_SEARCH.json", case.reuse)
    outputs["native_hit_reuse"] = peptide_inputs.file_identity(stage / "REUSED_NATIVE_SEARCH.json")


def _reuse_confidence_certificate(case):
    stage, outputs = case.stage, case.outputs
    tools = stage / "tools"
    tools.mkdir()
    (tools / "MSFragger-4.1.jar").symlink_to(outputs["adapter"]["path"])
    case.launch = {
        "schema": native_hits.SCHEMA,
        "execution": native_hits.EXECUTION,
        "inputs": case.inputs,
        "outputs": dict(outputs),
        "execution_inputs": case.execution_inputs,
        "execution_inputs_retained": False,
        "command": [
            case.inputs["fragpipe"]["path"],
            "--workflow",
            outputs["workflow"]["path"],
            "--manifest",
            outputs["search_manifest"]["path"],
            "--workdir",
            str(stage),
            "--config-tools-folder",
            str(tools),
        ],
    }
    _json(stage / "LAUNCH.json", case.launch)
    outputs["launch"] = peptide_inputs.file_identity(stage / "LAUNCH.json")
    _reports(stage / "stool", [_psm(PARENT, protein=AN)])
    case.completed = {
        "schema": native_hits.SCHEMA,
        "status": "complete",
        "execution": native_hits.EXECUTION,
        "scoring_recomputed": False,
        "rows_dropped": 0,
        "inputs": case.inputs,
        "outputs": outputs,
        "native_hit_population": case.census,
        "execution_changes": case.changes,
        "execution_inputs": case.execution_inputs,
        "execution_inputs_retained": False,
        "command": case.launch["command"],
        "reports": {
            str(path.relative_to(stage)): peptide_inputs.file_identity(path) for path in (stage / "stool").glob("*.tsv")
        },
    }
    _json(stage / "COMPLETE.json", case.completed)


def test_honest_native_hit_reuse_reports_retain_original_scoring_and_fresh_acceptance(reuse_generation, monkeypatch):
    case = reuse_generation
    calls = []
    validate = peptide_inputs.validate_index_proof_manifest

    def record(stage, *args):
        calls.append(stage)
        return validate(stage, *args)

    monkeypatch.setattr(peptide_inputs, "validate_index_proof_manifest", record)
    certificate = results._load(results.prepare_search(case.root, case.name))
    accepted = pd.read_parquet(certificate["outputs"]["accepted"]["path"])
    assert calls == [case.original]
    assert accepted.primary_appended_assignment.tolist() == [True]
    assert accepted.sequence.tolist() == [PARENT]
    assert certificate["inputs"]["original_complete"] == case.completed["inputs"]["original_complete"]
    assert certificate["inputs"]["assignment_proof"] == case.completed["outputs"]["assignment_proof"]
    assert not (case.stage / "intact_index_proofs.json").exists()
    assert not Path(case.completed["execution_inputs"]["acquisition_0"]["path"]).exists()


def _rebind_reuse_fixture(case):
    outputs = case.completed["outputs"]
    for name, filename in (
        ("assignment_proof", "NATIVE_ASSIGNMENTS.json"),
        ("assignment_inventory", "native_assignment_inventory.jsonl"),
        ("workflow", "search.workflow"),
        ("parameters", "fragger.params"),
        ("search_manifest", "search.fp-manifest"),
    ):
        outputs[name] = peptide_inputs.file_identity(case.stage / filename)
    case.reuse["outputs"] = {key: value for key, value in outputs.items() if key not in {"native_hit_reuse", "launch"}}
    _json(case.stage / "REUSED_NATIVE_SEARCH.json", case.reuse)
    outputs["native_hit_reuse"] = peptide_inputs.file_identity(case.stage / "REUSED_NATIVE_SEARCH.json")
    case.launch["outputs"] = {key: value for key, value in outputs.items() if key != "launch"}
    _json(case.stage / "LAUNCH.json", case.launch)
    outputs["launch"] = peptide_inputs.file_identity(case.stage / "LAUNCH.json")
    _json(case.stage / "COMPLETE.json", case.completed)
    _seal_reuse_generation(case.generation, case.row, case.completed)


@pytest.mark.parametrize(
    "change",
    [
        "execution",
        "missing_run",
        "row_loss",
        "score_fingerprint",
        "original_input",
        "corrected_output",
        "inventory",
        "labels",
        "workflow",
        "launch_manifest",
        "command_workflow",
        "raw_manifest",
        "reports",
    ],
)
def test_rebound_reuse_certificates_cannot_hide_changed_science_or_incomplete_population(reuse_generation, change):
    case = reuse_generation
    if change in {
        "execution",
        "missing_run",
        "row_loss",
        "score_fingerprint",
        "original_input",
        "corrected_output",
        "inventory",
        "labels",
    }:
        _damage_reuse_scoring_proof(case, change)
    else:
        _damage_reuse_execution(case, change)
    _json(case.stage / "NATIVE_ASSIGNMENTS.json", case.audit)
    wrong = dict(case.launch["outputs"]["search_manifest"]) if change == "launch_manifest" else None
    _rebind_reuse_fixture(case)
    if wrong is not None:
        case.launch["outputs"]["search_manifest"] = wrong
        _json(case.stage / "LAUNCH.json", case.launch)
        case.completed["outputs"]["launch"] = peptide_inputs.file_identity(case.stage / "LAUNCH.json")
        _json(case.stage / "COMPLETE.json", case.completed)
        _seal_reuse_generation(case.generation, case.row, case.completed)
    with pytest.raises((ValueError, KeyError)):
        results.prepare_search(case.root, case.name)
    assert not (case.root / "reporting/searches" / case.name / "COMPLETE.json").exists()


def _damage_reuse_scoring_proof(case, change):
    if change == "execution":
        case.completed["execution"] = "new_native_search"
    elif change == "missing_run":
        case.audit["files"] = []
    elif change == "row_loss":
        case.audit["rows_dropped"] = 1
    elif change == "score_fingerprint":
        case.audit["files"][0]["pin"]["score_fingerprint"] = ""
    elif change == "original_input":
        case.completed["native_hit_population"][0]["pin"]["private_input"]["sha256"] = "another raw population"
    elif change == "corrected_output":
        case.audit["files"][0]["pin"]["output"]["sha256"] = "another corrected raw output"
    elif change == "inventory":
        case.audit["inventory"]["offered_forms"]["sha256"] = "another offered-form domain"
    elif change == "labels":
        case.audit["label_counts"]["after"]["1"] = 5


def _damage_reuse_execution(case, change):
    if change == "workflow":
        path = case.stage / "search.workflow"
        path.write_text(path.read_text().replace("--psm 0.01", "--psm 0.02"))
    elif change == "launch_manifest":
        case.launch["outputs"]["search_manifest"] = case.completed["inputs"]["fragpipe_manifest"]
    elif change == "raw_manifest":
        path = case.stage / "search.fp-manifest"
        path.write_text(path.read_text().replace("\tstool\t", "\tother_population\t"))
    elif change == "command_workflow":
        command = case.launch["command"]
        command[command.index("--workflow") + 1] = case.old["outputs"]["workflow"]["path"]
    else:
        case.completed["reports"] = {}


@pytest.mark.parametrize(
    "filename", ["stool/run.pin", "native-proof.json", "intact_index_proofs.json", "COMPLETE.json"]
)
def test_changed_original_native_sources_block_reused_reporting(reuse_generation, filename):
    case = reuse_generation
    path = case.original / filename
    path.write_bytes(path.read_bytes() + b" changed original scoring artifact")
    with pytest.raises((ValueError, json.JSONDecodeError)):
        results.prepare_search(case.root, case.name)
    assert not (case.root / "reporting/searches" / case.name / "COMPLETE.json").exists()


def test_mass_groups_require_observed_intermediates_and_symmetric_rules():
    ends = {"ANQK", "AGGAGK", "ADK", "ANK"}
    grouped = results.mass_groups(ends).set_index("normalized_sequence").group_id
    assert grouped["ANQK"] != grouped["AGGAGK"]
    assert grouped["ADK"] != grouped["ANK"]
    grouped = results.mass_groups(ends | {"AGGQK"}).set_index("normalized_sequence").group_id
    assert grouped["ANQK"] == grouped["AGGQK"] == grouped["AGGAGK"]
    with pytest.raises(ValueError, match="normalized"):
        results.mass_groups({"PEPTLDEK"})


def test_parallel_mass_group_coverage_matches_serial(monkeypatch):
    monkeypatch.setattr(results, "GROUP_BATCH", 2)
    population = {"ANQK", "AGGQK", "AGGAGK", "ADK", "ANK", "PEPTIDEK"}
    pd.testing.assert_frame_equal(results.mass_groups(population, 1), results.mass_groups(population, 2))


def test_scoped_reinjection_aggregation_does_not_wait_for_pools(generation):
    for name in results.EXPECTED_SEARCHES:
        if not name.startswith("pooled_"):
            results.prepare_search(generation.root, name)
    complete = results._load(results.aggregate_results(generation.root, scope="reinjection"))
    assert complete["scope"] == "reinjection"
    assert len(complete["inputs"]["search_reports"]) == 9
    yields = results._load(Path(complete["outputs"]["reinjection_yields"]["path"]))
    assert [row["yield_percent"] for row in yields["per_fold"]] == [100, 100, 100]
    observations = pd.read_parquet(complete["outputs"]["reinjection_observations"]["path"])
    assert set(observations.search_name) == set(results.EXPECTED_SEARCHES) - {"pooled_standard", "pooled_augmented"}
    comparisons = results._load(Path(complete["outputs"]["identification_yields"]["path"]))
    assert len(comparisons["rows"]) == 6
    with pytest.raises(FileExistsError):
        results.aggregate_results(generation.root, scope="reinjection")


def test_pooled_primary_cohort_and_independent_report_endpoints(generation):
    minus, plus = generation.stage("pooled_standard"), generation.stage("pooled_augmented")
    _reports(minus, [_psm()], peptides=[_peptide("PEPTIDEK"), _peptide("ANQK")], ions=[])
    _reports(
        plus,
        [_psm(PARENT, 1, mapped=AN), _psm(PARENT, 2, protein=AN), _psm("PEPTIDEK", 3, mapped=AN)],
        peptides=[_peptide(PARENT, AN), _peptide("PEPTIDEK"), _peptide("AGGQK")],
        ions=[],
    )
    results.prepare_search(generation.root, "pooled_standard")
    results.prepare_search(generation.root, "pooled_augmented")
    complete = results._load(results.aggregate_results(generation.root, scope="pooled"))
    cohort = pd.read_parquet(complete["outputs"]["pooled_cohort"]["path"]).set_index("normalized_sequence")
    assert bool(cohort.loc[normalize_peptide_sequence(PARENT), "appended"])
    assert bool(cohort.loc[normalize_peptide_sequence(PARENT), "any_reference_primary"])
    assert not bool(cohort.loc[normalize_peptide_sequence(PARENT), "reference"])
    assert bool(cohort.loc["PEPTIDEK", "reference"])
    assert "AGGQK" not in cohort.index
    endpoints = results._load(Path(complete["outputs"]["pooled_endpoints"]["path"]))
    assert endpoints["psm"]["AN+"] == {"reference": 2, "appended": 1, "unresolved": 0, "total": 3}
    assert endpoints["ambiguity_groups"]["AN+"]["total"] == 2
    assert endpoints["ambiguity_groups"]["AN\N{MINUS SIGN}"]["total"] == 1
    assert set(complete["inputs"]["search_reports"]) == {"pooled_standard", "pooled_augmented"}


def test_an_only_group_excludes_reference_or_unresolved_population_members():
    frame = pd.DataFrame(
        [
            {"fold": "A", "condition": "heldout_augmented", "group_id": "one", "an_only": True},
            {"fold": "A", "condition": "all_injection_discovery", "group_id": "one", "an_only": False},
        ]
    )
    row = results._yield_rows(frame)[0]
    assert row["heldout_an_only_groups"] == 1
    assert row["all12_an_only_groups"] == 0
    assert row["yield_percent"] is None
    assert row["ratio_status"] == "undefined_zero_denominator"


def test_report_output_never_overwrites_searches_and_scope_is_explicit(generation):
    with pytest.raises(ValueError, match="reporting workspace"):
        results.prepare_search(
            generation.root, "crossfit_A_standard", generation.stage("crossfit_A_standard") / "report"
        )
    with pytest.raises(ValueError, match="scope"):
        results.aggregate_results(generation.root, scope="implicit")
    cli = CliRunner().invoke(results.app, ["aggregate", "--run-root", str(generation.root), "--scope", "implicit"])
    assert cli.exit_code != 0
    assert not (generation.root / "reporting/summary/COMPLETE.json").exists()


def test_report_change_during_reduction_never_publishes_complete(generation, monkeypatch):
    original = results._membership

    def membership(inputs, output, reference, inventory, psm_forms):
        result = original(inputs, output, reference, inventory, psm_forms)
        with Path(inputs.reports["peptide"]["path"]).open("a") as handle:
            handle.write("PEPTIDEK\treference\t\t\t0.99\n")
        return result

    monkeypatch.setattr(results, "_membership", membership)
    with pytest.raises(ValueError, match="changed"):
        results.prepare_search(generation.root, "crossfit_A_standard")
    assert not (generation.root / "reporting/searches/crossfit_A_standard/COMPLETE.json").exists()


def test_zero_accepted_report_is_valid_and_missing_report_runs_stay_audited(generation):
    _reports(generation.stage("crossfit_A_standard"), [], peptides=[], ions=[])
    record = results._load(results.prepare_search(generation.root, "crossfit_A_standard"))
    assert pd.read_parquet(record["outputs"]["accepted"]["path"]).empty
    assert record["counts"]["runs_without_report_psms"] == 1
    assert record["run_stems"] == ["run"]


def test_reinjection_group_source_precedence_is_population_specific(tmp_path):
    columns = ["fold", "condition", "sequence", "normalized_sequence", *results.SOURCE_FLAGS]
    frames = [
        ["A", "baseline", "AGGQK", "AGGQK", True, False, False],
        ["A", "heldout_augmented", "ANQK", "ANQK", False, True, False],
        ["A", "heldout_augmented", "AGGQK", "AGGQK", True, False, False],
        ["A", "all_injection_discovery", "AGGAGK", "AGGAGK", False, True, False],
        ["B", "heldout_augmented", "ANQK", "ANQK", False, True, False],
        ["B", "heldout_augmented", "AGGQK", "AGGQK", False, False, True],
    ]
    path = tmp_path / "accepted.parquet"
    pq.write_table(
        pa.Table.from_pylist([dict(zip(columns, row, strict=True)) for row in frames], schema=results.OBS_SCHEMA), path
    )
    stages = {"crossfit_A_augmented": {"outputs": {"accepted": {"path": str(path)}}}}
    output = tmp_path / "summary"
    output.mkdir()
    outputs = results._reinjection_outputs(stages, output, 1)
    rows = results._load(Path(outputs["reinjection_yields"]["path"]))["per_fold"]
    assert rows[0]["heldout_an_only_groups"] == 0
    assert rows[0]["all12_an_only_groups"] == 1
    assert rows[0]["yield_percent"] == 0
    assert rows[1]["heldout_an_only_groups"] == 0


@pytest.fixture
def native_union(tmp_path):
    data = results._load(Path("tests/test_data/fig5_native_report_union.json"))
    assert data["engine_sha256"] == peptide_inputs.ENGINE_SHA256
    settings = screen.ScreenSettings(max_variable_mods=data["max_variable_mods"])
    forms = tmp_path / "forms.jsonl"
    forms.write_text("".join(json.dumps(row) + "\n" for row in data["native_forms"]))
    candidates = pd.DataFrame(
        [
            {
                "candidate_id": data["protein_id"],
                "protein_id": data["protein_id"],
                "sequence": normalize_peptide_sequence(data["sequence"]),
            }
        ]
    )
    products, counts = results.search_space._native_products(forms, candidates)
    assert max(len(form["oxidation_sites"]) for form in data["native_forms"]) == 3
    assert counts["target_form_occurrences"] == 15
    inventory = results.reports._appended_form_inventory(pd.DataFrame(products), {data["protein_id"]}, settings)
    return data, inventory, settings


def _union_inputs(tmp_path, data, settings, psms, ions):
    paths = {}
    for label, rows, fields in (
        ("psm", psms, PSM_FIELDS),
        ("ion", ions, ION_FIELDS),
        ("peptide", data["peptide"], PEPTIDE_FIELDS),
    ):
        path = tmp_path / f"{label}.tsv"
        _tsv(path, fields, [{key: row[key] for key in fields} for row in rows])
        paths[label] = peptide_inputs.file_identity(path)
    runs = sorted({row["Spectrum"].rsplit(".", 3)[0] for row in data["psm"]})
    return results.SearchInputs(
        {"name": "crossfit_A_augmented", "run_stems": runs}, tmp_path, {}, {}, {}, {}, paths, settings
    )


def test_real_native_peptide_union_resolves_actual_forms_without_relaxing_cap(tmp_path, native_union):
    data, inventory, settings = native_union
    with pytest.raises(ValueError, match="count exceeds"):
        results.reports._reported_form(data["sequence"], data["peptide"][0]["Assigned Modifications"], settings)
    inputs = _union_inputs(tmp_path, data, settings, data["psm"], data["ion"])
    requested, reported, supporting = results._requested_accessions(inputs.reports)
    assert data["protein_id"] in requested
    peptides, ions, counts = results._membership(inputs, tmp_path, set(), inventory, (reported, supporting))
    frame = pd.read_parquet(tmp_path / "peptide_report.parquet")
    supported = json.loads(frame.iloc[0].supported_constituent_forms)[data["protein_id"]]
    assert {form[2] for form in supported} == {"13;15;17", "13;17;22"}
    assert bool(frame.iloc[0].primary_appended_assignment)
    assert not bool(frame.iloc[0].primary_unresolved_assignment)
    assert frame.iloc[0].assigned_modifications == data["peptide"][0]["Assigned Modifications"]
    assert counts["accepted_peptide_report_rows"] == 1
    observations = results._stream_observations(inputs, tmp_path, set(), inventory, (peptides, ions))
    accepted = pd.read_parquet(tmp_path / "accepted.parquet")
    assert observations["accepted_psms"] == 1
    assert observations["excluded_decoy_or_literal_intersection"] == 1
    assert accepted.assigned_modifications.tolist() == [data["psm"][0]["Assigned Modifications"]]
    assert accepted.primary_appended_assignment.all()
    assert settings.max_variable_mods == 3


@pytest.mark.parametrize("ion_present", [False, True])
def test_peptide_report_requires_qualifying_psm_support(tmp_path, native_union, ion_present):
    data, inventory, settings = native_union
    inputs = _union_inputs(tmp_path, data, settings, [], data["ion"] if ion_present else [])
    _requested, reported, supporting = results._requested_accessions(inputs.reports)
    peptides, ions, counts = results._membership(inputs, tmp_path, set(), inventory, (reported, supporting))
    assert peptides == set()
    assert bool(ions) is ion_present
    assert counts["peptide_rows_without_qualifying_psm"] == 1
    assert pd.read_parquet(tmp_path / "peptide_report.parquet").empty


def test_peptide_primary_source_never_inherits_a_mapped_owners_supported_forms(native_union):
    data, inventory, settings = native_union
    reported = {data["protein_id"]: {(row["Peptide"], row["Assigned Modifications"]) for row in data["psm"]}}
    evidence = results._psm_form_support(reported, inventory, settings)
    row = data["peptide"][0] | {"Protein": "reference", "Mapped Proteins": data["protein_id"]}
    sources = results._peptide_sources(row, {"reference"}, inventory, evidence)
    assert sources["appended_assignment"]
    assert sources["reference_assignment"]
    assert sources["primary_reference_assignment"]
    assert not sources["primary_appended_assignment"]
    other = "a|alphanovo_other"
    inventory = inventory | {other: inventory[data["protein_id"]]}
    row["Protein"] = other
    sources = results._peptide_sources(row, set(), inventory, evidence)
    assert sources["appended_assignment"]
    assert not sources["primary_appended_assignment"]
    assert sources["primary_unresolved_assignment"]


@pytest.mark.parametrize(
    "modified",
    [
        "ADAADIVVADAGM[147]NM[147]SM[147]APYAM[147]TK",
        "n[43]ADAADIVVADAGMNMSMAPYAMTK",
        "ADAADIVVADAGM[148]NM[147]SM[147]APYAMTK",
    ],
)
def test_ion_representative_cannot_admit_over_cap_terminal_or_wrong_mass_forms(native_union, modified):
    data, _inventory, settings = native_union
    row = data["ion"][0] | {"Modified Sequence": modified}
    assert results._ion_form(row, settings) is None


@pytest.mark.parametrize("name", ["pooled_standard", "pooled_augmented", "crossfit_A_standard", "crossfit_A_augmented"])
def test_reported_psm_probability_is_inclusive_before_peptide_deduplication(generation, name):
    psms = [_psm("PEPTIDEK", number) for number in (1, 2, 3)]
    for row, probability in zip(psms, ("0.989999", "0.99", "0.990001"), strict=True):
        row["Probability"] = probability
    _reports(generation.stage(name), psms, peptides=[_peptide("PEPTIDEK")], ions=[_ion(psms[0])])
    complete = results._load(results.prepare_search(generation.root, name))
    accepted = pd.read_parquet(complete["outputs"]["accepted"]["path"])
    assert accepted.scan.tolist() == [2, 3]
    assert complete["counts"]["accepted_psms"] == 2
    assert pd.read_parquet(complete["outputs"]["peptide_report"]["path"]).sequence.tolist() == ["PEPTIDEK"]
