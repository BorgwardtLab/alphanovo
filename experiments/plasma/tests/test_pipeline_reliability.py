from dataclasses import fields, replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from experiments.plasma import joint_figure_inputs
from experiments.plasma.personal_proteome_panel import merge_cohort_fasta


def _write_fasta(path: Path, sample: str) -> None:
    path.write_text(f">{sample}_variant\nPEPTIDE\n")


def test_cohort_fasta_rejects_a_missing_manifest_sample(tmp_path: Path) -> None:
    manifest = tmp_path / "samples.txt"
    fasta_dir = tmp_path / "stage"
    output = tmp_path / "cohort.fasta"
    manifest.write_text("donor_a\ndonor_b\n")
    fasta_dir.mkdir()
    _write_fasta(fasta_dir / "donor_a_mutated_peptide_sequences.fasta", "donor_a")
    output.write_text(">previous\nPREVIOUS\n")

    with pytest.raises(ValueError, match=r"donor_b_mutated_peptide_sequences.fasta"):
        merge_cohort_fasta.manifest_fastas(
            fasta_dir,
            manifest,
            "*_mutated_peptide_sequences.fasta",
        )

    assert output.read_text() == ">previous\nPREVIOUS\n"


def _figure_input(root: Path, name: str) -> joint_figure_inputs.FigureInputs:
    combined = root / f"combined_{name}"
    predictions = root / f"predictions_{name}"
    cohort = root / f"cohort_{name}"
    ig_dir = root / f"ig_{name}"
    wgs = root / f"wgs_{name}"
    for directory in (combined, predictions, cohort, ig_dir, wgs):
        directory.mkdir(parents=True)
    (combined / "report.parquet").write_bytes(f"report-{name}".encode())
    (predictions / "Ind1_predictions.csv").write_text(f"peptide\n{name}\n")
    (cohort / "cohort_manifest.tsv").write_text("donor\tprediction_csv\nInd1\tprediction.csv\n")
    reference = root / f"reference_{name}.fasta"
    reference.write_text(">reference\nPEPTIDE\n")
    ig_fasta = ig_dir / "Ind1.ig.fasta"
    ig_fasta.write_text(">record\nPEPTIDE\n")
    ig_fasta.with_suffix(".records.parquet").write_bytes(b"records")
    ig_fasta.with_suffix(".selection.json").write_text("{}\n")
    ig_manifest = ig_dir / "ig_fasta_manifest.tsv"
    ig_manifest.write_text(f"donor\tig_fasta\nInd1\t{ig_fasta}\n")
    (ig_dir / "generation.json").write_text('{"schema": 1, "airr_inputs": []}\n')
    (wgs / "s01_mutated_peptide_sequences.fasta").write_text(">variant\nPEPTIDE\n")
    distance = root / f"distance_{name}.fasta"
    distance.write_text(">distance\nPEPTIDE\n")
    return joint_figure_inputs.FigureInputs(
        combined=combined,
        predictions=predictions,
        cohort=cohort,
        reference_fasta=reference,
        ig_manifest=ig_manifest,
        wgs_fasta_dir=wgs,
        distance_sources=(distance,),
    )


def _prepare(inputs: joint_figure_inputs.FigureInputs, run_root: Path, results_dir: Path) -> str:
    return joint_figure_inputs.prepare_run(inputs, run_root, results_dir)


def test_figure_manifest_rejects_non_object_json(tmp_path: Path) -> None:
    manifest = tmp_path / joint_figure_inputs.MANIFEST_NAME
    manifest.write_text("[]")

    with pytest.raises(TypeError, match=r"manifest is not a JSON object"):
        joint_figure_inputs._read_manifest(manifest)


@pytest.mark.parametrize("changed", ["combined", "predictions"])
def test_figure_run_rejects_different_inputs(tmp_path: Path, changed: str) -> None:
    selected = _figure_input(tmp_path, "a")
    other = _figure_input(tmp_path, "b")
    cohort = selected.cohort
    run_root = tmp_path / "figures"
    results_dir = tmp_path / "results"
    _prepare(selected, run_root, results_dir)
    selected = replace(selected, **{changed: getattr(other, changed)})

    with pytest.raises(RuntimeError, match=r"different material input generation|combined_search_diann points"):
        _prepare(selected, run_root, results_dir)

    assert (cohort / "combined_search_diann").resolve() == (tmp_path / "combined_a").resolve()


def test_figure_run_rejects_unrecorded_derived_output(tmp_path: Path) -> None:
    inputs = _figure_input(tmp_path, "a")
    cohort = inputs.cohort
    derived = cohort / "personal_origins" / "peptide_origins.tsv"
    derived.parent.mkdir(parents=True)
    derived.write_text("peptide\nPEPTIDE\n")

    with pytest.raises(RuntimeError, match=r"derived outputs but no joint_figure_inputs.json"):
        _prepare(inputs, tmp_path / "figures", tmp_path / "results")


def test_joint_input_typer_commands_preserve_machine_readable_identity(tmp_path: Path) -> None:
    inputs = _figure_input(tmp_path, "cli")
    args = []
    for field in fields(inputs):
        option = "--distance-source" if field.name == "distance_sources" else f"--{field.name.replace('_', '-')}"
        value = getattr(inputs, field.name)
        values = value if isinstance(value, tuple) else (value,)
        for item in values:
            args.extend((option, str(item)))
    identity = CliRunner().invoke(joint_figure_inputs.app, ["identity", *args])

    assert identity.exit_code == 0
    assert identity.stdout.strip() == joint_figure_inputs.record_digest(joint_figure_inputs.input_record(inputs))


def test_figure4_rejects_mismatched_generations(tmp_path: Path) -> None:
    inputs = _figure_input(tmp_path, "a")
    results_dir = tmp_path / "results"
    _prepare(inputs, tmp_path / "figures", results_dir)
    manifest = results_dir / joint_figure_inputs.MANIFEST_NAME
    changed = joint_figure_inputs._read_manifest(manifest)
    changed["schema"] = 999
    manifest.write_text(joint_figure_inputs.record_text(changed))

    with pytest.raises(RuntimeError, match="mismatched generations"):
        joint_figure_inputs.assert_matching_generations(inputs.cohort, results_dir)


def test_merge_cohort_fasta_typer_command_publishes_the_output(tmp_path: Path) -> None:
    fasta_dir = tmp_path / "stage"
    fasta_dir.mkdir()
    manifest = tmp_path / "samples.txt"
    manifest.write_text("donor_a\n")
    _write_fasta(fasta_dir / "donor_a_mutated_peptide_sequences.fasta", "donor_a")
    output = tmp_path / "cohort.fasta"

    result = CliRunner().invoke(
        merge_cohort_fasta.app,
        ["--in-dir", str(fasta_dir), "--manifest", str(manifest), "--out", str(output)],
    )

    assert result.exit_code == 0
    assert output.read_text().startswith(">donor_a_variant")
