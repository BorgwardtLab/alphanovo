import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from pyprojroot import here

from alphanovo.cli import dia_search, search


def test_lab_cohort_profile_resolves_experiment_manifest(hydra_config) -> None:
    config = hydra_config(config_name="dia_search", overrides=["dia_search/dataset=lab_cohort_tryptic"])

    assert not (here() / "config/dia_search").exists()
    manifest = here() / config.paths.dia_files
    assert manifest == here() / "experiments/dia_search/dataset/lab_cohort_dia_files.csv"
    assert manifest.is_file()


def test_cross_species_profile_composes(cross_species_config) -> None:
    config = cross_species_config()

    assert config.paths.dia_name == config.cross_species.species == "E_coli"
    assert "E_coli" in Path(config.paths.dia_files[0]).name


@pytest.fixture
def dia_config(hydra_config, tmp_path: Path):
    return hydra_config(
        config_name="dia_search",
        overrides=["dia_search/dataset=humanp1", f"paths.output_dir={tmp_path / 'out'}"],
    )


@pytest.fixture
def cross_species_config(hydra_config, tmp_path: Path):
    def compose(*overrides: str):
        return hydra_config(
            config_name="dia_search",
            overrides=[
                "dia_search/dataset=cross_species",
                "cross_species.species=E_coli",
                f"paths.output_dir={tmp_path / 'out'}",
                *overrides,
            ],
        )

    return compose


@pytest.fixture
def executors(monkeypatch):
    executors = [Mock() for _ in dia_search.DIA_SEARCH_STEPS]
    for index, executor in enumerate(executors):
        executor.submit.return_value.job_id = str(101 + index)
    executors[0].map_array.return_value = [SimpleNamespace(job_id="101_0")]
    monkeypatch.setattr(search.submitit, "AutoExecutor", Mock(side_effect=executors))
    return executors


@pytest.fixture
def speclib_python(monkeypatch) -> Path:
    python = Path("/uv/environments/generate-speclib/bin/python3")
    monkeypatch.setattr(dia_search, "prepare_speclib_environment", Mock(return_value=python))
    return python


def test_select_steps_contract(dia_config) -> None:
    assert search.select_steps(dia_config, dia_search.DIA_SEARCH_STEPS) == dia_search.DIA_SEARCH_STEPS

    dia_config.workflow.from_stage = "search"
    assert search.select_steps(dia_config, dia_search.DIA_SEARCH_STEPS) == tuple(dia_search.DIASearchStep)[3:]

    dia_config.workflow.from_stage = "inference"
    dia_config.workflow.only_stage = "analysis"
    assert search.select_steps(dia_config, dia_search.DIA_SEARCH_STEPS) == (dia_search.DIASearchStep.ANALYSIS,)

    dia_config.workflow.only_stage = "unknown"
    with pytest.raises(ValueError, match=r"workflow\.only_stage"):
        search.select_steps(dia_config, dia_search.DIA_SEARCH_STEPS)

    dia_config.workflow.from_stage = "speclib"
    dia_config.workflow.only_stage = "analysis"
    with pytest.raises(ValueError, match="cannot both select"):
        search.select_steps(dia_config, dia_search.DIA_SEARCH_STEPS)


def test_preflight_checks_generated_inputs_before_submission(dia_config, executors) -> None:
    dia_config.workflow.only_stage = "speclib"
    dia_config.speclib.binding_model = None
    steps = search.select_steps(dia_config, dia_search.DIA_SEARCH_STEPS)

    assert dia_search.validate_static_inputs(dia_config, steps) == ([], [])
    with pytest.raises(FileNotFoundError, match="extended FASTA"):
        dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    assert not Path(dia_config.paths.output_dir).exists()
    search.submitit.AutoExecutor.assert_not_called()


def test_read_dia_files_accepts_direct_paths(dia_config) -> None:
    dia_config.paths.dia_files = ["first.raw", "second.raw"]
    dia_config.paths.dia_name = "direct"

    assert search.read_acquisition_files(dia_config.paths.dia_files) == [Path("first.raw"), Path("second.raw")]
    assert dia_search._diann_search_dir(dia_config).name == "search_direct_diann"


@pytest.mark.parametrize(("substitutions", "appended"), [(1, True), (2, False)])
def test_extend_fasta_filters_composed_reference_alternatives(
    dia_config, tmp_path: Path, substitutions: int, *, appended: bool
) -> None:
    reference = tmp_path / "reference.fasta"
    reference.write_text(">reference\nVEIIANNQGNR\n", encoding="utf-8")
    predictions = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["VEIIANDQGDR"],
            "peptide_prediction_detokenized": ["VEIIANDQGDR"],
            "sequence_with_bags": ["VEIIANDQGDR"],
            "uncalibrated_score": [0.95],
        }
    ).to_csv(predictions, index=False)
    dia_config.paths.reference_fastas = [str(reference)]
    dia_config.paths.predictions = [str(predictions)]
    dia_config.filter.mass_equiv_max_substitutions = substitutions
    dia_config.paths.extended_fasta = str(tmp_path / "selection" / "target.fasta")

    search.run_extend_fasta_job(dia_config)

    fasta = Path(dia_config.paths.extended_fasta).read_text(encoding="utf-8")
    assert ("VEIIANDQGDR" in fasta) is appended
    assert ">reference\nVEIIANNQGNR\n" in fasta


def test_submit_pipeline_builds_five_stage_chain(dia_config, monkeypatch, executors, speclib_python) -> None:
    hdf_files = [Path("a.hdf"), Path("b.hdf")]
    raw_files = [Path("a.raw"), Path("b.raw")]
    monkeypatch.setattr(dia_search, "validate_selected_steps", lambda config, steps: (hdf_files, raw_files))

    job_ids = dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    assert tuple(job_ids) == tuple(stage.value for stage in dia_search.DIASearchStep)
    assert executors[0].map_array.call_args.args[0] is search.run_inference_job
    assert list(executors[0].map_array.call_args.args[3]) == hdf_files
    assert [executor.submit.call_args.args[0] for executor in executors[1:]] == [
        search.run_extend_fasta_job,
        dia_search.run_speclib_job,
        dia_search.run_search_job,
        dia_search._run_analysis_job,
    ]
    for job_id, executor in zip(range(101, 105), executors[1:], strict=True):
        assert any(
            call.kwargs.get("slurm_dependency") == f"afterok:{job_id}"
            for call in executor.update_parameters.call_args_list
        )
    assert executors[2].submit.call_args.args[3] == speclib_python
    assert executors[3].submit.call_args.args[2] == raw_files
    manifest = json.loads((Path(dia_config.paths.output_dir) / "dia_search_submission.json").read_text())
    assert manifest["job_ids"] == job_ids


@pytest.mark.parametrize(
    ("hydra_overrides", "pinned"), [(["model.n_beams=5"], True), (["inference=nine_sp_filtered"], False)]
)
def test_inference_job_requires_windows_unless_a_preset_sets_the_mode(
    dia_config, monkeypatch, tmp_path, hydra_overrides, pinned
) -> None:
    run = Mock()
    monkeypatch.setattr(search.subprocess, "run", run)
    dia_config.inference.hydra_overrides = hydra_overrides

    search.run_inference_job(dia_config, tmp_path, tmp_path / "run.hdf")

    command = run.call_args.args[0]
    assert ("inference.precursor_match_mode=window" in command) is pinned
    assert hydra_overrides[0] in command


def test_submit_pipeline_stops_at_failed_submission(dia_config, monkeypatch, executors, speclib_python) -> None:
    executors[2].submit.side_effect = RuntimeError("submission failed")
    monkeypatch.setattr(
        dia_search,
        "validate_selected_steps",
        lambda config, steps: ([Path("a.hdf")], [Path("a.raw")]),
    )

    with pytest.raises(RuntimeError, match="submission failed"):
        dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    assert not (Path(dia_config.paths.output_dir) / "dia_search_submission.json").exists()
    executors[3].submit.assert_not_called()


def test_submit_pipeline_prepares_speclib_environment_only_for_speclib(dia_config, monkeypatch, executors) -> None:
    dia_config.workflow.from_stage = "search"
    monkeypatch.setattr(dia_search, "validate_selected_steps", lambda config, steps: ([], [Path("a.raw")]))
    monkeypatch.setattr(dia_search, "prepare_speclib_environment", Mock(side_effect=AssertionError))

    assert tuple(dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))) == ("search", "analysis")


def test_prepare_speclib_environment_builds_before_resolving_the_interpreter(monkeypatch) -> None:
    run = Mock(return_value=SimpleNamespace(stdout="/uv/environments/generate-speclib/bin/python3\n"))
    monkeypatch.setattr(dia_search.subprocess, "run", run)

    python = dia_search.prepare_speclib_environment(Path("/repository"))

    script = "/repository/scripts/dia_search/generate_speclib.py"
    assert [call.args[0] for call in run.call_args_list] == [
        ["uv", "sync", "--script", script],
        ["uv", "python", "find", "--script", script],
    ]
    assert python == Path("/uv/environments/generate-speclib/bin/python3")


def test_build_diann_command_for_hla_search(dia_config, monkeypatch) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: {2, 4, 6}, raising=False)
    raw_file = Path("sample.raw")
    command = dia_search.build_diann_command(dia_config, [raw_file])

    assert command[command.index("--cut") + 1] == dia_search.ALL_20_CUT
    assert [command[index + 1] for index, value in enumerate(command) if value == "--mod"] == [
        "Cysteinyl,119.004099",
        "Cysteinyl@C,119.004099",
    ]
    assert command[command.index("--out") + 1].endswith("report.tsv")
    assert command[command.index("--threads") + 1] == "3"
    assert command[-2:] == ["--f", str(raw_file)]
    assert {"--gen-spec-lib", "--reanalyse"} <= set(command)
    assert "--use-quant" not in command


def test_submit_pipeline_can_run_search_only(dia_config, monkeypatch, executors) -> None:
    dia_config.workflow.only_stage = "search"
    monkeypatch.setattr(dia_search, "validate_selected_steps", lambda config, steps: ([], [Path("sample.raw")]))

    job_ids = dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    assert job_ids == {"search": "101"}
    assert executors[0].submit.call_args.args[0] is dia_search.run_search_job
    assert all("slurm_dependency" not in call.kwargs for call in executors[0].update_parameters.call_args_list)
    search.submitit.AutoExecutor.assert_called_once()


def test_build_diann_command_for_tryptic_search(hydra_config, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: {2, 4, 6}, raising=False)
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=lab_cohort_tryptic",
            f"paths.output_dir={tmp_path / 'out'}",
            "diann.use_quant=true",
            "speclib.reference_forms=null",
        ],
    )
    raw_files = [Path("a.raw"), Path("b.raw")]

    command = dia_search.build_diann_command(config, raw_files)

    assert command[command.index("--cut") + 1] == "K*,R*"
    assert [command[index + 1] for index, value in enumerate(command) if value == "--var-mod"] == list(
        dia_search.DIANN_VAR_MOD_VALUES.values()
    )
    assert command[command.index("--out") + 1].endswith("report.tsv")
    assert command[-4:] == ["--f", "a.raw", "--f", "b.raw"]
    assert {"--gen-spec-lib", "--reanalyse", "--use-quant", "--unimod4", "--met-excision"} <= set(command)
    assert command[command.index("--fasta") + 1] == str(Path(config.paths.output_dir) / "extended.fasta")
    assert "--reannotate" not in command
    assert not {"--individual-mass-acc", "--individual-windows", "--no-norm"} & set(command)


def test_build_diann_command_with_reannotation_and_run_settings(cross_species_config, monkeypatch) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    config = cross_species_config(
        "diann.reannotate=true",
        "diann.individual_mass_acc=true",
        "diann.individual_windows=true",
        "diann.no_norm=true",
        "diann.full_unimod=true",
        "speclib.reference_forms=null",
    )

    command = dia_search.build_diann_command(config, [Path("a.raw")])

    assert {"--reannotate", "--fasta"} <= set(command)
    assert {"--individual-mass-acc", "--individual-windows", "--no-norm", "--full-unimod"} <= set(command)


def test_speclib_job_passes_appended_and_reference_forms(cross_species_config, tmp_path: Path, monkeypatch) -> None:
    forms = tmp_path / "appended_forms.tsv"
    config = cross_species_config(f"speclib.appended_forms={forms}")
    run = Mock()
    monkeypatch.setattr(dia_search.subprocess, "run", run)

    dia_search.run_speclib_job(config, tmp_path, Path("/uv/environments/generate-speclib/bin/python3"))

    command = run.call_args.args[0]
    assert command[:2] == ["/uv/environments/generate-speclib/bin/python3", str(tmp_path / dia_search.SPECLIB_SCRIPT)]
    assert command[command.index("--appended-forms") + 1] == str(forms)
    assert command[command.index("--reference-forms") + 1] == str(tmp_path / "out" / "extended.reference_forms.tsv")


def test_restart_at_the_speclib_requires_the_reference_forms(cross_species_config) -> None:
    config = cross_species_config("workflow.only_stage=speclib")
    Path(config.paths.output_dir).mkdir()
    (Path(config.paths.output_dir) / "extended.fasta").write_text(">P1\nPEPTIDEK\n")

    with pytest.raises(FileNotFoundError, match="reference forms"):
        dia_search.validate_selected_steps(config, search.select_steps(config, dia_search.DIA_SEARCH_STEPS))


def _write_forms(path: Path, mods: list[str], sites: list[str]) -> Path:
    pd.DataFrame({"sequence": "QAMSK", "mods": mods, "mod_sites": sites}).to_csv(path, sep="\t", index=False)
    return path


def test_search_declares_form_accessions_the_digestion_leaves_undeclared(
    cross_species_config, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: {0}, raising=False)
    appended = _write_forms(
        tmp_path / "appended_forms.tsv", ["Gln->pyro-Glu@Q^Any_N-term;Oxidation@M", "Crotonyl@K", ""], ["1;3", "5", ""]
    )
    reference = _write_forms(tmp_path / "reference_forms.tsv", ["Deamidated@N;Carbamidomethyl@K"], ["4;5"])
    config = cross_species_config(f"speclib.appended_forms={appended}", f"speclib.reference_forms={reference}")

    command = dia_search.build_diann_command(config, [Path("a.raw")])

    assert [command[index + 1] for index, value in enumerate(command) if value == "--mod"] == [
        "UniMod:1363,68.026215",
        "UniMod:28,-17.026549",
        "UniMod:7,0.984016",
    ]


def test_preflight_rejects_appended_forms_without_a_unimod_accession(cross_species_config, tmp_path: Path) -> None:
    forms = _write_forms(tmp_path / "appended_forms.tsv", ["Oxidation@M", "Lactyl@K"], ["3", "5"])
    config = cross_species_config("workflow.only_stage=speclib", f"speclib.appended_forms={forms}")

    with pytest.raises(ValueError, match=r"without a UniMod accession.*Lactyl@K"):
        dia_search.validate_static_inputs(config, search.select_steps(config, dia_search.DIA_SEARCH_STEPS))


def test_preflight_requires_the_appended_forms_file(cross_species_config, tmp_path: Path) -> None:
    config = cross_species_config("workflow.only_stage=speclib", f"speclib.appended_forms={tmp_path / 'absent.tsv'}")

    with pytest.raises(FileNotFoundError, match="appended forms"):
        dia_search.validate_static_inputs(config, search.select_steps(config, dia_search.DIA_SEARCH_STEPS))


def test_hla_search_with_reference_forms_keeps_reannotation_and_declares_their_accessions(
    dia_config, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: {0}, raising=False)
    reference = _write_forms(
        tmp_path / "reference_forms.tsv", ["Gln->pyro-Glu@Q^Any_N-term;Oxidation@M", ""], ["1;3", ""]
    )
    dia_config.speclib.reference_forms = str(reference)
    dia_config.workflow.only_stage = "speclib"
    dia_search.validate_static_inputs(dia_config, search.select_steps(dia_config, dia_search.DIA_SEARCH_STEPS))

    command = dia_search.build_diann_command(dia_config, [Path("a.raw")])

    assert "--reannotate" in command
    assert [command[index + 1] for index, value in enumerate(command) if value == "--mod"] == [
        "Cysteinyl,119.004099",
        "Cysteinyl@C,119.004099",
        "UniMod:28,-17.026549",
        "UniMod:35,15.994915",
    ]


def test_preflight_rejects_reference_forms_with_reannotation(cross_species_config) -> None:
    config = cross_species_config("workflow.only_stage=speclib", "diann.reannotate=true")

    with pytest.raises(ValueError, match=r"requires diann\.reannotate=false"):
        dia_search.validate_static_inputs(config, search.select_steps(config, dia_search.DIA_SEARCH_STEPS))


def test_run_search_job_refuses_existing_search_directory(
    dia_config,
    monkeypatch,
) -> None:
    search_dir = dia_search._diann_search_dir(dia_config)
    search_dir.mkdir(parents=True)
    run = Mock()
    monkeypatch.setattr(dia_search.subprocess, "run", run)

    with pytest.raises(FileExistsError, match=str(search_dir)):
        dia_search.run_search_job(dia_config, [Path("sample.raw")])

    run.assert_not_called()


def test_diann_environment_isolates_dotnet_cli_writes(dia_config, tmp_path: Path) -> None:
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    environment = dia_search.diann_environment(
        dia_config,
        {
            "PATH": "/usr/bin",
            "TMPDIR": str(temp_root),
            "DOTNET_CLI_HOME": "/shared/dotnet-home",
        },
    )

    cli_home = temp_root / f"alphanovo-dotnet-{os.getuid()}"
    assert environment["DOTNET_CLI_HOME"] == str(cli_home)
    assert environment["DOTNET_SKIP_FIRST_TIME_EXPERIENCE"] == "1"
    assert environment["DOTNET_NOLOGO"] == "1"
    assert environment["DOTNET_CLI_TELEMETRY_OPTOUT"] == "1"
    assert cli_home.is_dir()
    assert cli_home.stat().st_mode & 0o777 == 0o700


def test_diann_version_probe_uses_runtime_environment(dia_config, monkeypatch) -> None:
    run = Mock(return_value=SimpleNamespace(stdout="DIA-NN 2.3.2", stderr=""))
    monkeypatch.setattr(dia_search.subprocess, "run", run)

    dia_search._assert_supported_diann_version(dia_config)
    environment = run.call_args.kwargs["env"]
    assert environment["LC_ALL"] == "C"
    assert environment["LANG"] == "C"
    assert environment["DOTNET_ROOT"] == dia_config.tools.dotnet_root

    run.return_value = SimpleNamespace(stdout="DIA-NN 2.4.0", stderr="")
    with pytest.raises(ValueError, match=r"2.3.x is required.*2.4.0"):
        dia_search._assert_supported_diann_version(dia_config)


@pytest.fixture
def dotnet_runtime(dia_config, tmp_path: Path, monkeypatch):
    dotnet_root = tmp_path / "dotnet"
    dotnet_root.mkdir()
    dotnet = dotnet_root / "dotnet"
    dotnet.touch(mode=0o755)
    dia_config.tools.dotnet_root = str(dotnet_root)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout="8.0.407", stderr=""))
    monkeypatch.setattr(dia_search.subprocess, "run", run)
    return dia_config, dotnet, run


@pytest.mark.parametrize("executable_state", ["missing", "not_executable"])
def test_validate_dotnet_runtime_requires_accessible_executable(dotnet_runtime, executable_state: str) -> None:
    config, dotnet, run = dotnet_runtime
    if executable_state == "missing":
        dotnet.unlink()
    else:
        dotnet.chmod(0o644)

    with pytest.raises(FileNotFoundError, match=str(dotnet)):
        dia_search.validate_dotnet_runtime(config)

    run.assert_not_called()


@pytest.mark.parametrize("version", ["8.0.407", "8.0.408"])
def test_validate_dotnet_runtime_accepts_supported_sdk(dotnet_runtime, version: str) -> None:
    config, dotnet, run = dotnet_runtime
    run.return_value.stdout = version

    assert dia_search.validate_dotnet_runtime(config) == dotnet
    assert run.call_args.args == ([str(dotnet), "--version"],)
    assert run.call_args.kwargs["env"]["DOTNET_ROOT"] == str(dotnet.parent)


@pytest.mark.parametrize(
    ("version", "returncode", "error", "message"),
    [
        ("8.0.302", 0, ValueError, r"8\.0\.407"),
        ("8.0.407-preview.1", 0, ValueError, "stable"),
        ("not-a-version", 0, RuntimeError, "determine"),
        ("runtime failure", 17, RuntimeError, "exit code 17"),
    ],
)
def test_validate_dotnet_runtime_rejects_invalid_sdk(dotnet_runtime, version, returncode, error, message) -> None:
    config, dotnet, run = dotnet_runtime
    run.return_value.stdout = version
    run.return_value.returncode = returncode

    with pytest.raises(error, match=message) as caught:
        dia_search.validate_dotnet_runtime(config)

    assert str(dotnet) in str(caught.value)


def test_validate_dotnet_runtime_rejects_version_timeout(dotnet_runtime) -> None:
    config, dotnet, run = dotnet_runtime
    run.side_effect = subprocess.TimeoutExpired([str(dotnet)], 30)

    with pytest.raises(RuntimeError, match="Timed out"):
        dia_search.validate_dotnet_runtime(config)


def test_validate_dotnet_runtime_resolves_path_when_root_is_null(dotnet_runtime, monkeypatch) -> None:
    config, dotnet, _run = dotnet_runtime
    config.tools.dotnet_root = None
    monkeypatch.setenv("PATH", str(dotnet.parent))

    assert dia_search.validate_dotnet_runtime(config) == dotnet
