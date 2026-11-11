"""DDA stage dependencies, required inputs and peptide-spectrum match counts."""

import csv
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alphanovo.cli import dda_search, search
from alphanovo.errors import InputFileError
from alphanovo.utils.fragpipe import read_fragpipe_manifest


@pytest.fixture
def pipeline_config(hydra_config, tmp_path):
    config = hydra_config(config_name="dda_search")
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    for name in ("first.hdf", "second.hdf"):
        (hdf_dir / name).write_bytes(b"HDF fixture")
    inputs = {}
    for name in ("checkpoint", "reference", "acquisition.mzML", "fragpipe"):
        path = tmp_path / name
        path.write_text("fixture\n")
        inputs[name] = path
    inputs["workflow"] = tmp_path / "workflow"
    inputs["workflow"].write_text("# FragPipe\ndatabase.decoy-tag=rev_\nmsfragger.run-msfragger=true\n")
    config.paths.checkpoint = str(inputs["checkpoint"])
    config.paths.hdf_dir = str(hdf_dir)
    config.paths.reference_fastas = [str(inputs["reference"])]
    config.paths.dda_files = [str(inputs["acquisition.mzML"])]
    config.paths.output_dir = str(tmp_path / "output")
    config.tools.fragpipe = str(inputs["fragpipe"])
    config.msfragger.workflow_template = str(inputs["workflow"])
    return config


@pytest.mark.parametrize(
    ("first", "only", "expected"),
    [
        ("inference", None, ("inference", "extend_fasta", "search", "analysis")),
        ("extend_fasta", None, ("extend_fasta", "search", "analysis")),
        ("search", None, ("search", "analysis")),
        ("inference", "search", ("search",)),
    ],
)
def test_selected_stages_preserve_execution_order(pipeline_config, first, only, expected):
    pipeline_config.workflow.from_stage = first
    pipeline_config.workflow.only_stage = only
    assert tuple(search.select_steps(pipeline_config, dda_search.DDA_SEARCH_STEPS)) == expected


def test_conflicting_stage_selectors_fail(pipeline_config):
    pipeline_config.workflow.from_stage = "search"
    pipeline_config.workflow.only_stage = "analysis"
    with pytest.raises(ValueError, match="cannot both select"):
        search.select_steps(pipeline_config, dda_search.DDA_SEARCH_STEPS)


def test_submit_pipeline_chains_whole_inference_array_to_search_and_analysis(pipeline_config, tmp_path, monkeypatch):
    executors = [Mock() for _ in dda_search.DDASearchStep]
    for index, executor in enumerate(executors):
        executor.submit.return_value.job_id = str(101 + index)
    executors[0].map_array.return_value = [SimpleNamespace(job_id="101_0")]
    monkeypatch.setattr(search.submitit, "AutoExecutor", Mock(side_effect=executors))
    jobs = dda_search.submit_dda_search_pipeline(pipeline_config, tmp_path)
    assert jobs == {"inference": "101", "extend_fasta": "102", "search": "103", "analysis": "104"}
    assert executors[0].map_array.call_args.args[0] is search.run_inference_job
    for job_id, executor in zip(range(101, 104), executors[1:], strict=True):
        assert any(
            call.kwargs.get("slurm_dependency") == f"afterok:{job_id}"
            for call in executor.update_parameters.call_args_list
        )
    assert [executor.submit.call_args.args[0] for executor in executors[1:]] == [
        search.run_extend_fasta_job,
        dda_search._run_search_job,
        dda_search._run_analysis_job,
    ]
    assert [path.name for path in executors[0].map_array.call_args.args[3]] == ["first.hdf", "second.hdf"]
    assert executors[2].submit.call_args.args[2] == [tmp_path / "acquisition.mzML"]


def test_search_restart_requires_extended_fasta_but_full_pipeline_does_not(pipeline_config):
    steps = search.select_steps(pipeline_config, dda_search.DDA_SEARCH_STEPS)
    hdf_files, acquisitions = dda_search.validate_selected_steps(pipeline_config, steps)
    assert len(hdf_files) == 2
    assert len(acquisitions) == 1
    pipeline_config.workflow.from_stage = "search"
    with pytest.raises(FileNotFoundError, match=r"extended\.fasta"):
        dda_search.validate_selected_steps(
            pipeline_config, search.select_steps(pipeline_config, dda_search.DDA_SEARCH_STEPS)
        )


def test_report_counts_accepted_target_psms_and_alphanovo_only_assignments(tmp_path):
    search = tmp_path / "search" / "dda"
    search.mkdir(parents=True)
    fields = ("Peptide", "Probability", "Protein", "Mapped Proteins")
    mapped_proteins = ",".join(f"reference_{index}" for index in range(10000))
    matches = [
        ("PEPTIDEIK", "0.99", "reference", mapped_proteins),
        ("PEPTIDELK", "0.999", "a|alphanovo_1", ""),
        ("PEPTIDELK", "0.99", "reference", "a|alphanovo_1"),
        ("PEPTIDELK", "0.99", "rev_reference", "reference"),
        ("DECOYPEPTIDEK", "1", "rev_reference", ""),
        ("LOWERPEPTIDEK", "0.989", "a|alphanovo_2", ""),
    ]
    with (search / "psm.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(fields)
        writer.writerows(matches)
    destination = tmp_path / "dda_search_report.txt"
    dda_search.analyze_dda_reports(search.parent, destination)
    report = destination.read_text()
    assert "Accepted target PSMs (reported probability >= 0.99): 4" in report
    assert "Distinct peptide sequences (I/L equivalent): 1" in report
    assert "AlphaNovo-only PSMs (every target protein appended): 1" in report
    assert "Distinct AlphaNovo-only peptide sequences (I/L equivalent): 1" in report
    with (search / "psm.tsv").open("a", newline="") as stream:
        csv.writer(stream, delimiter="\t").writerow(("INVALIDPEPTIDEK", "nan", "reference", ""))
    with pytest.raises(ValueError, match="Invalid reported Percolator probability"):
        dda_search.analyze_dda_reports(search.parent, tmp_path / "invalid_report.txt")


@pytest.mark.parametrize("invalid_input", ["predictions", "unique_stems", "decoy_tag", "existing_stage", "output_dir"])
def test_submission_rejects_invalid_inputs_before_queueing(pipeline_config, tmp_path, invalid_input, monkeypatch):
    monkeypatch.setattr(search.submitit, "AutoExecutor", Mock())
    if invalid_input == "predictions":
        pipeline_config.workflow.from_stage = "extend_fasta"
        pipeline_config.paths.predictions = [str(tmp_path / "missing*_predictions.csv")]
        exception, message = FileNotFoundError, "No prediction CSV"
    elif invalid_input == "unique_stems":
        second = tmp_path / "acquisition.raw"
        second.write_text("fixture acquisition")
        pipeline_config.paths.dda_files.append(str(second))
        exception, message = ValueError, "stems must be unique"
    elif invalid_input == "decoy_tag":
        (tmp_path / "workflow").write_text("database.decoy-tag=decoy_\nmsfragger.run-msfragger=true\n")
        exception, message = ValueError, "decoy-tag"
    elif invalid_input == "existing_stage":
        (tmp_path / "output" / "search_inputs").mkdir(parents=True)
        exception, message = FileExistsError, "search_inputs"
    else:
        pipeline_config.paths.output_dir = None
        exception, message = ValueError, r"paths\.output_dir is required"
    with pytest.raises(exception, match=message):
        dda_search.submit_dda_search_pipeline(pipeline_config, tmp_path)
    search.submitit.AutoExecutor.assert_not_called()


def test_read_dda_files_skips_blank_csv_rows(pipeline_config, tmp_path):
    manifest = tmp_path / "acquisitions.csv"
    manifest.write_text(f"sample,path\nfirst,{tmp_path / 'first.mzML'}\n\nsecond,{tmp_path / 'second.mzML'}\n")
    pipeline_config.paths.dda_files = str(manifest)
    assert dda_search.read_dda_files(pipeline_config) == [tmp_path / "first.mzML", tmp_path / "second.mzML"]


@pytest.mark.parametrize(
    ("rows", "message"),
    [([], "manifest is empty"), (["/first/run.mzML", "/second/run.mzML"], r"must be unique: \['run'\]")],
)
def test_manifest_requires_distinct_acquisition_basenames(tmp_path, rows, message):
    """Staged acquisitions share one directory, so repeated basenames would overwrite each other."""
    manifest = tmp_path / "search.fp-manifest"
    manifest.write_text("".join(f"{row}\tsample\t\tDDA\n" for row in rows))
    with pytest.raises(InputFileError, match=message):
        read_fragpipe_manifest(manifest)


@pytest.mark.parametrize(("appended", "decoy_kept"), [("ACDEK", True), ("EDCLK", False), ("EDCIK", False)])
def test_appended_decoy_dropped_when_il_equivalent_to_an_appended_target(tmp_path, appended, decoy_kept):
    source = tmp_path / "targets.faa"
    source.write_text(f">a|alphanovo_1\nLCDEK\n>a|alphanovo_2\n{appended}\n")
    destination = tmp_path / "target_decoy.faa"
    dda_search.prepare_target_decoys(source, destination)
    assert (">rev_a|alphanovo_1\n" in destination.read_text()) is decoy_kept
