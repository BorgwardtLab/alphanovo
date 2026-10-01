"""Exercise the reusable DDA entry point through an installed FragPipe runtime."""

import json
import os
from pathlib import Path

import pytest
from defusedxml import ElementTree

from alphanovo.cli import dda_search
from scripts.dda_search import native_hits, peptide_inputs
from tests import test_metaproteomics_intact_msfragger as native_tests


@pytest.fixture(scope="module")
def fragpipe_runtime() -> dict[str, Path]:
    """Use explicitly configured tools; portable CI skips the native runtime lane."""
    names = {
        "fragpipe": "FRAGPIPE_BIN",
        "tools_folder": "FRAGPIPE_TOOLS",
        "msfragger": "MSFRAGGER_JAR",
        "java_home": "MSFRAGGER_JAVA_HOME",
    }
    if any(os.environ.get(name) is None for name in names.values()):
        pytest.skip("Set FRAGPIPE_BIN, FRAGPIPE_TOOLS, MSFRAGGER_JAR and MSFRAGGER_JAVA_HOME")
    paths = {key: Path(os.environ[name]).resolve() for key, name in names.items()}
    assert paths["fragpipe"].is_file()
    assert paths["tools_folder"].is_dir()
    assert paths["msfragger"].is_file()
    assert (paths["java_home"] / "bin/java").is_file()
    paths["default_workflow"] = paths["fragpipe"].parent.parent / "workflows/Default.workflow"
    assert paths["default_workflow"].is_file()
    return paths


def _search_only_workflow(source: Path, destination: Path, database: Path, parts: int) -> None:
    fields = {
        key.strip(): value.strip()
        for line in source.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
        for key, value in [line.split("=", 1)]
    }
    for key in fields:
        if ".run-" in key or ".run_" in key or key.startswith("run-"):
            fields[key] = "true" if key == "msfragger.run-msfragger" else "false"
    fields.update(
        {
            "database.db-path": str(database),
            "msfragger.calibrate_mass": "0",
            "msfragger.misc.slice-db": str(parts),
            "msfragger.use_all_mods_in_first_search": "false",
        }
    )
    destination.write_text("".join(f"{key}={value}\n" for key, value in fields.items()))


def _assert_native_proofs(stage: Path, proofs: list[dict], parts: int) -> None:
    records = [json.loads(Path(proof["path"]).read_text()) for proof in proofs]
    assert len({record.get("source_cache", record["cache"])["path"] for record in records}) == parts
    if parts > 1:
        assert not (stage / "split_peptide_index_tempdir").exists()
        for record in records:
            assert record["archive_method"] == "verified_hard_links"
            assert Path(record["cache"]["path"]).is_relative_to(stage / "intact_indices")
            assert not Path(record["source_cache"]["path"]).exists()


@pytest.fixture
def scratch_root(tmp_path) -> Path:
    path = tmp_path / "nvme"
    path.mkdir()
    return path


def _assert_private_acquisition(completed: dict, original: dict, stage: Path, scratch_root: Path) -> None:
    private = completed["execution_inputs"]["acquisition_0"]
    raw = Path(private["path"])
    assert raw.is_relative_to(scratch_root)
    assert not raw.exists()
    assert not list(scratch_root.iterdir())
    assert completed["execution_inputs_retained"] is False
    assert {key: private[key] for key in ("sha256", "size")} == {key: original[key] for key in ("sha256", "size")}
    assert completed["inputs"]["acquisition_0"] == original
    manifest = Path(completed["outputs"]["search_manifest"]["path"])
    assert manifest.is_relative_to(stage)
    assert manifest.read_text() == f"{raw}\tsmoke\t\tDDA\n"


def _toy_native_inputs(inputs: Path, acquisitions: Path) -> tuple[Path, Path, Path, str, str]:
    sequence = "MMPEPTIDERKAAAARAAAAK"
    decoy = sequence[0] + sequence[1:-1][::-1] + sequence[-1]
    reference = b">reference original description\r\nQLNLELGVPK\r\n>rev_reference\r\nKPVGLELNLQ\r\n"
    fasta = inputs / "target_decoy.faa"
    fasta.write_bytes(reference + (f">{native_tests.AN_ID}\n{sequence}\n>rev_{native_tests.AN_ID}\n{decoy}\n").encode())
    spectra = acquisitions / "toy.mgf"
    native_tests._mgf(spectra, [sequence, "QLNLELGVPK"])
    manifest = inputs / "toy.fp-manifest"
    manifest.write_text(f"{spectra}\tsmoke\t\tDDA\n")
    return fasta, spectra, manifest, sequence, decoy


def _assert_native_hit_reuse(config, stage: Path, scratch_root: Path, output: Path, spectra: Path) -> None:
    original_outputs = {path: peptide_inputs.file_identity(path) for path in stage.rglob("*") if path.is_file()}
    reused_config = config.copy()
    reused_config.paths.output_dir = str(output)
    reused = native_hits.run_native_hit_reuse(reused_config, stage, scratch_root=scratch_root)
    assert reused["schema"] == native_hits.SCHEMA
    assert reused["status"] == "complete"
    assert reused["scoring_recomputed"] is False
    assert reused["rows_dropped"] == 0
    assert reused["reports"] == {}
    assert [item["run"] for item in reused["native_hit_population"]] == [spectra.stem]
    assert all(peptide_inputs.file_identity(path) == identity for path, identity in original_outputs.items())
    assert not list(output.rglob("*.pepindex"))
    assert not list(scratch_root.iterdir())


@pytest.mark.parametrize("parts", [1, 2])
def test_reusable_dda_entry_point_searches_intact_an_through_actual_fragpipe(
    tmp_path, hydra_config, fragpipe_runtime, monkeypatch, parts, scratch_root
):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    inputs, acquisitions = tmp_path / "inputs", tmp_path / "acquisitions"
    inputs.mkdir()
    acquisitions.mkdir()
    fasta, spectra, manifest, sequence, decoy = _toy_native_inputs(inputs, acquisitions)
    reference = b">reference original description\r\nQLNLELGVPK\r\n>rev_reference\r\nKPVGLELNLQ\r\n"
    workflow = inputs / "search-only.workflow"
    default_workflow = fragpipe_runtime["default_workflow"]
    _search_only_workflow(default_workflow, workflow, fasta, parts)
    bindings = {
        path: peptide_inputs.file_identity(path) for path in (default_workflow, fasta, workflow, manifest, spectra)
    }
    listings = {
        directory: {path.relative_to(directory) for path in directory.rglob("*")}
        for directory in (inputs, acquisitions)
    }
    stage = tmp_path / "outputs/search"
    config = hydra_config(
        config_name="dda_search",
        overrides=[
            f"paths.target_decoy_fasta={fasta}",
            f"paths.fragpipe_workflow={workflow}",
            f"paths.fragpipe_manifest={manifest}",
            f"paths.output_dir={stage}",
            *(f"tools.{name}={fragpipe_runtime[name]}" for name in dda_search.TOOL_PATHS),
            "tools.ram_gb=4",
            "resources.cpus_per_task=2",
            "resources.mem_gb=8",
            "resources.timeout_min=5",
        ],
    )
    try:
        completed = dda_search.run_dda_search(config, scratch_root=scratch_root)
    except Exception:
        log = stage / "fragpipe.log"
        if log.is_file():
            print(log.read_text())
        raise
    assert completed["status"] == "complete"
    assert json.loads((stage / "COMPLETE.json").read_text()) == completed
    _assert_private_acquisition(completed, bindings[spectra], stage, scratch_root)
    encoded = (stage / "database/target_decoy.faa").read_bytes()
    assert encoded.startswith(reference)
    assert f">{native_tests.AN_ID}\nXK{sequence}\n".encode() in encoded
    assert f">rev_{native_tests.AN_ID}\nXK{decoy}\n".encode() in encoded
    assert all(peptide_inputs.file_identity(path) == identity for path, identity in bindings.items())
    for directory, original in listings.items():
        assert {path.relative_to(directory) for path in directory.rglob("*")} == original
    adapter = completed["outputs"]["adapter"]
    proofs = peptide_inputs.collect_index_proofs(
        stage,
        adapter=adapter,
        parameters=stage / "fragger.params",
        database=completed["outputs"]["search_database"],
        parts=parts,
    )
    _assert_native_proofs(stage, proofs, parts)
    recorded = json.loads((stage / "intact_index_proofs.json").read_text())
    assert recorded == {"adapter": adapter, "proofs": proofs}
    command = completed["command"]
    assert (Path(command[command.index("--config-tools-folder") + 1]) / "MSFragger-4.1.jar").resolve() == Path(
        adapter["path"]
    )
    hits = [hit for path in stage.rglob("*.pepXML") for hit in ElementTree.parse(path).findall(".//{*}search_hit")]
    assert any(hit.attrib["peptide"] == sequence and hit.attrib["protein"] == native_tests.AN_ID for hit in hits)
    _assert_native_hit_reuse(config, stage, scratch_root, tmp_path / "outputs/reused", spectra)
