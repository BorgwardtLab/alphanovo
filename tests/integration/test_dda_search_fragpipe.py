"""Exercise the reusable DDA entry point through an installed FragPipe runtime."""

import json
import os
from pathlib import Path

import pytest
from lxml import etree
from pyteomics import mass

from alphanovo.cli import dda_search

AN_ID = "a|alphanovo_pooled_MMPEPTLDERKAAAARAAAAK"


@pytest.fixture(scope="module")
def fragpipe_runtime() -> dict[str, Path]:
    """Use explicitly configured tools; portable CI skips the native runtime lane."""
    names = {"fragpipe": "FRAGPIPE_BIN", "tools_folder": "FRAGPIPE_TOOLS", "java_home": "MSFRAGGER_JAVA_HOME"}
    if any(os.environ.get(name) is None for name in names.values()):
        pytest.skip("Set FRAGPIPE_BIN, FRAGPIPE_TOOLS and MSFRAGGER_JAVA_HOME")
    paths = {key: Path(os.environ[name]).resolve() for key, name in names.items()}
    assert paths["fragpipe"].is_file()
    assert paths["tools_folder"].is_dir()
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


@pytest.fixture
def scratch_root(tmp_path) -> Path:
    path = tmp_path / "nvme"
    path.mkdir()
    return path


def _assert_private_acquisition(completed: dict, original: str, stage: Path, scratch_root: Path) -> None:
    private = completed["execution_inputs"]["acquisition_0"]
    raw = Path(private)
    assert raw.is_relative_to(scratch_root)
    assert not raw.exists()
    assert not list(scratch_root.iterdir())
    assert completed["execution_inputs_retained"] is False
    assert completed["inputs"]["acquisition_0"] == original
    manifest = Path(completed["outputs"]["search_manifest"])
    assert manifest.is_relative_to(stage)
    assert manifest.read_text() == f"{raw}\tsmoke\t\tDDA\n"


def _mgf(path: Path, sequences: list[str]) -> None:
    with path.open("w") as handle:
        for scan, sequence in enumerate(sequences, start=1):
            peaks = sorted(
                mass.fast_mass(sequence=fragment, ion_type=kind, charge=1)
                for cut in range(1, len(sequence))
                for fragment, kind in ((sequence[:cut], "b"), (sequence[cut:], "y"))
            )
            handle.write(
                f"BEGIN IONS\nTITLE=toy.{scan:05}.{scan:05}.2\nSCANS={scan}\n"
                f"PEPMASS={mass.fast_mass(sequence=sequence, charge=2):.8f}\nCHARGE=2+\nRTINSECONDS={scan}\n"
            )
            handle.writelines(f"{mz:.8f} 10000.0\n" for mz in peaks)
            handle.write("END IONS\n")


def _toy_inputs(inputs: Path, acquisitions: Path) -> tuple[Path, Path, Path]:
    fasta = inputs / "extended.fasta"
    fasta.write_text(f">sp|P1|REF reference\nQLNLELGVPK\n>{AN_ID}\nMMPEPTLDERKAAAARAAAAK\n")
    database = inputs / "target_decoy.faa"
    dda_search.prepare_target_decoys(fasta, database)
    spectra = acquisitions / "toy.mgf"
    _mgf(spectra, ["MMPEPTLDER", "QLNLELGVPK"])
    manifest = inputs / "toy.fp-manifest"
    manifest.write_text(f"{spectra}\tsmoke\t\tDDA\n")
    return database, spectra, manifest


@pytest.mark.parametrize("parts", [1, 2])
def test_reusable_dda_entry_point_digests_appended_entries_through_actual_fragpipe(
    tmp_path, hydra_config, fragpipe_runtime, monkeypatch, parts, scratch_root
):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    inputs, acquisitions = tmp_path / "inputs", tmp_path / "acquisitions"
    inputs.mkdir()
    acquisitions.mkdir()
    fasta, spectra, manifest = _toy_inputs(inputs, acquisitions)
    workflow = inputs / "search-only.workflow"
    default_workflow = fragpipe_runtime["default_workflow"]
    _search_only_workflow(default_workflow, workflow, fasta, parts)
    bindings = {path: path.read_bytes() for path in (default_workflow, fasta, workflow, manifest, spectra)}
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
            "msfragger.ram_gb=4",
            "workflow.stages.search.cpus_per_task=2",
            "workflow.stages.search.mem_gb=8",
            "workflow.stages.search.timeout_min=5",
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
    _assert_private_acquisition(completed, str(spectra.resolve()), stage, scratch_root)
    assert all(path.read_bytes() == contents for path, contents in bindings.items())
    for directory, original in listings.items():
        assert {path.relative_to(directory) for path in directory.rglob("*")} == original
    hits = [hit for path in stage.rglob("*.pepXML") for hit in etree.parse(path).findall(".//{*}search_hit")]
    assert any(hit.attrib["peptide"] == "MMPEPTLDER" and hit.attrib["protein"] == AN_ID for hit in hits)
