"""Tiny explicit reference-repair evidence used by scoring boundary regressions."""

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from submitit.core import utils as submitit_utils
from submitit.slurm.slurm import SlurmExecutor


@pytest.fixture
def submitit_scheduler(monkeypatch):
    state = SimpleNamespace(scripts=[], error=None, before_submit=None)

    def submit(command):
        assert command.command[0] == "sbatch"
        if state.before_submit is not None:
            state.before_submit()
        state.scripts.append(Path(command.command[1]).read_text())
        if state.error is not None:
            raise state.error
        return "Submitted batch job 123"

    monkeypatch.setattr(SlurmExecutor, "affinity", classmethod(lambda cls: 2))
    monkeypatch.setattr(submitit_utils.CommandFunction, "__call__", submit)
    return state


@pytest.fixture
def repaired_reference_pair(tmp_path):
    """Keep obsolete labels, certified full-precision targets, and one strict row."""
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    source_dir = tmp_path / "source"
    for directory in (mgf_dir, hdf_dir, source_dir):
        directory.mkdir()
    mgf = mgf_dir / "repaired.mgf"
    mgf.write_text(
        "BEGIN IONS\nTITLE=first\nPEPMASS=500\nCHARGE=2+\nSEQ=E-17.027PEPTIDE\nEND IONS\n"
        "BEGIN IONS\nTITLE=second\nPEPMASS=600\nCHARGE=3+\nSEQ=AM-29.993PEPTIDE\nEND IONS\n"
        "BEGIN IONS\nTITLE=third\nPEPMASS=700\nCHARGE=2+\nSEQ=PEPTIDE\nEND IONS\n"
    )
    sequences = ["EPEPTIDE", "AMPEPTIDE", "PEPTIDE"]
    mods = ["Glu->pyro-Glu@E^Any_N-term", "MassShift:-29.992806@M", ""]
    old_mods = ["Gln->pyro-Glu@Q^Any_N-term", "Met->Hse@M^Any_C-term"]
    sites = ["1", "2", ""]
    hdf = hdf_dir / "repaired.hdf"
    with h5py.File(hdf, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for field, values in {
            "sequence": np.asarray(sequences, dtype="S"),
            "mods": np.asarray(mods, dtype="S"),
            "mod_sites": np.asarray(sites, dtype="S"),
            "charge": [2, 3, 2],
            "precursor_mz": [500.0, 600.0, 700.0],
            "spec_idx": [0, 1, 2],
            "mod_seq_hash": [11, 12, 13],
            "mod_seq_charge_hash": [13, 15, 15],
        }.items():
            group.create_dataset(field, data=values)
    producer = tmp_path / "producer.py"
    producer.write_text("# Immutable historical producer fixture.\n")
    shard = source_dir / "data-00000.arrow"
    shard.write_bytes(b"immutable source shard fixture")

    report = {
        "schema_version": 2,
        "cell_root": str(tmp_path),
        "source_root": str(source_dir),
        "producer": {"path": str(producer)},
        "inputs": ["mgf/repaired.mgf", "hdf/repaired.hdf"],
        "outputs": ["hdf/repaired.hdf"],
        "source_shards": [shard.name],
        "unchanged": {"mgf": {"repaired": "mgf/repaired.mgf"}},
        "counts": {"approved_annotation_repair": 2},
        "expected_counts": {"approved_annotation_repair": 2},
        "patches": [
            {
                "stratum": "repaired",
                "row": row,
                "sequence": sequences[row],
                "charge": [2, 3][row],
                "old_mods": old_mods[row],
                "new_mods": mods[row],
                "mod_sites": sites[row],
                "old_mod_seq_hash": 11 + row,
                "new_mod_seq_hash": 11 + row,
                "old_mod_seq_charge_hash": [13, 15][row],
                "new_mod_seq_charge_hash": [13, 15][row],
                "reason": "approved_annotation_repair",
                "source": {
                    "shard": shard.name,
                    "row": row,
                    "mods": old_mods[row],
                    "mod_sites": sites[row],
                    "mod_seq_hash": 11 + row,
                    "mod_seq_charge_hash": [13, 15][row],
                },
            }
            for row in range(2)
        ],
    }
    manifest = tmp_path / "reference_repair.json"
    manifest.write_text(json.dumps(report))
    return {"mgf": mgf, "hdf": hdf, "manifest": manifest, "producer": producer, "shard": shard, "report": report}
