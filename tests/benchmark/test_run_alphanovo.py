from pathlib import Path
from types import SimpleNamespace

import h5py
import pandas as pd
import pytest
from omegaconf import OmegaConf

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import Results
from experiments.benchmark.run_alphanovo import main


def test_benchmark_entrypoint_saves_predictions_without_native_metrics(tmp_path, monkeypatch):
    input_hdf = _acquisition_hdf(tmp_path / "human.hdf")
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.touch()
    output = tmp_path / "predictions"
    config = OmegaConf.create(
        {
            "inference": {
                "model": {"checkpoint": str(checkpoint)},
                "species_data_root": str(input_hdf),
                "compute_metrics": False,
                "precursor_match_mode": "window",
                "results": {"path": str(output), "filename": "cell_alphanovo.csv"},
            }
        }
    )

    def evaluate(paths, *, name):
        assert paths == [input_hdf]
        return Results(
            metrics=None,
            predictions=pd.DataFrame(
                {"source_file": ["run.raw"], "source_spectrum_id": ["00017"], "prediction": ["PEPTIDE"]}
            ),
            name=name,
        )

    monkeypatch.setattr(
        "experiments.benchmark.run_alphanovo.ModelController",
        lambda _config: SimpleNamespace(evaluate=evaluate, model=SimpleNamespace(alphabet=Alphabet())),
    )
    main.__wrapped__(config)

    predictions = pd.read_csv(output / "human" / "human_predictions.csv", dtype={"source_spectrum_id": str})
    assert predictions["source_spectrum_id"].tolist() == ["00017"]
    assert not (output / "human" / "human_metrics.csv").exists()
    assert pd.read_csv(output / "cell_alphanovo.csv")["name"].tolist() == ["human"]

    with pytest.raises(FileExistsError, match="fresh AlphaNovo prediction path"):
        main.__wrapped__(config)
    assert pd.read_csv(output / "human" / "human_predictions.csv", dtype={"source_spectrum_id": str}).equals(
        predictions
    )


def _acquisition_hdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in {
            "precursor_mz": [500.2],
            "precursor_mz_observed": [500.2],
            "charge": [2],
            "charge_observed": [2],
            "isolation_window_target_mz": [500.2],
            "isolation_window_lower_offset": [0.5],
            "isolation_window_upper_offset": [0.75],
            "rt": [10.0],
            "rt_norm": [1.0],
            "spec_idx": [17],
            "source_file": [b"run.raw"],
            "source_spectrum_id": [b"00017"],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [1],
            "nAA": [7],
            "sequence": [b"PEPTIDE"],
            "mods": [b""],
            "mod_sites": [b""],
        }.items():
            group[name] = values
        fragments = handle.create_group("library/fragment_df")
        fragments["mz"] = [150.0]
        fragments["intensity"] = [10.0]
    return path
