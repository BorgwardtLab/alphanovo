"""Prediction ignores attached labels without changing the training targets."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch
from alphabase.spectral_library.flat import SpecLibFlat
from datasets import DatasetInfo
from pyarrow import ipc

from alphanovo.dataset.collate import Collator
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.datamodule import DeNovoDataModule


@pytest.fixture(params=["in_memory", "streaming"])
def make_input(tmp_path, request):
    def write(labels):
        count = len(labels)
        spectra = pd.DataFrame(
            {
                "charge": [2] * count,
                "precursor_mz": [500.0] * count,
                "rt": [10.0] * count,
                "rt_norm": [0.5] * count,
                "spec_idx": list(range(count)),
                "sequence": [label[0] for label in labels],
                "mods": [label[1] for label in labels],
                "mod_sites": [label[2] for label in labels],
                "nAA": [len(label[0]) for label in labels],
                "sequence_coverage": [label[3] for label in labels],
            }
        )
        if request.param == "in_memory":
            path = tmp_path / "spectra.hdf"
            spectra["flat_frag_start_idx"] = np.arange(count) * 2
            spectra["flat_frag_stop_idx"] = (np.arange(count) + 1) * 2
            library = SpecLibFlat()
            library._precursor_df = spectra
            library._fragment_df = pd.DataFrame(
                {"mz": np.tile([100.0, 200.0], count), "intensity": np.tile([1.0, 0.5], count)}
            )
            library._protein_df = pd.DataFrame()
            library.save_hdf(str(path))
        else:
            path = tmp_path / "train"
            path.mkdir()
            spectra["mzs"] = [[100.0, 200.0]] * count
            spectra["intensities"] = [[1.0, 0.5]] * count
            table = pa.Table.from_pandas(spectra, preserve_index=False)
            with (
                (path / "data-00000-of-00001.arrow").open("wb") as handle,
                ipc.new_stream(handle, table.schema) as writer,
            ):
                writer.write_table(table)
            DatasetInfo(splits={"train": {"name": "train", "num_examples": count, "num_bytes": 0}}).write_to_directory(
                str(tmp_path)
            )
        return str(path), request.param

    return write


@pytest.fixture
def make_datamodule(make_input, alphabet):
    def create(labels, *, include_targets=True, stage="test"):
        path, dataset_type = make_input(labels)
        return DeNovoDataModule(
            **{"train_paths" if stage == "fit" else "test_paths": path},
            dataset_type=dataset_type,
            alphabet=alphabet,
            n_workers=0,
            is_preprocessed=True,
            precursor_match_mode="ppm",
            hf_shuffle_buffer_size=10,
            shuffle_train=False,
            max_length=7,
            min_sequence_coverage=0.5,
            include_targets=include_targets,
            train_batch_size=1,
        )

    return create


@pytest.mark.parametrize("method", ["greedy", "constrained"])
def test_prediction_preserves_entries_and_ignores_labels(make_datamodule, tiny_model_kwargs, mock_trainer, method):
    labels = [("PEP", "", "", 1.0), ("PEP", "MassShift:+12.3456789@P", "1", 1.0), ("A" * 150, "", "", 0.0)]
    datamodule = make_datamodule(labels, include_targets=False)
    datamodule.setup("predict")
    records = list(datamodule.test_dataset)
    assert [(record["sequence"], record["mods"], record["mod_sites"]) for record in records] == [
        label[:3] for label in labels
    ]
    batch = next(iter(datamodule.predict_dataloader()))
    assert batch["gt_tokens"] is None
    assert batch["spec_idx"].tolist() == [0, 1, 2]
    model = AlphaNovo(
        **{**tiny_model_kwargs, "max_length": 7, "n_beams": 2, "num_return_sequences": 2, "prediction_method": method}
    ).eval()
    model._trainer = mock_trainer
    with torch.inference_mode():
        output = model.predict_step(batch, 0)
    assert output.gt_tokens is None
    assert output.prediction.shape[0] == len(labels)
    for index in range(1, len(labels)):
        torch.testing.assert_close(output.prediction[0], output.prediction[index], rtol=0, atol=0)
        torch.testing.assert_close(output.conf[0], output.conf[index], rtol=0, atol=0)


@pytest.mark.parametrize("stage", ["fit", "test"])
def test_targets_keep_training_and_evaluation_filters(make_datamodule, stage):
    datamodule = make_datamodule([("PEP", "", "", 1.0), ("A" * 150, "", "", 1.0), ("PEP", "", "", 0.0)], stage=stage)
    datamodule.setup(stage)
    loader = datamodule.train_dataloader() if stage == "fit" else datamodule.test_dataloader()
    batches = list(loader)
    assert len(batches) == 1
    assert batches[0]["spec_idx"].tolist() == [0]
    assert batches[0]["gt_tokens"] is not None


def test_targets_still_enforce_decoder_length(alphabet):
    record = {
        "sequence": "PEP",
        "mods": "",
        "mod_sites": "",
        "mzs": [100.0, 200.0],
        "intensities": [1.0, 0.5],
        "charge": 2,
        "model_precursor_mz": 500.0,
        "spec_idx": 0,
    }
    with pytest.raises(ValueError, match="targets exceeding max_length"):
        Collator(alphabet, max_length=1)([record])
    batch = Collator(alphabet, max_length=1, include_targets=False)([record])
    assert batch["gt_tokens"] is None
    assert batch["spec_idx"].tolist() == [0]
