"""Prediction loads spectra without labels while training requires targets."""

from pathlib import Path

import h5py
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
    def write(labels, *, include_labels=True):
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
            if not include_labels:
                with h5py.File(path, "a") as handle:
                    for column in ("sequence", "mods", "mod_sites", "nAA", "sequence_coverage"):
                        del handle["library/precursor_df"][column]
        else:
            path = tmp_path / "train"
            path.mkdir()
            spectra["mzs"] = [[100.0, 200.0]] * count
            spectra["intensities"] = [[1.0, 0.5]] * count
            if not include_labels:
                spectra = spectra.drop(columns=["sequence", "mods", "mod_sites", "nAA", "sequence_coverage"])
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
    def create(labels, *, include_targets=True, include_labels=True, stage="test"):
        path, dataset_type = make_input(labels, include_labels=include_labels)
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
            eval_batch_size=1,
        )

    return create


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@pytest.mark.parametrize("include_labels", [True, False])
@pytest.mark.parametrize("method", ["greedy", "constrained"])
def test_prediction_preserves_entries_without_loading_labels(
    make_datamodule, tiny_model_kwargs, mock_trainer, method, include_labels, device
):
    labels = [("PEP", "", "", 1.0), ("PEP", "MassShift:+12.3456789@P", "1", 1.0), ("A" * 150, "", "", 0.0)]
    datamodule = make_datamodule(labels, include_targets=False, include_labels=include_labels)
    datamodule.setup("predict")
    dataset = datamodule.test_dataset
    columns_target = {"sequence", "mods", "mod_sites", "nAA", "sequence_coverage"}
    records = list(dataset)
    assert len(records) == len(labels)
    assert all(columns_target.isdisjoint(record) for record in records)
    if datamodule.dataset_type == "in_memory":
        assert columns_target.isdisjoint(dataset.speclib_flat.precursor_df.columns)
        with h5py.File(datamodule.test_paths, "r") as handle:
            spectra_source = handle["library/precursor_df"]
            columns_source = set(spectra_source)
            source = {
                column: spectra_source[column].asstr()[:]
                for column in ("sequence", "mods", "mod_sites")
                if column in spectra_source
            }
    else:
        assert columns_target.isdisjoint(dataset._base_iterable.column_names)
        path = Path(datamodule.test_paths) / "data-00000-of-00001.arrow"
        with path.open("rb") as handle:
            source = ipc.open_stream(handle).read_all().to_pydict()
        columns_source = set(source)
    if include_labels:
        assert columns_target.issubset(columns_source)
        labels_source = list(zip(*(source[column] for column in ("sequence", "mods", "mod_sites")), strict=True))
        assert labels_source == [label[:3] for label in labels]
    else:
        assert columns_target.isdisjoint(columns_source)
    batches = list(datamodule.predict_dataloader())
    assert all(batch["gt_tokens"] is None for batch in batches)
    assert [batch["spec_idx"].item() for batch in batches] == [0, 1, 2]
    model = (
        AlphaNovo(
            **{
                **tiny_model_kwargs,
                "max_length": 7,
                "n_beams": 2,
                "num_return_sequences": 2,
                "prediction_method": method,
            }
        )
        .to(device)
        .eval()
    )
    batches = [
        {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
        for batch in batches
    ]
    model._trainer = mock_trainer
    with torch.inference_mode():
        outputs = [model.predict_step(batch, index) for index, batch in enumerate(batches)]
    assert all(output.gt_tokens is None and output.prediction.shape[0] == 1 for output in outputs)
    for output in outputs[1:]:
        torch.testing.assert_close(outputs[0].prediction, output.prediction, rtol=0, atol=0)
        torch.testing.assert_close(outputs[0].conf, output.conf, rtol=0, atol=0)


@pytest.mark.parametrize("stage", ["fit", "test"])
def test_targets_keep_training_and_evaluation_filters(make_datamodule, stage):
    datamodule = make_datamodule([("PEP", "", "", 1.0), ("A" * 150, "", "", 1.0), ("PEP", "", "", 0.0)], stage=stage)
    datamodule.setup(stage)
    loader = datamodule.train_dataloader() if stage == "fit" else datamodule.test_dataloader()
    batches = list(loader)
    assert len(batches) == 1
    assert batches[0]["spec_idx"].tolist() == [0]
    assert batches[0]["gt_tokens"] is not None


@pytest.mark.parametrize("stage", ["fit", "test"])
def test_targets_require_label_columns(make_datamodule, stage):
    datamodule = make_datamodule([("PEP", "", "", 1.0)], include_labels=False, stage=stage)
    with pytest.raises(ValueError, match="'sequence'"):
        datamodule.setup(stage)


def test_targets_still_reject_unsupported_modifications(alphabet):
    record = {
        "sequence": "PEP",
        "mods": "MassShift:+12.3456789@P",
        "mod_sites": "1",
        "mzs": [100.0, 200.0],
        "intensities": [1.0, 0.5],
        "charge": 2,
        "model_precursor_mz": 500.0,
        "spec_idx": 0,
    }
    with pytest.raises((KeyError, ValueError)):
        Collator(alphabet)([record])
