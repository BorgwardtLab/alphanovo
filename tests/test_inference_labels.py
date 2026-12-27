"""Prediction uses spectra independently of stored peptide annotations."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch
from datasets import DatasetInfo
from omegaconf import OmegaConf
from pyarrow import ipc

from alphanovo.cli import inference
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.model.outputs import InferenceOutput
from alphanovo.runtime.controller import ModelController
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
)
from scripts import evaluate_per_file


@pytest.fixture(params=["in_memory", "streaming"])
def inference_input(tmp_path_factory, alphabet, request):
    def create(labels, *, min_sequence_coverage=0.0):
        tmp_path = tmp_path_factory.mktemp("spectra")
        data = {
            "charge": [2, 3],
            "precursor_mz_observed": [500.0, 600.0],
            "rt": [10.0, 20.0],
            "rt_norm": [0.5, 1.0],
            "source_file": ["spectra.raw", "spectra.raw"],
            "spec_idx": [17, 29],
            "sequence_coverage": [0.1, 1.0],
            "mzs": [[100.0, 200.0], [300.0, 400.0]],
            "intensities": [[10.0, 20.0], [30.0, 40.0]],
        }
        if labels is not None:
            data.update(
                sequence=[row[0] for row in labels],
                mods=[row[1] for row in labels],
                mod_sites=[row[2] for row in labels],
                nAA=[len(row[0]) for row in labels],
            )
        if request.param == "in_memory":
            path = tmp_path / "spectra.hdf"
            with h5py.File(path, "w") as handle:
                precursor = handle.create_group("library/precursor_df")
                for column, values in data.items():
                    if column not in {"mzs", "intensities"}:
                        precursor[column] = values
                precursor["flat_frag_start_idx"] = [0, 2]
                precursor["flat_frag_stop_idx"] = [2, 4]
                handle["library/fragment_df/mz"] = np.asarray(data["mzs"]).flatten()
                handle["library/fragment_df/intensity"] = np.asarray(data["intensities"]).flatten()
            source_paths = [path]
        else:
            path = tmp_path / "arrow" / "test"
            path.mkdir(parents=True)
            shard = path / "data-00000-of-00001.arrow"
            table = pa.Table.from_pydict(data)
            with shard.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
                writer.write_table(table)
            DatasetInfo(splits={"test": {"name": "test", "num_examples": 2, "num_bytes": 0}}).write_to_directory(
                str(path.parent)
            )
            source_paths = [shard, path.parent / "dataset_info.json"]
        datamodule = DeNovoDataModule(
            train_paths=str(path),
            valid_paths=str(path),
            test_paths=str(path),
            dataset_type=request.param,
            sort_by_precursor_mass=request.param == "in_memory",
            alphabet=alphabet,
            n_workers=0,
            is_preprocessed=True,
            precursor_match_mode="ppm",
            hf_shuffle_buffer_size=1,
            shuffle_train=False,
            train_batch_size=2,
            eval_batch_size=2,
            max_length=10,
            min_sequence_coverage=min_sequence_coverage,
        )
        return datamodule, source_paths

    return create


@pytest.fixture
def checkpoint_file(tmp_path_factory) -> str:
    """An existing file to name as the checkpoint in runs whose controller is mocked."""
    path = tmp_path_factory.mktemp("checkpoint") / "model.ckpt"
    path.touch()
    return str(path)


@pytest.mark.parametrize("inference_input", ["streaming"], indirect=True)
def test_sorting_streaming_prediction_input_raises(inference_input):
    datamodule, _ = inference_input([("PEPTIDE", "", ""), ("PEPTIDE", "", "")])
    datamodule.sort_by_precursor_mass = True
    datamodule.setup("predict")

    with pytest.raises(ValueError, match="sort_by_precursor_mass=false"):
        datamodule.predict_dataloader()


@pytest.mark.parametrize(
    "label",
    [
        ("PEPTIDE", "MassShift:+12.3456789@P", "1"),
        ("PEPTIDE", "not-a-modification", "invalid-site"),
        ("PEPTIDE" * 20, "", ""),
        None,
    ],
    ids=["unsupported-chemistry", "malformed", "over-length", "no-label-columns"],
)
def test_prediction_ignores_labels_and_label_filters(inference_input, label):
    labels = [label, ("PEPTIDE", "", "")] if label is not None else None
    datamodule, paths = inference_input(labels, min_sequence_coverage=0.9)
    source_bytes = {path: path.read_bytes() for path in paths}

    datamodule.setup("predict")
    batch = next(iter(datamodule.predict_dataloader()))

    assert batch["gt_tokens"] is None
    assert batch["spectra"][:, :, 0].tolist() == [[100.0, 200.0], [300.0, 400.0]]
    assert batch["precursors"][:, 1].tolist() == [2.0, 3.0]
    positions = batch["spec_idx"].numpy()
    target_columns = {"sequence", "mods", "mod_sites", "nAA", "sequence_coverage"}
    if datamodule.dataset_type == "in_memory":
        assert target_columns.isdisjoint(datamodule.test_dataset.speclib_flat.precursor_df.columns)
        identities = datamodule.test_dataset.spectrum_identity(positions)
        assert identities["source_file"].tolist() == ["spectra.raw", "spectra.raw"]
        assert identities["spec_idx"].tolist() == [17, 29]
    else:
        assert target_columns.isdisjoint(datamodule.test_dataset._base_iterable.column_names)
        assert positions.tolist() == [17, 29]
    assert {path: path.read_bytes() for path in paths} == source_bytes


@pytest.mark.parametrize("method", ["greedy", "constrained"])
def test_decoding_is_independent_of_stored_targets(inference_input, tiny_model_kwargs, mock_trainer, method):
    kwargs = tiny_model_kwargs | {"max_length": 7, "n_beams": 2, "num_return_sequences": 2, "prediction_method": method}
    model = AlphaNovo(**kwargs).eval()
    model._trainer = mock_trainer
    outputs = []
    for labels in (None, [("A" * 150, "", ""), ("PEP", "MassShift:+12.3456789@P", "1")]):
        datamodule, _ = inference_input(labels, min_sequence_coverage=0.9)
        datamodule.setup("predict")
        batch = next(iter(datamodule.predict_dataloader()))
        with torch.inference_mode():
            output = model.predict_step(batch, 0)
        assert output.gt_tokens is None
        assert output.prediction.shape[0] == 2
        outputs.append(output)
    unlabeled, labeled = outputs
    torch.testing.assert_close(unlabeled.prediction, labeled.prediction, rtol=0, atol=0)
    torch.testing.assert_close(unlabeled.conf, labeled.conf, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("stage", ["fit", "validate", "test"])
@pytest.mark.parametrize(
    ("label", "message"),
    [
        (("PEPTIDE", "MassShift:+12.3456789@P", "1"), "fixed vocabulary"),
        (("PEPTIDE", "not-a-modification", "1"), "Unknown modification"),
    ],
    ids=["unsupported-chemistry", "malformed"],
)
def test_labeled_stages_remain_strict_after_prediction(inference_input, stage, label, message):
    datamodule, _ = inference_input([label, ("PEPTIDE", "", "")])
    datamodule.setup("predict")
    assert next(iter(datamodule.predict_dataloader()))["gt_tokens"] is None

    datamodule.max_length = None
    datamodule.setup(stage)
    loader = {
        "fit": datamodule.train_dataloader,
        "validate": datamodule.val_dataloader,
        "test": datamodule.test_dataloader,
    }
    with pytest.raises(ValueError, match=message):
        list(loader[stage]())


def test_prediction_reloads_spectra_after_labeled_filtering(inference_input):
    datamodule, _ = inference_input([("PEPTIDE" * 20, "", ""), ("PEPTIDE", "", "")])
    datamodule.setup("test")
    assert next(iter(datamodule.test_dataloader()))["spectra"].shape[0] == 1

    datamodule.setup("predict")
    batch = next(iter(datamodule.predict_dataloader()))
    assert batch["spectra"].shape[0] == 2
    assert batch["gt_tokens"] is None

    datamodule.setup()
    batch = next(iter(datamodule.test_dataloader()))
    assert batch["spectra"].shape[0] == 1
    assert batch["gt_tokens"] is not None


@pytest.mark.parametrize("compute_metrics", [False, True])
def test_controller_only_loads_targets_for_requested_metrics(inference_input, test_config, alphabet, compute_metrics):
    datamodule, paths = inference_input([("PEPTIDE", "", ""), ("PEPTIDE", "", "")])
    config = test_config(config_name="inference")
    config.data.dataset_type = datamodule.dataset_type
    config.inference.sort_by_precursor_mass = datamodule.sort_by_precursor_mass
    config.inference.compute_metrics = compute_metrics
    config.compute.n_workers = 0
    config.model.context_conditioning.enabled = False
    config.loaders.is_preprocessed = True
    config.inference.precursor_match_mode = "ppm"
    controller = ModelController(config)
    controller.model = SimpleNamespace(alphabet=alphabet)
    observed = []

    class PredictionTrainer:
        def predict(self, model, *, dataloaders):
            observed.extend(list(dataloaders))
            return []

    controller.trainer = PredictionTrainer()
    input_path = paths[0] if datamodule.dataset_type == "in_memory" else paths[0].parent

    assert controller.predict_prepared([input_path])[0] == []

    assert observed
    assert all((batch["gt_tokens"] is not None) == compute_metrics for batch in observed)


@pytest.mark.parametrize("inference_input", ["streaming"], indirect=True)
def test_streaming_inference_writes_decoded_candidates_without_bags(
    inference_input, test_config, alphabet, checkpoint_file, tmp_path
):
    datamodule, paths = inference_input(None)
    datamodule.setup("predict")
    tokens = alphabet.encode("AMK", "Oxidation@M", "2")
    predictions = pd.DataFrame(
        {"source_file": ["spectra.raw"], "spec_idx": [17], "beam_rank": [0], "peptide_prediction": [tokens]}
    )
    config = test_config()
    config.inference.model.checkpoint = checkpoint_file
    config.inference.peak_path = str(paths[0])
    config.inference.output_path = str(tmp_path)
    config.inference.save_speclib = False
    with patch.object(inference, "ModelController") as controller:
        controller.return_value.predict_prepared.return_value = ([predictions], timedelta(0))
        controller.return_value.prediction_blocks.return_value = iter([predictions])
        controller.return_value.model.alphabet = alphabet
        controller.return_value.datamodule = datamodule
        inference.main.__wrapped__(config)

    exported = pd.read_csv(tmp_path / f"{paths[0].stem}_predictions.csv")
    assert exported[PREDICTION_COLUMN_PEPTIDE_MODIFIED].item() == alphabet.decode(tokens)
    assert exported[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].item() == "AMK"
    assert PREDICTION_COLUMN_BAGS not in exported


def test_inference_numbers_mgf_spectra_by_position_on_request(scans_mgf, test_config, checkpoint_file, tmp_path):
    config = test_config(config_name="inference")
    config.inference.model.checkpoint = checkpoint_file
    config.inference.peak_path = str(scans_mgf)
    config.inference.output_path = str(tmp_path / "output")
    config.inference.mgf_spec_idx_by_position = True
    with patch.object(inference, "ModelController") as controller:
        controller.return_value.predict_prepared.return_value = ([], timedelta(0))
        inference.main.__wrapped__(config)

    (library,) = controller.return_value.predict_prepared.call_args.args[0]
    with h5py.File(library) as handle:
        assert handle["library/precursor_df/spec_idx"][:].tolist() == [0, 2]


@pytest.mark.parametrize(
    ("setting", "value", "error", "message"),
    [
        ("inference.precursor_match_mode", "PPM", ValueError, r"precursor_match_mode must be one of .* got 'PPM'"),
        ("inference.model.checkpoint", "absent.ckpt", FileNotFoundError, "Checkpoint file not found: absent.ckpt"),
        ("data.limit_loaded_files", 0, ValueError, r"data\.limit_loaded_files must be null or at least 1, got 0"),
    ],
)
def test_inference_rejects_settings_before_reading_spectra(
    scans_mgf, test_config, checkpoint_file, tmp_path, setting, value, error, message
):
    config = test_config(config_name="inference")
    config.inference.model.checkpoint = checkpoint_file
    config.inference.peak_path = str(scans_mgf)
    config.inference.output_path = str(tmp_path / "output")
    OmegaConf.update(config, setting, value)

    with pytest.raises(error, match=message):
        inference.main.__wrapped__(config)

    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("inference_input", ["in_memory"], indirect=True)
def test_inference_output_does_not_depend_on_block_size(
    inference_input, test_config, alphabet, checkpoint_file, tmp_path, caplog
):
    datamodule, paths = inference_input(None)
    datamodule.setup("predict")
    peptides = [
        [alphabet.cls_idx, *alphabet.encode(sequence, "", ""), alphabet.eos_idx, alphabet.padding_idx]
        for sequence in ("PEPTIDEK", "PEPTLDEK", "AMKQRSTV", "GGGGGGGG")
    ]
    output = InferenceOutput(
        prediction=torch.tensor([[peptides[0], peptides[1]], [peptides[2], peptides[3]], [peptides[1], peptides[0]]]),
        precursors=torch.tensor([[1197.6, 3.0, 600.0], [998.0, 2.0, 500.0], [1197.6, 3.0, 600.0]]),
        conf=torch.tensor([[0.9, 0.8], [0.7, 0.6], [0.95, 0.5]]),
        calibrated_score=torch.tensor([[0.99, 0.2], [0.3, 0.95], [0.99, 0.1]]),
        token_scores=torch.linspace(0, 1, 3 * 2 * len(peptides[0])).reshape(3, 2, -1),
        spec_idx=torch.tensor([1, 0, 1]),
    )
    config = test_config(config_name="inference")
    config.inference.model.checkpoint = checkpoint_file
    config.inference.peak_path = str(paths[0])
    config.inference.save_speclib = False
    written = {}
    for spectra_per_block in (1, 2):
        config.inference.export_block_spectra = spectra_per_block
        config.inference.output_path = str(tmp_path / str(spectra_per_block))
        controller = ModelController(config)
        controller.model = SimpleNamespace(alphabet=alphabet)
        controller.datamodule = datamodule
        with (
            patch.object(inference, "ModelController", return_value=controller),
            patch.object(controller, "prepare_inference"),
            patch.object(controller, "predict_prepared", return_value=([output], timedelta(0))),
            patch.object(inference, "_annotate_block", wraps=inference._annotate_block) as annotate_block,
        ):
            inference.main.__wrapped__(config)
        assert annotate_block.call_count == 3 - spectra_per_block
        written[spectra_per_block] = tmp_path / str(spectra_per_block) / f"{paths[0].stem}_predictions.csv"
        assert "Sequenced 2 spectra, 1 with a best candidate of calibrated_score >= 0.9" in caplog.text
        assert str(written[spectra_per_block]) in caplog.text
        caplog.clear()

    assert written[1].read_bytes() == written[2].read_bytes()
    exported = pd.read_csv(written[2])
    assert set(exported[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]) == {"PEPTLDEK", "AMKQRSTV", "GGGGGGGG"}
    assert exported[PREDICTION_COLUMN_BAGS].notna().all()


def test_per_file_evaluation_rejects_disabled_labels_before_loading(tmp_path):
    (tmp_path / "spectra.hdf").touch()
    with (
        patch.object(evaluate_per_file, "configure_logging"),
        patch.object(evaluate_per_file, "ModelController") as controller,
        pytest.raises(ValueError, match="compute_metrics"),
    ):
        evaluate_per_file.main(
            checkpoint=tmp_path / "model.ckpt",
            peak_dir=tmp_path,
            output_csv=tmp_path / "metrics.csv",
            overrides=["inference.compute_metrics=false"],
        )
    controller.assert_not_called()
