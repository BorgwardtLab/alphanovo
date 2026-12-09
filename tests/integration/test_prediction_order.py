"""Check spectrum and candidate identities across prediction batch orders."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.datamodule import PREDICTION_GROUP_BATCHES
from alphanovo.runtime.controller import ModelController


@pytest.fixture
def prediction_controller(minimal_config, tiny_model_kwargs, test_data, peak_cap):
    minimal_config.preprocessing.n_peaks = peak_cap
    minimal_config.loaders.val_batch_size = 2
    minimal_config.compute.n_workers = 0
    minimal_config.inference.precursor_match_mode = "ppm"
    controller = ModelController(minimal_config)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        controller.model = AlphaNovo(
            **(tiny_model_kwargs | {"max_length": 8, "n_beams": 2, "num_return_sequences": 2}),
            prediction_method="constrained",
        ).eval()
    controller.initialize_data_module(test_paths=str(test_data["dataset_path"]))
    controller.datamodule.setup("predict")
    return controller


def _prediction_loaders(loader, world_size):
    if world_size == 1:
        return [loader]
    return [
        DataLoader(
            loader.dataset,
            batch_size=loader.batch_size,
            collate_fn=loader.collate_fn,
            sampler=DistributedSampler(loader.dataset, num_replicas=world_size, rank=rank, shuffle=False),
        )
        for rank in range(world_size)
    ]


@pytest.mark.parametrize("world_size", [1, 3])
@pytest.mark.parametrize(
    ("peak_cap", "score_atol"),
    [(8, 0.0), (32, np.finfo(np.float32).eps)],
    ids=["equal-peak-width", "variable-peak-width"],
)
@torch.inference_mode()
def test_mass_sorted_predictions_restore_all_candidates(prediction_controller, world_size, score_atol) -> None:
    controller = prediction_controller
    frames = []
    for sort_by_mass in (False, True):
        controller.datamodule.sort_by_precursor_mass = sort_by_mass
        loader = controller.datamodule.predict_dataloader()
        rows = torch.cat([batch["spec_idx"] for batch in loader]).numpy()
        dataset = controller.datamodule.test_dataset
        expected = (
            dataset.prediction_order(PREDICTION_GROUP_BATCHES * loader.batch_size)
            if sort_by_mass
            else np.arange(len(dataset))
        )
        np.testing.assert_array_equal(rows, expected)
        outputs = [
            controller.model.predict_step(batch)
            for partition in _prediction_loaders(loader, world_size)
            for batch in partition
        ]
        frames.append(pd.concat(controller.prediction_blocks(outputs), ignore_index=True))

    original, sorted_predictions = frames
    # Changing the padded peak width can round token and peptide scores differently.
    pd.testing.assert_frame_equal(
        original.drop(columns=["uncalibrated_score", "aa_scores"]),
        sorted_predictions.drop(columns=["uncalibrated_score", "aa_scores"]),
        check_exact=True,
    )
    np.testing.assert_allclose(
        original["uncalibrated_score"], sorted_predictions["uncalibrated_score"], rtol=0, atol=score_atol
    )
    np.testing.assert_allclose(
        np.stack(original["aa_scores"]), np.stack(sorted_predictions["aa_scores"]), rtol=0, atol=score_atol
    )
    assert len(sorted_predictions) == len(controller.datamodule.test_dataset) * controller.model.num_return_sequences
    assert not sorted_predictions.duplicated(["source_file", "spec_idx", "beam_rank"]).any()
    assert sorted_predictions["predicted_mz"].tolist() == [
        controller.alphabet.get_sequence_mass(tokens, int(charge))
        for tokens, charge in zip(
            sorted_predictions["peptide_prediction"], sorted_predictions["prec_charge"], strict=True
        )
    ]
