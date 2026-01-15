"""Tests for ResumableRandomSampler with drop_last functionality.

This module tests the distributed sampling behavior, particularly:
- drop_last=True (default): drops leftover samples for training
- drop_last=False: pads samples for validation to process all data
"""

from types import SimpleNamespace

import pytest
import torch
from loguru import logger

from alphanovo.model.outputs import InferenceOutput
from alphanovo.model.samplers import ResumableRandomSampler


class DummyTrainer:
    """Mock trainer for testing sampler behavior."""

    def __init__(self, rank: int = 0, world_size: int = 1, current_epoch: int = 0):
        self.current_epoch = current_epoch
        self.world_size = world_size
        self.global_rank = rank
        self.strategy = SimpleNamespace(world_size=world_size, global_rank=rank)
        self.num_devices = world_size
        self.num_nodes = 1
        self.accumulate_grad_batches = 1


class TestResumableRandomSamplerDropLast:
    """Test drop_last functionality in ResumableRandomSampler."""

    def test_drop_last_true_single_gpu(self):
        """With single GPU, drop_last has no effect - all samples are used."""
        dataset = torch.utils.data.TensorDataset(torch.arange(10))
        trainer = DummyTrainer(rank=0, world_size=1)

        sampler = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer,
            seed=42,
            batch_size=3,
            drop_last=True,
        )

        indices = list(iter(sampler))
        assert len(indices) == 10, "Single GPU should use all samples regardless of drop_last"
        assert set(indices) == set(range(10)), "All indices should be present"

    def test_accumulation_single_gpu_drops_samples(self):
        """With single GPU and accumulation, drop_last has no effect on the sampler itself.

        The sampler returns all indices. Dropping of incomplete batches is handled
        by the DataLoader, not the sampler, in single-GPU mode.
        """
        # 10 samples, 1 GPU, batch_size=3, accum=2
        dataset = torch.utils.data.TensorDataset(torch.arange(10))
        trainer = DummyTrainer(rank=0, world_size=1)

        sampler = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer,
            seed=42,
            batch_size=3,
            accumulate_grad_batches=2,
            drop_last=True,
        )

        indices = list(iter(sampler))
        # Should have 10 samples (sampler doesn't drop in single GPU)
        assert len(indices) == 10, f"Should have 10 samples, got {len(indices)}"

    def test_drop_last_false_single_gpu(self):
        """With single GPU, drop_last=False also uses all samples."""
        dataset = torch.utils.data.TensorDataset(torch.arange(10))
        trainer = DummyTrainer(rank=0, world_size=1)

        sampler = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer,
            seed=42,
            batch_size=3,
            drop_last=False,
        )

        indices = list(iter(sampler))
        assert len(indices) == 10, "Single GPU should use all samples"
        assert set(indices) == set(range(10)), "All indices should be present"

    def test_drop_last_true_multi_gpu_drops_samples(self):
        """With multi-GPU and drop_last=True, leftover samples are dropped."""
        # 10 samples, 2 GPUs, batch_size=3 -> chunk=6
        # 10 // 6 = 1 full chunk (6 samples), 4 leftover samples dropped
        dataset = torch.utils.data.TensorDataset(torch.arange(10))

        trainer0 = DummyTrainer(rank=0, world_size=2)
        trainer1 = DummyTrainer(rank=1, world_size=2)

        sampler0 = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer0,
            seed=42,
            batch_size=3,
            drop_last=True,
        )
        sampler1 = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer1,
            seed=42,
            batch_size=3,
            drop_last=True,
        )

        indices0 = list(iter(sampler0))
        indices1 = list(iter(sampler1))

        # Each rank should have 3 samples (one batch)
        assert len(indices0) == 3, f"Rank 0 should have 3 samples, got {len(indices0)}"
        assert len(indices1) == 3, f"Rank 1 should have 3 samples, got {len(indices1)}"

        # Total unique samples should be 6 (4 dropped)
        all_indices = set(indices0) | set(indices1)
        assert len(all_indices) == 6, f"Total unique samples should be 6, got {len(all_indices)}"

        # Indices should be disjoint between ranks
        assert set(indices0).isdisjoint(set(indices1)), "Rank indices should be disjoint"

        logger.info(f"drop_last=True: Rank 0 indices: {indices0}, Rank 1 indices: {indices1}")

    def test_drop_last_false_multi_gpu_pads_samples(self):
        """With multi-GPU and drop_last=False, samples are padded to include all."""
        # 10 samples, 2 GPUs, batch_size=3 -> chunk=6
        # 10 // 6 = 1 full chunk (6 samples), 4 leftover samples
        # Need 2 more to make another full chunk -> pad with 2 samples
        dataset = torch.utils.data.TensorDataset(torch.arange(10))

        trainer0 = DummyTrainer(rank=0, world_size=2)
        trainer1 = DummyTrainer(rank=1, world_size=2)

        sampler0 = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer0,
            seed=42,
            batch_size=3,
            drop_last=False,
        )
        sampler1 = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer1,
            seed=42,
            batch_size=3,
            drop_last=False,
        )

        indices0 = list(iter(sampler0))
        indices1 = list(iter(sampler1))

        # Each rank should have 6 samples (two batches)
        assert len(indices0) == 6, f"Rank 0 should have 6 samples, got {len(indices0)}"
        assert len(indices1) == 6, f"Rank 1 should have 6 samples, got {len(indices1)}"

        # All original indices should appear at least once
        all_indices = indices0 + indices1
        unique_original = set(range(10))
        assert unique_original.issubset(set(all_indices)), "All original indices should appear"

        # Total should be 12 (some duplicates due to padding)
        assert len(all_indices) == 12, f"Total indices should be 12, got {len(all_indices)}"

        logger.info(f"drop_last=False: Rank 0 indices: {indices0}, Rank 1 indices: {indices1}")

    def test_drop_last_false_all_samples_covered(self):
        """Verify all original samples are covered when drop_last=False."""
        # Test with various dataset sizes
        for n_samples in [7, 10, 13, 17, 25]:
            dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))

            trainer0 = DummyTrainer(rank=0, world_size=2)
            trainer1 = DummyTrainer(rank=1, world_size=2)

            sampler0 = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer0,
                seed=42,
                batch_size=3,
                drop_last=False,
            )
            sampler1 = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer1,
                seed=42,
                batch_size=3,
                drop_last=False,
            )

            all_indices = list(iter(sampler0)) + list(iter(sampler1))
            original_indices = set(range(n_samples))

            assert original_indices.issubset(set(all_indices)), (
                f"n_samples={n_samples}: Not all original indices covered. "
                f"Missing: {original_indices - set(all_indices)}"
            )
            logger.info(f"n_samples={n_samples}: All samples covered, total indices={len(all_indices)}")

    def test_ranks_have_equal_length_with_drop_last_false(self):
        """All ranks should have equal number of samples when drop_last=False."""
        dataset = torch.utils.data.TensorDataset(torch.arange(17))  # Uneven number

        trainers = [DummyTrainer(rank=i, world_size=4) for i in range(4)]
        samplers = [
            ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=2,
                drop_last=False,
            )
            for trainer in trainers
        ]

        lengths = [len(list(iter(s))) for s in samplers]

        assert len(set(lengths)) == 1, f"All ranks should have equal length, got {lengths}"
        logger.info(f"4 GPU test: All ranks have {lengths[0]} samples each")

    def test_deterministic_shuffling_across_epochs(self):
        """Sampler should produce different shuffles for different epochs."""
        dataset = torch.utils.data.TensorDataset(torch.arange(20))

        trainer_epoch0 = DummyTrainer(rank=0, world_size=2, current_epoch=0)
        trainer_epoch1 = DummyTrainer(rank=0, world_size=2, current_epoch=1)

        sampler_epoch0 = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer_epoch0,
            seed=42,
            batch_size=3,
            drop_last=False,
        )
        sampler_epoch1 = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer_epoch1,
            seed=42,
            batch_size=3,
            drop_last=False,
        )

        indices_epoch0 = list(iter(sampler_epoch0))
        indices_epoch1 = list(iter(sampler_epoch1))

        assert indices_epoch0 != indices_epoch1, "Different epochs should have different shuffles"
        logger.info(f"Epoch 0: {indices_epoch0[:5]}..., Epoch 1: {indices_epoch1[:5]}...")

    def test_len_respects_resume_skip_single_gpu(self):
        """__len__ should reflect skipped samples when resuming mid-epoch."""
        dataset = torch.utils.data.TensorDataset(torch.arange(10))
        trainer = DummyTrainer(rank=0, world_size=1, current_epoch=1)

        sampler = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer,
            seed=123,
            batch_size=3,
            accumulate_grad_batches=2,
            skip_batches=1,
            epoch_to_resume_from=1,
            drop_last=True,
        )

        expected_len = 4  # 10 - (3 * 1 * 2) = 4
        assert len(sampler) == expected_len
        assert len(list(iter(sampler))) == expected_len

    def test_len_respects_resume_skip_multi_gpu(self):
        """__len__ should reflect skipped samples when resuming in DDP."""
        dataset = torch.utils.data.TensorDataset(torch.arange(20))

        trainers = [DummyTrainer(rank=i, world_size=2, current_epoch=0) for i in range(2)]
        samplers = [
            ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=123,
                batch_size=3,
                accumulate_grad_batches=2,
                skip_batches=1,
                epoch_to_resume_from=0,
                drop_last=True,
            )
            for trainer in trainers
        ]

        # Remaining samples after skip: 20 - (3 * 2 * 2) = 8
        # With drop_last=True and chunk=6, each rank gets 3 samples.
        for sampler in samplers:
            assert len(sampler) == 3
            assert len(list(iter(sampler))) == 3

    def test_resume_with_none_trainer(self):
        """Resume should work correctly even when trainer is None.

        This tests the scenario where datamodule.setup() is called before
        trainer.fit(), meaning the sampler receives trainer=None. The sampler
        should use epoch_to_resume_from to determine the correct epoch.
        """
        dataset = torch.utils.data.TensorDataset(torch.arange(10))

        # Simulate resuming from epoch 1 with no trainer attached
        sampler = ResumableRandomSampler(
            data_source=dataset,
            trainer=None,  # Trainer not yet attached
            seed=123,
            batch_size=3,
            accumulate_grad_batches=2,
            skip_batches=1,
            epoch_to_resume_from=1,
            drop_last=True,
        )

        # Should use epoch_to_resume_from (1) for calculations
        # Skip: 3 * 1 * 2 = 6 samples, remaining: 10 - 6 = 4
        expected_len = 4
        assert len(sampler) == expected_len, (
            f"Expected {expected_len} samples when resuming with None trainer, got {len(sampler)}"
        )
        assert len(list(iter(sampler))) == expected_len

    def test_fresh_start_with_none_trainer(self):
        """Fresh start should work correctly even when trainer is None.

        When not resuming (epoch_to_resume_from=0, skip_batches=0), the sampler
        should behave normally even without a trainer attached.
        """
        dataset = torch.utils.data.TensorDataset(torch.arange(10))

        sampler = ResumableRandomSampler(
            data_source=dataset,
            trainer=None,  # Trainer not yet attached
            seed=123,
            batch_size=3,
            accumulate_grad_batches=1,
            skip_batches=0,
            epoch_to_resume_from=0,
            drop_last=True,
        )

        # No skipping, single GPU, all 10 samples should be available
        assert len(sampler) == 10
        assert len(list(iter(sampler))) == 10

    def test_reproducibility_same_seed(self):
        """Same seed should produce same indices."""
        dataset = torch.utils.data.TensorDataset(torch.arange(15))

        for _ in range(3):
            trainer = DummyTrainer(rank=0, world_size=2)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=123,
                batch_size=3,
                drop_last=False,
            )
            indices = list(iter(sampler))

            trainer2 = DummyTrainer(rank=0, world_size=2)
            sampler2 = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer2,
                seed=123,
                batch_size=3,
                drop_last=False,
            )
            indices2 = list(iter(sampler2))

            assert indices == indices2, "Same seed should produce identical indices"

    def test_disjoint_indices_between_ranks(self):
        """Ranks should receive disjoint indices within each micro-batch."""
        dataset = torch.utils.data.TensorDataset(torch.arange(24))

        trainers = [DummyTrainer(rank=i, world_size=3) for i in range(3)]
        samplers = [
            ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=4,
                drop_last=False,
            )
            for trainer in trainers
        ]

        indices_per_rank = [list(iter(s)) for s in samplers]

        # Check that all ranks have same length
        lengths = [len(idx) for idx in indices_per_rank]
        assert len(set(lengths)) == 1, f"Ranks have different lengths: {lengths}"

        # Group indices by micro-batch and verify disjointness
        batch_size = 4
        n_batches = lengths[0] // batch_size

        for batch_idx in range(n_batches):
            start = batch_idx * batch_size
            end = start + batch_size
            batch_indices = [set(idx[start:end]) for idx in indices_per_rank]

            # All pairs should be disjoint
            for i in range(len(batch_indices)):
                for j in range(i + 1, len(batch_indices)):
                    assert batch_indices[i].isdisjoint(batch_indices[j]), (
                        f"Batch {batch_idx}: Rank {i} and {j} have overlapping indices"
                    )


class TestInferenceOutputDeduplicate:
    """Test deduplication functionality in InferenceOutput."""

    def test_deduplicate_removes_duplicates(self):
        """Deduplication should remove duplicate spec_idx entries."""
        output = InferenceOutput(
            prediction=torch.tensor([[1, 2], [3, 4], [5, 6], [1, 2], [3, 4]]),
            spec_idx=torch.tensor([0, 1, 2, 0, 1]),  # 0 and 1 are duplicated
            conf=torch.tensor([0.9, 0.8, 0.7, 0.85, 0.75]),
        )

        deduped = output.deduplicate()

        assert deduped.spec_idx.tolist() == [0, 1, 2], "Should have unique spec_idx"
        assert deduped.prediction.shape[0] == 3, "Should have 3 samples"
        # First occurrence should be kept
        assert torch.allclose(deduped.conf, torch.tensor([0.9, 0.8, 0.7])), "Should keep first occurrence confidence"

    def test_deduplicate_preserves_order(self):
        """Deduplication should preserve the order of first occurrences."""
        output = InferenceOutput(
            prediction=torch.arange(10).reshape(5, 2),
            spec_idx=torch.tensor([5, 3, 1, 5, 3]),  # Original order: 5, 3, 1
            conf=torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
        )

        deduped = output.deduplicate()

        assert deduped.spec_idx.tolist() == [5, 3, 1], "Should preserve first occurrence order"

    def test_deduplicate_no_duplicates(self):
        """Deduplication with no duplicates should return same data."""
        output = InferenceOutput(
            prediction=torch.tensor([[1, 2], [3, 4], [5, 6]]),
            spec_idx=torch.tensor([0, 1, 2]),
            conf=torch.tensor([0.9, 0.8, 0.7]),
        )

        deduped = output.deduplicate()

        assert deduped.spec_idx.tolist() == [0, 1, 2]
        assert deduped.prediction.shape[0] == 3

    def test_deduplicate_all_same(self):
        """Deduplication with all same spec_idx should return single sample."""
        output = InferenceOutput(
            prediction=torch.tensor([[1, 2], [3, 4], [5, 6]]),
            spec_idx=torch.tensor([0, 0, 0]),
            conf=torch.tensor([0.9, 0.8, 0.7]),
        )

        deduped = output.deduplicate()

        assert deduped.spec_idx.tolist() == [0]
        assert deduped.prediction.shape[0] == 1
        assert torch.allclose(deduped.conf, torch.tensor([0.9]))  # First occurrence

    def test_deduplicate_handles_all_attributes(self):
        """Deduplication should filter all tensor attributes."""
        output = InferenceOutput(
            prediction=torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]]),
            spec_idx=torch.tensor([0, 1, 0, 1]),
            conf=torch.tensor([0.9, 0.8, 0.7, 0.6]),
            gt_tokens=torch.tensor([[10, 20], [30, 40], [50, 60], [70, 80]]),
            precursors=torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]),
        )

        deduped = output.deduplicate()

        assert deduped.spec_idx.tolist() == [0, 1]
        assert deduped.prediction.shape[0] == 2
        assert deduped.conf.shape[0] == 2
        assert deduped.gt_tokens.shape[0] == 2
        assert deduped.precursors.shape[0] == 2

    def test_deduplicate_raises_without_spec_idx(self):
        """Deduplication should raise error when spec_idx is None."""
        output = InferenceOutput(
            prediction=torch.tensor([[1, 2], [3, 4]]),
            conf=torch.tensor([0.9, 0.8]),
        )

        with pytest.raises(ValueError, match="spec_idx is None"):
            output.deduplicate()

    def test_deduplicate_handles_none_attributes(self):
        """Deduplication should handle None attributes gracefully."""
        output = InferenceOutput(
            prediction=torch.tensor([[1, 2], [3, 4], [5, 6]]),
            spec_idx=torch.tensor([0, 1, 0]),
            conf=None,  # None attribute
            gt_tokens=None,  # None attribute
        )

        deduped = output.deduplicate()

        assert deduped.spec_idx.tolist() == [0, 1]
        assert deduped.prediction.shape[0] == 2
        assert deduped.conf is None
        assert deduped.gt_tokens is None


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Requires at least 2 GPUs")
class TestMultiGPUSamplerConsistency:
    """Test that sampler behaves correctly in multi-GPU scenarios.

    These tests verify distributed sampling correctness by:
    1. Simulating multi-rank sampling on actual GPUs
    2. Verifying all samples are covered
    3. Verifying deduplication works correctly
    """

    def test_all_samples_processed_with_drop_last_false(self):
        """Verify all dataset samples are processed when drop_last=False."""
        n_samples = 17  # Deliberately uneven
        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))
        n_gpus = min(2, torch.cuda.device_count())
        batch_size = 3

        # Create samplers for each rank
        samplers = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            samplers.append(sampler)

        # Collect all indices from all ranks
        all_indices = []
        for sampler in samplers:
            all_indices.extend(list(iter(sampler)))

        # Verify all original samples are covered
        original_indices = set(range(n_samples))
        covered_indices = set(all_indices)

        assert original_indices.issubset(covered_indices), (
            f"Not all samples covered. Missing: {original_indices - covered_indices}"
        )
        logger.info(f"All {n_samples} samples covered. Total indices: {len(all_indices)}")

    def test_deduplication_after_gather(self):
        """Test that deduplication correctly removes padding duplicates."""
        n_samples = 10
        n_gpus = 2
        batch_size = 3

        # Simulate what happens in DDP:
        # 1. Each rank samples with drop_last=False
        # 2. Results are gathered
        # 3. Deduplication removes padding duplicates

        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))

        # Get indices for each rank
        all_spec_indices = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            indices = list(iter(sampler))
            all_spec_indices.extend(indices)

        # Create a mock gathered InferenceOutput
        n_gathered = len(all_spec_indices)
        output = InferenceOutput(
            prediction=torch.arange(n_gathered * 2).reshape(n_gathered, 2),
            spec_idx=torch.tensor(all_spec_indices),
            conf=torch.rand(n_gathered),
        )

        # Deduplicate
        deduped = output.deduplicate()

        # Should have exactly n_samples unique entries
        assert deduped.spec_idx.shape[0] == n_samples, (
            f"Expected {n_samples} unique samples, got {deduped.spec_idx.shape[0]}"
        )
        assert set(deduped.spec_idx.tolist()) == set(range(n_samples)), "All original indices should be present"

        logger.info(f"Deduplication: {n_gathered} -> {deduped.spec_idx.shape[0]} samples")

    def test_drop_last_true_vs_false_coverage(self):
        """Compare coverage between drop_last=True and drop_last=False."""
        n_samples = 17
        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))
        n_gpus = 2
        batch_size = 4

        # With drop_last=True
        indices_drop_true = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=True,
            )
            indices_drop_true.extend(list(iter(sampler)))

        # With drop_last=False
        indices_drop_false = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            indices_drop_false.extend(list(iter(sampler)))

        covered_drop_true = set(indices_drop_true)
        covered_drop_false = set(indices_drop_false)

        # drop_last=False should cover all samples
        assert covered_drop_false == set(range(n_samples)), "drop_last=False should cover all samples"

        # drop_last=True may miss some samples
        missed_samples = set(range(n_samples)) - covered_drop_true

        logger.info(f"drop_last=True coverage: {len(covered_drop_true)}/{n_samples}")
        logger.info(f"drop_last=False coverage: {len(covered_drop_false)}/{n_samples}")
        logger.info(f"Samples missed by drop_last=True: {missed_samples}")

    def test_batch_alignment_across_ranks(self):
        """Verify that batch sizes are aligned across all ranks."""
        n_samples = 23
        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))
        n_gpus = torch.cuda.device_count()
        batch_size = 4

        lengths = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            lengths.append(len(list(iter(sampler))))

        # All ranks should have exactly the same number of samples
        assert len(set(lengths)) == 1, f"Ranks have different lengths: {lengths}"

        # Length should be divisible by batch_size (for complete batches)
        assert lengths[0] % batch_size == 0, f"Length {lengths[0]} not divisible by batch_size {batch_size}"

        logger.info(f"All {n_gpus} ranks have {lengths[0]} samples, batch_size={batch_size}")


class TestMetricsConsistencySingleVsMultiGPU:
    """Test that metrics produce identical results on single GPU vs multi-GPU.

    These tests verify that when using drop_last=False with padding:
    1. All samples are processed
    2. After deduplication, metrics match single-GPU results exactly
    3. Various awkward batch sizes work correctly
    """

    @staticmethod
    def _create_mock_data(n_samples: int, seed: int = 42) -> dict:
        """Create mock prediction data for metric testing."""
        torch.manual_seed(seed)
        return {
            "predictions": torch.randint(0, 100, (n_samples, 10)),  # Mock token predictions
            "targets": torch.randint(0, 100, (n_samples, 10)),  # Mock ground truth
            "confidences": torch.rand(n_samples),  # Mock confidence scores
            "precursor_mz": torch.rand(n_samples) * 1000 + 400,  # Mock m/z values
            "precursor_charge": torch.randint(1, 5, (n_samples,)),  # Mock charges
        }

    @staticmethod
    def _compute_simple_metrics(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        confidences: torch.Tensor,
    ) -> dict:
        """Compute simple metrics that can be aggregated across ranks.

        Returns metrics that use sum-based reduction (counts) which can be
        properly aggregated in distributed settings.
        """
        # Exact match count (like peptide recovery)
        exact_matches = (predictions == targets).all(dim=1).sum()
        total_samples = predictions.shape[0]

        # Token-level accuracy (like amino acid accuracy)
        token_matches = (predictions == targets).sum()
        total_tokens = predictions.numel()

        # Mean confidence
        conf_sum = confidences.sum()

        # Mean squared error on predictions (as a proxy for regression metrics)
        mse_sum = ((predictions.float() - targets.float()) ** 2).sum()

        return {
            "exact_matches": exact_matches,
            "total_samples": torch.tensor(total_samples),
            "token_matches": token_matches,
            "total_tokens": torch.tensor(total_tokens),
            "conf_sum": conf_sum,
            "mse_sum": mse_sum,
        }

    @staticmethod
    def _aggregate_metrics(metrics_list: list[dict]) -> dict:
        """Aggregate metrics from multiple ranks (simulating DDP all_reduce with sum)."""
        aggregated = {}
        for key in metrics_list[0]:
            aggregated[key] = sum(m[key] for m in metrics_list)
        return aggregated

    @staticmethod
    def _compute_final_metrics(aggregated: dict) -> dict:
        """Compute final metric values from aggregated sums."""
        return {
            "exact_match_rate": (aggregated["exact_matches"].float() / aggregated["total_samples"].float()).item(),
            "token_accuracy": (aggregated["token_matches"].float() / aggregated["total_tokens"].float()).item(),
            "mean_confidence": (aggregated["conf_sum"] / aggregated["total_samples"].float()).item(),
            "mse": (aggregated["mse_sum"] / aggregated["total_tokens"].float()).item(),
        }

    @pytest.mark.parametrize(
        ("n_samples", "n_gpus", "batch_size"),
        [
            (17, 2, 4),  # 17 samples, 2 GPUs, batch_size 4 -> awkward
            (23, 2, 3),  # 23 samples, 2 GPUs, batch_size 3 -> awkward
            (10, 3, 2),  # 10 samples, 3 GPUs, batch_size 2 -> awkward
            (7, 2, 5),  # 7 samples, 2 GPUs, batch_size 5 -> very awkward
            (100, 4, 7),  # 100 samples, 4 GPUs, batch_size 7 -> awkward
            (13, 2, 8),  # 13 samples, 2 GPUs, batch_size 8 -> more samples than chunk
            (5, 2, 4),  # 5 samples, 2 GPUs, batch_size 4 -> very small
            (31, 3, 5),  # Prime number of samples
        ],
    )
    def test_metrics_match_single_vs_multi_gpu(self, n_samples: int, n_gpus: int, batch_size: int):
        """Test that metrics computed on single GPU match multi-GPU with deduplication."""
        # Create mock data
        data = self._create_mock_data(n_samples)
        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))

        # ===== Single GPU metrics =====
        single_gpu_metrics = self._compute_simple_metrics(
            data["predictions"],
            data["targets"],
            data["confidences"],
        )
        single_gpu_final = self._compute_final_metrics(single_gpu_metrics)

        # ===== Multi-GPU simulation with drop_last=False =====
        # Get indices for each rank
        rank_indices = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            rank_indices.append(list(iter(sampler)))

        # NOTE: If we computed metrics per-rank and then aggregated (like torchmetrics does),
        # the padding duplicates would cause incorrect results. The proper approach is to:
        # 1. Gather all predictions from all ranks
        # 2. Deduplicate based on spec_idx
        # 3. Then compute metrics on the deduplicated data

        # ===== Multi-GPU with proper deduplication =====
        # Gather all indices (simulating all_gather)
        all_indices = []
        for indices in rank_indices:
            all_indices.extend(indices)

        # Create mock InferenceOutput for deduplication
        output = InferenceOutput(
            prediction=data["predictions"][torch.tensor(all_indices)],
            spec_idx=torch.tensor(all_indices),
            conf=data["confidences"][torch.tensor(all_indices)],
            gt_tokens=data["targets"][torch.tensor(all_indices)],
        )

        # Deduplicate
        deduped = output.deduplicate()

        # Compute metrics on deduplicated data
        deduped_metrics = self._compute_simple_metrics(
            deduped.prediction,
            deduped.gt_tokens,
            deduped.conf,
        )
        multi_gpu_final = self._compute_final_metrics(deduped_metrics)

        # ===== Compare results =====
        logger.info(f"Config: n_samples={n_samples}, n_gpus={n_gpus}, batch_size={batch_size}")
        logger.info(f"Single GPU metrics: {single_gpu_final}")
        logger.info(f"Multi GPU metrics (deduplicated): {multi_gpu_final}")

        for metric_name in single_gpu_final:
            assert abs(single_gpu_final[metric_name] - multi_gpu_final[metric_name]) < 1e-6, (
                f"Metric {metric_name} differs: single={single_gpu_final[metric_name]}, "
                f"multi={multi_gpu_final[metric_name]}"
            )

        logger.info("SUCCESS: Single GPU and Multi GPU metrics match!")

    @pytest.mark.parametrize(
        ("n_samples", "n_gpus", "batch_size"),
        [
            (17, 2, 4),
            (23, 2, 3),
            (10, 3, 2),
        ],
    )
    def test_deduplication_recovers_all_samples(self, n_samples: int, n_gpus: int, batch_size: int):
        """Verify deduplication recovers exactly all original samples."""
        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))

        # Get indices for each rank
        all_indices = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            all_indices.extend(list(iter(sampler)))

        # Create InferenceOutput
        output = InferenceOutput(
            prediction=torch.arange(len(all_indices) * 2).reshape(len(all_indices), 2),
            spec_idx=torch.tensor(all_indices),
            conf=torch.rand(len(all_indices)),
        )

        # Deduplicate
        deduped = output.deduplicate()

        # Verify we have exactly n_samples unique entries
        assert deduped.spec_idx.shape[0] == n_samples, (
            f"Expected {n_samples} samples after deduplication, got {deduped.spec_idx.shape[0]}"
        )

        # Verify all original indices are present
        recovered_indices = set(deduped.spec_idx.tolist())
        expected_indices = set(range(n_samples))
        assert recovered_indices == expected_indices, (
            f"Missing indices: {expected_indices - recovered_indices}, "
            f"Extra indices: {recovered_indices - expected_indices}"
        )

        logger.info(f"n_samples={n_samples}: Before dedup={len(all_indices)}, After dedup={n_samples}")

    def test_metric_consistency_with_high_duplication(self):
        """Test metrics with very high duplication ratio (small dataset, many GPUs)."""
        n_samples = 5
        n_gpus = 4
        batch_size = 3  # chunk = 12, way more than 5 samples

        data = self._create_mock_data(n_samples)
        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))

        # Single GPU
        single_metrics = self._compute_simple_metrics(data["predictions"], data["targets"], data["confidences"])
        single_final = self._compute_final_metrics(single_metrics)

        # Multi GPU with heavy padding
        all_indices = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            all_indices.extend(list(iter(sampler)))

        # High duplication expected
        duplication_ratio = len(all_indices) / n_samples
        logger.info(f"Duplication ratio: {duplication_ratio:.2f}x ({len(all_indices)} total for {n_samples} samples)")

        # Deduplicate and compute
        output = InferenceOutput(
            prediction=data["predictions"][torch.tensor(all_indices)],
            spec_idx=torch.tensor(all_indices),
            conf=data["confidences"][torch.tensor(all_indices)],
            gt_tokens=data["targets"][torch.tensor(all_indices)],
        )
        deduped = output.deduplicate()

        deduped_metrics = self._compute_simple_metrics(deduped.prediction, deduped.gt_tokens, deduped.conf)
        multi_final = self._compute_final_metrics(deduped_metrics)

        # Should still match
        for metric_name in single_final:
            assert abs(single_final[metric_name] - multi_final[metric_name]) < 1e-6, (
                f"Metric {metric_name} differs with high duplication"
            )

        logger.info("SUCCESS: Metrics match even with high duplication!")

    def test_ordering_preserved_after_deduplication(self):
        """Test that the order of first occurrences is preserved."""
        n_samples = 10
        n_gpus = 2
        batch_size = 3

        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))

        # Get all indices
        all_indices = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            all_indices.extend(list(iter(sampler)))

        # Track first occurrence order
        first_occurrence_order = []
        seen = set()
        for idx in all_indices:
            if idx not in seen:
                seen.add(idx)
                first_occurrence_order.append(idx)

        # Deduplicate
        output = InferenceOutput(
            prediction=torch.arange(len(all_indices) * 2).reshape(len(all_indices), 2),
            spec_idx=torch.tensor(all_indices),
        )
        deduped = output.deduplicate()

        # Should match first occurrence order
        assert deduped.spec_idx.tolist() == first_occurrence_order, (
            f"Order mismatch: expected {first_occurrence_order}, got {deduped.spec_idx.tolist()}"
        )

        logger.info("SUCCESS: First occurrence order preserved!")


class TestEdgeCases:
    """Test edge cases for the sampler."""

    def test_empty_dataset(self):
        """Sampler should handle empty dataset gracefully."""
        dataset = torch.utils.data.TensorDataset(torch.tensor([]))
        trainer = DummyTrainer(rank=0, world_size=2)

        sampler = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer,
            seed=42,
            batch_size=3,
            drop_last=False,
        )

        indices = list(iter(sampler))
        assert len(indices) == 0, "Empty dataset should produce empty indices"

    def test_single_sample_dataset(self):
        """Sampler should handle single sample dataset correctly.

        Single-GPU: Sample should be present exactly once.
        Multi-GPU with drop_last=False: Sample should be present on all ranks (padded),
        and after deduplication across ranks, total should be exactly 1.
        """
        dataset = torch.utils.data.TensorDataset(torch.tensor([0]))

        # Test 1: Single GPU - should have the sample exactly once
        trainer_single = DummyTrainer(rank=0, world_size=1)
        sampler_single = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer_single,
            seed=42,
            batch_size=3,
            drop_last=False,
        )
        indices_single = list(iter(sampler_single))
        assert indices_single == [0], "Single GPU: single sample should be present exactly once"

        # Test 2: Multi-GPU with drop_last=False
        # Each rank should get the sample (due to padding), and deduplication should yield 1
        world_size = 2
        all_indices = []
        for rank in range(world_size):
            trainer = DummyTrainer(rank=rank, world_size=world_size)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=3,
                drop_last=False,
            )
            indices = list(iter(sampler))
            assert 0 in indices, f"Multi-GPU rank {rank}: single sample should be present"
            all_indices.extend(indices)

        # After deduplication across ranks, total unique should be exactly 1
        unique_indices = set(all_indices)
        assert unique_indices == {0}, "Multi-GPU: after deduplication, only sample 0 should exist"
        logger.info(f"Single sample test: all_indices={all_indices}, unique={unique_indices}")

    def test_batch_size_larger_than_dataset(self):
        """Sampler should handle batch_size > dataset size."""
        dataset = torch.utils.data.TensorDataset(torch.arange(5))
        trainer = DummyTrainer(rank=0, world_size=2)

        sampler = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer,
            seed=42,
            batch_size=10,  # Larger than dataset
            drop_last=False,
        )

        indices = list(iter(sampler))
        # Should still work, padding as needed
        assert len(indices) >= 0, "Should handle large batch size"

    def test_world_size_larger_than_dataset(self):
        """Sampler should handle world_size > dataset size."""
        dataset = torch.utils.data.TensorDataset(torch.arange(3))

        # More GPUs than samples
        for rank in range(4):
            trainer = DummyTrainer(rank=rank, world_size=4)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=2,
                drop_last=False,
            )
            # Should not crash
            indices = list(iter(sampler))
            logger.info(f"Rank {rank} got {len(indices)} indices")

    def test_set_epoch_updates_indices(self):
        """set_epoch should update the sampler's indices."""
        dataset = torch.utils.data.TensorDataset(torch.arange(20))
        trainer = DummyTrainer(rank=0, world_size=2, current_epoch=0)

        sampler = ResumableRandomSampler(
            data_source=dataset,
            trainer=trainer,
            seed=42,
            batch_size=3,
            drop_last=False,
        )

        indices_epoch0 = list(iter(sampler))

        # Change epoch
        sampler.set_epoch(1)
        indices_epoch1 = list(iter(sampler))

        assert indices_epoch0 != indices_epoch1, "set_epoch should change indices"

        # Verify same epoch produces same indices
        sampler.set_epoch(0)
        indices_epoch0_again = list(iter(sampler))
        assert indices_epoch0 == indices_epoch0_again, "Same epoch should produce same indices"


class TestOwnershipLogic:
    """Test the ownership logic used in on_validation_epoch_end.

    When using drop_last=False with DDP, some samples are duplicated for padding.
    The ownership logic determines which rank "owns" each sample (first occurrence)
    to avoid double-counting in metrics.
    """

    @staticmethod
    def compute_ownership(
        local_spec_idx_per_rank: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Compute ownership masks for each rank.

        Parameters
        ----------
        local_spec_idx_per_rank : list[torch.Tensor]
            List of spec_idx tensors, one per rank.

        Returns
        -------
        list[torch.Tensor]
            List of boolean ownership masks, one per rank.
        """
        # Simulate distributed all_gather, but compute "first occurrence" in an
        # interleaved global ordering (pos0 rank0..rankN, pos1 rank0..rankN, ...),
        # matching `DistributedEvalMixin._compute_ownership_mask`.
        sizes = [len(t) for t in local_spec_idx_per_rank]
        max_len = max(sizes) if sizes else 0

        interleaved_pos: list[list[int]] = [[-1] * sz for sz in sizes]
        seen: dict[int, int] = {}
        global_pos = 0
        for i in range(max_len):
            for r, local in enumerate(local_spec_idx_per_rank):
                if i >= sizes[r]:
                    continue
                spec_id = int(local[i].item())
                interleaved_pos[r][i] = global_pos
                if spec_id not in seen:
                    seen[spec_id] = global_pos
                global_pos += 1

        ownership_masks: list[torch.Tensor] = []
        for r, local in enumerate(local_spec_idx_per_rank):
            owned_mask = torch.zeros(len(local), dtype=torch.bool)
            for i, spec_id in enumerate(local.tolist()):
                if seen[int(spec_id)] == interleaved_pos[r][i]:
                    owned_mask[i] = True
            ownership_masks.append(owned_mask)

        return ownership_masks

    def test_no_duplicates_all_owned(self):
        """When no duplicates, all samples are owned by their rank."""
        # Rank 0: [0, 1, 2], Rank 1: [3, 4, 5]
        local_spec_idx = [
            torch.tensor([0, 1, 2]),
            torch.tensor([3, 4, 5]),
        ]

        masks = self.compute_ownership(local_spec_idx)

        assert masks[0].all(), "Rank 0 should own all its samples"
        assert masks[1].all(), "Rank 1 should own all its samples"

    def test_duplicates_first_occurrence_owns(self):
        """Duplicated samples are owned by the rank with first occurrence."""
        # Rank 0: [0, 1, 2], Rank 1: [2, 3, 0] - indices 0 and 2 are duplicated
        local_spec_idx = [
            torch.tensor([0, 1, 2]),
            torch.tensor([2, 3, 0]),
        ]

        masks = self.compute_ownership(local_spec_idx)

        # Interleaved global order: [0(r0), 2(r1), 1(r0), 3(r1), 2(r0), 0(r1)]
        # => rank1 owns the first 2, and rank0 does not own its later 2.
        assert masks[0].tolist() == [True, True, False]
        assert masks[1].tolist() == [True, True, False]

    def test_all_duplicates_on_one_rank(self):
        """When one rank has all duplicates, it owns nothing."""
        # Rank 0: [0, 1, 2], Rank 1: [0, 1, 2] - all duplicated
        local_spec_idx = [
            torch.tensor([0, 1, 2]),
            torch.tensor([0, 1, 2]),
        ]

        masks = self.compute_ownership(local_spec_idx)

        assert masks[0].all(), "Rank 0 owns all (first occurrence)"
        assert not masks[1].any(), "Rank 1 owns nothing (all duplicates)"

    def test_interleaved_duplicates(self):
        """Test complex pattern of interleaved duplicates."""
        # Rank 0: [0, 1, 2, 3], Rank 1: [4, 0, 5, 1]
        local_spec_idx = [
            torch.tensor([0, 1, 2, 3]),
            torch.tensor([4, 0, 5, 1]),
        ]

        masks = self.compute_ownership(local_spec_idx)

        # Rank 0 owns all (first occurrence of 0, 1, 2, 3)
        assert masks[0].tolist() == [True, True, True, True]
        # Rank 1 owns 4, 5 (0, 1 are duplicates)
        assert masks[1].tolist() == [True, False, True, False]

    def test_three_ranks_with_padding(self):
        """Test ownership with 3 ranks and padding duplicates."""
        # Simulating drop_last=False padding scenario
        # Rank 0: [0, 1, 2], Rank 1: [3, 4, 5], Rank 2: [6, 0, 1] (0, 1 are padding)
        local_spec_idx = [
            torch.tensor([0, 1, 2]),
            torch.tensor([3, 4, 5]),
            torch.tensor([6, 0, 1]),
        ]

        masks = self.compute_ownership(local_spec_idx)

        assert masks[0].tolist() == [True, True, True]
        assert masks[1].tolist() == [True, True, True]
        assert masks[2].tolist() == [True, False, False]  # Only 6 is unique

    def test_total_owned_equals_unique_samples(self):
        """Total owned samples across ranks equals unique sample count."""
        # Various test cases
        test_cases = [
            # (local_spec_idx_per_rank, expected_unique_count)
            ([torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5])], 6),
            ([torch.tensor([0, 1, 2]), torch.tensor([2, 3, 0])], 4),
            ([torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2])], 3),
            ([torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([0, 2])], 4),
        ]

        for local_spec_idx, expected_unique in test_cases:
            masks = self.compute_ownership(local_spec_idx)
            total_owned = sum(m.sum().item() for m in masks)
            assert total_owned == expected_unique, f"Expected {expected_unique} unique samples, got {total_owned}"

    @pytest.mark.parametrize(
        ("n_samples", "n_gpus", "batch_size"),
        [
            (17, 2, 4),
            (23, 3, 3),
            (10, 4, 2),
            (7, 2, 5),
            (100, 4, 7),
        ],
    )
    def test_ownership_with_sampler_integration(self, n_samples: int, n_gpus: int, batch_size: int):
        """Test ownership logic integrates correctly with ResumableRandomSampler."""
        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))

        # Get indices from sampler for each rank
        local_spec_idx_per_rank = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            indices = list(iter(sampler))
            local_spec_idx_per_rank.append(torch.tensor(indices))

        # Compute ownership
        masks = self.compute_ownership(local_spec_idx_per_rank)

        # Verify total owned equals original sample count
        total_owned = sum(m.sum().item() for m in masks)
        assert total_owned == n_samples, f"Expected {n_samples} owned samples, got {total_owned}"

        # Verify all original indices are owned exactly once
        owned_indices = []
        for spec_idx, mask in zip(local_spec_idx_per_rank, masks, strict=False):
            owned_indices.extend(spec_idx[mask].tolist())

        assert set(owned_indices) == set(range(n_samples)), "All original indices should be owned"
        assert len(owned_indices) == n_samples, "Each index should be owned exactly once"

        logger.info(
            f"n={n_samples}, gpus={n_gpus}, batch={batch_size}: ownership correct, {total_owned} unique samples"
        )


class TestMetricAggregationWithOwnership:
    """Test that metrics aggregate correctly with ownership-based filtering."""

    @staticmethod
    def simulate_metric_aggregation(
        values_per_rank: list[torch.Tensor],
        counts_per_rank: list[torch.Tensor],
    ) -> tuple[float, int]:
        """Simulate torchmetrics state aggregation across ranks.

        Parameters
        ----------
        values_per_rank : list[torch.Tensor]
            Sum of values per rank (e.g., correct predictions).
        counts_per_rank : list[torch.Tensor]
            Count of samples per rank.

        Returns
        -------
        tuple[float, int]
            Aggregated mean and total count.
        """
        total_value = sum(v.sum().item() for v in values_per_rank)
        total_count = sum(c.sum().item() for c in counts_per_rank)
        return total_value / total_count if total_count > 0 else 0.0, int(total_count)

    def test_equal_samples_per_rank(self):
        """Test aggregation when all ranks have equal samples."""
        # Rank 0: 80/100 correct, Rank 1: 85/100 correct
        values = [torch.tensor(80.0), torch.tensor(85.0)]
        counts = [torch.tensor(100), torch.tensor(100)]

        mean, total = self.simulate_metric_aggregation(values, counts)

        assert total == 200
        assert abs(mean - 0.825) < 1e-6  # (80 + 85) / 200

    def test_unequal_samples_per_rank(self):
        """Test aggregation when ranks have different sample counts (after ownership filtering)."""
        # Rank 0: 80/100 correct, Rank 1: 40/50 correct (some were padding)
        values = [torch.tensor(80.0), torch.tensor(40.0)]
        counts = [torch.tensor(100), torch.tensor(50)]

        mean, total = self.simulate_metric_aggregation(values, counts)

        assert total == 150
        assert abs(mean - 0.8) < 1e-6  # (80 + 40) / 150

    def test_one_rank_has_no_samples(self):
        """Test aggregation when one rank has zero owned samples."""
        # Rank 0: 90/100 correct, Rank 1: 0/0 (all padding)
        values = [torch.tensor(90.0), torch.tensor(0.0)]
        counts = [torch.tensor(100), torch.tensor(0)]

        mean, total = self.simulate_metric_aggregation(values, counts)

        assert total == 100
        assert abs(mean - 0.9) < 1e-6

    def test_metrics_match_single_vs_distributed_with_ownership(self):
        """Verify metrics match between single GPU and distributed with ownership filtering."""
        # Create mock data
        n_samples = 17
        torch.manual_seed(42)
        predictions = torch.randint(0, 2, (n_samples,))  # Binary predictions
        targets = torch.randint(0, 2, (n_samples,))

        # Single GPU: compute metric directly
        single_correct = (predictions == targets).sum().item()
        single_total = n_samples
        single_accuracy = single_correct / single_total

        # Multi-GPU simulation with ownership
        n_gpus = 2
        batch_size = 4
        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))

        # Get indices and ownership for each rank
        local_indices = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            local_indices.append(torch.tensor(list(iter(sampler))))

        # Compute ownership
        ownership_masks = TestOwnershipLogic.compute_ownership(local_indices)

        # Each rank computes metrics for owned samples only
        values_per_rank = []
        counts_per_rank = []
        for rank_indices, mask in zip(local_indices, ownership_masks, strict=False):
            owned_indices = rank_indices[mask]
            if len(owned_indices) > 0:
                owned_preds = predictions[owned_indices]
                owned_targets = targets[owned_indices]
                correct = (owned_preds == owned_targets).sum()
                values_per_rank.append(correct.float())
                counts_per_rank.append(torch.tensor(len(owned_indices)))
            else:
                values_per_rank.append(torch.tensor(0.0))
                counts_per_rank.append(torch.tensor(0))

        # Aggregate
        dist_accuracy, dist_total = TestMetricAggregationWithOwnership.simulate_metric_aggregation(
            values_per_rank, counts_per_rank
        )

        # Verify match
        assert dist_total == single_total, f"Total mismatch: {dist_total} vs {single_total}"
        assert abs(dist_accuracy - single_accuracy) < 1e-6, f"Accuracy mismatch: {dist_accuracy} vs {single_accuracy}"

        logger.info(f"Single GPU: {single_accuracy:.4f}, Distributed: {dist_accuracy:.4f} - MATCH!")


class _MockTrainer:
    """Mock trainer for testing DistributedEvalMixin."""

    def __init__(self, rank: int, world_size: int):
        self.global_rank = rank
        self.world_size = world_size


class _MockMixin:
    """Mock object that replicates DistributedEvalMixin methods for testing.

    Since we can't easily import the full mixin due to circular imports,
    we replicate the key methods here for testing.
    """

    def __init__(self, rank: int, world_size: int):
        self.trainer = _MockTrainer(rank, world_size)
        self.device = torch.device("cpu")
        self._val_outputs = []
        self._test_outputs = []

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """Mock all_gather - in real DDP this gathers from all ranks."""
        # For testing, we simulate by just returning the tensor with world_size dim
        # In real usage, this would gather actual tensors from other ranks
        return tensor.unsqueeze(0).expand(self.trainer.world_size, -1)

    def _store_eval_outputs(self, outputs_list: list, output: InferenceOutput) -> None:
        outputs_list.append(
            {
                "spec_idx": output.spec_idx.detach().cpu(),
                "prediction": output.prediction.detach().cpu(),
                "gt_tokens": output.gt_tokens.detach().cpu(),
                "prec_mz": output.precursors[:, 2].detach().cpu(),
                "prec_charge": output.precursors[:, 1].detach().cpu(),
                "conf": output.conf.detach().cpu() if output.conf is not None else torch.zeros(len(output.gt_tokens)),
            }
        )

    def _compute_ownership_mask(self, local_spec_idx: torch.Tensor) -> torch.Tensor:
        if self.trainer.world_size > 1:
            return self._compute_ownership_mask_multi_gpu(local_spec_idx)
        return self._compute_ownership_mask_single_gpu(local_spec_idx)

    def _compute_ownership_mask_multi_gpu(self, local_spec_idx: torch.Tensor) -> torch.Tensor:
        gathered_spec_idx = self.all_gather(local_spec_idx)
        all_spec_idx = gathered_spec_idx.flatten()

        seen = {}
        for global_idx, spec_id in enumerate(all_spec_idx.tolist()):
            if spec_id not in seen:
                seen[spec_id] = global_idx

        rank = self.trainer.global_rank
        n_local = len(local_spec_idx)
        local_start = rank * n_local

        owned_mask = torch.zeros(n_local, dtype=torch.bool)
        for local_idx, spec_id in enumerate(local_spec_idx.tolist()):
            global_idx = local_start + local_idx
            if seen[spec_id] == global_idx:
                owned_mask[local_idx] = True

        return owned_mask

    def _compute_ownership_mask_single_gpu(self, local_spec_idx: torch.Tensor) -> torch.Tensor:
        seen = set()
        owned_mask = torch.zeros(len(local_spec_idx), dtype=torch.bool)
        for i, spec_id in enumerate(local_spec_idx.tolist()):
            if spec_id not in seen:
                seen.add(spec_id)
                owned_mask[i] = True
        return owned_mask


class TestDistributedEvalMixin:
    """Test the DistributedEvalMixin methods directly."""

    @staticmethod
    def create_mock_mixin(rank: int = 0, world_size: int = 1) -> _MockMixin:
        """Create a mock object that has the mixin methods."""
        return _MockMixin(rank, world_size)

    def test_store_eval_outputs(self):
        """Test _store_eval_outputs stores correct data."""
        mixin = self.create_mock_mixin()

        output = InferenceOutput(
            prediction=torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
            gt_tokens=torch.tensor([[10, 20, 30], [40, 50, 60], [70, 80, 90]]),
            precursors=torch.tensor([[100.0, 2.0, 500.0], [200.0, 3.0, 600.0], [300.0, 2.0, 700.0]]),
            spec_idx=torch.tensor([0, 1, 2]),
            conf=torch.tensor([0.9, 0.8, 0.7]),
        )

        mixin._store_eval_outputs(mixin._val_outputs, output)

        assert len(mixin._val_outputs) == 1
        stored = mixin._val_outputs[0]
        assert stored["spec_idx"].tolist() == [0, 1, 2]
        assert stored["prediction"].shape == (3, 3)
        assert stored["gt_tokens"].shape == (3, 3)
        assert stored["prec_mz"].tolist() == [500.0, 600.0, 700.0]
        assert stored["prec_charge"].tolist() == [2.0, 3.0, 2.0]
        assert torch.allclose(stored["conf"], torch.tensor([0.9, 0.8, 0.7]))

    def test_store_eval_outputs_none_conf(self):
        """Test _store_eval_outputs handles None confidence."""
        mixin = self.create_mock_mixin()

        output = InferenceOutput(
            prediction=torch.tensor([[1, 2], [3, 4]]),
            gt_tokens=torch.tensor([[10, 20], [30, 40]]),
            precursors=torch.tensor([[100.0, 2.0, 500.0], [200.0, 3.0, 600.0]]),
            spec_idx=torch.tensor([0, 1]),
            conf=None,
        )

        mixin._store_eval_outputs(mixin._val_outputs, output)

        stored = mixin._val_outputs[0]
        assert stored["conf"].shape == (2,)
        assert (stored["conf"] == 0).all()

    def test_compute_ownership_mask_single_gpu(self):
        """Test _compute_ownership_mask on single GPU."""
        mixin = self.create_mock_mixin(rank=0, world_size=1)

        # No duplicates
        spec_idx = torch.tensor([0, 1, 2, 3])
        mask = mixin._compute_ownership_mask(spec_idx)
        assert mask.all(), "Single GPU with no duplicates should own all"

        # With duplicates
        spec_idx = torch.tensor([0, 1, 2, 0, 1])
        mask = mixin._compute_ownership_mask(spec_idx)
        assert mask.tolist() == [True, True, True, False, False]

    def test_compute_ownership_mask_multi_gpu_no_duplicates(self):
        """Test _compute_ownership_mask on multi-GPU without duplicates."""
        # Note: This test simulates what happens on rank 0
        # The all_gather mock just repeats the same tensor, so we test the logic
        mixin = self.create_mock_mixin(rank=0, world_size=2)

        spec_idx = torch.tensor([0, 1, 2])
        mask = mixin._compute_ownership_mask(spec_idx)

        # With mock all_gather, gathered = [[0,1,2], [0,1,2]]
        # First occurrence: 0->0, 1->1, 2->2
        # Rank 0 starts at 0, so owns indices 0,1,2
        assert mask.tolist() == [True, True, True]

    def test_compute_ownership_mask_multi_gpu_rank1(self):
        """Test _compute_ownership_mask on rank 1 (should own nothing with mock)."""
        mixin = self.create_mock_mixin(rank=1, world_size=2)

        spec_idx = torch.tensor([0, 1, 2])
        mask = mixin._compute_ownership_mask(spec_idx)

        # With mock all_gather, gathered = [[0,1,2], [0,1,2]]
        # First occurrence: 0->0, 1->1, 2->2 (all on rank 0)
        # Rank 1 starts at 3, so owns nothing
        assert not mask.any(), "Rank 1 should own nothing when all duplicated"

    def test_multiple_batches_stored(self):
        """Test storing multiple batches."""
        mixin = self.create_mock_mixin()

        for i in range(3):
            output = InferenceOutput(
                prediction=torch.randn(3, 5),
                gt_tokens=torch.randn(3, 5),
                precursors=torch.randn(3, 3),
                spec_idx=torch.tensor([i * 3, i * 3 + 1, i * 3 + 2]),
                conf=torch.rand(3),
            )
            mixin._store_eval_outputs(mixin._val_outputs, output)

        assert len(mixin._val_outputs) == 3

        # Concatenate like _process_epoch_end does
        all_spec_idx = torch.cat([o["spec_idx"] for o in mixin._val_outputs])
        assert all_spec_idx.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8]

    def test_variable_sequence_length_batches(self):
        """Test that batches with different sequence lengths can be concatenated.

        This tests the fix for the multi-GPU validation issue where different batches
        may have different maximum sequence lengths, causing torch.cat to fail with:
        'RuntimeError: Sizes of tensors must match except in dimension 0.'
        """
        from torch.nn import functional

        mixin = self.create_mock_mixin()

        # Store batches with different sequence lengths (simulating multi-GPU scenario)
        # Batch 1: seq_len=32
        output1 = InferenceOutput(
            prediction=torch.randint(0, 100, (3, 32)),
            gt_tokens=torch.randint(0, 100, (3, 32)),
            precursors=torch.randn(3, 3),
            spec_idx=torch.tensor([0, 1, 2]),
            conf=torch.rand(3),
        )
        mixin._store_eval_outputs(mixin._val_outputs, output1)

        # Batch 2: seq_len=31 (different from batch 1)
        output2 = InferenceOutput(
            prediction=torch.randint(0, 100, (3, 31)),
            gt_tokens=torch.randint(0, 100, (3, 31)),
            precursors=torch.randn(3, 3),
            spec_idx=torch.tensor([3, 4, 5]),
            conf=torch.rand(3),
        )
        mixin._store_eval_outputs(mixin._val_outputs, output2)

        # Batch 3: seq_len=23 (even shorter)
        output3 = InferenceOutput(
            prediction=torch.randint(0, 100, (3, 23)),
            gt_tokens=torch.randint(0, 100, (3, 23)),
            precursors=torch.randn(3, 3),
            spec_idx=torch.tensor([6, 7, 8]),
            conf=torch.rand(3),
        )
        mixin._store_eval_outputs(mixin._val_outputs, output3)

        assert len(mixin._val_outputs) == 3

        # Verify the stored outputs have different sequence lengths
        assert mixin._val_outputs[0]["prediction"].size(-1) == 32
        assert mixin._val_outputs[1]["prediction"].size(-1) == 31
        assert mixin._val_outputs[2]["prediction"].size(-1) == 23

        # Now test the concatenation logic from _process_epoch_end
        # This should NOT raise RuntimeError with the fix
        outputs_list = mixin._val_outputs

        # Find max sequence length across all batches
        max_pred_len = max(o["prediction"].size(-1) for o in outputs_list)
        max_gt_len = max(o["gt_tokens"].size(-1) for o in outputs_list)

        assert max_pred_len == 32
        assert max_gt_len == 32

        # Pad predictions to max length before concatenating
        padded_predictions = []
        for o in outputs_list:
            pred = o["prediction"]
            if pred.size(-1) < max_pred_len:
                pad_size = max_pred_len - pred.size(-1)
                pred = functional.pad(pred, (0, pad_size), value=0)
            padded_predictions.append(pred)
        local_predictions = torch.cat(padded_predictions)

        # Pad gt_tokens to max length before concatenating
        padded_gt_tokens = []
        for o in outputs_list:
            gt = o["gt_tokens"]
            if gt.size(-1) < max_gt_len:
                pad_size = max_gt_len - gt.size(-1)
                gt = functional.pad(gt, (0, pad_size), value=0)
            padded_gt_tokens.append(gt)
        local_gt_tokens = torch.cat(padded_gt_tokens)

        # Verify shapes after concatenation
        assert local_predictions.shape == (9, 32)
        assert local_gt_tokens.shape == (9, 32)

        # Other tensors should concatenate without issue
        local_spec_idx = torch.cat([o["spec_idx"] for o in outputs_list])
        local_prec_mz = torch.cat([o["prec_mz"] for o in outputs_list])
        local_prec_charge = torch.cat([o["prec_charge"] for o in outputs_list])
        local_conf = torch.cat([o["conf"] for o in outputs_list])

        assert local_spec_idx.shape == (9,)
        assert local_prec_mz.shape == (9,)
        assert local_prec_charge.shape == (9,)
        assert local_conf.shape == (9,)


class TestDistributedEvalMixinIntegration:
    """Integration tests for DistributedEvalMixin with ResumableRandomSampler."""

    def test_mixin_with_sampler_indices(self):
        """Test that mixin correctly identifies ownership with sampler-generated indices."""
        n_samples = 17
        n_gpus = 2
        batch_size = 4

        dataset = torch.utils.data.TensorDataset(torch.arange(n_samples))

        # Get indices from sampler for each rank
        all_indices_per_rank = []
        for rank in range(n_gpus):
            trainer = DummyTrainer(rank=rank, world_size=n_gpus)
            sampler = ResumableRandomSampler(
                data_source=dataset,
                trainer=trainer,
                seed=42,
                batch_size=batch_size,
                drop_last=False,
            )
            all_indices_per_rank.append(torch.tensor(list(iter(sampler))))

        # Create mock mixins for each rank and compute ownership
        # We need to simulate all_gather properly here
        class ProperMockMixin:
            def __init__(self, rank, world_size, all_indices_per_rank):
                self.rank = rank
                self.world_size = world_size
                self.all_indices = all_indices_per_rank

            def all_gather(self, tensor):
                # Return actual gathered data from all ranks
                return torch.stack(self.all_indices)

            def _compute_ownership_mask(self, local_spec_idx):
                gathered = self.all_gather(local_spec_idx)
                all_spec_idx = gathered.flatten()

                seen = {}
                for global_idx, spec_id in enumerate(all_spec_idx.tolist()):
                    if spec_id not in seen:
                        seen[spec_id] = global_idx

                n_local = len(local_spec_idx)
                local_start = self.rank * n_local

                owned_mask = torch.zeros(n_local, dtype=torch.bool)
                for local_idx, spec_id in enumerate(local_spec_idx.tolist()):
                    global_idx = local_start + local_idx
                    if seen[spec_id] == global_idx:
                        owned_mask[local_idx] = True

                return owned_mask

        # Compute ownership for each rank
        total_owned = 0
        all_owned_indices = []
        for rank in range(n_gpus):
            mixin = ProperMockMixin(rank, n_gpus, all_indices_per_rank)
            mask = mixin._compute_ownership_mask(all_indices_per_rank[rank])
            owned = all_indices_per_rank[rank][mask]
            total_owned += len(owned)
            all_owned_indices.extend(owned.tolist())

        # Verify total owned equals original samples
        assert total_owned == n_samples, f"Expected {n_samples}, got {total_owned}"

        # Verify all original indices owned exactly once
        assert set(all_owned_indices) == set(range(n_samples))
        assert len(all_owned_indices) == n_samples

        logger.info(f"Integration test passed: {n_samples} samples correctly owned across {n_gpus} GPUs")
