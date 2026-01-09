from unittest import mock

import pytest
import torch

from alphanovo.model.distributed import all_gather_variable_tensor, get_world_size_and_rank


@pytest.fixture
def mock_distributed(monkeypatch):
    """Mock torch.distributed functions."""
    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_world_size", return_value=4),
        mock.patch("torch.distributed.get_rank", return_value=0),
        mock.patch("torch.distributed.all_gather") as mock_all_gather,
    ):
        yield mock_all_gather


class TestDistributedUtils:
    def test_get_world_size_and_rank_distributed(self, mock_distributed):
        """Test getting world size and rank when distributed is initialized."""
        world_size, rank = get_world_size_and_rank()
        assert world_size == 4
        assert rank == 0

    def test_get_world_size_and_rank_slurm(self, monkeypatch):
        """Test getting world size and rank from SLURM env vars."""
        monkeypatch.setattr("torch.distributed.is_initialized", lambda: False)
        monkeypatch.setenv("SLURM_NTASKS", "4")
        monkeypatch.setenv("SLURM_PROCID", "1")

        world_size, rank = get_world_size_and_rank()
        assert world_size == 4
        assert rank == 1

    def test_get_world_size_and_rank_fallback(self, monkeypatch):
        """Test fallback to single process when no distributed info available."""
        monkeypatch.setattr("torch.distributed.is_initialized", lambda: False)
        monkeypatch.delenv("SLURM_NTASKS", raising=False)

        world_size, rank = get_world_size_and_rank()
        assert world_size == 1
        assert rank == 0


class TestAllGatherVariableTensor:
    """Test all_gather_variable_tensor logic with simulated distributed environment."""

    def test_single_gpu(self):
        """Test single GPU behavior (passthrough)."""
        tensor = torch.randn(5)
        gathered, sizes = all_gather_variable_tensor(tensor, world_size=1, device=tensor.device)
        assert torch.equal(gathered, tensor)
        assert sizes == [5]

    @mock.patch("torch.distributed.all_gather")
    def test_multi_gpu_variable_sizes(self, mock_all_gather):
        """
        Test gathering tensors of different sizes from multiple ranks.

        Simulate 3 ranks with tensor sizes: [3, 2, 4]
        """
        world_size = 3
        device = torch.device("cpu")

        # Determine behavior for current rank (let's say we are rank 0)
        # However, the function logic is rank-agnostic regarding inputs,
        # it just calls dist.all_gather.

        # We need to mock the side effects of dist.all_gather.
        # The function calls all_gather twice:
        # 1. Gather sizes
        # 2. Gather tensors

        # Define the simulated global state
        tensor_sizes = [3, 2, 4]
        tensors = [
            torch.tensor([1.0, 2.0, 3.0]),  # Rank 0
            torch.tensor([4.0, 5.0]),  # Rank 1
            torch.tensor([6.0, 7.0, 8.0, 9.0]),  # Rank 2
        ]

        # Local tensor for "this" rank (Rank 0)
        local_tensor = tensors[0]

        def side_effect(output_list, input_tensor):
            # Check if we are gathering sizes or tensors based on input_tensor type/shape
            if input_tensor.dtype == torch.long and input_tensor.numel() == 1:
                # Gathering sizes
                assert len(output_list) == world_size
                for i, size in enumerate(tensor_sizes):
                    output_list[i].copy_(torch.tensor([size]))
            else:
                # Gathering data
                assert len(output_list) == world_size
                # Check device consistency (in this test, everything is CPU, but we can verify logic)
                assert input_tensor.device == device, f"Input tensor should be on {device}, got {input_tensor.device}"

                # Fill output_list with the "global" data
                for i, t in enumerate(tensors):
                    output_list[i].copy_(t)

        mock_all_gather.side_effect = side_effect

        # Run the function
        gathered, sizes = all_gather_variable_tensor(local_tensor, world_size=world_size, device=device)

        # Verify results
        assert sizes == tensor_sizes
        expected_cat = torch.cat(tensors)
        assert torch.equal(gathered, expected_cat)

        # Verify calls
        assert mock_all_gather.call_count == 2
