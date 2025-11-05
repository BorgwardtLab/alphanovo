import pytest
import torch

from alphanovo.model.utils import InferenceOutput


def test_to_cpu():
    """Test to_cpu method moves tensors to CPU."""
    output = InferenceOutput(
        logits=torch.randn(2, 10, 100, requires_grad=True),
        conf=torch.randn(2),
        greedy_prediction=torch.randint(0, 100, (2, 10)),
        gen_pred=torch.randint(0, 100, (2, 1, 15)),
        spec_idx=torch.arange(2),
        generate_prediction=None,
        gt_tokens=torch.randint(0, 100, (2, 15)),
        precursors=torch.randn(2, 3),
    )

    result = output.to_cpu()

    assert result.logits is not None
    assert result.logits.requires_grad is False
    assert result.logits.device.type == "cpu"
    assert result.conf is not None
    assert result.conf.device.type == "cpu"
    assert result.generate_prediction is None


def test_to_cpu_with_none_values():
    """Test to_cpu handles None values correctly."""
    output = InferenceOutput(
        logits=None,
        conf=None,
        greedy_prediction=None,
        gen_pred=None,
        spec_idx=None,
        generate_prediction=None,
        gt_tokens=None,
        precursors=None,
    )

    result = output.to_cpu()

    assert result.logits is None
    assert result.conf is None
    assert result.greedy_prediction is None


def test_concat_empty_list(alphabet):
    """Test concat raises error on empty list."""
    with pytest.raises(ValueError, match="No InferenceOutput instances to concatenate"):
        InferenceOutput.concat([], alphabet)


def test_concat_single_output(alphabet):
    """Test concat with a single output."""
    output = InferenceOutput(
        logits=torch.randn(2, 10, 100),
        conf=torch.randn(2),
        greedy_prediction=torch.randint(0, 100, (2, 10)),
        gen_pred=None,
        spec_idx=torch.arange(2),
        generate_prediction=None,
        gt_tokens=torch.randint(0, 100, (2, 15)),
        precursors=torch.randn(2, 3),
    )

    result = InferenceOutput.concat([output], alphabet)

    assert result.logits is not None
    assert result.logits.shape == (2, 10, 100)
    assert result.conf.shape == (2,)
    assert result.spec_idx.shape == (2,)


def test_concat_multiple_outputs(alphabet):
    """Test concat with multiple outputs."""
    outputs = []
    for i in range(3):
        output = InferenceOutput(
            logits=torch.randn(2, 10, 100),
            conf=torch.randn(2),
            greedy_prediction=torch.randint(0, 100, (2, 10)),
            gen_pred=torch.randint(0, 100, (2, 1, 12 + i)),
            spec_idx=torch.arange(2) + i * 2,
            generate_prediction=None,
            gt_tokens=torch.randint(0, 100, (2, 15)),
            precursors=torch.randn(2, 3),
        )
        outputs.append(output)

    result = InferenceOutput.concat(outputs, alphabet)

    assert result.logits is not None
    assert result.logits.shape == (6, 10, 100)
    assert result.conf.shape == (6,)
    assert result.spec_idx.shape == (6,)
    assert result.gen_pred.shape == (6, 1, 14)  # Padded to max length


def test_concat_inconsistent_attributes(alphabet):
    """Test concat raises error when outputs have inconsistent attributes."""
    output1 = InferenceOutput(logits=torch.randn(2, 10, 100), conf=torch.randn(2))
    output2 = InferenceOutput(logits=torch.randn(2, 10, 100), conf=None)

    with pytest.raises(ValueError, match="Some outputs have 'conf' while others don't"):
        InferenceOutput.concat([output1, output2], alphabet)


def test_concat_different_gen_configs(alphabet):
    """Test concat raises error when gen_configs differ."""
    output1 = InferenceOutput(generate_prediction={"param": 1})
    output2 = InferenceOutput(generate_prediction={"param": 2})

    with pytest.raises(ValueError, match="gen_config differs between InferenceOutput instances"):
        InferenceOutput.concat([output1, output2], alphabet)


def test_to_df_with_logits():
    """Test to_df converts InferenceOutput to DataFrame."""
    output = InferenceOutput(
        logits=torch.randn(2, 10, 100),
        conf=torch.randn(2),
        greedy_prediction=torch.randint(0, 100, (2, 10)),
        gen_pred=torch.randint(0, 100, (2, 1, 12)),
        spec_idx=torch.arange(2),
        generate_prediction=None,
        gt_tokens=torch.randint(0, 100, (2, 15)),
        precursors=torch.randn(2, 3),
    )

    df = output.to_df()

    assert len(df) == 2
    assert "truth" in df.columns
    assert "prec_charge" in df.columns
    assert "prec_mz" in df.columns
    assert "peptide_prediction" in df.columns
    assert "greedy_prediction" in df.columns
    assert "conf" in df.columns
    assert "spec_idx" in df.columns


def test_to_df_missing_data():
    """Test to_df raises error when neither logits nor gen_pred are available."""
    output = InferenceOutput()

    with pytest.raises(ValueError, match="gen_pred and logits are not available"):
        output.to_df()


def test_to_df_with_only_gen_pred(alphabet):
    """Test to_df works with only gen_pred."""
    output = InferenceOutput(
        gen_pred=torch.randint(0, 100, (3, 1, 12)),
    )

    df = output.to_df()
    assert len(df) == 3
