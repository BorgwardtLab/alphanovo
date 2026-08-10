import pandas as pd
import pytest
import torch

from alphanovo.model.outputs import InferenceOutput
from alphanovo.utils.windows import ISOLATION_WINDOW_COLUMNS


def test_coordinate_system_contract_is_explicit():
    assert InferenceOutput.canonical_decode_direction == "n_to_c"

    with pytest.raises(ValueError, match="logits and logits_decode_direction"):
        InferenceOutput(logits=torch.randn(1, 2, 3))
    with pytest.raises(ValueError, match="logits and logits_decode_direction"):
        InferenceOutput(logits_decode_direction="c_to_n")


def test_to_cpu():
    """Test to_cpu method moves tensors to CPU."""
    output = InferenceOutput(
        logits=torch.randn(2, 10, 100, requires_grad=True),
        logits_decode_direction="c_to_n",
        conf=torch.randn(2),
        prediction=torch.randint(0, 100, (2, 10)),
        spec_idx=torch.arange(2),
        gen_config=None,
        gt_tokens=torch.randint(0, 100, (2, 15)),
        precursors=torch.randn(2, 3),
        isolation_windows=torch.randn(2, 3),
    )

    result = output.to_cpu()

    assert result.logits is not None
    assert result.logits.requires_grad is False
    assert result.logits.device.type == "cpu"
    assert result.logits_decode_direction == "c_to_n"
    assert result.conf is not None
    assert result.conf.device.type == "cpu"
    assert result.isolation_windows is not None
    assert result.isolation_windows.device.type == "cpu"
    assert result.gen_config is None


def test_to_cpu_with_none_values():
    """Test to_cpu handles None values correctly."""
    output = InferenceOutput(
        logits=None,
        conf=None,
        prediction=None,
        spec_idx=None,
        gen_config=None,
        gt_tokens=None,
        precursors=None,
    )

    result = output.to_cpu()

    assert result.logits is None
    assert result.conf is None
    assert result.prediction is None


def test_concat_empty_list(alphabet):
    """Test concat raises error on empty list."""
    with pytest.raises(ValueError, match="No InferenceOutput instances to concatenate"):
        InferenceOutput.concat([], alphabet)


def test_concat_single_output(alphabet):
    """Test concat with a single output."""
    output = InferenceOutput(
        logits=torch.randn(2, 10, 100),
        logits_decode_direction="n_to_c",
        conf=torch.randn(2),
        prediction=torch.randint(0, 100, (2, 10)),
        spec_idx=torch.arange(2),
        gen_config=None,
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
            logits_decode_direction="n_to_c",
            conf=torch.randn(2),
            prediction=torch.randint(0, 100, (2, 1, 12 + i)),  # 3D tensor for constrained generation
            spec_idx=torch.arange(2) + i * 2,
            gen_config=None,
            gt_tokens=torch.randint(0, 100, (2, 15)),
            precursors=torch.randn(2, 3),
        )
        outputs.append(output)

    result = InferenceOutput.concat(outputs, alphabet)

    assert result.logits is not None
    assert result.logits.shape == (6, 10, 100)
    assert result.conf.shape == (6,)
    assert result.spec_idx.shape == (6,)
    assert result.prediction.shape == (6, 1, 14)  # Padded to max length


def test_concat_multiple_outputs_2d_conf(alphabet):
    """Test concat with multiple outputs having 2D confidence tensors."""
    outputs = []
    for i in range(3):
        output = InferenceOutput(
            logits=None,
            conf=torch.randn(2, 3),  # 2D conf: (batch, num_sequences)
            prediction=torch.randint(0, 100, (2, 3, 12 + i)),  # 3D tensor: (batch, num_sequences, length)
            spec_idx=torch.arange(2) + i * 2,
            gen_config=None,
            gt_tokens=torch.randint(0, 100, (2, 15)),
            precursors=torch.randn(2, 3),
        )
        outputs.append(output)

    result = InferenceOutput.concat(outputs, alphabet)

    assert result.conf is not None
    assert result.conf.dim() == 2
    assert result.conf.shape == (6, 3)  # Concatenated along batch dimension
    assert result.prediction.shape[:2] == result.conf.shape  # Matching dimensions


def test_concat_mixed_conf_dims(alphabet):
    """Test concat raises error when mixing 1D and 2D confidence tensors."""
    output1 = InferenceOutput(
        conf=torch.randn(2),  # 1D: shape ()
        prediction=torch.randint(0, 100, (2, 1, 10)),  # 3D to match output2
    )
    output2 = InferenceOutput(
        conf=torch.randn(2, 1),  # 2D: shape (1,)
        prediction=torch.randint(0, 100, (2, 1, 10)),
    )

    with pytest.raises(ValueError, match="Confidence tensors have inconsistent shapes"):
        InferenceOutput.concat([output1, output2], alphabet)


def test_concat_inconsistent_attributes(alphabet):
    """Test concat raises error when outputs have inconsistent attributes."""
    output1 = InferenceOutput(logits=torch.randn(2, 10, 100), logits_decode_direction="n_to_c", conf=torch.randn(2))
    output2 = InferenceOutput(logits=torch.randn(2, 10, 100), logits_decode_direction="n_to_c", conf=None)

    with pytest.raises(ValueError, match="Some outputs have 'conf' while others don't"):
        InferenceOutput.concat([output1, output2], alphabet)


def test_concat_different_gen_configs(alphabet):
    """Test concat raises error when gen_configs differ."""
    output1 = InferenceOutput(gen_config={"param": 1})
    output2 = InferenceOutput(gen_config={"param": 2})

    with pytest.raises(ValueError, match="gen_config differs between InferenceOutput instances"):
        InferenceOutput.concat([output1, output2], alphabet)


def test_concat_rejects_different_logits_coordinate_systems(alphabet):
    output1 = InferenceOutput(logits=torch.randn(1, 2, 3), logits_decode_direction="n_to_c")
    output2 = InferenceOutput(logits=torch.randn(1, 2, 3), logits_decode_direction="c_to_n")

    with pytest.raises(ValueError, match="logits_decode_direction differs"):
        InferenceOutput.concat([output1, output2], alphabet)


def test_to_df_with_logits():
    """Test to_df converts InferenceOutput to DataFrame."""
    output = InferenceOutput(
        logits=torch.randn(2, 10, 100),
        logits_decode_direction="n_to_c",
        conf=torch.randn(2),
        prediction=torch.randint(0, 100, (2, 10)),
        spec_idx=torch.arange(2),
        gen_config=None,
        gt_tokens=torch.randint(0, 100, (2, 15)),
        precursors=torch.randn(2, 3),
    )

    df = output.to_df()

    assert len(df) == 2
    assert "truth" in df.columns
    assert "prec_charge" in df.columns
    assert "prec_mz" in df.columns
    assert "peptide_prediction" in df.columns
    assert "conf" in df.columns
    assert "spec_idx" in df.columns


def test_to_df_missing_data():
    """Test to_df creates DataFrame with None values when data is missing."""
    output = InferenceOutput()

    df = output.to_df()

    assert isinstance(df, pd.DataFrame)
    assert "truth" in df.columns
    assert "prec_charge" in df.columns
    assert "prec_mz" in df.columns
    assert "peptide_prediction" in df.columns
    assert "conf" in df.columns
    assert "spec_idx" in df.columns
    # When all values are None, pandas creates an empty DataFrame
    assert len(df) == 0


def test_to_df_with_only_prediction(alphabet):
    """Test to_df works with only prediction."""
    output = InferenceOutput(
        prediction=torch.randint(0, 100, (3, 1, 12)),
    )

    df = output.to_df()
    assert len(df) == 3


def test_to_df_omits_isolation_window_columns_when_absent():
    """Test to_df does not fabricate isolation-window columns."""
    output = InferenceOutput(prediction=torch.randint(0, 100, (2, 10)))

    df = output.to_df()

    assert all(col not in df.columns for col in ISOLATION_WINDOW_COLUMNS)


def test_to_df_with_isolation_windows():
    """Test to_df includes per-spectrum isolation-window metadata."""
    output = InferenceOutput(
        prediction=torch.randint(0, 100, (2, 10)),
        isolation_windows=torch.tensor([[500.1, 0.4, 0.6], [600.2, 0.5, 0.7]], dtype=torch.float64),
    )

    df = output.to_df()

    assert df["isolation_window_target_mz"].tolist() == [500.1, 600.2]
    assert df["isolation_window_lower_offset"].tolist() == [0.4, 0.5]
    assert df["isolation_window_upper_offset"].tolist() == [0.6, 0.7]


def test_to_df_with_2d_conf(alphabet):
    """Test to_df works with 2D confidence tensors."""
    output = InferenceOutput(
        prediction=torch.randint(0, 100, (2, 3, 12)),  # (batch, num_sequences, length)
        conf=torch.randn(2, 3),  # (batch, num_sequences)
    )

    df = output.to_df()
    assert len(df) == 2
    assert "conf" in df.columns
    # Conf should be converted to list of lists
    assert isinstance(df["conf"].iloc[0], list)
    assert len(df["conf"].iloc[0]) == 3
