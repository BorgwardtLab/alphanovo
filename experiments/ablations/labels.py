"""Rows of the ablation comparison: their display labels and prediction sources."""

from typing import NamedTuple

from alphanovo.tokenizers import DecodeDirection


class Row(NamedTuple):
    """One compared model and decoding setting.

    Parameters
    ----------
    label : str
        Display label.
    variant : str
        Training variant whose checkpoint produced the predictions.
    profile : str
        Inference profile.
    decoder : {"n_to_c", "c_to_n"} or None
        Rank this decoder's candidates alone; ``None`` uses the fused ranking.
    """

    label: str
    variant: str
    profile: str = "holdouts"
    decoder: DecodeDirection | None = None


TRAINING_ROWS = {
    "baseline": Row("Baseline", "baseline"),
    "rope_off": Row("No mass RoPE", "rope_off"),
    "pseudo_none": Row("No pseudopeaks", "pseudo_none"),
    "rope_off_pseudo_none": Row("No mass RoPE or pseudopeaks", "rope_off_pseudo_none"),
    "loss_ce_only": Row("Cross-entropy loss only", "loss_ce_only"),
    "bootstrap_none": Row("Observed spectra only", "bootstrap_none"),
    "precursor_instrument_no_swap": Row("No isolation-centre swap", "precursor_instrument_no_swap"),
    "augmentation_none": Row("No augmentation", "augmentation_none"),
    "token_dropout_none": Row("No token dropout", "token_dropout_none"),
    "data_fraction_50": Row("50% of training data", "data_fraction_50"),
    "data_fraction_25": Row("25% of training data", "data_fraction_25"),
    "model_d256": Row("Half model width", "model_d256"),
    "model_layers_6": Row("6 + 6 layers", "model_layers_6"),
    "massive_deleaked": Row("MassIVE-KB training data", "massive_deleaked"),
}

# The joint 20-beam run keeps all 40 candidates, so each decoder's best candidate
# equals that decoder's own 20-beam result.
INFERENCE_ROWS = {
    "direction_n_to_c": Row("N→C decoder only (20 beams)", "baseline", "joint_beams_20", "n_to_c"),
    "direction_c_to_n": Row("C→N decoder only (20 beams)", "baseline", "joint_beams_20", "c_to_n"),
    "joint_beams_20": Row("20 + 20 beams", "baseline", "joint_beams_20"),
    "joint_beams_2": Row("2 + 2 beams", "baseline", "joint_beams_2"),
    "no_beam_search": Row("Greedy decoding", "baseline", "no_beam_search"),
    "metadata_ppm": Row("50 ppm precursor window", "baseline", "metadata_ppm"),
    "precursor_tol_20ppm": Row("20 ppm precursor tolerance", "baseline", "precursor_tol_20ppm"),
    "precursor_tol_10ppm": Row("10 ppm precursor tolerance", "baseline", "precursor_tol_10ppm"),
    "isotope_error_none": Row("No isotope-error matching", "baseline", "isotope_error_none"),
    "precursor_input_ms1_peak": Row("MS1-peak precursor m/z", "baseline", "precursor_input_ms1_peak"),
    "precursor_input_observed": Row("Observed precursor m/z", "baseline", "precursor_input_observed"),
    "constraints_enabled": Row("Residue constraints", "baseline", "constraints_enabled"),
    "intensity_filtering": Row("Intensity filtering", "baseline", "intensity_filtering"),
}

GROUPS = {"Training": TRAINING_ROWS, "Inference": INFERENCE_ROWS}
