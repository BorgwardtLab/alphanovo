"""Dynamic peak-aligned fragment pseudo-label generation."""

import numpy as np
import pandas as pd
from alphabase.peptide.fragment import (
    create_fragment_mz_dataframe,
    flatten_fragments,
    get_charged_frag_types,
)
from alphabase.spectral_library.annotate import annotate_spectrum


def annotate_projected_spectrum(  # noqa: PLR0913
    spectrum_mz: np.ndarray,
    sequence: str,
    mods: str,
    mod_sites: str,
    *,
    precursor_charge: int,
    mass_error_ppm: float,
    max_fragment_charge: int = 2,
) -> dict[str, np.ndarray]:
    """Annotate a post-preprocessing peak array with theoretical fragments."""
    precursor_df = pd.DataFrame(
        {
            "sequence": [sequence],
            "mods": [mods],
            "mod_sites": [mod_sites],
            "charge": [precursor_charge],
            "nAA": [len(sequence)],
        }
    )
    charged_types = get_charged_frag_types(
        ["a", "x", "b", "y", "c", "z", "b_NH3", "y_NH3", "b_H2O", "y_H2O", "c_lossH", "z_addH"],
        max_fragment_charge,
    )
    fragment_mz = create_fragment_mz_dataframe(precursor_df, charged_types)
    _precursors, fragments = flatten_fragments(precursor_df, fragment_mz, pd.DataFrame())
    annotated = annotate_spectrum(
        np.asarray(spectrum_mz, dtype=np.float64),
        fragments["mz"].to_numpy(),
        fragments["type"].to_numpy(),
        fragments["loss_type"].to_numpy(),
        fragments["charge"].to_numpy(),
        fragments["number"].to_numpy(),
        fragments["position"].to_numpy(),
        mass_error_ppm=mass_error_ppm,
    )
    fragment_types, _loss_types, fragment_charges, fragment_numbers, _positions, errors = annotated
    return {
        "fragment_types": fragment_types.astype(np.int64),
        "fragment_charges": fragment_charges.astype(np.int64),
        "fragment_numbers": fragment_numbers.astype(np.int64),
        "fragment_mass_error_ppm": errors,
    }
