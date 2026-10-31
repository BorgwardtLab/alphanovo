"""Digest descriptions count retained PSMs and retain every PTM class."""

import pandas as pd

from experiments.benchmark.digest_profile import build_digest_profile


def test_profile_counts_psms_and_multiple_modification_classes():
    references = pd.DataFrame(
        {
            "dataset": "benchmark",
            "species": "species",
            "input_file": "input.hdf",
            "input_entry_id": ["0", "1", "2"],
            "sequence": ["MSK", "MSK", "PEPTIDE"],
            "mods": ["Oxidation@M;Phospho@S", "Oxidation@M;Phospho@S", ""],
            "mod_sites": ["1;2", "1;2", ""],
        }
    )
    profile = build_digest_profile(references)
    assert profile.n_psms.eq(3).all()
    categories = profile.set_index(["kind", "label"])
    assert categories.loc[("ptm", "Oxidation"), "count"] == 2
    assert categories.loc[("ptm", "Phospho"), "count"] == 2
    assert categories.loc[("ptm", "Unmodified"), "count"] == 1
    assert categories.loc[("cterm", "K"), "fraction"] == 2 / 3
    assert categories.loc[("cterm", "E"), "fraction"] == 1 / 3
