"""constants.py

Constants for the alphapeptseq package.
"""

keys_required = [
    "charge",
    "precursor_mz",
    "rt",
    "mods",
    "mod_sites",
    "sequence",
    "nAA",
    "flat_frag_start_idx",
    "flat_frag_stop_idx",
    "mz",
    "intensity",
]
dfs_required = ["fragment_df", "precursor_df"]
