"""HLA-II reference peptide length bins and Figure 2 label placement."""

import pandas as pd

from experiments.immunopeptidomics.shared.novor import LengthBins

_LENGTH_LABELS = ["<=12", "13-15", "16-18", "19-21", ">=22"]
LENGTH_BINS = LengthBins(
    edges=(0, 12, 15, 18, 21, float("inf")),
    labels=pd.CategoricalIndex(_LENGTH_LABELS, categories=_LENGTH_LABELS, ordered=True, name="len_bin"),
    include_empty=False,
    count_label_rotation=90,
    # The tallest bars reach the model lines, so these counts sit inside.
    inside_label_bins=("13-15", "16-18"),
    # Rotate the five length ranges to fit them at single-column width.
    tick_rotation=45,
)
