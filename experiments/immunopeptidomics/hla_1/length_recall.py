"""HLA-I reference peptide length bins and Figure 2 label placement."""

import pandas as pd

from experiments.immunopeptidomics.shared.novor import LengthBins

LENGTH_BINS = LengthBins(edges=(7, 8, 9, 10, 11), labels=pd.Index(range(8, 12), name="nAA"), include_empty=True)
