Peptide recall and precision versus training-sequence distance. Columns show
HLA-I, HLA-II and non-tryptic benchmark PSMs from the supplement cohorts. AlphaNovo
and InstaNovo+ points show mass-matched peptide recall (correct predictions divided
by all reference PSMs) and precision (correct predictions divided by emitted
predictions), without confidence filtering. Gray bars show the number of
reference PSMs in each bin, labelled above the bars. Each cohort's bars use their
own count scale, independent of the metric axes. Distance is the exact minimum
number of amino-acid insertions, deletions or substitutions to any AlphaNovo
training peptide, after I/L normalization. Both models use identical reference
PSMs and bins; distance does not describe InstaNovo+ training similarity.
Modifications are ignored for distance and retained for mass-based correctness.
Distances through 8 have separate bins; all distances greater than 8 are pooled
in the `>8` bin before calculating rates and intervals. Error bars show pointwise
95% percentile confidence intervals from 5,000 paired bootstrap resamples of reference peptide
backbones within each cohort. All PSMs for a sampled backbone receive its
multiplicity, and both models share resamples. Repeated observations of one
peptide contribute separate PSMs to the rates. Hollow markers indicate unavailable
intervals because of insufficient backbones, constant bootstrap estimates or
undefined bootstrap denominators.
