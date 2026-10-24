# Paired bootstrap utilities

`alphanovo.utils.bootstrap` contains the common resampling mechanics for
ablation and benchmark uncertainty estimates. Callers define their populations,
resampling units, metric reductions and interpretation.

Use `cluster_bootstrap` for observation-weighted means. Equal cluster identities
keep their observations together; every replicate draws the full observed
cluster count with replacement. All value columns use the same draws. Selecting
a reference column computes paired differences with exact zero bounds for the
reference itself.

```python
import numpy as np

from alphanovo.utils.bootstrap import BootstrapSettings, cluster_bootstrap

correct = np.array([[True, False], [False, True], [True, True]])
backbones = np.array(["PEPTIDE", "PEPTIDE", "ANOTHER"])
result = cluster_bootstrap(
    correct,
    backbones,
    settings=BootstrapSettings(replicates=2000, seed=42),
)
```

Use `multinomial_weights` when a metric is a ratio of counts or combines several
strata. Construct per-unit counts once, then apply each multiplicity matrix to
every compared model and endpoint. Keep the RNG seed, unit ordering and RNG
consumption order fixed when replacing an existing resampling loop. The iterator
advances the supplied generator rather than reseeding it.

`percentile_interval` summarizes scalar draws at the requested central confidence
level. It reports unavailable bounds for insufficient independent units,
nonfinite draws or a degenerate empirical distribution. An undefined direct
estimate must be handled by the caller before computing an interval. An empirical
all-success distribution does not establish a population rate with zero uncertainty.

The shared functions do not select peptide identities, change spectrum-versus-
backbone resampling, pool strata, define precision for an empty predicted set, or
choose a simultaneous versus pointwise interpretation.
