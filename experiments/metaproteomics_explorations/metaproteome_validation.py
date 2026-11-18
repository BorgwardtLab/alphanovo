"""Check peptide recovery in held-out injections.

Inputs are retained discovery peptides and accepted search matches from the
held-out injections. A discovery peptide is recovered when an accepted match in
its fold's expanded held-out search carries the same I/L-normalized sequence or
differs from it by one mass-equivalent replacement. Every
retained peptide stays in the denominator; the search digests appended entries
like proteins, so only peptides it can search whole can be recovered. Outputs
record recovery by peptide and fold."""

from pathlib import Path

import pandas as pd

from alphanovo.utils.io import json2dict
from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions, build_swap_table, variant_map

HELDOUT_CONDITIONS = ("baseline", "heldout_augmented")


def prepare_validation_inputs(run_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read held-out peptide matches and the retained discovery candidates of each fold.

    Parameters
    ----------
    run_root : Path
        Analysis directory containing search reports and retained discovery peptides.

    Returns
    -------
    tuple of pandas.DataFrame
        Accepted held-out matches and retained discovery candidates with ``fold``.
    """
    prepared = json2dict(run_root / "PREPARED.json")
    observations = pd.read_parquet(run_root / "reporting/summary/reinjection_observations.parquet")
    observations = observations.loc[observations.condition.isin(HELDOUT_CONDITIONS)]
    candidates = []
    for fold in "ABC":
        retained = pd.read_parquet(Path(prepared["candidate_populations"][fold]["retention"]))
        candidates.append(retained.loc[retained.retained].assign(fold=fold))
    return observations, pd.concat(candidates, ignore_index=True)


def candidate_recovery(candidates: pd.DataFrame, observations: pd.DataFrame) -> pd.DataFrame:
    """Flag each candidate that an accepted held-out match carries.

    A match recovers the candidate when its I/L-normalized sequence equals the
    candidate or is one mass-equivalent replacement of it, applied from the
    candidate to the observed sequence.

    Parameters
    ----------
    candidates : pandas.DataFrame
        Retained peptides with ``fold`` and ``normalized_sequence``.
    observations : pandas.DataFrame
        Held-out matches with ``fold``, ``search``, ``run`` and ``normalized_sequence``.

    Returns
    -------
    pandas.DataFrame
        Each candidate with ``recovered`` and the sorted ``recovered_runs`` of the expanded held-out search.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.metaproteome_validation import candidate_recovery
    >>> candidates = pd.DataFrame({"fold": ["A", "A", "A"], "normalized_sequence": ["PEPTIDEK", "ACDEFGK", "PEPGGK"]})
    >>> observations = pd.DataFrame(
    ...     {
    ...         "fold": ["A", "A", "A"],
    ...         "search": ["augmented", "standard", "augmented"],
    ...         "run": ["run1", "run2", "run3"],
    ...         "normalized_sequence": ["PEPTIDEK", "ACDEFGK", "PEPNK"],
    ...     }
    ... )
    >>> recovery = candidate_recovery(candidates, observations)
    >>> recovery[["normalized_sequence", "recovered", "recovered_runs"]].values.tolist()
    [['PEPTIDEK', True, ['run1']], ['ACDEFGK', False, []], ['PEPGGK', True, ['run3']]]
    """
    accepted = observations.loc[observations.search.eq("augmented")]
    options = MassEquivalentSearchOptions(max_substitutions=1, include_exact=True)
    reach = variant_map(candidates.normalized_sequence.unique().tolist(), build_swap_table(), None, options)
    recovered = {}
    for (fold, observed), runs in accepted.groupby(["fold", "normalized_sequence"]).run.agg(set).items():
        for sequence in reach.get(observed, ()):
            recovered.setdefault((fold, sequence), set()).update(runs)
    keys = zip(candidates.fold, candidates.normalized_sequence, strict=True)
    recovered_runs = [sorted(recovered.get(key, ())) for key in keys]
    return candidates.assign(recovered=[bool(value) for value in recovered_runs], recovered_runs=recovered_runs)


def run_reinjection(run_root: Path, output: Path) -> None:
    """Measure recovery of discovery peptides in each held-out fold.

    Parameters
    ----------
    run_root : Path
        Analysis directory with search reports and retained discovery peptides.
    output : Path
        New directory receiving ``candidate_recovery.parquet`` and ``per_fold.csv``.
    """
    observations, candidates = prepare_validation_inputs(run_root)
    recovery = candidate_recovery(candidates, observations)
    output.mkdir(parents=True)
    recovery.to_parquet(output / "candidate_recovery.parquet", index=False)
    per_fold = recovery.groupby("fold").agg(candidates=("normalized_sequence", "size"), recovered=("recovered", "sum"))
    per_fold.reset_index().to_csv(output / "per_fold.csv", index=False)
