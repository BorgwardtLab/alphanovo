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
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from experiments.metaproteomics_explorations.metaproteome_inputs import write_json

SEARCH_NAMES = {f"crossfit_{fold}_{mode}" for fold in "ABC" for mode in ("standard", "augmented")}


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
    observations = observations.loc[observations.search_name.isin(SEARCH_NAMES)]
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
        Retained peptides with ``fold`` and I/L-normalized ``sequence``.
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
    >>> candidates = pd.DataFrame({"fold": ["A", "A", "A"], "sequence": ["PEPTIDEK", "ACDEFGK", "PEPGGK"]})
    >>> observations = pd.DataFrame(
    ...     {
    ...         "fold": ["A", "A", "A"],
    ...         "search": ["augmented", "standard", "augmented"],
    ...         "run": ["run1", "run2", "run3"],
    ...         "normalized_sequence": ["PEPTIDEK", "ACDEFGK", "PEPNK"],
    ...     }
    ... )
    >>> candidate_recovery(candidates, observations)[["sequence", "recovered", "recovered_runs"]].values.tolist()
    [['PEPTIDEK', True, ['run1']], ['ACDEFGK', False, []], ['PEPGGK', True, ['run3']]]
    """
    accepted = observations.loc[observations.search.eq("augmented")]
    runs = accepted.groupby(["fold", "normalized_sequence"]).run.agg(set).to_dict()
    replacements = build_swap_table()
    recovered_runs = [
        sorted(
            set().union(
                *(
                    runs.get((fold, observed), set())
                    for observed in {sequence} | generate_variants(sequence, replacements, max_substitutions=1)
                )
            )
        )
        for fold, sequence in zip(candidates.fold, candidates.sequence, strict=True)
    ]
    return candidates.assign(recovered=[bool(value) for value in recovered_runs], recovered_runs=recovered_runs)


def run_reinjection(run_root: Path, output: Path) -> Path:
    """Measure recovery of discovery peptides in each held-out fold.

    Parameters
    ----------
    run_root : Path
        Analysis directory with search reports and retained discovery peptides.
    output : Path
        New directory for the recovery tables.

    Returns
    -------
    Path
        The completion record listing the per-fold summary and candidate table.
    """
    observations, candidates = prepare_validation_inputs(run_root)
    recovery = candidate_recovery(candidates, observations)
    output.mkdir(parents=True)
    recovery.to_parquet(output / "candidate_recovery.parquet", index=False)
    per_fold = recovery.groupby("fold").agg(candidates=("sequence", "size"), recovered=("recovered", "sum"))
    per_fold.reset_index().to_csv(output / "per_fold.csv", index=False)
    outputs = {"candidate_recovery": output / "candidate_recovery.parquet", "per_fold": output / "per_fold.csv"}
    write_json(output / "COMPLETE.json", {"outputs": {name: str(path) for name, path in outputs.items()}})
    return output / "COMPLETE.json"
