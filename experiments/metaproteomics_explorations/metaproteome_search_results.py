"""Count accepted peptide-spectrum matches and unique peptides from database searches.

Inputs are the FragPipe reports of each search. Reported Probability >= 0.99
selects target peptide-spectrum matches before aggregation. A match is credited
to AlphaNovo when every target protein it maps to is an appended AlphaNovo entry;
any reference protein credits the reference instead.

The pooled AN+ search also appends a shuffled control beside each candidate that has one.
Among matches without a reference protein, those explained only by controls are entrapment
hits, and those explained by both a candidate and a control are shared and credited to
neither side. Credit is resolved per I/L-normalized peptide: a peptide whose non-reference
matches name both candidates and controls is shared. Control and shared matches leave the
accepted matches and peptide reports, so every count below covers reference and AlphaNovo
credit only. The entrapment estimate counts the paired intact candidates and controls the
search accepts at its own 1% FDR filter, with and without the probability cutoff.

Peptides MSFragger digests from appended entries keep this protein-mapping
credit; they are not screened against the references again. Each spectrum counts
once: when one scan is accepted at several charges, the row with the highest
reported Probability is kept. Held-out searches also require the match's peptide
in the peptide report and its peptide, modified form and charge in the ion report.

Outputs include accepted matches, their reference/AlphaNovo assignments and
unique peptides. A unique peptide is a distinct sequence after I/L normalization;
it counts as reference in a search when any of its rows there is credited to the
reference. For each fold, split the accepted matches of the pooled reference-only
search by injection. Reference reproducibility is the percentage of unique peptides
in the held-out injections that also occur in the discovery injections. This measures
repeat identification with a fixed reference across technical injections.
Search-level confidence estimates do not establish an error rate for an AlphaNovo-only subset."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.cli import dda_search
from alphanovo.entrapment.accepted_psms import Source, passes_percolator_probability, read_target_rows, target_source
from alphanovo.entrapment.estimators import panel_discoveries, panel_estimates, panel_pairs, panel_sides
from alphanovo.utils import peptides
from alphanovo.utils.io import json2dict
from experiments.metaproteomics_explorations.metaproteome_inputs import write_json

SOURCE_FLAGS = ("reference_assignment", "appended_assignment")
REFERENCE_ONLY = "AN\N{MINUS SIGN}"
POOLED_SEARCHES = {REFERENCE_ONLY: "pooled_standard", "AN+": "pooled_augmented"}
CONTROLLED_SEARCH = POOLED_SEARCHES["AN+"]
COUNTED_SOURCES = (Source.REFERENCE, Source.APPENDED)
EVIDENCE_FILTERS = ("search_fdr_only", "with_accept_probability")
PSM_COLUMNS = {
    "Spectrum": "spectrum",
    "Peptide": "sequence",
    "Modified Peptide": "modified_form",
    "Charge": "charge",
    "Probability": "probability",
    "Assigned Modifications": "assigned_modifications",
    "Observed M/Z": "precursor_mz",
    "Retention": "retention",
}


def resolve_sources(normalized: pd.Series, sources: pd.Series) -> pd.Series:
    """Give each non-reference row the appended credit of its I/L-normalized peptide.

    Parameters
    ----------
    normalized : pandas.Series
        I/L-normalized peptide of each row.
    sources : pandas.Series
        :class:`Source` of each row from its own protein list.

    Returns
    -------
    pandas.Series
        Reference rows unchanged. Other rows become shared when their peptide has a shared
        row or both candidate and control rows, control when it has only control rows and
        appended otherwise.
    """
    appended = sources.ne(Source.REFERENCE)
    kinds = pd.crosstab(normalized[appended], sources[appended]).gt(0)
    kinds = kinds.reindex(columns=[Source.APPENDED, Source.CONTROL, Source.SHARED], fill_value=False)
    shared = kinds[Source.SHARED] | (kinds[Source.APPENDED] & kinds[Source.CONTROL])
    verdict = pd.Series(
        np.where(shared, Source.SHARED, np.where(kinds[Source.CONTROL], Source.CONTROL, Source.APPENDED)),
        index=kinds.index,
    )
    return sources.where(~appended, normalized.map(verdict))


def _credit(targets: pd.Series, sources: pd.Series) -> dict[str, pd.Series]:
    return {
        "reference_assignment": sources.eq(Source.REFERENCE),
        "appended_assignment": sources.eq(Source.APPENDED),
        "protein_ids": targets.map(json.dumps),
    }


def _with_modified(sequence: pd.Series, modified: pd.Series) -> pd.Series:
    return modified.where(modified != "", sequence)


def _best_per_scan(psms: pd.DataFrame) -> pd.DataFrame:
    spectrum = psms["spectrum"].str.rsplit(".", n=3)
    psms = psms.assign(run=spectrum.str[0], scan=spectrum.str[1].astype("int64"))
    best = psms.sort_values("probability", ascending=False, kind="stable").drop_duplicates(["run", "scan"])
    return best.sort_index()


def prepare_search(run_root: Path, search_name: str, output: Path) -> None:
    """Read one database search and write its accepted matches and peptide report.

    Parameters
    ----------
    run_root : pathlib.Path
        Analysis directory containing PREPARED.json and the search outputs.
    search_name : str
        Search name listed in PREPARED.json.
    output : pathlib.Path
        Directory receiving ``accepted.parquet`` and ``peptide_report.parquet``, and for the
        pooled AN+ search ``entrapment_matches.parquet``: the best match of every scan at the
        search's FDR filter, with its unresolved :class:`Source`.
    """
    row = next(row for row in json2dict(run_root / "PREPARED.json")["searches"] if row["name"] == search_name)
    reports = Path(OmegaConf.load(Path(row["config"])).paths.output_dir)
    psm_path, ion_path, peptide_path = (next(reports.rglob(f"{label}.tsv")) for label in ("psm", "ion", "peptide"))
    psms = read_target_rows(psm_path, list(PSM_COLUMNS)).rename(columns=PSM_COLUMNS)
    psms = psms.assign(
        source=psms["targets"].map(target_source).astype(str),
        normalized_sequence=psms["sequence"].map(peptides.normalize_peptide_sequence),
    )
    output.mkdir(parents=True)
    if search_name == CONTROLLED_SEARCH:
        matches = _best_per_scan(psms)
        matches.assign(probability=matches["probability"].astype(float))[
            ["run", "scan", "sequence", "normalized_sequence", "probability", "source"]
        ].to_parquet(output / "entrapment_matches.parquet", index=False)
    psms = psms.loc[psms["probability"].map(passes_percolator_probability).astype(bool)]
    report = read_target_rows(peptide_path, ["Peptide"])
    report = report.loc[report["Peptide"].isin(set(psms["sequence"]))]
    if row["fold"] != "pooled":
        ions = read_target_rows(ion_path, ["Peptide Sequence", "Modified Sequence", "Charge"])
        ion_keys = set(
            zip(
                ions["Peptide Sequence"],
                _with_modified(ions["Peptide Sequence"], ions["Modified Sequence"]),
                ions["Charge"],
                strict=True,
            )
        )
        keys = zip(
            psms["sequence"], _with_modified(psms["sequence"], psms["modified_form"]), psms["charge"], strict=True
        )
        in_ions = np.fromiter((key in ion_keys for key in keys), dtype=bool, count=len(psms))
        psms = psms.loc[psms["sequence"].isin(set(report["Peptide"])).to_numpy() & in_ions]
    best = _best_per_scan(psms)
    report = report.loc[report["Peptide"].isin(set(best["sequence"]))]
    report = report.assign(
        source=report["targets"].map(target_source).astype(str),
        normalized_sequence=report["Peptide"].map(peptides.normalize_peptide_sequence),
    )
    rows = pd.concat(
        [best[["normalized_sequence", "source"]], report[["normalized_sequence", "source"]]], ignore_index=True
    )
    resolved = resolve_sources(rows["normalized_sequence"], rows["source"])
    best = best.assign(source=resolved.iloc[: len(best)].to_numpy())
    report = report.assign(source=resolved.iloc[len(best) :].to_numpy())
    logger.info("{}: accepted PSMs by source {}", search_name, best["source"].value_counts().to_dict())
    best = best.loc[best["source"].isin(COUNTED_SOURCES)]
    report = report.loc[report["source"].isin(COUNTED_SOURCES)]
    pd.DataFrame(
        {
            "sequence": report["Peptide"],
            "normalized_sequence": report["normalized_sequence"],
            **_credit(report["targets"], report["source"]),
        }
    ).to_parquet(output / "peptide_report.parquet", index=False)
    accepted = pd.DataFrame(
        {
            "observation_id": search_name + ":" + best["run"] + ":" + best["scan"].astype(str),
            "search_name": search_name,
            **{key: row[key] for key in ("fold", "condition", "search")},
            **{
                column: best[column]
                for column in (
                    "run",
                    "scan",
                    "charge",
                    "spectrum",
                    "sequence",
                    "assigned_modifications",
                    "precursor_mz",
                    "retention",
                    "normalized_sequence",
                )
            },
            **_credit(best["targets"], best["source"]),
        }
    )
    accepted.to_parquet(output / "accepted.parquet", index=False)
    logger.info("Accepted {} PSMs in {}", len(accepted), search_name)


def heldout_yields(observations: pd.DataFrame) -> list[dict]:
    """Compare each fold's held-out AlphaNovo-only unique peptides with its all-injection search.

    Parameters
    ----------
    observations : pandas.DataFrame
        Accepted matches of the non-pooled searches with ``fold``, ``condition``,
        ``normalized_sequence`` and the source flags.

    Returns
    -------
    list of dict
        Per fold, the AlphaNovo-only unique peptides of the held-out and all-injection searches
        and their ratio in percent, None when the all-injection search has none.
    """
    keys = ["fold", "condition", "normalized_sequence"]
    unique = observations.groupby(keys, as_index=False)[list(SOURCE_FLAGS)].any()
    an_only = unique.loc[unique["appended_assignment"] & ~unique["reference_assignment"]]
    rows = []
    for fold in "ABC":
        part = an_only.loc[an_only["fold"].eq(fold)]
        heldout = int(part["condition"].eq("heldout_augmented").sum())
        all12 = int(part["condition"].eq("all_injection_discovery").sum())
        rows.append(
            {
                "fold": fold,
                "heldout_an_only_peptides": heldout,
                "all12_an_only_peptides": all12,
                "yield_percent": 100 * (heldout / all12) if all12 else None,
            }
        )
    return rows


def reference_reproducibility(accepted: pd.DataFrame, folds: dict[str, dict[str, list[str]]]) -> list[dict]:
    """Count held-out reference peptides also identified in a fold's discovery runs.

    Parameters
    ----------
    accepted : pandas.DataFrame
        Accepted matches from ``pooled_standard`` with ``run`` and ``normalized_sequence``.
    folds : dict
        Held-out and discovery run names for each fold under ``heldout`` and ``discovery``.

    Returns
    -------
    list of dict
        Per fold, the held-out, discovery and shared unique peptide counts and the
        shared count as a percentage of the held-out count.

    Raises
    ------
    ValueError
        If any run in a fold is absent from the accepted matches.
    """
    observed_runs = set(accepted["run"].unique())
    rows = []
    for fold, runs in folds.items():
        heldout_runs, discovery_runs = runs["heldout"], runs["discovery"]
        missing = set(heldout_runs).union(discovery_runs) - observed_runs
        if missing:
            raise ValueError(f"Fold {fold} runs missing from pooled_standard: {', '.join(sorted(missing))}")
        heldout = set(accepted.loc[accepted["run"].isin(heldout_runs), "normalized_sequence"])
        discovery = set(accepted.loc[accepted["run"].isin(discovery_runs), "normalized_sequence"])
        shared = len(heldout & discovery)
        rows.append(
            {
                "fold": fold,
                "heldout_reference_peptides": len(heldout),
                "discovery_reference_peptides": len(discovery),
                "shared_reference_peptides": shared,
                "reproducibility_percent": 100 * shared / len(heldout),
            }
        )
    return rows


def pooled_endpoints(accepted: dict[str, pd.DataFrame], reports: dict[str, pd.DataFrame]) -> dict:
    """Count reference and AlphaNovo PSMs and unique peptides of the two pooled searches.

    Parameters
    ----------
    accepted, reports : dict of str to pandas.DataFrame
        Accepted matches and peptide reports of each search in ``POOLED_SEARCHES``, with the source flags.

    Returns
    -------
    dict
        ``psm`` and ``peptides`` counts per search; a unique peptide is AlphaNovo-only when
        none of its peptide-report rows is credited to the reference.
    """
    result = {"psm": {}, "peptides": {}}
    for search in POOLED_SEARCHES:
        psms = accepted[search]
        result["psm"][search] = {
            "reference": int(psms["reference_assignment"].sum()),
            "appended": int(psms["appended_assignment"].sum()),
            "total": len(psms),
        }
        flags = reports[search].groupby("normalized_sequence")[list(SOURCE_FLAGS)].any()
        reference, appended = flags["reference_assignment"], flags["appended_assignment"]
        result["peptides"][search] = {
            "reference": int(reference.sum()),
            "appended_only": int((appended & ~reference).sum()),
            "total": len(flags),
        }
    return result


def appended_only_peptides(report: pd.DataFrame) -> set[str]:
    """I/L-normalized peptides of a peptide report without any reference-credited row."""
    flags = report.groupby("normalized_sequence")[list(SOURCE_FLAGS)].any()
    return set(flags.index[flags["appended_assignment"] & ~flags["reference_assignment"]])


def entrapment_estimates(matches: pd.DataFrame, receipt: dict, min_length: int, max_length: int) -> dict:
    """Estimate the false discovery proportion of the paired intact candidates with their shuffled controls.

    Each evidence filter resolves credit within the matches it keeps. A peptide counts as a
    discovery when it is a panel member with appended or control credit and no reference
    credit; shared peptides count for neither side.

    Parameters
    ----------
    matches : pandas.DataFrame
        ``entrapment_matches.parquet`` of the pooled AN+ search.
    receipt : dict
        Panel receipt from ``prepare_pooled_controls``.
    min_length, max_length : int
        Shortest candidate and the search's digest bound; longer panel members cannot be
        identified intact and leave the panel.

    Returns
    -------
    dict
        Panel size, excluded control and shared matches, the Wen et al. estimates and the
        discovered candidates under each filter in ``EVIDENCE_FILTERS``.
    """
    target_panel, entrap_panel = panel_sides(receipt, min_length, max_length)
    pairs = panel_pairs(receipt, min_length, max_length)
    accepted_sets, excluded = [], {}
    for evidence_filter in EVIDENCE_FILTERS:
        subset = matches
        if evidence_filter == "with_accept_probability":
            subset = matches.loc[matches["probability"].map(passes_percolator_probability).astype(bool)]
        source = resolve_sources(subset["normalized_sequence"], subset["source"])
        peptide = subset["normalized_sequence"]
        counted = ~peptide.isin(set(peptide[source.eq(Source.REFERENCE)]))
        accepted_sets.append(
            pd.DataFrame(
                {
                    "peptide": peptide,
                    "probability": subset["probability"],
                    "is_novel": source.eq(Source.APPENDED),
                    "is_entrap": source.eq(Source.CONTROL),
                }
            ).loc[counted]
        )
        excluded[evidence_filter] = {
            f"{kind}_{unit}": int(count)
            for kind in (Source.CONTROL, Source.SHARED)
            for unit, count in (
                ("psms", source.eq(kind).sum()),
                ("peptides", peptide[source.eq(kind) & counted].nunique()),
            )
        }
    discoveries = panel_discoveries(
        accepted_sets, target_panel, entrap_panel, pairs, "probability", higher_is_better=True
    )
    members = np.array(sorted(target_panel))
    return {
        "counting_unit": "distinct I/L-normalized intact candidates and controls",
        "min_length": min_length,
        "max_length": max_length,
        "panel_pairs": len(pairs),
        "unpaired_candidates": len(receipt["dropped_unshufflable_targets"]),
        "estimates": [
            {"evidence_filter": evidence_filter, **estimate, "excluded": excluded[evidence_filter]}
            for evidence_filter, estimate in zip(EVIDENCE_FILTERS, panel_estimates(discoveries), strict=True)
        ],
        "discovered_candidates": {
            evidence_filter: members[discoveries.target[:, column]].tolist()
            for column, evidence_filter in enumerate(EVIDENCE_FILTERS)
        },
    }


def aggregate_results(run_root: Path, output: Path) -> None:
    """Combine search results into pooled counts, held-out yields, reference reproducibility and entrapment.

    Parameters
    ----------
    run_root : pathlib.Path
        Analysis directory containing PREPARED.json, ``inputs/COMPLETE.json`` and ``reporting/searches``.
    output : pathlib.Path
        New summary directory.

    Raises
    ------
    ValueError
        If a paired candidate the entrapment estimate counts at the probability cutoff is not
        an AlphaNovo-only peptide of the pooled AN+ peptide report.
    """
    searches = run_root / "reporting" / "searches"
    prepared = json2dict(run_root / "PREPARED.json")
    rows = prepared["searches"]
    output.mkdir(parents=True)
    reinjection = pd.concat(
        [pd.read_parquet(searches / row["name"] / "accepted.parquet") for row in rows if row["fold"] != "pooled"],
        ignore_index=True,
    )
    reinjection.to_parquet(output / "reinjection_observations.parquet", index=False)
    accepted = {
        search: pd.read_parquet(searches / name / "accepted.parquet") for search, name in POOLED_SEARCHES.items()
    }
    folds = json2dict(run_root / "inputs" / "COMPLETE.json")["folds"]
    write_json(
        output / "reinjection_yields.json",
        {
            "per_fold": heldout_yields(reinjection),
            "reference_per_fold": reference_reproducibility(accepted[REFERENCE_ONLY], folds),
        },
    )
    pd.concat(accepted.values(), ignore_index=True).to_parquet(output / "pooled_observations.parquet", index=False)
    reports = {
        search: pd.read_parquet(searches / name / "peptide_report.parquet") for search, name in POOLED_SEARCHES.items()
    }
    write_json(output / "pooled_endpoints.json", pooled_endpoints(accepted, reports))

    controlled = next(row for row in rows if row["name"] == CONTROLLED_SEARCH)
    workflow = Path(OmegaConf.load(Path(controlled["config"])).paths.fragpipe_workflow)
    entrapment = entrapment_estimates(
        pd.read_parquet(searches / CONTROLLED_SEARCH / "entrapment_matches.parquet"),
        json2dict(Path(prepared["controls"])),
        prepared["selection"]["min_length"],
        int(dda_search.workflow_fields(workflow.read_text())["msfragger.digest_max_length"]),
    )
    discovered = set(entrapment.pop("discovered_candidates")["with_accept_probability"])
    missing = discovered - appended_only_peptides(reports["AN+"])
    if missing:
        raise ValueError(
            f"{len(missing)} paired candidates counted by the entrapment estimate are not AlphaNovo-only "
            f"peptides of {CONTROLLED_SEARCH}, e.g. {sorted(missing)[0]}"
        )
    write_json(output / "entrapment.json", entrapment)
    logger.info("Pooled entrapment: {}", entrapment["estimates"])
    logger.info("Completed Figure 5 report aggregation: {}", output)
