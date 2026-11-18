"""Count accepted peptide-spectrum matches and unique peptides from database searches.

Inputs are the FragPipe reports of each search. Reported Probability >= 0.99
selects target peptide-spectrum matches before aggregation. A match is credited
to AlphaNovo when every target protein it maps to is an appended AlphaNovo entry;
any reference protein credits the reference instead.

Peptides MSFragger digests from appended entries keep this protein-mapping
credit; they are not screened against the references again. Each spectrum counts
once: when one scan is accepted at several charges, the row with the highest
reported Probability is kept. Held-out searches also require the match's peptide
in the peptide report and its peptide, modified form and charge in the ion report.

Outputs include accepted matches, their reference/AlphaNovo assignments and
unique peptides. A unique peptide is a distinct sequence after I/L normalization;
it counts as reference in a search when any of its rows there is credited to the
reference. Search-level confidence estimates do not establish an error rate for
an AlphaNovo-only subset."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.constants.search import ACCEPT_PROBABILITY
from alphanovo.entrapment.accepted_psms import appended_only, target_proteins
from alphanovo.utils import peptides
from alphanovo.utils.io import json2dict
from experiments.metaproteomics_explorations.metaproteome_inputs import write_json

SOURCE_FLAGS = ("reference_assignment", "appended_assignment")
POOLED_SEARCHES = {"AN\N{MINUS SIGN}": "pooled_standard", "AN+": "pooled_augmented"}
PSM_COLUMNS = {
    "Spectrum": "spectrum",
    "Peptide": "sequence",
    "Modified Peptide": "modified_form",
    "Charge": "charge",
    "Probability": "probability",
    "Assigned Modifications": "assigned_modifications",
    "Calculated Peptide Mass": "calculated_mass",
    "Calibrated Observed Mass": "observed_mass",
    "Observed M/Z": "precursor_mz",
    "Retention": "retention",
}


def _read_report(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read FragPipe report columns, keeping rows with a target protein and listing those proteins."""
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=[*columns, "Protein", "Mapped Proteins"],
        keep_default_na=False,
        float_precision="round_trip",
    )
    frame["targets"] = [
        target_proteins({"Protein": protein, "Mapped Proteins": mapped})
        for protein, mapped in zip(frame["Protein"], frame["Mapped Proteins"], strict=True)
    ]
    return frame.loc[frame["targets"].map(bool)]


def _credit(targets: pd.Series) -> dict[str, pd.Series]:
    appended = targets.map(appended_only).astype(bool)
    return {"reference_assignment": ~appended, "appended_assignment": appended, "protein_ids": targets.map(json.dumps)}


def _search_labels(name: str) -> dict[str, str]:
    """Name the fold, condition and search of one Figure 5 search."""
    if name.startswith("pooled_"):
        return {"fold": "pooled", "condition": name, "search": name.removeprefix("pooled_")}
    if name.startswith("all12_"):
        return {"fold": name[-1], "condition": "all_injection_discovery", "search": "augmented"}
    _, fold, search = name.split("_")
    return {"fold": fold, "condition": "baseline" if search == "standard" else "heldout_augmented", "search": search}


def _with_modified(sequence: pd.Series, modified: pd.Series) -> pd.Series:
    return modified.where(modified != "", sequence)


def prepare_search(run_root: Path, search_name: str, output: Path) -> None:
    """Read one database search and write its accepted matches and peptide report.

    Parameters
    ----------
    run_root : pathlib.Path
        Analysis directory containing PREPARED.json and the search outputs.
    search_name : str
        Search name listed in PREPARED.json.
    output : pathlib.Path
        Directory receiving ``accepted.parquet`` and ``peptide_report.parquet``.
    """
    row = next(row for row in json2dict(run_root / "PREPARED.json")["searches"] if row["name"] == search_name)
    reports = Path(OmegaConf.load(Path(row["config"])).paths.output_dir)
    psm_path, ion_path, peptide_path = (next(reports.rglob(f"{label}.tsv")) for label in ("psm", "ion", "peptide"))
    psms = _read_report(psm_path, list(PSM_COLUMNS)).rename(columns=PSM_COLUMNS)
    psms = psms.loc[psms["probability"] >= ACCEPT_PROBABILITY]
    report = _read_report(peptide_path, ["Peptide"])
    report = report.loc[report["Peptide"].isin(set(psms["sequence"]))]
    if not search_name.startswith("pooled_"):
        ions = _read_report(ion_path, ["Peptide Sequence", "Modified Sequence", "Charge"])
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
    spectrum = psms["spectrum"].str.rsplit(".", n=3)
    psms = psms.assign(run=spectrum.str[0], scan=spectrum.str[1].astype("int64"))
    best = psms.sort_values("probability", ascending=False, kind="stable").drop_duplicates(["run", "scan"])
    best = best.sort_index()
    output.mkdir(parents=True)
    report = report.loc[report["Peptide"].isin(set(best["sequence"]))]
    pd.DataFrame(
        {
            "sequence": report["Peptide"],
            "normalized_sequence": report["Peptide"].map(peptides.normalize_peptide_sequence),
            **_credit(report["targets"]),
        }
    ).to_parquet(output / "peptide_report.parquet", index=False)
    accepted = pd.DataFrame(
        {
            "observation_id": search_name + ":" + best["run"] + ":" + best["scan"].astype(str),
            "search_name": search_name,
            **_search_labels(search_name),
            **{
                column: best[column]
                for column in (
                    "run",
                    "scan",
                    "charge",
                    "spectrum",
                    "sequence",
                    "assigned_modifications",
                    "calculated_mass",
                    "observed_mass",
                    "precursor_mz",
                    "retention",
                )
            },
            "normalized_sequence": best["sequence"].map(peptides.normalize_peptide_sequence),
            **_credit(best["targets"]),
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


def aggregate_results(run_root: Path, output: Path) -> None:
    """Combine search results into pooled counts and held-out recovery inputs.

    Parameters
    ----------
    run_root : pathlib.Path
        Analysis directory containing PREPARED.json and ``reporting/searches``.
    output : pathlib.Path
        New summary directory.
    """
    searches = run_root / "reporting" / "searches"
    names = [row["name"] for row in json2dict(run_root / "PREPARED.json")["searches"]]
    output.mkdir(parents=True)
    reinjection = pd.concat(
        [pd.read_parquet(searches / name / "accepted.parquet") for name in names if not name.startswith("pooled_")],
        ignore_index=True,
    )
    reinjection.to_parquet(output / "reinjection_observations.parquet", index=False)
    write_json(output / "reinjection_yields.json", {"per_fold": heldout_yields(reinjection)})
    accepted = {
        search: pd.read_parquet(searches / name / "accepted.parquet") for search, name in POOLED_SEARCHES.items()
    }
    pd.concat(accepted.values(), ignore_index=True).to_parquet(output / "pooled_observations.parquet", index=False)
    reports = {
        search: pd.read_parquet(searches / name / "peptide_report.parquet") for search, name in POOLED_SEARCHES.items()
    }
    write_json(output / "pooled_endpoints.json", pooled_endpoints(accepted, reports))
    logger.info("Completed Figure 5 report aggregation: {}", output)
