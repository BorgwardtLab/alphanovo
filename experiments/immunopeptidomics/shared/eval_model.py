"""Fair de-novo eval for any model (AlphaNovo / Casanovo / InstaNovo / InstaNovo+) on labeled HLA-II spectra.

LEFT-joins every labeled GT spectrum to the model's predictions: a spectrum the model skipped (e.g.
Casanovo's min-peaks filter) counts as a miss, not an exclusion, and sorts to the bottom of the coverage
curve. Every model is scored over the same labelled set: pass the shared-run list written by
``deleak.write_shared_rawbases`` as the fourth argument and the denominator is identical across models by
construction rather than by coincidence.
Outputs ``{prefix}_overall.csv`` / ``_per_allele.csv`` / ``_per_length.csv`` / ``_curve.csv`` /
``_per_allele_curve.csv`` atomically, then publishes ``{prefix}_generation.json`` as the completion marker.

    uv run python experiments/immunopeptidomics/shared/eval_model.py <pred_dir> <gt.parquet> <prefix> \\
        [shared_rawbases.txt]
"""

import hashlib
import importlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GENERATION_SCHEMA_VERSION = 1
EVAL_OUTPUT_SUFFIXES = ("overall", "per_allele", "per_length", "curve", "per_allele_curve")

# Resolved the same way as the `eval` sibling below, not as a plain `from experiments...` import:
# a dozen sbatch launchers run this file by path, where the absolute package does not resolve.
_atomic_io = importlib.import_module(f"{__package__}.atomic_io" if __package__ else "atomic_io")
write_csv_atomic = _atomic_io.write_csv_atomic
write_text_atomic = _atomic_io.write_text_atomic

ev = importlib.import_module(f"{__package__}.eval" if __package__ else "eval")


@dataclass(frozen=True)
class _PublishPayload:
    overall: dict[str, object]
    per_allele: pd.DataFrame
    per_length: pd.DataFrame
    scored: pd.DataFrame
    shared_runs: list[str]


def _auc(d: pd.DataFrame) -> float:
    if d.empty:
        return float("nan")
    d = d.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
    cum = d["exact"].to_numpy().cumsum()
    n = np.arange(1, len(d) + 1)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # noqa: NPY201
    return float(trapz(cum / n, n / len(d)))


def summarize(df: pd.DataFrame) -> dict:
    return {
        "n_labeled": len(df),
        "n_predicted": int((df["pep_pred"] != "").sum()),
        "coverage": round((df["pep_pred"] != "").mean(), 4) if len(df) else float("nan"),
        "peptide_exact_recall": round(df["exact"].mean(), 4) if len(df) else float("nan"),
        "aa_recall": round(df["aa_recall"].mean(), 4) if len(df) else float("nan"),
        "prec_coverage_auc": round(_auc(df), 4),
    }


def eval_output_paths(out_prefix: str | Path) -> dict[str, Path]:
    """Return every CSV path belonging to one evaluation generation.

    Parameters
    ----------
    out_prefix : str or Path
        Prefix shared by the five evaluation outputs.

    Returns
    -------
    dict[str, Path]
        Output suffix to final CSV path.
    """
    return {suffix: Path(f"{out_prefix}_{suffix}.csv") for suffix in EVAL_OUTPUT_SUFFIXES}


def generation_marker_path(out_prefix: str | Path) -> Path:
    """Return the completion-marker path for one evaluation generation.

    Parameters
    ----------
    out_prefix : str or Path
        Prefix shared by the evaluation outputs.

    Returns
    -------
    Path
        Schema-versioned generation marker path.
    """
    return Path(f"{out_prefix}_generation.json")


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of one materialized file.

    Parameters
    ----------
    path : str or Path
        File to hash.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.
    """
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def shared_runs_sha256(runs: Sequence[str]) -> str:
    """Hash the canonical newline-delimited representation of a sorted run list.

    Parameters
    ----------
    runs : Sequence[str]
        Exact sorted shared-run list.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.

    Raises
    ------
    ValueError
        If ``runs`` is not sorted or contains duplicates.
    """
    if list(runs) != sorted(runs):
        raise ValueError("shared runs must be sorted before hashing")
    if len(runs) != len(set(runs)):
        raise ValueError("shared runs must not contain duplicates")
    payload = "".join(f"{run}\n" for run in runs).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_generation_marker(out_prefix: str | Path, shared_runs: list[str]) -> None:
    """Publish the sole completion marker after every output is materialized."""
    outputs = {
        suffix: {"path": path.name, "sha256": sha256_file(path)}
        for suffix, path in eval_output_paths(out_prefix).items()
    }
    marker = {
        "schema_version": GENERATION_SCHEMA_VERSION,
        "outputs": outputs,
        "shared_runs": shared_runs,
        "shared_runs_sha256": shared_runs_sha256(shared_runs),
    }
    write_text_atomic(
        json.dumps(marker, indent=2, sort_keys=True) + "\n",
        generation_marker_path(out_prefix),
    )


def _publish_outputs(out_prefix: str | Path, payload: _PublishPayload) -> None:
    """Atomically publish every CSV, then the marker that authenticates the complete generation."""
    output_paths = eval_output_paths(out_prefix)
    write_csv_atomic(pd.DataFrame([payload.overall]), output_paths["overall"], sep=",")
    write_csv_atomic(payload.per_allele, output_paths["per_allele"], sep=",")
    write_csv_atomic(payload.per_length, output_paths["per_length"], sep=",")
    _dump_curve(payload.scored, output_paths["curve"])
    _dump_per_allele_curve(payload.scored, output_paths["per_allele_curve"])
    _write_generation_marker(out_prefix, payload.shared_runs)


def evaluate_model(pred_dir: str, gt_parquet: str, out_prefix: str, rawbase_file: str | None = None) -> pd.DataFrame:
    generation_marker_path(out_prefix).unlink(missing_ok=True)
    gt = pd.read_parquet(gt_parquet)
    gt["pep_gt"] = gt["peptide_unmod"].map(ev.il)
    # multi-allelic GT (PXD006939) has no per-run `allele`; group by `sample` instead.
    if "allele" not in gt.columns:
        gt["allele"] = gt["sample"].astype(str) if "sample" in gt.columns else "all"
    if "nAA" not in gt.columns:
        gt["nAA"] = gt["pep_gt"].str.len()
    lab = gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "pep_gt", "allele", "nAA"]]

    preds = ev.load_predictions(pred_dir)
    pep_col = next(c for c in preds.columns if "detokenized_unmodified" in c)
    preds = preds.rename(columns={"spec_idx": "scan"})
    preds["pep_pred"] = preds[pep_col].map(ev.il)
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    preds = preds.drop_duplicates(["rawbase", "scan"])

    # Restrict the denominator to runs that were actually processed. `rawbase_file` holds the runs EVERY
    # compared model predicted on, so the head-to-head shares one denominator by construction. Without it
    # the fallback is this model's own runs, which only coincides across models when they were all run on
    # the same input set -- and they were not: AlphaNovo ran on the raw files directly (51 PXD006939-I
    # runs) while the external models ran on the labelled-spectrum MGFs (31), and Modanovo covers 164 of
    # CAPTAn's 199. Comparing those denominators would credit coverage as accuracy.
    if rawbase_file:
        keep = {line.strip() for line in Path(rawbase_file).read_text().splitlines() if line.strip()}
        missing = keep - set(preds["rawbase"])
        if missing:
            raise ValueError(f"{pred_dir} lacks predictions for {len(missing)} shared runs, e.g. {sorted(missing)[:3]}")
    else:
        keep = set(preds["rawbase"])
    lab = lab[lab["rawbase"].isin(keep)]
    preds = preds[preds["rawbase"].isin(keep)]

    # Search recovery uses exactly the labelled spectrum keys in the shared run denominator. Some
    # AlphaNovo directories contain predictions for every MS2 scan in a raw file while competitor MGFs
    # contain only search-labelled scans; admitting those extra scans would make recovery incomparable.
    evaluated_preds = preds.merge(lab[["rawbase", "scan"]], on=["rawbase", "scan"], how="inner")
    gt_pepset = set(lab["pep_gt"])
    pred_pepset = set(evaluated_preds.loc[evaluated_preds["pep_pred"].str.len() > 0, "pep_pred"])
    recovery = len(pred_pepset & gt_pepset) / max(1, len(gt_pepset))
    m = lab.merge(preds[["rawbase", "scan", "pep_pred", "score"]], on=["rawbase", "scan"], how="left")
    m["pep_pred"] = m["pep_pred"].fillna("")
    m["exact"] = m["pep_pred"] == m["pep_gt"]
    m["aa_recall"] = [ev.aa_recall(p, g) for p, g in zip(m["pep_pred"], m["pep_gt"], strict=False)]

    overall = summarize(m)
    overall.update(
        {
            "denovo_search_recovery": round(recovery, 4),
            "novel_peptides": len(pred_pepset - gt_pepset),
            "gt_peptides": len(gt_pepset),
        }
    )
    per_allele = m.groupby("allele").apply(lambda d: pd.Series(summarize(d)), include_groups=False).reset_index()
    m["len_bin"] = pd.cut(
        m["nAA"], [0, 12, 15, 18, 21, 25, 100], labels=["<=12", "13-15", "16-18", "19-21", "22-25", ">25"]
    )
    per_len = (
        m.groupby("len_bin", observed=True).apply(lambda d: pd.Series(summarize(d)), include_groups=False).reset_index()
    )

    payload = _PublishPayload(
        overall=overall,
        per_allele=per_allele,
        per_length=per_len,
        scored=m,
        shared_runs=sorted(keep),
    )
    _publish_outputs(out_prefix, payload)
    print("OVERALL:", overall)
    print("\nPER LENGTH:\n", per_len.to_string(index=False))
    return m


def _dump_curve(m: pd.DataFrame, path: str | Path, n_points: int = 500) -> None:
    """Write cumulative peptide/AA recall vs coverage, including a schema-valid empty curve."""
    d = m.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
    n = len(d)
    if n:
        idx = np.linspace(0, n - 1, min(n, n_points)).astype(int)
        frame = pd.DataFrame(
            {
                "coverage": (np.arange(1, n + 1) / n)[idx],
                "pep_recall": (d["exact"].to_numpy().cumsum() / n)[idx],
                "aa_recall": (d["aa_recall"].to_numpy().cumsum() / n)[idx],
            }
        )
    else:
        frame = pd.DataFrame(columns=["coverage", "pep_recall", "aa_recall"])
    write_csv_atomic(frame, path, sep=",")


def _dump_per_allele_curve(m: pd.DataFrame, path: str | Path, n_points: int = 200) -> None:
    """Write the coverage sweep per allele, including a schema-valid empty curve.

    Written here rather than by a separate re-eval job because the per-spectrum scored table is not
    cached: recovering it later means re-reading every prediction file for no other gain.
    """
    blocks = []
    for allele, group in m.groupby("allele"):
        d = group.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
        n = len(d)
        if not n:
            continue
        idx = np.linspace(0, n - 1, min(n, n_points)).astype(int)
        blocks.append(
            pd.DataFrame(
                {
                    "allele": allele,
                    "coverage": (np.arange(1, n + 1) / n)[idx],
                    "pep_recall": (d["exact"].to_numpy().cumsum() / n)[idx],
                    "aa_recall": (d["aa_recall"].to_numpy().cumsum() / n)[idx],
                }
            )
        )
    if blocks:
        frame = pd.concat(blocks, ignore_index=True)
    else:
        frame = pd.DataFrame(columns=["allele", "coverage", "pep_recall", "aa_recall"])
    write_csv_atomic(frame, path, sep=",")


if __name__ == "__main__":
    evaluate_model(*sys.argv[1:5])
