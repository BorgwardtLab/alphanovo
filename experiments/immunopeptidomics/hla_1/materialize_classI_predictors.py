"""Materialize class-I NetMHCpan %Rank_EL per de novo model for PXD006939 HLA-I (predictor robustness).

Step 1 of the class-I robustness check: for each sample, score its GT peptides and each model's de novo
peptides against the sample's own A/B/C genotype with NetMHCpan-4.2 (best %Rank_EL over the 6 alleles) and
persist per peptide. Step 2 (``add_mhcflurry_ranks.py``, isolated env) adds an independent predictor.

Parallel by construction: one array task per sample, and within a task NetMHCpan chunks run concurrently
across cores. ``merge`` concatenates the per-sample parquets.

    uv run python -m experiments.immunopeptidomics.hla_1.materialize_classI_predictors build \\
        --sample '3849-BR' --out-dir $IMMUNO/pxd6939_hla1_bench/classI_pred --jobs 16
    uv run python -m experiments.immunopeptidomics.hla_1.materialize_classI_predictors merge \\
        --in-dir $IMMUNO/pxd6939_hla1_bench/classI_pred --out $IMMUNO/pxd6939_hla1_bench/classI_predictors.parquet
"""

import concurrent.futures
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
import eval as ev

from experiments.immunopeptidomics.shared.binder_by_allele import NMI

app = typer.Typer(add_completion=False, help=__doc__)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_hla1_bench"
GT_PARQUET = f"{BENCH}/pxd6939_hla1_gt.parquet"
MIN_LEN, MAX_LEN = 8, 11

MODEL_PRED_DIRS = {
    "alphanovo": f"{BENCH}/predictions",
    "casanovo": f"{BENCH}/predictions_casanovo",
    "instanovoplus": f"{BENCH}/predictions_instanovoplus",
    "modanovo": f"{BENCH}/predictions_modanovo",
    "primenovo": f"{BENCH}/predictions_primenovo",
    "rnova": f"{BENCH}/predictions/rnova",
}


def _sample_alleles(gt: pd.DataFrame) -> dict[str, list[str]]:
    return {s: str(g["hla"].iloc[0]).split(";") for s, g in gt.groupby("sample")}


def _score_chunk(peptides: list[str], nm_alleles: list[str]) -> pd.DataFrame:
    """NetMHCpan best %Rank_EL over the alleles for a chunk; returns columns peptide, np_rank."""
    with tempfile.TemporaryDirectory() as td:
        inp, xls = f"{td}/in.txt", f"{td}/out.xls"
        Path(inp).write_text("\n".join(peptides) + "\n", encoding="utf-8")
        subprocess.run(  # noqa: S603
            [NMI, "-p", inp, "-a", ",".join(nm_alleles), "-xls", "-xlsfile", xls],
            capture_output=True,
            text=True,
            check=False,
        )
        if not os.path.exists(xls):
            return pd.DataFrame(columns=["peptide", "np_rank"])
        d = pd.read_csv(xls, sep="\t", skiprows=1)
    rank_cols = [c for c in d.columns if c == "Rank" or c.startswith("Rank.")]
    best = d[rank_cols].apply(pd.to_numeric, errors="coerce").min(axis=1)
    return pd.DataFrame({"peptide": d["Peptide"].astype(str), "np_rank": best.to_numpy()})


def best_rank_parallel(peptides: list[str], alleles: list[str], jobs: int, chunk_size: int) -> dict[str, float]:
    """NetMHCpan best %Rank_EL per peptide over the given alleles, chunks scored concurrently across cores."""
    nm_alleles = ["HLA-" + a.replace("*", "") for a in alleles]
    chunks = [peptides[i : i + chunk_size] for i in range(0, len(peptides), chunk_size)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        parts = list(ex.map(lambda c: _score_chunk(c, nm_alleles), chunks))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["peptide", "np_rank"])
    return dict(zip(out["peptide"], out["np_rank"], strict=False))


def _model_peptides(pred_dir: str, scan_to_sample: dict[tuple[str, int], str], sample: str) -> set[str]:
    preds = ev.load_predictions(pred_dir)
    pep_col = next(c for c in preds.columns if "detokenized_unmodified" in c)
    preds = preds.rename(columns={"spec_idx": "scan"})
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    preds = preds.drop_duplicates(["rawbase", "scan"])
    out: set[str] = set()
    for rb, sc, pep in zip(preds["rawbase"], preds["scan"], preds[pep_col], strict=False):
        if scan_to_sample.get((rb, int(sc))) != sample or not isinstance(pep, str):
            continue
        pep_il = ev.il(pep)
        if MIN_LEN <= len(pep_il) <= MAX_LEN:
            out.add(pep_il)
    return out


@app.command()
def build(
    sample: str = typer.Option(..., help="Sample id, e.g. '3849-BR'."),
    out_dir: Path = typer.Option(..., help="Directory for the per-sample parquet."),
    gt_parquet: str = typer.Option(GT_PARQUET, help="PXD006939 HLA-I GT parquet."),
    jobs: int = typer.Option(16, help="Parallel NetMHCpan workers."),
    chunk_size: int = typer.Option(5000, help="Peptides per NetMHCpan call."),
) -> None:
    """Score one sample's GT + de novo peptides with NetMHCpan best-rank; write its parquet."""
    gt = pd.read_parquet(gt_parquet)
    alleles = _sample_alleles(gt)[sample]
    scan_to_sample = {
        (r.rawbase, int(r.scan)): r.sample
        for r in gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "sample"]].itertuples()
    }
    gsub = gt[gt["sample"] == sample]
    sets = {"GT": {p for p in gsub["peptide_unmod"].dropna().astype(str) if MIN_LEN <= len(p) <= MAX_LEN}}
    for model, pred_dir in MODEL_PRED_DIRS.items():
        sets[model] = _model_peptides(pred_dir, scan_to_sample, sample)

    all_peps = sorted({p for peps in sets.values() for p in peps})
    logger.info(f"{sample}: {len(all_peps):,} unique peptides x {len(alleles)} alleles ({jobs} workers)")
    best = best_rank_parallel(all_peps, alleles, jobs, chunk_size)

    frames = []
    for set_name, peps in sets.items():
        if not peps:
            continue
        sub = pd.DataFrame({"peptide": sorted(peps)})
        sub["np_rank"] = sub["peptide"].map(best)
        sub["sample"] = sample
        sub["set"] = set_name
        sub["length"] = sub["peptide"].str.len()
        frames.append(sub)

    out = pd.concat(frames, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"classI_{sample}.parquet"
    out.to_parquet(out_path, index=False)
    logger.info(f"{sample}: wrote {len(out):,} rows -> {out_path}")


@app.command()
def merge(
    in_dir: Path = typer.Option(..., help="Directory of per-sample parquets."),
    out: str = typer.Option(f"{BENCH}/classI_predictors.parquet", help="Combined output parquet."),
) -> None:
    """Concatenate the per-sample parquets into one table."""
    parts = sorted(in_dir.glob("classI_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no per-sample parquets in {in_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_parquet(out, index=False)
    logger.info(f"merged {len(parts)} samples, {len(df):,} rows -> {out}")


if __name__ == "__main__":
    app()
