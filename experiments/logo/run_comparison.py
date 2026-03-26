"""Run the logo pipeline comparison across models at a given percentile threshold.

Usage
-----
::

    uv run python experiments/logo/run_comparison.py --percentile 90
    uv run python experiments/logo/run_comparison.py --percentile 95
    uv run python experiments/logo/run_comparison.py --percentile 90 --bootstrap 1000
"""

import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from _motif_utils import build_pfm, compute_ic_weighted_means, find_reference_mat, load_reference_pssm
from loguru import logger

app = typer.Typer()

SCRIPTS_DIR = Path(__file__).parent
DATA_DIR = SCRIPTS_DIR / "data"
PYTHON = sys.executable
ALLELES_STR = "HLA-A01:01,HLA-A02:01,HLA-B44:03,HLA-B57:01,HLA-C06:02,HLA-C16:02"
REFERENCE_DIR = DATA_DIR / "reference"

MOD_UNIMOD = re.compile(r"\[UNIMOD:\d+\]")
MOD_MASS = re.compile(r"\[\+[0-9.]+\]|\+[0-9.]+")

ALPHANOVO_PREDICTIONS = "/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/DDA/alphanovo"

MODELS = {
    "10ms": {
        "AlphaNovo": {
            "predictions": f"{ALPHANOVO_PREDICTIONS}/10ms",
            "output": "alphanovo/10ms",
        },
        "InstaNovo": {
            "predictions": "instanovo/10ms",
            "output": "instanovo/10ms",
        },
        "PiPrimeNovo": {
            "predictions": "piprimenovo/10ms",
            "output": "piprimenovo/10ms",
        },
    },
    "3ms": {
        "AlphaNovo": {
            "predictions": f"{ALPHANOVO_PREDICTIONS}/3ms",
            "output": "alphanovo/3ms",
        },
        "InstaNovo": {
            "predictions": "instanovo/3ms",
            "output": "instanovo/3ms",
        },
        "PiPrimeNovo": {
            "predictions": "piprimenovo/3ms",
            "output": "piprimenovo/3ms",
        },
    },
}


def _make_fasta(peptides: set[str], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for i, p in enumerate(sorted(peptides), 1):
            f.write(f">peptide_{i}\n{p}\n")
    return len(peptides)


def _load_and_filter_alphanovo(pred_dir: Path, percentile: int) -> set[str]:
    csvs = sorted(pred_dir.glob("*_predictions.csv"))
    df = pd.concat(
        [pd.read_csv(f, usecols=["score", "peptide_prediction_detokenized_unmodified"]) for f in csvs],
        ignore_index=True,
    )
    threshold = df["score"].quantile(percentile / 100)
    df = df[df["score"] >= threshold]
    logger.info(f"AlphaNovo: threshold={threshold:.4f}, {len(df):,} predictions pass")
    return set(df["peptide_prediction_detokenized_unmodified"].dropna().unique())


def _load_and_filter_instanovo(pred_dir: Path, percentile: int) -> set[str]:
    csvs = sorted(pred_dir.glob("*_instanovo.csv"))
    df = pd.concat(
        [pd.read_csv(f, usecols=["predictions", "log_probs"]) for f in csvs],
        ignore_index=True,
    )
    df["clean_seq"] = df["predictions"].fillna("").apply(lambda x: MOD_UNIMOD.sub("", x))
    df["seq_len"] = df["clean_seq"].str.len()
    df["per_token_prob"] = np.exp(df["log_probs"] / df["seq_len"].clip(lower=1))
    threshold = df["per_token_prob"].quantile(percentile / 100)
    df = df[df["per_token_prob"] >= threshold]
    logger.info(f"InstaNovo: threshold={threshold:.4f}, {len(df):,} predictions pass")
    return set(df["clean_seq"].unique())


def _load_and_filter_piprimenovo(pred_dir: Path, percentile: int) -> set[str]:
    tsvs = sorted(pred_dir.glob("*_piprimenovo.tsv"))
    df = pd.concat(
        [pd.read_csv(f, sep="\t", usecols=["score", "prediction"]) for f in tsvs],
        ignore_index=True,
    )
    threshold = df["score"].quantile(percentile / 100)
    df = df[df["score"] >= threshold]
    logger.info(f"PiPrimeNovo: threshold={threshold:.6f}, {len(df):,} predictions pass")
    return set(df["prediction"].dropna().apply(lambda x: MOD_MASS.sub("", x)).unique())


LOADERS = {
    "AlphaNovo": _load_and_filter_alphanovo,
    "InstaNovo": _load_and_filter_instanovo,
    "PiPrimeNovo": _load_and_filter_piprimenovo,
}


def _run_step(script: str, args: list[str]) -> None:
    cmd = [PYTHON, str(SCRIPTS_DIR / script), *args]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)  # noqa: S603
    if result.returncode != 0:
        logger.error(f"{script} failed:\n{result.stderr}")
        raise SystemExit(result.returncode)


def _run_pipeline(fasta: Path, base: Path) -> None:
    _run_step("01_filter_9mers.py", ["--input", str(fasta), "--output", str(base / "filtered_9mers.tsv")])
    _run_step(
        "02_predict_binding.py",
        [
            "--input",
            str(base / "filtered_9mers.tsv"),
            "--output",
            str(base / "binding_predictions.tsv"),
            "--alleles",
            ALLELES_STR,
        ],
    )
    _run_step(
        "03_plot_logos.py",
        ["--input", str(base / "binding_predictions.tsv"), "--output-dir", str(base / "logos"), "--format", "pdf"],
    )
    _run_step(
        "04_compare_motifs.py",
        [
            "--input",
            str(base / "binding_predictions.tsv"),
            "--reference-dir",
            str(REFERENCE_DIR),
            "--output",
            str(base / "motif_comparison.tsv"),
        ],
    )


def _bootstrap_chunk(
    allele_peptides: dict[str, list[str]],
    ref_pfms: dict[str, np.ndarray],
    n_iterations: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a chunk of bootstrap iterations for multiprocessing."""
    rng = np.random.default_rng(seed)
    spearmans = np.empty(n_iterations)
    jsds = np.empty(n_iterations)
    for i in range(n_iterations):
        allele_s = []
        allele_j = []
        for allele, peps in allele_peptides.items():
            idx = rng.integers(0, len(peps), size=len(peps))
            sampled = [peps[j] for j in idx]
            obs_pfm = build_pfm(sampled)
            s, j = compute_ic_weighted_means(obs_pfm, ref_pfms[allele])
            allele_s.append(s)
            allele_j.append(j)
        spearmans[i] = np.mean(allele_s)
        jsds[i] = np.mean(allele_j)
    return spearmans, jsds


def _bootstrap_binder_ratio_chunk(
    all_9mers: np.ndarray,
    binder_mask: np.ndarray,
    n_iterations: int,
    seed: int,
) -> np.ndarray:
    """Bootstrap the binder/9-mer ratio by resampling 9-mers."""
    rng = np.random.default_rng(seed)
    ratios = np.empty(n_iterations)
    n = len(all_9mers)
    for i in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        ratios[i] = binder_mask[idx].mean()
    return ratios


def _bootstrap_metrics(
    binding_predictions_path: Path,
    n_bootstrap: int,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Bootstrap Spearman(IC) and JSD(IC) by resampling binders per allele.

    Parameters
    ----------
    binding_predictions_path : Path
        Path to the binding predictions TSV.
    n_bootstrap : int
        Number of bootstrap iterations.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict[str, tuple[float, float, float]]
        Keys: ``pearson_ic``, ``jsd_ic``. Values: ``(mean, ci_lo, ci_hi)``.
    """
    bp = pd.read_csv(binding_predictions_path, sep="\t")

    ref_pfms: dict[str, np.ndarray] = {}
    allele_peptides: dict[str, list[str]] = {}
    for allele in sorted(bp["allele"].unique()):
        mat_path = find_reference_mat(allele, REFERENCE_DIR)
        if mat_path is None:
            continue
        peps = bp[bp["allele"] == allele]["peptide"].tolist()
        if len(peps) < 20:
            continue
        ref_pfms[allele] = load_reference_pssm(mat_path)
        allele_peptides[allele] = peps

    if not allele_peptides:
        return {"spearman_ic": (np.nan, np.nan, np.nan), "jsd_ic": (np.nan, np.nan, np.nan)}

    max_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    n_workers = max(1, min(max_cpus, n_bootstrap))
    chunk_size = n_bootstrap // n_workers
    remainder = n_bootstrap % n_workers
    rng = np.random.default_rng(seed)
    child_seeds = rng.integers(0, 2**31, size=n_workers).tolist()

    chunks = []
    for w in range(n_workers):
        size = chunk_size + (1 if w < remainder else 0)
        chunks.append((allele_peptides, ref_pfms, size, child_seeds[w]))

    logger.info(f"  Bootstrapping {n_bootstrap} iterations across {n_workers} workers...")

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_bootstrap_chunk, *c) for c in chunks]
        all_spearmans = []
        all_jsds = []
        for f in futures:
            p, j = f.result()
            all_spearmans.append(p)
            all_jsds.append(j)

    boot_spearmans = np.concatenate(all_spearmans)
    boot_jsds = np.concatenate(all_jsds)
    return {
        "spearman_ic": (
            float(np.mean(boot_spearmans)),
            float(np.percentile(boot_spearmans, 2.5)),
            float(np.percentile(boot_spearmans, 97.5)),
        ),
        "jsd_ic": (
            float(np.mean(boot_jsds)),
            float(np.percentile(boot_jsds, 2.5)),
            float(np.percentile(boot_jsds, 97.5)),
        ),
    }


def _bootstrap_binder_ratio(
    filtered_9mers_path: Path,
    binding_predictions_path: Path,
    n_bootstrap: int,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap the ratio of binders to total 9-mers.

    Parameters
    ----------
    filtered_9mers_path : Path
        Path to the filtered 9-mers TSV.
    binding_predictions_path : Path
        Path to the binding predictions TSV.
    n_bootstrap : int
        Number of bootstrap iterations.
    seed : int
        Random seed.

    Returns
    -------
    tuple[float, float, float]
        ``(mean, ci_lo, ci_hi)`` of the binder ratio.
    """
    all_9mers = pd.read_csv(filtered_9mers_path, sep="\t")["peptide"].to_numpy()
    binders = set(pd.read_csv(binding_predictions_path, sep="\t")["peptide"].unique())
    binder_mask = np.array([p in binders for p in all_9mers])

    max_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    n_workers = max(1, min(max_cpus, n_bootstrap))
    chunk_size = n_bootstrap // n_workers
    remainder = n_bootstrap % n_workers
    rng = np.random.default_rng(seed)
    child_seeds = rng.integers(0, 2**31, size=n_workers).tolist()

    chunks = []
    for w in range(n_workers):
        size = chunk_size + (1 if w < remainder else 0)
        chunks.append((all_9mers, binder_mask, size, child_seeds[w]))

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_bootstrap_binder_ratio_chunk, *c) for c in chunks]
        all_ratios = [f.result() for f in futures]

    boot_ratios = np.concatenate(all_ratios)
    return (
        float(np.mean(boot_ratios)),
        float(np.percentile(boot_ratios, 2.5)),
        float(np.percentile(boot_ratios, 97.5)),
    )


@app.command()
def main(
    percentile: int = typer.Option(95, "--percentile", "-p", help="Percentile threshold (e.g. 90 = top 10%)"),
    bootstrap: int = typer.Option(0, "--bootstrap", "-b", help="Number of bootstrap iterations (0 = disabled)"),
) -> None:
    """Run the logo pipeline comparison at a given percentile threshold."""
    top_pct = 100 - percentile
    logger.info(f"Running comparison at top {top_pct}% (percentile {percentile})")

    results = []
    for dataset, models in MODELS.items():
        for model_name, cfg in models.items():
            logger.info(f"--- {model_name} {dataset} ---")
            pred_dir = Path(cfg["predictions"])
            if not pred_dir.is_absolute():
                pred_dir = DATA_DIR / pred_dir
            base = DATA_DIR / cfg["output"]
            base.mkdir(parents=True, exist_ok=True)

            peptides = LOADERS[model_name](pred_dir, percentile)
            fasta = base / "peptides.fasta" if model_name == "AlphaNovo" else base / "peptides_filtered.fasta"
            n_peps = _make_fasta(peptides, fasta)
            logger.info(f"  {n_peps:,} unique peptides")

            _run_pipeline(fasta, base)

            n_9mers = len(pd.read_csv(base / "filtered_9mers.tsv", sep="\t"))
            bp = pd.read_csv(base / "binding_predictions.tsv", sep="\t")
            mc = pd.read_csv(base / "motif_comparison.tsv", sep="\t")

            n_binders = bp["peptide"].nunique()
            row = {
                "model": model_name,
                "dataset": dataset,
                "n_9mers": n_9mers,
                "n_binders": n_binders,
                "binder_ratio": n_binders / n_9mers if n_9mers > 0 else 0.0,
                "spearman_ic": mc["spearman_ic_weighted"].mean(),
                "jsd_ic": mc["js_ic_weighted"].mean(),
            }

            if bootstrap > 0:
                boot = _bootstrap_metrics(base / "binding_predictions.tsv", bootstrap)
                row["spearman_ci"] = boot["spearman_ic"]
                row["jsd_ci"] = boot["jsd_ic"]
                row["binder_ratio_ci"] = _bootstrap_binder_ratio(
                    base / "filtered_9mers.tsv",
                    base / "binding_predictions.tsv",
                    bootstrap,
                )

            results.append(row)

    print()
    print(f"PERCENTILE-MATCHED COMPARISON (top {top_pct}% of each model)")
    if bootstrap > 0:
        print(f"Bootstrapped 95% CIs ({bootstrap} iterations)")
    print()

    if bootstrap > 0:
        header = (
            f"{'Model':>15s}  {'Dataset':>7s}  {'9-mers':>8s}  {'Binders':>8s}"
            f"  {'Binder Ratio':>22s}  {'Spearman(IC)':>22s}  {'JSD(IC)':>22s}"
        )
        print(header)
        print("-" * 110)
        for r in results:
            s_mean, s_lo, s_hi = r["spearman_ci"]
            j_mean, j_lo, j_hi = r["jsd_ci"]
            b_mean, b_lo, b_hi = r["binder_ratio_ci"]
            print(
                f"{r['model']:>15s}  {r['dataset']:>7s}  {r['n_9mers']:>8,}  {r['n_binders']:>8,}"
                f"  {b_mean:.3f} [{b_lo:.3f}, {b_hi:.3f}]"
                f"  {s_mean:.3f} [{s_lo:.3f}, {s_hi:.3f}]"
                f"  {j_mean:.3f} [{j_lo:.3f}, {j_hi:.3f}]"
            )
    else:
        header = (
            f"{'Model':>15s}  {'Dataset':>7s}  {'9-mers':>8s}  {'Binders':>8s}"
            f"  {'Ratio':>7s}  {'Spearman(IC)':>12s}  {'JSD(IC)':>9s}"
        )
        print(header)
        print("-" * 75)
        for r in results:
            print(
                f"{r['model']:>15s}  {r['dataset']:>7s}  {r['n_9mers']:>8,}  {r['n_binders']:>8,}"
                f"  {r['binder_ratio']:>7.3f}  {r['spearman_ic']:>12.3f}  {r['jsd_ic']:>9.3f}"
            )


if __name__ == "__main__":
    app()
