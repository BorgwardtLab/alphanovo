"""Run the logo pipeline comparison across models at a given percentile threshold.

Usage
-----
::

    uv run python experiments/logo/run_comparison.py --percentile 90
    uv run python experiments/logo/run_comparison.py --percentile 95
    uv run python experiments/logo/run_comparison.py --percentile 90 --bootstrap 1000
"""

import glob
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr

app = typer.Typer()

SCRIPTS_DIR = Path(__file__).parent
DATA_DIR = SCRIPTS_DIR / "data"
PYTHON = sys.executable
ALLELES_STR = "HLA-A01:01,HLA-A02:01,HLA-B44:03,HLA-B57:01,HLA-C06:02,HLA-C16:02"
ALLELES = ALLELES_STR.split(",")
REFERENCE_DIR = DATA_DIR / "reference"
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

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


def make_fasta(peptides: set[str], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for i, p in enumerate(sorted(peptides), 1):
            f.write(f">peptide_{i}\n{p}\n")
    return len(peptides)


def load_and_filter_alphanovo(pred_dir: str, percentile: int) -> set[str]:
    csvs = sorted(glob.glob(f"{pred_dir}/*_predictions.csv"))
    df = pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True)
    threshold = df["score"].quantile(percentile / 100)
    df = df[df["score"] >= threshold]
    logger.info(f"AlphaNovo: threshold={threshold:+.4f}, {len(df):,} predictions pass")
    return set(df["peptide_prediction_detokenized_unmodified"].dropna().unique())


def load_and_filter_instanovo(pred_dir: str, percentile: int) -> set[str]:
    csvs = sorted(glob.glob(f"{pred_dir}/20*_instanovo.csv"))
    df = pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True)
    df["clean_seq"] = df["predictions"].fillna("").apply(lambda x: MOD_UNIMOD.sub("", x))
    df["seq_len"] = df["clean_seq"].str.len()
    df["per_token_prob"] = np.exp(df["log_probs"] / df["seq_len"].clip(lower=1))
    threshold = df["per_token_prob"].quantile(percentile / 100)
    df = df[df["per_token_prob"] >= threshold]
    logger.info(f"InstaNovo: threshold={threshold:.4f}, {len(df):,} predictions pass")
    return set(df["clean_seq"].unique())


def load_and_filter_piprimenovo(pred_dir: str, percentile: int) -> set[str]:
    tsvs = sorted(glob.glob(f"{pred_dir}/20*_piprimenovo.tsv"))
    df = pd.concat([pd.read_csv(f, sep="\t") for f in tsvs], ignore_index=True)
    threshold = df["score"].quantile(percentile / 100)
    df = df[df["score"] >= threshold]
    logger.info(f"PiPrimeNovo: threshold={threshold:.6f}, {len(df):,} predictions pass")
    return set(df["prediction"].dropna().apply(lambda x: MOD_MASS.sub("", x)).unique())


LOADERS = {
    "AlphaNovo": load_and_filter_alphanovo,
    "InstaNovo": load_and_filter_instanovo,
    "PiPrimeNovo": load_and_filter_piprimenovo,
}


def run_step(script: str, args: list[str]) -> None:
    cmd = [PYTHON, str(SCRIPTS_DIR / script), *args]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)  # noqa: S603
    if result.returncode != 0:
        logger.error(f"{script} failed:\n{result.stderr}")
        raise SystemExit(result.returncode)


def run_pipeline(fasta: Path, base: Path) -> None:
    run_step("01_filter_9mers.py", ["--input", str(fasta), "--output", str(base / "filtered_9mers.tsv")])
    run_step(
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
    run_step(
        "03_plot_logos.py",
        ["--input", str(base / "binding_predictions.tsv"), "--output-dir", str(base / "logos"), "--format", "pdf"],
    )
    run_step(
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


def find_reference_mat(allele: str) -> Path | None:
    sanitized = allele.replace(":", "").replace("*", "")
    mat_path = REFERENCE_DIR / f"{sanitized}.mat"
    if mat_path.exists():
        return mat_path
    sanitized_alt = re.sub(r"HLA-([A-C])(\d)", r"HLA-\g<1>0\2", sanitized)
    mat_path_alt = REFERENCE_DIR / f"{sanitized_alt}.mat"
    return mat_path_alt if mat_path_alt.exists() else None


def load_reference_pssm(mat_path: Path) -> pd.DataFrame:
    header_cols = None
    rows = []
    with open(mat_path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "Last")):
                continue
            parts = stripped.split()
            if all(len(p) == 1 and p.isalpha() for p in parts):
                header_cols = parts
                continue
            scores = [float(x) for x in parts[2:]]
            rows.append(scores)
    if header_cols is None:
        header_cols = AMINO_ACIDS
    pssm = np.array(rows)
    probs = np.exp(pssm)
    probs = probs / probs.sum(axis=1, keepdims=True)
    pfm = pd.DataFrame(probs, columns=header_cols)
    for aa in AMINO_ACIDS:
        if aa not in pfm.columns:
            pfm[aa] = 0.0
    pfm = pfm[AMINO_ACIDS]
    pfm["I"] = pfm["I"] + pfm["L"]
    pfm["L"] = 0.0
    return pfm


def build_pfm(peptides: list[str]) -> np.ndarray:
    aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
    length = len(peptides[0])
    counts = np.zeros((length, len(AMINO_ACIDS)))
    for pep in peptides:
        for pos, aa in enumerate(pep):
            if aa in aa_to_idx:
                counts[pos, aa_to_idx[aa]] += 1
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return counts / row_sums


def compute_ic_weighted_metrics(obs_pfm: np.ndarray, ref_pfm: np.ndarray) -> tuple[float, float]:
    n_positions = min(len(obs_pfm), len(ref_pfm))
    pearson_vals = []
    js_vals = []
    ic_weights = []
    for pos in range(n_positions):
        obs_row = np.clip(obs_pfm[pos], 1e-10, None)
        ref_row = np.clip(ref_pfm[pos], 1e-10, None)
        obs_row = obs_row / obs_row.sum()
        ref_row = ref_row / ref_row.sum()
        r, _ = pearsonr(obs_row, ref_row)
        js = jensenshannon(obs_row, ref_row)
        ic = float(np.log2(len(AMINO_ACIDS)) + np.sum(ref_row * np.log2(ref_row)))
        pearson_vals.append(r)
        js_vals.append(js)
        ic_weights.append(ic)
    ic_arr = np.array(ic_weights)
    if ic_arr.sum() > 0:
        w = ic_arr / ic_arr.sum()
        return float(np.sum(w * np.array(pearson_vals))), float(np.sum(w * np.array(js_vals)))
    return float(np.mean(pearson_vals)), float(np.mean(js_vals))


def _bootstrap_chunk(
    allele_peptides: dict[str, list[str]],
    ref_pfms: dict[str, np.ndarray],
    n_iterations: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a chunk of bootstrap iterations. Designed for multiprocessing."""
    rng = np.random.default_rng(seed)
    pearsons = np.empty(n_iterations)
    jsds = np.empty(n_iterations)
    for i in range(n_iterations):
        allele_p = []
        allele_j = []
        for allele, peps in allele_peptides.items():
            idx = rng.integers(0, len(peps), size=len(peps))
            sampled = [peps[j] for j in idx]
            obs_pfm = build_pfm(sampled)
            p, j = compute_ic_weighted_metrics(obs_pfm, ref_pfms[allele])
            allele_p.append(p)
            allele_j.append(j)
        pearsons[i] = np.mean(allele_p)
        jsds[i] = np.mean(allele_j)
    return pearsons, jsds


def bootstrap_metrics(
    binding_predictions_path: Path,
    n_bootstrap: int,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Bootstrap Pearson(IC) and JSD(IC) by resampling binders per allele.

    Uses all available CPUs to parallelize bootstrap iterations.

    Returns
    -------
    dict
        Keys: ``pearson_ic``, ``jsd_ic``. Values: ``(mean, ci_lo, ci_hi)``.
    """
    bp = pd.read_csv(binding_predictions_path, sep="\t")
    allele_col = "allele" if "allele" in bp.columns else "best_allele"

    ref_pfms: dict[str, np.ndarray] = {}
    allele_peptides: dict[str, list[str]] = {}
    for allele in sorted(bp[allele_col].unique()):
        mat_path = find_reference_mat(allele)
        if mat_path is None:
            continue
        peps = bp[bp[allele_col] == allele]["peptide"].tolist()
        if len(peps) < 20:
            continue
        ref_pfms[allele] = load_reference_pssm(mat_path).to_numpy()
        allele_peptides[allele] = peps

    if not allele_peptides:
        return {"pearson_ic": (np.nan, np.nan, np.nan), "jsd_ic": (np.nan, np.nan, np.nan)}

    n_workers = min(os.cpu_count() or 1, n_bootstrap)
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
        all_pearsons = []
        all_jsds = []
        for f in futures:
            p, j = f.result()
            all_pearsons.append(p)
            all_jsds.append(j)

    boot_pearsons = np.concatenate(all_pearsons)
    boot_jsds = np.concatenate(all_jsds)
    return {
        "pearson_ic": (
            float(np.mean(boot_pearsons)),
            float(np.percentile(boot_pearsons, 2.5)),
            float(np.percentile(boot_pearsons, 97.5)),
        ),
        "jsd_ic": (
            float(np.mean(boot_jsds)),
            float(np.percentile(boot_jsds, 2.5)),
            float(np.percentile(boot_jsds, 97.5)),
        ),
    }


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
            pred_dir = cfg["predictions"]
            if not pred_dir.startswith("/"):
                pred_dir = str(DATA_DIR / pred_dir)
            base = DATA_DIR / cfg["output"]
            base.mkdir(parents=True, exist_ok=True)

            peptides = LOADERS[model_name](pred_dir, percentile)
            fasta = base / "peptides.fasta" if model_name == "AlphaNovo" else base / "peptides_filtered.fasta"
            n_peps = make_fasta(peptides, fasta)
            logger.info(f"  {n_peps:,} unique peptides")

            run_pipeline(fasta, base)

            with open(base / "filtered_9mers.tsv") as f:
                n_9mers = sum(1 for _ in f) - 1
            bp = pd.read_csv(base / "binding_predictions.tsv", sep="\t")
            mc = pd.read_csv(base / "motif_comparison.tsv", sep="\t")

            row = {
                "model": model_name,
                "dataset": dataset,
                "n_9mers": n_9mers,
                "n_binders": bp["peptide"].nunique(),
                "pearson_ic": mc["pearson_ic_weighted"].mean(),
                "jsd_ic": mc["js_ic_weighted"].mean(),
            }

            if bootstrap > 0:
                boot = bootstrap_metrics(base / "binding_predictions.tsv", bootstrap)
                row["pearson_ci"] = boot["pearson_ic"]
                row["jsd_ci"] = boot["jsd_ic"]

            results.append(row)

    print()
    print(f"PERCENTILE-MATCHED COMPARISON (top {top_pct}% of each model)")
    if bootstrap > 0:
        print(f"Bootstrapped 95% CIs ({bootstrap} iterations)")
    print()

    if bootstrap > 0:
        header = (
            f"{'Model':>15s}  {'Dataset':>7s}  {'9-mers':>8s}  {'Binders':>8s}  {'Pearson(IC)':>22s}  {'JSD(IC)':>22s}"
        )
        print(header)
        print("-" * 90)
        for r in results:
            p_mean, p_lo, p_hi = r["pearson_ci"]
            j_mean, j_lo, j_hi = r["jsd_ci"]
            print(
                f"{r['model']:>15s}  {r['dataset']:>7s}  {r['n_9mers']:>8,}  {r['n_binders']:>8,}"
                f"  {p_mean:.3f} [{p_lo:.3f}, {p_hi:.3f}]"
                f"  {j_mean:.3f} [{j_lo:.3f}, {j_hi:.3f}]"
            )
    else:
        header = (
            f"{'Model':>15s}  {'Dataset':>7s}  {'9-mers':>8s}  {'Binders':>8s}  {'Pearson(IC)':>11s}  {'JSD(IC)':>9s}"
        )
        print(header)
        print("-" * 65)
        for r in results:
            print(
                f"{r['model']:>15s}  {r['dataset']:>7s}  {r['n_9mers']:>8,}  {r['n_binders']:>8,}  {r['pearson_ic']:>11.3f}  {r['jsd_ic']:>9.3f}"
            )


if __name__ == "__main__":
    app()
