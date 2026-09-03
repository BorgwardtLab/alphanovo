"""A375 HLA-I predictor-robustness: score every de novo model's peptides with many binding predictors.

Tests whether the per-model ranking (AlphaNovo vs baselines) is robust to the choice of binding predictor,
on the A375 3ms benchmark. A375 is a single cell line with a fixed 6-allele genotype, so we model each de
novo model as its own single-"sample" genotype (sample id = model name, same 6 alleles). This lets the
existing per-sample PXD006939 predictor scripts (``add_netmhcpan_ba``, ``add_mixmhcpred``, ``add_bigmhc``,
``add_mhcnuggets``, ``add_mhcflurry_ranks``, ``add_peptdeep_hla``) run unchanged with ``--base``/``--gt``
pointed here. Each predictor keeps the best score over the 6 alleles per peptide; the robustness metric is
the fraction of a model's de novo peptides each predictor calls a binder.

    uv run python -m experiments.immunopeptidomics.hla_1.a375_predictors base
    uv run python -m experiments.immunopeptidomics.hla_1.a375_predictors el --model alphanovo --out-dir $B/np_el
    uv run python -m experiments.immunopeptidomics.hla_1.a375_predictors assemble
    uv run python -m experiments.immunopeptidomics.hla_1.a375_predictors fractions
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.binder_by_allele import CLASS_I_RANK, nmi_rank_matrix

app = typer.Typer(add_completion=False, help=__doc__)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/a375_hla1_bench"
BINDER_RECOVERY = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data/binder_recovery"
MODELS = ["alphanovo", "instanovoplus", "casanovo", "modanovo", "piprimenovo"]
A375_ALLELES = ["A*01:01", "A*02:01", "B*44:03", "B*57:01", "C*06:02", "C*16:02"]
DATASET = "3ms"
MIN_LEN, MAX_LEN = 8, 15

# (column, threshold, direction): a peptide is a binder when score `ge`/`le` threshold. Matches make_robustness_multi.
PREDICTORS = [
    ("NetMHCpan-EL", "np_rank", CLASS_I_RANK, "le"),
    ("NetMHCpan-BA", "np_ba_rank", 2.0, "le"),
    ("MHCflurry", "mf_pct", 2.0, "le"),
    ("MixMHCpred", "mixmhcpred_rank", 2.0, "le"),
    ("BigMHC-EL", "bigmhc_el", 0.5, "ge"),
    ("MHCnuggets", "mhcnuggets_ic50", 500.0, "le"),
    ("AlphaPeptDeep-HLA", "peptdeep_prob", 0.5, "ge"),
]


@app.command()
def base() -> None:
    """Build the A375 base peptide table and gt genotype table (each model = one single-genotype sample)."""
    rows = []
    for model in MODELS:
        fp = Path(BINDER_RECOVERY) / model / DATASET / "filtered_peptides.tsv"
        if not fp.exists():
            raise FileNotFoundError(fp)
        peps = pd.read_csv(fp, sep="\t")["peptide"].dropna().astype(str).unique()
        peps = [p for p in peps if MIN_LEN <= len(p) <= MAX_LEN and p.isalpha()]
        rows.extend({"peptide": p, "sample": model, "set": model, "length": len(p)} for p in peps)
        logger.info(f"{model}: {len(peps):,} peptides ({DATASET})")
    Path(BENCH).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(f"{BENCH}/a375_base.parquet", index=False)
    gt = pd.DataFrame({"sample": MODELS, "hla": [";".join(A375_ALLELES)] * len(MODELS)})
    gt.to_parquet(f"{BENCH}/a375_gt.parquet", index=False)
    logger.info(f"wrote {len(rows):,} rows -> {BENCH}/a375_base.parquet and a375_gt.parquet")


@app.command()
def el(
    model: str = typer.Option(..., help="Model (= sample) to score."),
    out_dir: Path = typer.Option(..., help="Output dir for the per-model parquet."),
) -> None:
    """NetMHCpan-4.2 %Rank_EL best-over-genotype per peptide; write ``[sample, peptide, np_rank]``."""
    df = pd.read_parquet(f"{BENCH}/a375_base.parquet")
    peps = df.loc[df["sample"] == model, "peptide"].astype(str).unique().tolist()
    logger.info(f"{model}: NetMHCpan-EL on {len(peps):,} peptides x {len(A375_ALLELES)} alleles")
    rmat = nmi_rank_matrix(peps, A375_ALLELES)
    np_rank = rmat.min(axis=1)
    out = pd.DataFrame({"sample": model, "peptide": rmat.index.astype(str), "np_rank": np_rank.to_numpy()})
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / f"np_el_{model}.parquet", index=False)
    logger.info(f"{model}: wrote {out_dir}/np_el_{model}.parquet")


def _concat(dirpath: str, glob: str) -> pd.DataFrame:
    parts = sorted(Path(dirpath).glob(glob))
    if not parts:
        logger.warning(f"no parts: {dirpath}/{glob}")
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


@app.command()
def assemble() -> None:
    """Join every predictor's per-model scores onto the base; write ``a375_classI_all.parquet``."""
    df = pd.read_parquet(f"{BENCH}/a375_base.parquet")[["peptide", "sample", "set", "length"]]
    per_sample = {
        "np_rank": _concat(f"{BENCH}/np_el", "np_el_*.parquet"),
        "np_ba_rank": _concat(f"{BENCH}/np_ba", "*.parquet"),
        "mixmhcpred_rank": _concat(f"{BENCH}/mixmhcpred", "*.parquet"),
        "bigmhc_el": _concat(f"{BENCH}/bigmhc", "*.parquet"),
        "mhcnuggets_ic50": _concat(f"{BENCH}/mhcnuggets", "*.parquet"),
    }
    for col, tbl in per_sample.items():
        if tbl.empty:
            continue
        keep = ["sample", "peptide", col]
        df = df.merge(tbl[keep].drop_duplicates(["sample", "peptide"]), on=["sample", "peptide"], how="left")
    mf = _concat(f"{BENCH}/mhcflurry", "*.parquet")
    if not mf.empty:
        df = df.merge(
            mf[["sample", "peptide", "mf_pct"]].drop_duplicates(["sample", "peptide"]),
            on=["sample", "peptide"],
            how="left",
        )
    pep = pd.read_parquet(f"{BENCH}/peptdeep_prob.parquet")
    df = df.merge(pep.drop_duplicates("peptide"), on="peptide", how="left")
    df.to_parquet(f"{BENCH}/a375_classI_all.parquet", index=False)
    logger.info(f"assembled {len(df):,} rows, cols={list(df.columns)} -> {BENCH}/a375_classI_all.parquet")


@app.command()
def fractions(out: str = typer.Option(f"{BENCH}/a375_binder_fractions.tsv", help="Output TSV.")) -> None:
    """Per (model, predictor) binder fraction + AlphaNovo's rank under each predictor."""
    df = pd.read_parquet(f"{BENCH}/a375_classI_all.parquet")
    rows = []
    for name, col, thr, direction in PREDICTORS:
        if col not in df.columns:
            logger.warning(f"{name}: column {col} missing, skipping")
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        binder = s >= thr if direction == "ge" else s <= thr
        for model in MODELS:
            m = df["set"] == model
            n = int(m.sum())
            nb = int(binder[m].sum())
            rows.append(
                {
                    "predictor": name,
                    "model": model,
                    "n": n,
                    "n_binders": nb,
                    "binder_frac": nb / n if n else float("nan"),
                }
            )
    res = pd.DataFrame(rows)
    res.to_csv(out, sep="\t", index=False)
    piv = res.pivot_table(index="predictor", columns="model", values="binder_frac")[MODELS]
    rank = piv.rank(axis=1, ascending=False)["alphanovo"].astype(int)
    logger.info(f"binder fraction (%) by predictor x model:\n{(piv * 100).round(1).to_string()}")
    logger.info(f"AlphaNovo rank per predictor (1=best):\n{rank.to_string()}")
    logger.info(f"AlphaNovo #1 in {(rank == 1).sum()}/{len(rank)} predictors -> {out}")


if __name__ == "__main__":
    app()
