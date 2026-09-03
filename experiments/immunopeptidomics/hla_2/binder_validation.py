"""Validate de novo HLA-II predictions with MixMHC2pred-2.0 binder %rank.

Mono-allelic ⇒ each run has one allele, so binding is scored against that single allele (no
deconvolution). Per allele we compare the binder fraction of four peptide sets:
  - GT      : Spectrum Mill search peptides (reference; should be strong binders)
  - DN_rec  : de novo predictions that match a GT peptide (recovered)
  - DN_novel: confident de novo predictions NOT in GT (the question — are they real ligands?)
  - decoy   : residue-shuffled GT peptides (length/composition-matched null)
Binder = %Rank_best <= threshold (report 2 / 5 / 10).
"""

import glob
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from experiments.immunopeptidomics.shared.atomic_io import write_csv_atomic

MIX_DIR = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/mixmhc2pred_2.0/release"
MIX_BIN = f"{MIX_DIR}/MixMHC2pred_unix"
PWMDEF = f"{MIX_DIR}/PWMdef"
GENE = {"DRB": "DRB1", "DRA": "DRA1", "DQB": "DQB1", "DQA": "DQA1", "DPB": "DPB1", "DPA": "DPA1"}


def to_mix_allele(tag: str) -> str | None:
    """`DRB0411_DRA0101`->`DRB1_04_11`; `DQB0302_DQA0301`->`DQA1_03_01__DQB1_03_02`;
    `DPB0901_DPA0201`->`DPA1_02_01__DPB1_09_01`. Returns None for KO/unparseable/unsupported."""
    if "KO" in tag.upper():
        return None
    chains = {}
    # handles CAPTAn `DRB0411`/`DQB0302_DQA0301` and Abelin `DRB1_1601`/`DPB1_0201_DPA1_0103`
    for m in re.finditer(r"(D[RQP][AB])(\d?)[_-]?(\d{2})(\d{2})", tag.upper()):
        gene = f"{m.group(1)}{m.group(2) or '1'}"  # DRB1 / DRB5 / DQA1 ...
        chains[m.group(1)] = f"{gene}_{m.group(3)}_{m.group(4)}"
    if "DRB" in chains:
        allele = chains["DRB"]  # DR: beta only (DRA monomorphic)
    elif "DQA" in chains and "DQB" in chains:
        allele = f"{chains['DQA']}__{chains['DQB']}"
    elif "DPA" in chains and "DPB" in chains:
        allele = f"{chains['DPA']}__{chains['DPB']}"
    else:
        return None
    return allele if os.path.exists(f"{PWMDEF}/{allele}.txt") else None


def _validate_ranks(ranks: np.ndarray, peptides: list[str], predictor: str, allele: str) -> np.ndarray:
    """Reject incomplete predictor output before it can reach a published binder table."""
    if len(ranks) != len(peptides):
        raise RuntimeError(f"{predictor} returned {len(ranks)} ranks for {len(peptides)} {allele} peptides")
    if not np.isfinite(ranks).any():
        raise RuntimeError(f"{predictor} returned no finite ranks for {allele}")
    return ranks


def run_mix(peptides: list[str], allele: str) -> np.ndarray:
    """Return %Rank_best for each peptide (NaN if dropped)."""
    peptides = [p for p in peptides if 9 <= len(p) <= 25 and p.isalpha()]
    if not peptides:
        return np.array([])
    with tempfile.TemporaryDirectory() as td:
        inp, out = f"{td}/in.txt", f"{td}/out.txt"
        with open(inp, "w") as f:
            f.write("\n".join(peptides) + "\n")
        result = subprocess.run(  # noqa: S603
            [MIX_BIN, "-i", inp, "-o", out, "-a", allele, "--no_context"],
            capture_output=True,
            text=True,
            cwd=MIX_DIR,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"MixMHC2pred failed for {allele} (exit {result.returncode}): {result.stderr[-300:]}")
        if not os.path.exists(out):
            raise RuntimeError(f"MixMHC2pred failed for {allele} (exit {result.returncode}): {result.stderr[-300:]}")
        d = pd.read_csv(out, sep="\t", comment="#")
        if "%Rank_best" not in d:
            raise RuntimeError(f"MixMHC2pred output for {allele} has no %Rank_best column")
        ranks = pd.to_numeric(d["%Rank_best"], errors="coerce").to_numpy()
        return _validate_ranks(ranks, peptides, "MixMHC2pred", allele)


NMII_HOME = os.environ.get("NETMHCIIPAN_HOME", "")  # set to the netMHCIIpan-4.3 install dir to also run it


def to_nmii_allele(tag: str) -> str | None:
    """MixMHC2pred->NetMHCIIpan allele naming: DR `DRB1_0411`; DQ `HLA-DQA10301-DQB10302`;
    DP `HLA-DPA10201-DPB10901`."""
    mix = to_mix_allele(tag)
    if mix is None:
        return None
    if mix.startswith("DRB"):
        p = mix.split("_")  # ['DRB1','04','11']
        return f"{p[0]}_{p[1]}{p[2]}"  # DRB1_0411
    a, b = mix.split("__")  # e.g. DQA1_03_01 , DQB1_03_02
    return f"HLA-{a.replace('_', '')}-{b.replace('_', '')}"  # HLA-DQA10301-DQB10302


def run_nmii(peptides: list[str], allele: str) -> np.ndarray:
    """%Rank_EL from NetMHCIIpan-4.3 (opt-in via NETMHCIIPAN_HOME). Untested until the DTU binary is
    present — verify the rank column name against your version (`%Rank_EL` vs `Rank`)."""
    peptides = [p for p in peptides if 9 <= len(p) <= 25 and p.isalpha()]
    if not peptides or not NMII_HOME:
        return np.array([])
    with tempfile.TemporaryDirectory() as td:
        inp, xls = f"{td}/in.txt", f"{td}/out.xls"
        with open(inp, "w") as f:
            f.write("\n".join(peptides) + "\n")
        result = subprocess.run(  # noqa: S603
            [f"{NMII_HOME}/netMHCIIpan", "-f", inp, "-inptype", "1", "-a", allele, "-xls", "-xlsfile", xls],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"NetMHCIIpan failed for {allele} (exit {result.returncode}): {result.stderr[-300:]}")
        if not os.path.exists(xls):
            raise RuntimeError(f"NetMHCIIpan failed for {allele} (exit {result.returncode}): {result.stderr[-300:]}")
        d = pd.read_csv(xls, sep="\t", skiprows=2)  # skip the '#cmd' line + the allele-name row
        col = next(
            (c for c in d.columns if c.lower().startswith("rank") and "el" in c.lower()),
            next((c for c in d.columns if c.lower().startswith("rank")), None),
        )
        if col is None:
            raise RuntimeError(f"NetMHCIIpan output for {allele} has no rank column")
        ranks = pd.to_numeric(d[col], errors="coerce").to_numpy()
        return _validate_ranks(ranks, peptides, "NetMHCIIpan", allele)


def binder_fracs(ranks: np.ndarray) -> dict:
    r = ranks[~np.isnan(ranks)]
    n = len(r)
    return {
        "n": n,
        "le2": round((r <= 2).mean(), 3) if n else float("nan"),
        "le5": round((r <= 5).mean(), 3) if n else float("nan"),
        "le10": round((r <= 10).mean(), 3) if n else float("nan"),
    }


def shuffle_decoy(peps: list[str], seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out = []
    for p in peps:
        a = list(p)
        rng.shuffle(a)
        out.append("".join(a))
    return out


def _load_predictions(pred_dir: str, raw_to_allele: dict) -> pd.DataFrame:
    """Load top-beam predictions and reject inputs that cannot be scored."""
    frames = []
    for path in glob.glob(f"{pred_dir}/*_predictions.csv"):
        frame = pd.read_csv(
            path,
            usecols=lambda column: (
                column in ("spec_idx", "score", "beam_rank", "peptide_prediction_detokenized_unmodified")
            ),
        )
        frame["rawbase"] = os.path.basename(path)[: -len("_predictions.csv")]
        frames.append(frame)
    if not frames:
        raise RuntimeError(f"no prediction CSVs found under {pred_dir}")

    predictions = pd.concat(frames, ignore_index=True)
    if "beam_rank" in predictions:
        predictions = predictions[predictions["beam_rank"] == 0]
    if predictions.empty:
        raise RuntimeError(f"prediction CSVs under {pred_dir} contain no top-beam rows")
    predictions["allele"] = predictions["rawbase"].map(raw_to_allele)
    predictions["pep_il"] = (
        predictions["peptide_prediction_detokenized_unmodified"].astype(str).str.upper().str.replace("I", "L")
    )
    predictions["score"] = pd.to_numeric(predictions["score"], errors="coerce")

    mapped = predictions["allele"].notna()
    if not mapped.any():
        raise RuntimeError(f"prediction CSVs under {pred_dir} do not match any ground-truth rawbase")
    finite_score = np.isfinite(predictions["score"])
    if not (mapped & finite_score).any():
        raise RuntimeError(f"predictions matching ground truth under {pred_dir} contain no finite scores")
    scoreable = predictions["pep_il"].str.len().between(9, 25) & predictions["pep_il"].str.isalpha()
    if not (mapped & finite_score & scoreable).any():
        raise RuntimeError(f"predictions matching ground truth under {pred_dir} contain no scoreable peptides")
    return predictions


def _score_allele(gt: pd.DataFrame, predictions: pd.DataFrame, tag: str) -> dict | None:
    """Build one output row, or skip an allele unsupported by MixMHC2pred."""
    mix = to_mix_allele(tag)
    if mix is None:
        return None
    gt_peps = gt.loc[gt["allele"] == tag, "pep_il"].unique().tolist()
    gtset = set(gt_peps)
    allele_predictions = predictions[predictions["allele"] == tag]
    if len(allele_predictions):
        threshold = allele_predictions["score"].quantile(0.75)
        novel = (
            allele_predictions[
                (~allele_predictions["pep_il"].isin(gtset)) & (allele_predictions["score"] >= threshold)
            ]["pep_il"]
            .unique()
            .tolist()
        )
        recalled = allele_predictions[allele_predictions["pep_il"].isin(gtset)]["pep_il"].unique().tolist()
    else:
        novel, recalled = [], []
    decoy = shuffle_decoy(gt_peps[:3000], seed=abs(hash(tag)) % (2**31))
    row = {
        "allele": tag,
        "mix_allele": mix,
        **{f"GT_{key}": value for key, value in binder_fracs(run_mix(gt_peps[:5000], mix)).items()},
        **{f"DNrec_{key}": value for key, value in binder_fracs(run_mix(recalled[:5000], mix)).items()},
        **{f"DNnovel_{key}": value for key, value in binder_fracs(run_mix(novel[:5000], mix)).items()},
        **{f"decoy_{key}": value for key, value in binder_fracs(run_mix(decoy, mix)).items()},
    }
    if NMII_HOME:
        nmii_allele = to_nmii_allele(tag)
        if nmii_allele:
            row.update(
                {f"nmii_GT_{key}": value for key, value in binder_fracs(run_nmii(gt_peps[:5000], nmii_allele)).items()}
            )
            row.update(
                {
                    f"nmii_DNnovel_{key}": value
                    for key, value in binder_fracs(run_nmii(novel[:5000], nmii_allele)).items()
                }
            )
            row.update(
                {f"nmii_decoy_{key}": value for key, value in binder_fracs(run_nmii(decoy, nmii_allele)).items()}
            )
    print(
        f"{tag:18s} {mix:26s} GT5={row['GT_le5']} DNnovel5={row['DNnovel_le5']} "
        f"decoy5={row['decoy_le5']} (n_novel={row['DNnovel_n']})",
        flush=True,
    )
    return row


def _print_weighted_means(results: pd.DataFrame) -> None:
    print("\n=== WEIGHTED MEANS (le5) ===")
    for column in ["GT_le5", "DNrec_le5", "DNnovel_le5", "decoy_le5"]:
        print(f"  {column}: {results[column].mean():.3f}")


def main() -> None:
    gt_path, pred_dir, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    only = sys.argv[4] if len(sys.argv) > 4 else None
    gt = pd.read_parquet(gt_path)
    gt["pep_il"] = gt["peptide_unmod"].str.upper().str.replace("I", "L")
    raw_to_allele = gt.drop_duplicates("rawbase").set_index("rawbase")["allele"].to_dict()
    predictions = _load_predictions(pred_dir, raw_to_allele)

    rows = []
    alleles = [only] if only else sorted(gt["allele"].unique())
    for tag in alleles:
        row = _score_allele(gt, predictions, tag)
        if row is not None:
            rows.append(row)
    results = pd.DataFrame(rows)
    if results.empty:
        raise RuntimeError("no supported alleles were scored")
    write_csv_atomic(results, out_csv)
    _print_weighted_means(results)


if __name__ == "__main__":
    main()
