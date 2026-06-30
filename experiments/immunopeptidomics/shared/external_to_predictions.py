"""Convert multi-file Casanovo mzTab / InstaNovo CSV output into AlphaNovo's predictions-CSV schema.

Both tools sequence many MGFs in one invocation (one model load) and tag the source file: Casanovo via
``MTD ms_run[i]-location`` + ``spectra_ref ms_run[i]:index=N``; InstaNovo via the ``experiment_name``
column + ``scan_number``. ``index``/``scan_number`` is the 0-based position within that file's MGF, and
the MGF was written with ``TITLE=Index={spec_idx}``, so reading the MGF titles in order gives
``pos -> spec_idx`` (the value that joins to GT ``scan``). Output per rawbase is
``{rawbase}_predictions.csv`` with columns (``spec_idx``, ``score``,
``peptide_prediction_detokenized_unmodified``) — exactly what eval.py / make_coverage_curves.py /
the binder scripts already consume, so they run unchanged per model.
"""

from __future__ import annotations

import ast
import os
import re
import sys

import pandas as pd

_BRACKET = re.compile(r"\[[^\]]*\]|\([^)]*\)")  # [UNIMOD:4], [+57.021], (+15.99)


def strip_mods(seq: str) -> str:
    """Bare uppercase AA sequence: drop bracketed mods and inline mass/charge tokens."""
    s = _BRACKET.sub("", str(seq))
    return re.sub(r"[^A-Za-z]", "", s).upper()


def _join_tokens(s: str) -> str:
    """instanovoplus_predictions is a list-repr like "['K','P','T[UNIMOD:21]',...]"."""
    try:
        return "".join(ast.literal_eval(s))
    except (ValueError, SyntaxError):
        return str(s)


def mgf_pos_to_specidx(mgf_path: str) -> list[int]:
    """Ordered spec_idx (from TITLE=Index=...) = file-position -> spec_idx map for one MGF."""
    out = []
    with open(mgf_path) as f:
        for line in f:
            if line.startswith("TITLE="):
                m = re.search(r"Index=(\d+)", line)
                if m:
                    out.append(int(m.group(1)))
    return out


def parse_casanovo(mztab_path: str) -> pd.DataFrame:
    """-> DataFrame[rawbase, pos, pep, score] across all ms_runs in the mzTab."""
    ms_run: dict[int, str] = {}
    rows = []
    with open(mztab_path) as f:
        for line in f:
            if line.startswith("MTD\t") and "-location" in line and "ms_run[" in line:
                i = int(re.search(r"ms_run\[(\d+)\]-location", line).group(1))
                ms_run[i] = os.path.basename(line.rstrip("\n").split("\t")[-1]).rsplit(".", 1)[0]
            elif line.startswith("PSM\t"):
                c = line.rstrip("\n").split("\t")
                m = re.search(r"ms_run\[(\d+)\]:index=(\d+)", c[14])
                if m:
                    rows.append((ms_run[int(m.group(1))], int(m.group(2)), strip_mods(c[1]), float(c[8])))
    return pd.DataFrame(rows, columns=["rawbase", "pos", "pep", "score"])


def parse_modanovo(mztab_path: str) -> pd.DataFrame:
    """Modanovo mzTab carries spec_idx directly in PSM_ID (``Index=N``) and the source filename in
    spectra_ref, so spec_idx is known without the MGF-position step. -> [rawbase, spec_idx, pep, score]."""
    rows = []
    with open(mztab_path) as f:
        for line in f:
            if not line.startswith("PSM\t"):
                continue
            c = line.rstrip("\n").split("\t")
            # spec_idx lives in PSM_ID (Index=N) when the MGF has no SCANS line, else in an opt
            # column (PSM_ID becomes a plain int from SCANS); search the whole row to cover both.
            m = re.search(r"Index=(\d+)", line)
            if not m:
                continue
            rawbase = os.path.basename(c[14]).rsplit(".", 1)[0]
            rows.append((rawbase, int(m.group(1)), strip_mods(c[1]), float(c[8])))
    return pd.DataFrame(rows, columns=["rawbase", "spec_idx", "pep", "score"])


def write_predictions_direct(df: pd.DataFrame, out_dir: str) -> int:
    """Write per-rawbase predictions when spec_idx is already resolved (Modanovo)."""
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for rawbase, g in df.groupby("rawbase"):
        nonempty = g[g["pep"].str.len() > 0]
        out = nonempty.rename(columns={"pep": "peptide_prediction_detokenized_unmodified"})[
            ["spec_idx", "score", "peptide_prediction_detokenized_unmodified"]
        ]
        out.to_csv(f"{out_dir}/{rawbase}_predictions.csv", index=False)
        total += len(out)
    return total


def parse_primenovo(tsv_path: str) -> pd.DataFrame:
    """π-PrimeNovo denovo.tsv: columns label (``Index=N,...``), prediction, charge, score.
    label = MGF TITLE = ``Index={spec_idx}``. -> [spec_idx, pep, score]."""
    d = pd.read_csv(tsv_path, sep="\t")
    idx = d["label"].astype(str).str.extract(r"Index=(\d+)")[0]
    return pd.DataFrame(
        {
            "spec_idx": pd.to_numeric(idx, errors="coerce").astype("Int64"),
            "pep": d["prediction"].map(strip_mods),
            "score": pd.to_numeric(d["score"], errors="coerce"),
        }
    ).dropna(subset=["spec_idx"])


def parse_rnova(csv_path: str) -> pd.DataFrame:
    """RNovA FDR-stage2 output ``title,sequence,score`` where title = SCANS = spec_idx.
    -> [spec_idx, pep, score]."""
    d = pd.read_csv(csv_path)
    return pd.DataFrame(
        {
            "spec_idx": pd.to_numeric(d["title"], errors="coerce").astype("Int64"),
            "pep": d["sequence"].map(strip_mods),
            "score": pd.to_numeric(d["score"], errors="coerce"),
        }
    ).dropna(subset=["spec_idx"])


def parse_instanovo(csv_path: str, pep_col: str, score_col: str, *, listcol: bool = False) -> pd.DataFrame:
    """-> DataFrame[rawbase, pos, pep, score] from a multi-file InstaNovo CSV."""
    d = pd.read_csv(csv_path)
    d = d[d[pep_col].notna()]
    seqs = d[pep_col].map(_join_tokens) if listcol else d[pep_col]
    return pd.DataFrame(
        {
            "rawbase": d["experiment_name"].astype(str).to_numpy(),
            "pos": d["scan_number"].astype(int).to_numpy(),
            "pep": seqs.map(strip_mods).to_numpy(),
            "score": pd.to_numeric(d[score_col], errors="coerce").to_numpy(),
        }
    )


def write_predictions(df: pd.DataFrame, mgf_dir: str, out_dir: str) -> int:
    """Map (rawbase, pos) -> spec_idx via each rawbase's MGF; write {rawbase}_predictions.csv."""
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for rawbase, g in df.groupby("rawbase"):
        mgf = f"{mgf_dir}/{rawbase}.mgf"
        if not os.path.exists(mgf):
            print(f"  MISSING mgf for {rawbase}", flush=True)
            continue
        pos2idx = mgf_pos_to_specidx(mgf)
        in_range = g[(g["pos"] >= 0) & (g["pos"] < len(pos2idx))].copy()
        in_range["spec_idx"] = [pos2idx[p] for p in in_range["pos"]]
        nonempty = in_range[in_range["pep"].str.len() > 0]
        out = nonempty.rename(columns={"pep": "peptide_prediction_detokenized_unmodified"})[
            ["spec_idx", "score", "peptide_prediction_detokenized_unmodified"]
        ]
        out.to_csv(f"{out_dir}/{rawbase}_predictions.csv", index=False)
        total += len(out)
    return total


def main() -> None:
    tool = sys.argv[1]
    if tool == "casanovo":
        _, _, mztab, mgf_dir, out_dir = sys.argv[:5]
        df = parse_casanovo(mztab)
        n = write_predictions(df, mgf_dir, out_dir)
    elif tool == "modanovo":
        _, _, mztab, out_dir = sys.argv[:4]
        df = parse_modanovo(mztab)
        n = write_predictions_direct(df, out_dir)
    elif tool == "rnova":
        # rnova <seq001fdr.csv> <out_dir> ; rawbase from the filename
        _, _, seq_csv, out_dir = sys.argv[:4]
        rawbase = os.path.basename(seq_csv).replace("_rnova_denovo_seq001fdr.csv", "")
        df = parse_rnova(seq_csv)
        df["rawbase"] = rawbase
        n = write_predictions_direct(df, out_dir)
    elif tool == "primenovo":
        # primenovo <denovo.tsv> <out_dir> <rawbase>
        _, _, tsv, out_dir, rawbase = sys.argv[:5]
        df = parse_primenovo(tsv)
        df["rawbase"] = rawbase
        n = write_predictions_direct(df, out_dir)
    elif tool == "instanovo":
        _, _, csv, mgf_dir, out_dir, pep_col, score_col = sys.argv[:7]
        listcol = len(sys.argv) > 7 and sys.argv[7].lower() in ("1", "true", "list")
        df = parse_instanovo(csv, pep_col, score_col, listcol=listcol)
        n = write_predictions(df, mgf_dir, out_dir)
    else:
        raise SystemExit(f"unknown tool {tool}")
    print(f"{tool}: wrote {n} predictions across {df['rawbase'].nunique()} rawbases -> {out_dir}")


if __name__ == "__main__":
    main()
