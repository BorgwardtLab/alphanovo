"""Convert multi-file Casanovo mzTab / InstaNovo CSV output into AlphaNovo's predictions-CSV schema.

Both tools sequence many MGFs in one invocation (one model load) and tag the source file: Casanovo via
``MTD ms_run[i]-location`` + ``spectra_ref ms_run[i]:index=N``; InstaNovo via the ``experiment_name``
column + ``scan_number``. ``index``/``scan_number`` is the 0-based position within that file's MGF, and
the MGF was written with ``TITLE=Index={spec_idx}``, so reading the MGF titles in order gives
``pos -> spec_idx`` (the value that joins to GT ``scan``). Output per rawbase is
``{rawbase}_predictions.csv`` with spectrum identity, confidence, the explicitly unmodified
backbone endpoint, original emitted content, and ``prediction_emitted``/``prediction_valid``.
Invalid emissions remain rows, not abstentions or silently shortened peptides.
"""

import ast
import os
import re
import sys

import pandas as pd

from alphanovo.tokenizers import Alphabet
from external_model_evals.alphanovo import parse_alphanovo_prediction
from external_model_evals.eval_rnova_predictions import _native_score
from external_model_evals.peptide import UNRESOLVED_MODIFICATION, parse_prediction


def resolved_backbone(backbone: str, annotations: list[str]) -> bool:
    """Whether canonical prediction content establishes the complete HLA backbone.

    Parameters
    ----------
    backbone : str
        Canonical residue sequence returned by the appropriate native or generic parser.
    annotations : list of str
        Canonical modification names or unresolved/mass-shift annotations.

    Returns
    -------
    bool
        True only for a nonempty standard-residue backbone whose annotations are
        resolved chemical modifications. Unknowns and mass gaps remain invalid.
    """
    return (
        bool(backbone)
        and re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", backbone) is not None
        and all(
            annotation != UNRESOLVED_MODIFICATION and not annotation.startswith("MassShift:")
            for annotation in annotations
        )
    )


def normalize_alphanovo_prediction(value: object, alphabet: Alphabet) -> tuple[str, str, bool, bool]:
    """Decode saved native IDs, never the lossy detokenized CSV decorations.

    Parameters
    ----------
    value : object
        Native token IDs as a list/tuple, or their serialized Python representation.
    alphabet : Alphabet
        Alphabet loaded from the saved inference token contract.

    Returns
    -------
    tuple[str, str, bool, bool]
        Raw serialized content, resolved backbone (empty for invalid predictions),
        whether the model emitted peptide content, and backbone validity. Unknown
        emissions are invalid predictions; framing-only output is an abstention.

    Raises
    ------
    TypeError
        If decoded IDs are not a list/tuple of integers.
    ValueError
        If IDs are malformed or outside the saved alphabet, or the alphabet has
        unsupported token semantics or inconsistent modification masses.
    """
    if isinstance(value, str):
        try:
            token_ids = ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"malformed AlphaNovo token IDs: {value!r}") from exc
    else:
        token_ids = value
    if not isinstance(token_ids, (list, tuple)):
        raise TypeError(f"AlphaNovo token IDs must be a sequence: {value!r}")
    backbone, annotations, _ = parse_alphanovo_prediction(token_ids, alphabet)
    emitted = bool(backbone or annotations)
    valid = resolved_backbone(backbone, annotations)
    return str(value), backbone if valid else "", emitted, valid


def normalize_prediction(value: object) -> tuple[str, str, bool, bool]:
    """Return raw content, resolved backbone, emission and validity for the unmodified endpoint.

    Only resolved PTM decorations can be removed. Numeric sequence masses, unknown
    modifications and decoder tokens do not establish a complete amino-acid backbone.
    """
    raw = "" if value is None or pd.isna(value) else str(value)
    text = raw.strip()
    if not text:
        return raw, "", False, False
    try:
        backbone, annotations, _ = parse_prediction(text)
    except (ValueError, KeyError):
        return raw, "", True, False
    valid = resolved_backbone(backbone, annotations)
    return raw, backbone if valid else "", True, valid


def prediction_frame(frame: pd.DataFrame, peptide_column: str = "pep") -> pd.DataFrame:
    """Build the adapter CSV contract without dropping blank or invalid rows."""
    out = frame[["spec_idx", "score"]].copy()
    parsed = pd.DataFrame(
        [normalize_prediction(value) for value in frame[peptide_column]],
        index=frame.index,
        columns=[
            "prediction_raw",
            "peptide_prediction_detokenized_unmodified",
            "prediction_emitted",
            "prediction_valid",
        ],
    )
    if "prediction_source_raw" in frame:
        parsed["prediction_source_raw"] = frame["prediction_source_raw"]
    return pd.concat([out, parsed], axis=1)


def _join_tokens(s: str) -> str:
    """instanovoplus_predictions is a list-repr like "['K','P','T[UNIMOD:21]',...]"."""
    try:
        tokens = ast.literal_eval(s)
        if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
            return str(s)
        return "".join(tokens)
    except (ValueError, SyntaxError, TypeError):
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
                    rows.append((ms_run[int(m.group(1))], int(m.group(2)), c[1], float(c[8])))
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
            rows.append((rawbase, int(m.group(1)), c[1], float(c[8])))
    return pd.DataFrame(rows, columns=["rawbase", "spec_idx", "pep", "score"])


def write_predictions_direct(df: pd.DataFrame, out_dir: str) -> int:
    """Write per-rawbase predictions when spec_idx is already resolved (Modanovo)."""
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for rawbase, g in df.groupby("rawbase"):
        out = prediction_frame(g)
        out.to_csv(f"{out_dir}/{rawbase}_predictions.csv", index=False)
        total += len(out)
    return total


def parse_primenovo(tsv_path: str) -> pd.DataFrame:
    """π-PrimeNovo denovo.tsv: columns label (``Index=N,...``), prediction, charge, score.
    label = MGF TITLE = ``Index={spec_idx}``. -> [spec_idx, pep, score]."""
    d = pd.read_csv(tsv_path, sep="\t", keep_default_na=False)
    idx = d["label"].astype(str).str.extract(r"Index=(\d+)")[0]
    if idx.isna().any():
        raise ValueError(f"{tsv_path}: prediction rows lack an Index= spectrum identity")
    return pd.DataFrame(
        {
            "spec_idx": pd.to_numeric(idx, errors="raise").astype("int64"),
            "pep": d["prediction"],
            "score": pd.to_numeric(d["score"], errors="coerce"),
        }
    )


def _rnova_sequence(raw: str) -> str:
    """Join native residue tokens only when every token carries a resolved backbone."""
    tokens = raw.split()
    if len(tokens) > 1 and all(normalize_prediction(token)[3] for token in tokens):
        return "".join(tokens)
    return raw


def parse_rnova(csv_path: str) -> pd.DataFrame:
    """Raw stage-five RNoVA output with summed native per-token Q-score confidence."""
    if "seq001fdr" in os.path.basename(csv_path):
        raise ValueError("HLA recall requires raw stage-five RNoVA sequences, not peptide-FDR-filtered output")
    d = pd.read_csv(csv_path, keep_default_na=False)
    sequences = d["sequence"].map(_rnova_sequence)
    parsed = [normalize_prediction(value) for value in sequences]
    scores = [
        _native_score(str(score), len(backbone) if valid or not emitted else None)
        for score, (_, backbone, emitted, valid) in zip(d["score"], parsed, strict=True)
    ]
    return pd.DataFrame(
        {
            "spec_idx": pd.to_numeric(d["title"], errors="raise").astype("int64"),
            "pep": sequences,
            "prediction_source_raw": d["sequence"],
            "score": scores,
        }
    )


def parse_instanovo(csv_path: str, pep_col: str, score_col: str, *, listcol: bool = False) -> pd.DataFrame:
    """-> DataFrame[rawbase, pos, pep, score] from a multi-file InstaNovo CSV."""
    d = pd.read_csv(csv_path, keep_default_na=False)
    seqs = d[pep_col].map(_join_tokens) if listcol else d[pep_col]
    return pd.DataFrame(
        {
            "rawbase": d["experiment_name"].astype(str).to_numpy(),
            "pos": d["scan_number"].astype(int).to_numpy(),
            "pep": seqs.to_numpy(),
            "prediction_source_raw": d[pep_col].to_numpy(),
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
            raise FileNotFoundError(f"missing input MGF for {rawbase}: {mgf}")
        pos2idx = mgf_pos_to_specidx(mgf)
        in_range = g[(g["pos"] >= 0) & (g["pos"] < len(pos2idx))].copy()
        if len(in_range) != len(g):
            raise ValueError(f"{rawbase}: prediction positions fall outside the supplied MGF")
        in_range["spec_idx"] = [pos2idx[p] for p in in_range["pos"]]
        out = prediction_frame(in_range)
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
        # rnova <raw stage-five seq.csv> <out_dir>; rawbase from the filename.
        _, _, seq_csv, out_dir = sys.argv[:4]
        rawbase = os.path.basename(seq_csv).removesuffix("_rnova_denovo_seq.csv")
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
