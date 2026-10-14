"""Export benchmark predictions and evaluate with pinned official ProteoBench code."""

import ast
import hashlib
import importlib
import json
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
from alphabase.constants.modification import MOD_DF
from loguru import logger

from alphanovo.constants import MODIFICATION_ALIASES
from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.logging import configure_logging
from external_model_evals.alphanovo import load_alphabet_contract

PROTEOBENCH_COMMIT = "cdbbe5506b1a23206a043ea36d88de08963233fd"
app = typer.Typer(no_args_is_help=True)


def file_sha256(path: Path) -> str:
    """Hash an artifact without loading it into memory.

    Parameters
    ----------
    path : Path
        Input artifact.

    Returns
    -------
    str
        SHA-256 hexadecimal digest.
    """
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tokens_to_proforma(tokens: list[str]) -> str:
    """Translate AlphaNovo tokens without dropping their modified residues.

    Parameters
    ----------
    tokens : list of str
        Canonical decoded tokens with special tokens removed.

    Returns
    -------
    str
        ProForma peptidoform without precursor charge.
    """
    prefix, residues, suffix = [], [], []
    for token in tokens:
        if not token.startswith("["):
            if not re.fullmatch("[A-Z]", token):
                raise ValueError(f"Unsupported decoded token {token!r}")
            residues.append(token)
            continue
        modification = MODIFICATION_ALIASES.get(token[1:-1], token[1:-1])
        accession = int(MOD_DF.loc[modification, "unimod_id"])
        # Custom vocabulary modifications have no UniMod accession; preserve their recorded mass.
        tag = f"[UNIMOD:{accession}]" if accession > 0 else f"[{float(MOD_DF.loc[modification, 'mass']):+.12f}]"
        location = modification.split("@", 1)[1].split("^", 1)[0]
        if location in {"Any_N-term", "Protein_N-term"}:
            if residues:
                raise ValueError("N-terminal token occurs after an amino acid")
            prefix.append(tag)
        elif location in {"Any_C-term", "Protein_C-term"}:
            suffix.append(tag)
        elif re.fullmatch("[A-Z]", location):
            residues.append(location + tag)
        else:
            raise ValueError(f"Unsupported modification location {modification}")
    return ("".join(prefix) + "-" if prefix else "") + "".join(residues) + ("-" + "".join(suffix) if suffix else "")


def adapt_predictions(predictions: pd.DataFrame, token_map: dict[int, str]) -> pd.DataFrame:
    """Retain beam zero and align native confidence values with ProForma tokens.

    Parameters
    ----------
    predictions : pd.DataFrame
        AlphaNovo prediction CSV contents.
    token_map : dict of int to str
        Actual inference Alphabet mapping recorded with the checkpoint.

    Returns
    -------
    pd.DataFrame
        Official Custom-format predictions, with scalar scores unchanged.
        Positional scores retain residue and N-terminal annotation confidences;
        standalone C-terminal annotations remain in ProForma but have no score
        because the native AA tokenizer omits those annotations. Initial pyro-Q
        uses the reference's terminal-prefix form, sharing its original token
        confidence between the prefix and Q.
    """
    selected = predictions.loc[predictions["beam_rank"] == 0].copy()
    if selected["spec_idx"].duplicated().any():
        raise ValueError("Multiple beam-zero predictions for a spectrum")
    output = []
    for row in selected.itertuples(index=False):
        ids = (
            ast.literal_eval(row.peptide_prediction)
            if isinstance(row.peptide_prediction, str)
            else row.peptide_prediction
        )
        scores = ast.literal_eval(row.aa_scores) if isinstance(row.aa_scores, str) else row.aa_scores
        if len(ids) != len(scores):
            raise ValueError(f"Token/score length mismatch for scan {row.spec_idx}")
        mapped_pairs = [(token_map[int(index)], float(score)) for index, score in zip(ids, scores, strict=True)]
        eos_positions = [index for index, (symbol, _) in enumerate(mapped_pairs) if symbol == "<eos>"]
        if eos_positions:
            mapped_pairs = mapped_pairs[: eos_positions[0]]
        display = "".join(token for token, _ in mapped_pairs if token not in {"<cls>", "<pad>"})
        decoded = row.peptide_prediction_detokenized
        if pd.isna(decoded):
            decoded = ""
        if display != decoded:
            raise ValueError(f"Token map disagrees with inference decode for scan {row.spec_idx}")
        pairs = [(token, score) for token, score in mapped_pairs if token not in Alphabet.SPECIAL_TOKENS]
        tokens = [token for token, _ in pairs]
        native_scores = [score for token, score in pairs if not token.endswith(("@Any_C-term]", "@Protein_C-term]"))]
        sequence = tokens_to_proforma(tokens)
        if sequence.startswith("Q[UNIMOD:28]"):
            # The native matcher separates terminal tags from residues even when their total mass agrees.
            sequence = "[UNIMOD:385]-Q" + sequence[len("Q[UNIMOD:28]") :]
            native_scores = [native_scores[0], *native_scores]
        output.append(
            {
                "spectrum_id": f"scan={int(row.spec_idx)}",
                "sequence": sequence,
                "score": float(row.score),
                "aa_scores": native_scores,
            }
        )
    return pd.DataFrame(output)


def _official_modules(source: Path, commit: str) -> tuple:
    actual = subprocess.check_output(  # noqa: S603
        ["git", "-C", str(source), "rev-parse", "HEAD"],  # noqa: S607
        text=True,
    ).strip()
    if actual != commit:
        raise ValueError(f"ProteoBench source mismatch: expected {commit}, found {actual}")
    sys.path.insert(0, str(source.resolve()))
    names = [
        "proteobench.io.parsing.parse_settings",
        "proteobench.score.denovoscores",
        "proteobench.datapoint.denovo_datapoint",
    ]
    modules = tuple(importlib.import_module(name) for name in names)
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(source.resolve()):
            raise ValueError(f"Imported ProteoBench outside the pinned source: {module.__file__}")
    return modules


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def score_official(custom_csv: Path, inputs: Path, source: Path, output: Path, commit: str) -> dict:
    """Run the official full-denominator parser, match logic, and metric aggregation.

    Parameters
    ----------
    custom_csv : Path
        Adapted predictions.
    inputs : Path
        Official ground truth and species peptide sets.
    source : Path
        Pinned official ProteoBench git checkout.
    output : Path
        Output directory for metrics and intermediate table.
    commit : str
        Required ProteoBench commit.

    Returns
    -------
    dict
        All official mass/exact variants and species metrics.
    """
    parsing, scoring, datapoints = _official_modules(source, commit)
    parsing.GROUND_TRUTH_DIR_SERVER = str(inputs.resolve())
    scoring.PEPTIDE_SETS_DIR_SERVER = str(inputs.resolve())
    settings = source / "proteobench/io/parsing/io_parse_settings/denovo/DDA/HCD"
    parser = parsing.ParseSettingsBuilder(str(settings), "denovo_DDA_HCD").build_parser("Custom")
    predictions = pd.read_csv(custom_csv, keep_default_na=False)
    if predictions["spectrum_id"].duplicated().any():
        raise ValueError("Duplicate official prediction identifiers")
    standard = parser.convert_to_standard_format(predictions)
    intermediate = scoring.DenovoScores().generate_intermediate(standard)
    aggregator = datapoints.DenovoDatapoint()
    metrics = {"official_commit": commit, "spectra": len(intermediate), "prediction_sha256": file_sha256(custom_csv)}
    metrics["environment"] = {
        "python": sys.version,
        "packages": {
            name: version(name) for name in ("proteobench", "numpy", "pandas", "scipy", "pyteomics", "psm-utils")
        },
    }
    for level in ("peptide", "aa"):
        metrics[level] = {"mass": aggregator.get_metrics(intermediate, level=level, evaluation="mass")}
        for suffix, flags in scoring.AMBIGUITY_COMBOS.items():
            metrics[level]["exact" + suffix] = aggregator.get_metrics(
                intermediate, level=level, evaluation="exact", **flags
            )
    metrics["species"] = {
        name: {"spectra": len(group), "mass": aggregator.get_metrics(group, "peptide", "mass")}
        for name, group in intermediate.groupby("collection", sort=True)
    }
    metrics["in_depth"] = aggregator.get_indepth_metrics(intermediate)
    output.mkdir(parents=True, exist_ok=True)
    intermediate.to_pickle(output / "official_intermediate.pkl.gz", compression="gzip")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_value) + "\n")
    return metrics


@app.command()
def adapt(
    predictions: Annotated[list[Path], typer.Option(exists=True)],
    alphabet_contract: Annotated[Path, typer.Option(exists=True)],
    output: Path = Path("outputs/proteobench/predictions/dda_custom.csv"),
) -> None:
    """Convert beam-zero predictions into the official Custom CSV format."""
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output.parent / "dda.log")
    alphabet = load_alphabet_contract(alphabet_contract)
    frame = pd.concat([pd.read_csv(path) for path in predictions], ignore_index=True)
    adapt_predictions(frame, alphabet.idx_to_tok).to_csv(output, index=False)


@app.command()
def score(
    custom_csv: Annotated[Path, typer.Option(exists=True)],
    inputs: Annotated[Path, typer.Option(exists=True)],
    source: Annotated[Path, typer.Option(exists=True)],
    output: Path = Path("outputs/proteobench/results/dda"),
    commit: str = PROTEOBENCH_COMMIT,
) -> None:
    """Calculate official metrics with the complete fixed ground-truth denominator."""
    output.mkdir(parents=True, exist_ok=True)
    configure_logging(output / "dda.log")
    metrics = score_official(custom_csv, inputs, source, output, commit)
    logger.info("Official peptide mass metrics: {}", metrics["peptide"]["mass"])


if __name__ == "__main__":
    app()
