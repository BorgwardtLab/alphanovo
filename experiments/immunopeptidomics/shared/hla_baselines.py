"""Run the species-benchmark baselines that never ran on the PXD006939 HLA benchmarks.

Five models in ``experiments/benchmark/config/models.yaml`` have predictions on every species cell
but on neither HLA benchmark: AdaNovo, ContraNovo, RefineNovo, pi-HelixNovo and pi-HelixNovo 2. They
are driven here through the benchmark registry rather than through a new per-model script, so each
one keeps the author-recommended decoding settings, checkpoint and pixi environment it already uses
in the species suite.

Two commands drive the campaign:

``manifest``
    Emit one TSV row per (model, run) still missing a prediction CSV. ``--arch`` splits the rows by
    the GPU generation a model's runtime supports, because pi-HelixNovo and pi-HelixNovo 2 pin
    torch 1.13.1+cu117 and cannot run on Hopper at all.

``adapt``
    Convert one raw benchmark output into the ``{rawbase}_predictions.csv`` schema
    ``shared/eval.load_predictions`` reads.

Spectrum identity is the delicate part. The HLA MGFs hold a labelled *subset* of each run, so their
``TITLE=Index=N`` values are the original spectrum indices and are not contiguous (a run starts at
Index=4, 6, 8, ... rather than 0, 1, 2). Every CSV-emitting benchmark model echoes the MGF title
verbatim, so those rows carry the true ``spec_idx`` and survive any reordering the model does.
:func:`resolve_spec_idx` uses them only after proving they are exactly the MGF's own index set, and
otherwise falls back to file position; anything else raises rather than silently mis-joining
predictions to ground truth, because a wrong join is indistinguishable from a weak model downstream.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.external_to_predictions import (
    mgf_pos_to_specidx,
    parse_casanovo,
    strip_mods,
)

IMMUNO = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics")

#: The prediction column is ``prediction`` for every CSV baseline here; only the score name differs.
_SCORE_COLUMN = {
    "contranovo": "score",
    "refinenovo": "score",
    "helixnovo": "log_probs",
    "helixnovo2": "score",
}
#: The column each model echoes the MGF ``TITLE=`` line into.
_TITLE_COLUMN = {
    "contranovo": "spectrum_id",
    "refinenovo": "title",
    "helixnovo": "title",
    "helixnovo2": "title",
}

#: HLA model key -> name in ``experiments/benchmark/config/models.yaml``.
REGISTRY_NAME = {
    "adanovo": "AdaNovo",
    "contranovo": "ContraNovo",
    "refinenovo": "RefineNovo",
    "helixnovo": "PiHelixNovo",
    "helixnovo2": "PiHelixNovo2",
}
#: torch 1.13.1+cu117 ships cubins up to sm_86 and no PTX, so these two decode to garbage on an
#: sm_90 Hopper card. sm_89 (L40S) and sm_75 (RTX 5000) run the sm_86 cubins; H100 does not.
PRE_HOPPER_MODELS = frozenset({"helixnovo", "helixnovo2"})


@dataclass(frozen=True)
class HlaBench:
    """One PXD006939 HLA benchmark: its labelled MGFs and where predictions belong.

    Attributes
    ----------
    mgf_dir : pathlib.Path
        Labelled-spectrum MGFs, one per run, named ``{rawbase}.mgf``.
    raw_dir : pathlib.Path
        Staging root for untouched benchmark-format model output.
    """

    mgf_dir: Path
    raw_dir: Path
    _pred_template: str

    def prediction_dir(self, model: str) -> Path:
        """Directory holding ``{rawbase}_predictions.csv`` for one model."""
        return Path(self._pred_template.format(model=model))

    def rawbases(self) -> list[str]:
        """Every run in this benchmark, largest MGF first so the long tasks start first."""
        mgfs = sorted(self.mgf_dir.glob("*.mgf"), key=lambda p: p.stat().st_size, reverse=True)
        return [p.stem for p in mgfs]


_HLA1 = IMMUNO / "pxd6939_hla1_bench"


def _external_bench(dataset: str) -> HlaBench:
    """One ``external_bench/<dataset>`` benchmark; all three share an identical layout."""
    root = IMMUNO / "external_bench" / dataset
    return HlaBench(
        mgf_dir=root / "mgf",
        raw_dir=root / "raw_baselines",
        _pred_template=str(root / "predictions/{model}"),
    )


# CAPTAn and Abelin carry the same non-contiguous ``TITLE=Index=N`` labelled-subset convention as
# PXD006939, verified against their MGFs, so the adapter needs no per-benchmark special case.
BENCHES = {
    "hla1": HlaBench(
        mgf_dir=_HLA1 / "mgf_labeled",
        raw_dir=_HLA1 / "raw_baselines",
        _pred_template=str(_HLA1 / "predictions_{model}"),
    ),
    "hla2": _external_bench("pxd6939"),
    "captan": _external_bench("captan"),
    "abelin": _external_bench("abelin"),
}

app = typer.Typer(add_completion=False, help=__doc__)


def raw_output(bench: HlaBench, model: str, rawbase: str) -> Path:
    """Where the untouched benchmark-format output for one (model, run) is staged."""
    suffix = "mztab" if model == "adanovo" else "csv"
    return bench.raw_dir / model / f"{rawbase}.{suffix}"


def resolve_spec_idx(titles: pd.Series, mgf: Path) -> pd.Series:
    """Map a model's per-row title to the MGF's own spectrum index.

    Parameters
    ----------
    titles : pandas.Series
        The model's echoed ``TITLE=`` values, one per output row, in output order.
    mgf : pathlib.Path
        The MGF the model was run on.

    Returns
    -------
    pandas.Series
        ``spec_idx`` aligned to ``titles``.

    Raises
    ------
    ValueError
        If the row count disagrees with the MGF, or the parsed indices are neither the MGF's own
        index set nor a plain positional enumeration.

    Example
    -------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import pandas as pd
    >>> from experiments.immunopeptidomics.shared.hla_baselines import resolve_spec_idx
    >>> with tempfile.NamedTemporaryFile("w", suffix=".mgf", delete=False) as handle:
    ...     _ = handle.write("BEGIN IONS\\nTITLE=Index=4\\nEND IONS\\nBEGIN IONS\\nTITLE=Index=9\\nEND IONS\\n")
    >>> resolve_spec_idx(pd.Series(["Index=9", "Index=4"]), Path(handle.name)).tolist()
    [9, 4]
    >>> Path(handle.name).unlink()
    """
    expected = mgf_pos_to_specidx(str(mgf))
    if len(titles) != len(expected):
        raise ValueError(f"{mgf.name}: model emitted {len(titles)} rows for {len(expected)} spectra")
    parsed = titles.astype(str).str.extract(r"Index=(\d+)", expand=False)
    if parsed.isna().any():
        raise ValueError(f"{mgf.name}: {int(parsed.isna().sum())} rows carry no Index= token")
    parsed = parsed.astype(int)
    if sorted(parsed) == sorted(expected):
        return parsed
    if sorted(parsed) == list(range(len(expected))):
        return pd.Series([expected[position] for position in parsed], index=parsed.index)
    raise ValueError(
        f"{mgf.name}: emitted indices match neither the MGF index set nor 0..n-1 "
        f"(first emitted {parsed.head(3).tolist()}, first expected {expected[:3]})"
    )


def parse_benchmark_csv(path: Path, model: str, mgf: Path) -> pd.DataFrame:
    """Read one benchmark CSV baseline into ``[spec_idx, score, peptide]``."""
    frame = pd.read_csv(path)
    title_column, score_column = _TITLE_COLUMN[model], _SCORE_COLUMN[model]
    missing = {title_column, score_column, "prediction"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return pd.DataFrame(
        {
            "spec_idx": resolve_spec_idx(frame[title_column], mgf),
            "score": pd.to_numeric(frame[score_column], errors="coerce"),
            "peptide": frame["prediction"].fillna("").map(strip_mods),
        }
    )


def parse_benchmark_mztab(path: Path, mgf: Path) -> pd.DataFrame:
    """Read AdaNovo's Casanovo-style mzTab into ``[spec_idx, score, peptide]``.

    AdaNovo writes no MGF title, only a per-``ms_run`` position, so this mapping is positional.
    """
    frame = parse_casanovo(str(path))
    expected = mgf_pos_to_specidx(str(mgf))
    in_range = frame[(frame["pos"] >= 0) & (frame["pos"] < len(expected))]
    if len(in_range) != len(frame):
        raise ValueError(f"{path}: {len(frame) - len(in_range)} rows fall outside {mgf.name}")
    return pd.DataFrame(
        {
            "spec_idx": [expected[position] for position in in_range["pos"]],
            "score": pd.to_numeric(in_range["score"], errors="coerce"),
            "peptide": in_range["pep"].fillna("").map(strip_mods),
        }
    )


def adapt_one(bench_key: str, model: str, rawbase: str) -> int:
    """Convert one staged benchmark output into the HLA predictions schema; return row count."""
    target = BENCHES[bench_key]
    mgf = target.mgf_dir / f"{rawbase}.mgf"
    source = raw_output(target, model, rawbase)
    frame = parse_benchmark_mztab(source, mgf) if model == "adanovo" else parse_benchmark_csv(source, model, mgf)
    frame = frame[frame["peptide"].str.len() > 0].rename(
        columns={"peptide": "peptide_prediction_detokenized_unmodified"}
    )
    destination = target.prediction_dir(model)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"{rawbase}_predictions.csv"
    # Publish atomically: a half-written CSV read by a concurrent eval looks like a sparse model.
    with tempfile.NamedTemporaryFile("w", dir=destination, prefix=f".{output.name}.", delete=False) as handle:
        frame.to_csv(handle, index=False)
        staged = Path(handle.name)
    staged.replace(output)
    logger.info(f"{bench_key}/{model}/{rawbase}: {len(frame)} predictions -> {output}")
    return len(frame)


@app.command()
def adapt(bench: str, model: str, rawbase: str) -> None:
    """Convert one staged benchmark output into the HLA predictions schema."""
    adapt_one(bench, model, rawbase)


@app.command()
def manifest(
    output: Path = typer.Option(..., help="TSV written for the array driver."),
    arch: str = typer.Option("hopper", help="'hopper' for H100-capable models, 'pre_hopper' for the rest."),
    benches: str = typer.Option(
        "hla1,hla2,captan,abelin",
        help="Comma-separated benchmark keys. Safe to leave at the default: rows whose prediction "
        "CSV already exists are skipped, so a completed benchmark contributes nothing.",
    ),
) -> None:
    """Emit one row per (model, run) whose prediction CSV is still missing."""
    if arch not in ("hopper", "pre_hopper"):
        raise typer.BadParameter("arch must be 'hopper' or 'pre_hopper'")
    selected = PRE_HOPPER_MODELS if arch == "pre_hopper" else set(REGISTRY_NAME).difference(PRE_HOPPER_MODELS)
    rows = []
    for bench_key in benches.split(","):
        target = BENCHES[bench_key]
        for rawbase in target.rawbases():
            mgf = target.mgf_dir / f"{rawbase}.mgf"
            for model in sorted(selected):
                if (target.prediction_dir(model) / f"{rawbase}_predictions.csv").exists():
                    continue
                rows.append(
                    (
                        model,
                        REGISTRY_NAME[model],
                        bench_key,
                        rawbase,
                        str(mgf),
                        str(raw_output(target, model, rawbase)),
                        str(mgf.stat().st_size),
                    )
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join("\t".join(row) + "\n" for row in rows))
    logger.info(f"{arch}: {len(rows)} tasks -> {output}")
    typer.echo(len(rows))


@app.command()
def status() -> None:
    """Print per-benchmark, per-model prediction coverage against the expected run count."""
    for bench_key, target in BENCHES.items():
        runs = target.rawbases()
        logger.info(f"{bench_key}: {len(runs)} runs")
        for model in sorted(REGISTRY_NAME):
            done = sum((target.prediction_dir(model) / f"{run}_predictions.csv").exists() for run in runs)
            logger.info(f"  {model:12s} {done}/{len(runs)}")


if __name__ == "__main__":
    app()
