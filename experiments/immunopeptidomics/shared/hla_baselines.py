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
    consumed by the shared PTM-aware HLA scorer.

Spectrum identity is the delicate part. The HLA MGFs hold a labelled *subset* of each run, so their
``TITLE=Index=N`` values are the original spectrum indices and are not contiguous (a run starts at
Index=4, 6, 8, ... rather than 0, 1, 2). Every CSV-emitting benchmark model echoes the MGF title
verbatim, so those rows carry the true ``spec_idx`` and survive any reordering the model does.
:func:`resolve_spec_idx` uses them only after proving they are exactly the MGF's own index set, and
otherwise falls back to file position; anything else raises rather than silently mis-joining
predictions to ground truth, because a wrong join is indistinguishable from a weak model downstream.
"""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.external_to_predictions import (
    mgf_pos_to_specidx,
    parse_casanovo,
    prediction_frame,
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
    prediction_dirs: dict[str, Path] | None = None
    native_dirs: dict[str, Path] | None = None

    def prediction_dir(self, model: str) -> Path:
        """Directory holding ``{rawbase}_predictions.csv`` for one model."""
        if self.prediction_dirs is not None:
            return self.prediction_dirs[model]
        return Path(self._pred_template.format(model=model))

    def rawbases(self) -> list[str]:
        """Every run in this benchmark, largest MGF first so the long tasks start first."""
        mgfs = sorted(self.mgf_dir.glob("*.mgf"), key=lambda p: p.stat().st_size, reverse=True)
        return [p.stem for p in mgfs]


_HLA1 = IMMUNO / "pxd6939_hla1_bench"


def _external_bench(dataset: str) -> HlaBench:
    """The PXD006939 class-II native-output layout."""
    root = IMMUNO / "external_bench" / dataset
    return HlaBench(
        mgf_dir=root / "mgf",
        raw_dir=root / "raw_baselines",
        _pred_template=str(root / "predictions/{model}"),
    )


BENCHES = {
    "hla1": HlaBench(
        mgf_dir=_HLA1 / "mgf_labeled",
        raw_dir=_HLA1 / "raw_baselines",
        _pred_template=str(_HLA1 / "predictions_{model}"),
    ),
    "hla2": _external_bench("pxd6939"),
}


def _configured_benches(path: str) -> dict[str, HlaBench]:
    """Read an explicit campaign subset; never mix configured and historical roots."""
    keys = {
        "hla1_pxd6939": "hla1",
        "hla2_pxd6939": "hla2",
    }
    with open(path) as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not payload or set(payload) - set(keys):
        raise ValueError("HLA_CAMPAIGN_CONFIG must map known dataset keys to explicit campaign paths")
    benches = {}
    for dataset, config in payload.items():
        if not isinstance(config, dict) or not {"mgf_dir", "native_dirs", "pred_dirs"} <= set(config):
            raise ValueError(f"{dataset}: campaign requires mgf_dir, native_dirs and pred_dirs")
        for field in ("native_dirs", "pred_dirs"):
            paths = config[field]
            if not isinstance(paths, dict) or set(REGISTRY_NAME) - set(paths):
                raise ValueError(f"{dataset}: {field} must include all HLA baseline models")
            if any(not isinstance(value, str) or not value.strip() for value in paths.values()):
                raise ValueError(f"{dataset}: {field} contains an empty or non-string path")
        if not isinstance(config["mgf_dir"], str) or not config["mgf_dir"].strip():
            raise ValueError(f"{dataset}: mgf_dir must be a nonempty path")
        benches[keys[dataset]] = HlaBench(
            mgf_dir=Path(config["mgf_dir"]),
            raw_dir=Path(config["mgf_dir"]).parent,
            _pred_template="",
            prediction_dirs={model: Path(value) for model, value in config["pred_dirs"].items()},
            native_dirs={model: Path(value) for model, value in config["native_dirs"].items()},
        )
    return benches


if campaign_config := os.environ.get("HLA_CAMPAIGN_CONFIG"):
    BENCHES = _configured_benches(campaign_config)

app = typer.Typer(add_completion=False, help=__doc__)


def raw_output(bench: HlaBench, model: str, rawbase: str) -> Path:
    """Where the untouched benchmark-format output for one (model, run) is staged."""
    suffix = "mztab" if model == "adanovo" else "csv"
    directory = bench.native_dirs[model] if bench.native_dirs is not None else bench.raw_dir / model
    return directory / f"{rawbase}.{suffix}"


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
    frame = pd.read_csv(path, keep_default_na=False)
    title_column, score_column = _TITLE_COLUMN[model], _SCORE_COLUMN[model]
    missing = {title_column, score_column, "prediction"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return pd.DataFrame(
        {
            "spec_idx": resolve_spec_idx(frame[title_column], mgf),
            "score": pd.to_numeric(frame[score_column], errors="coerce"),
            "peptide": frame["prediction"],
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
            "peptide": in_range["pep"],
        }
    )


def adapt_one(bench_key: str, model: str, rawbase: str) -> int:
    """Convert one staged benchmark output into the HLA predictions schema; return row count."""
    target = BENCHES[bench_key]
    mgf = target.mgf_dir / f"{rawbase}.mgf"
    source = raw_output(target, model, rawbase)
    frame = parse_benchmark_mztab(source, mgf) if model == "adanovo" else parse_benchmark_csv(source, model, mgf)
    frame = prediction_frame(frame, "peptide")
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
        "",
        help="Comma-separated benchmark keys; default is every configured campaign benchmark.",
    ),
) -> None:
    """Emit one row per (model, run) whose prediction CSV is still missing."""
    if arch not in ("hopper", "pre_hopper"):
        raise typer.BadParameter("arch must be 'hopper' or 'pre_hopper'")
    selected = PRE_HOPPER_MODELS if arch == "pre_hopper" else set(REGISTRY_NAME).difference(PRE_HOPPER_MODELS)
    rows = []
    for bench_key in benches.split(",") if benches else BENCHES:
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
