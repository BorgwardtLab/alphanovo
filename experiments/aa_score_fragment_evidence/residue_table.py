"""Per-residue confidence of the confidence head beside the fragment evidence at each residue.

The command decodes one HDF spectrum file with a checkpoint that holds a confidence head, as
``scripts/inference.py`` does, and writes two tables under ``<output_dir>/<file stem>/``:

``candidates.parquet``
    One row per candidate the head scores, the best ``n_candidates`` of every spectrum.
``residues.parquet``
    One row per residue of those candidates: the head's probability that the residue is right (``aa_score``),
    the teacher-forced log-probability and entropy of both decoders, which the head reads, and the matched
    fragment intensity of the cleavage sites on either side.

Residue ``r`` of a candidate with ``n`` residues (1-based, N to C) lies between cleavage sites ``r - 1`` and
``r``. Sites are numbered 1 to ``n - 1`` from the N terminus, so the first and the last residue have one
flanking site. Standalone terminal-modification tokens are not residues and have no row. Site intensities come
from the annotation behind ``sequence_with_bags`` (``CHARGED_FRAG_TYPES`` within ``FRAGMENT_MASS_TOL_PPM``),
summed over all ion types or over b and y ions without losses, relative to the spectrum's total intensity.
A site is covered when its intensity is above zero.

Labels come from reference PSMs kept apart from the spectra, so only spectra with a trusted reference are
labelled, with the residue alignment the head was fitted with.
"""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Annotated, Any, Self

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import typer
import yaml
from alphabase.spectral_library.flat import SpecLibFlat
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.constants import CHARGED_FRAG_TYPES
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.confidence_head import (
    TOKEN_FEATURE_NAMES,
    ConfidenceHeadLabelConfig,
    candidate_labels,
    stacked,
)
from alphanovo.peptides.errors import UnsupportedPeptideEncodingError
from alphanovo.runtime import ModelController
from alphanovo.tokenizers import Alphabet
from alphanovo.tokenizers.direction import DECODER_DIRECTIONS
from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_MODIFIED
from alphanovo.utils.io import resolve_peak_paths
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.prediction_speclib_writer import (
    CANDIDATE_IDENTITY,
    SPECTRUM_IDENTITY,
    annotate_predictions,
    decode_prediction_table,
)

EXPERIMENT_DIR = Path(__file__).parent
DEFAULT_CONFIG = EXPERIMENT_DIR / "config.yaml"
BY_FRAGMENT_TYPES = ("b_z1", "b_z2", "y_z1", "y_z2")
SITE_COLUMNS = ("site_left_intensity", "site_right_intensity", "site_left_intensity_by", "site_right_intensity_by")

if not set(BY_FRAGMENT_TYPES) <= set(CHARGED_FRAG_TYPES):
    raise RuntimeError(f"{BY_FRAGMENT_TYPES} are not all among CHARGED_FRAG_TYPES {CHARGED_FRAG_TYPES}.")
if TOKEN_FEATURE_NAMES[:2] != tuple(f"{direction}_log_probability" for direction in DECODER_DIRECTIONS):
    raise RuntimeError(f"TOKEN_FEATURE_NAMES {TOKEN_FEATURE_NAMES} do not start with one log-probability per decoder.")


def load_config(path: Path) -> dict[str, Any]:
    """Read the experiment configuration."""
    with path.open() as stream:
        return yaml.safe_load(stream)


def inference_config(checkpoint: Path, overrides: list[str]) -> DictConfig:
    """Compose ``config/inference.yaml`` for ``checkpoint`` with the given overrides."""
    with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
        return compose(config_name="inference", overrides=[f"inference.model.checkpoint={checkpoint}", *overrides])


def spectra_output_dir(config: dict[str, Any], name: str) -> Path:
    """Directory of the tables of the spectra ``name``, created if missing."""
    output_dir = here() / config["output_dir"] / name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def spectrum_paths(config: dict[str, Any], name: str) -> list[Path]:
    """HDF files of the spectra ``name``."""
    paths, _ = resolve_peak_paths(config["spectra"][name]["path"])
    return paths


def load_model_and_spectra(
    config: dict[str, Any], name: str, overrides: list[str]
) -> tuple[ModelController, InMemoryDataset]:
    """Load the configured checkpoint for inference and the spectra ``name`` into memory."""
    controller = ModelController(
        inference_config(
            Path(config["checkpoint"]),
            [
                *config["decode_overrides"],
                f"logs.path={spectra_output_dir(config, name) / 'lightning'}",
                *overrides,
            ],
        )
    )
    controller.prepare_inference()
    controller.initialize_data_module(test_paths=[str(path) for path in spectrum_paths(config, name)])
    controller.datamodule.setup(stage="predict")
    dataset = controller.datamodule.test_dataset
    if not isinstance(dataset, InMemoryDataset):
        raise TypeError(f"Annotation needs the spectra in memory (HDF input), got {type(dataset).__name__}.")
    return controller, dataset


def residue_token_mask(tokens: np.ndarray, alphabet: Alphabet) -> np.ndarray:
    """Positions of ``tokens`` that are residues: neither special tokens nor standalone terminal modifications."""
    return ~np.isin(tokens, sorted(alphabet.special_indices | alphabet.unmapped_modification_indices))


class HeadEvidence(pl.LightningModule):
    """Predict-only module that decodes as ``AlphaNovo.predict_step`` does and keeps what the head read.

    Each prediction holds, for one batch, the dataset row of every spectrum and, for its scored candidates, the
    tokens, the head's residue and candidate probabilities, the decoders' token features, the decode score and
    the generating decoder.

    Parameters
    ----------
    model : AlphaNovo
        Trained model with a confidence head.
    """

    def __init__(self, model: AlphaNovo) -> None:
        super().__init__()
        if model.confidence_head is None:
            raise ValueError("The checkpoint holds no confidence head; fit one with scripts/fit_confidence_head.py.")
        self.model = model

    def predict_step(self, batch: BatchDict, *_args: Any) -> dict[str, torch.Tensor]:
        """Decode one batch and score its best candidates with the head."""
        model = self.model
        head = model.confidence_head
        batch = {**batch, "gt_tokens": None}
        output, evidence = model.decode_with_evidence(
            batch, int(head.n_candidates), log_probability_min=head.feature_config.log_probability_min
        )
        calibrated_score, residue_probability = head.confidence(
            evidence,
            output.prediction,
            output.conf,
            output.chosen_direction,
            batch["precursors"],
            model.alphabet,
            model.isotope_error_range,
        )
        n_spectra, best, length = evidence.tokens.shape
        return {
            "rows": batch["spec_idx"].cpu(),
            "tokens": evidence.tokens.cpu(),
            "aa_scores": residue_probability.reshape(n_spectra, -1, residue_probability.size(-1))[:, :best, :length]
            .float()
            .cpu(),
            "token_features": evidence.token_features.float().cpu(),
            "calibrated_score": calibrated_score.reshape(n_spectra, -1)[:, :best].float().cpu(),
            "uncalibrated_score": output.conf.reshape(n_spectra, -1)[:, :best].float().cpu(),
            "generating_direction": output.chosen_direction.reshape(n_spectra, -1)[:, :best].cpu(),
            "charge": batch["precursors"][:, 1].round().long().cpu(),
        }


@dataclass
class HeadOutputs:
    """Outputs of :class:`HeadEvidence` for ``S`` spectra with ``N`` scored candidates of ``L`` tokens each."""

    rows: np.ndarray
    tokens: np.ndarray
    aa_scores: np.ndarray
    token_features: np.ndarray
    calibrated_score: np.ndarray
    uncalibrated_score: np.ndarray
    generating_direction: np.ndarray
    charge: np.ndarray

    @classmethod
    def concat(cls, batches: list[dict[str, torch.Tensor]], padding_idx: int) -> Self:
        """Join the batches, padded to the longest candidate, in the order of the dataset rows."""
        parts = {name: [batch[name] for batch in batches] for name in batches[0]}
        padding = {"tokens": padding_idx, "aa_scores": 0.0, "token_features": 0.0}
        joined = {
            name: (stacked(values, padding[name]) if name in padding else torch.cat(values)).numpy()
            for name, values in parts.items()
        }
        order = np.argsort(joined["rows"], kind="stable")
        return cls(**{name: values[order] for name, values in joined.items()})

    def select(self, index: slice) -> Self:
        """Outputs of the spectra at ``index``."""
        return type(self)(**{field.name: getattr(self, field.name)[index] for field in fields(self)})


@dataclass
class SpectrumFile:
    """One decoded spectrum file: its spectra, their identities and total intensities, and their references."""

    source: SpecLibFlat
    identity: pd.DataFrame
    total_intensity: np.ndarray
    references: dict[int, list[int]]


def total_intensity(source: SpecLibFlat) -> np.ndarray:
    """Summed peak intensity of every spectrum of ``source``, in the order of its precursor rows."""
    cumulative = np.concatenate(([0.0], np.cumsum(source.fragment_df["intensity"].to_numpy(dtype=np.float64))))
    precursors = source.precursor_df
    return (
        cumulative[precursors["flat_frag_stop_idx"].to_numpy()]
        - cumulative[precursors["flat_frag_start_idx"].to_numpy()]
    )


def stored_positions(paths: list[Path]) -> pd.DataFrame:
    """``source_file``, ``spec_idx`` and ``source_input_position`` of every spectrum the files store."""
    frames = []
    for path in paths:
        library = SpecLibFlat()
        library.load_hdf(str(path), load_mod_seq=False)
        frames.append(library.precursor_df[["source_file", "spec_idx", "source_input_position"]])
    return pd.concat(frames, ignore_index=True)


def reference_tokens(
    references: pd.DataFrame, stored_positions: pd.DataFrame, identity: pd.DataFrame, alphabet: Alphabet
) -> dict[int, list[int]]:
    """Encode the reference peptide of every dataset row that has one.

    Parameters
    ----------
    references : pd.DataFrame
        Reference PSMs of one spectrum file: ``source_file``, ``source_input_position``, ``sequence``, ``mods``
        and ``mod_sites``.
    stored_positions : pd.DataFrame
        ``source_file``, ``spec_idx`` and ``source_input_position`` of every spectrum the file stores.
    identity : pd.DataFrame
        ``source_file`` and ``spec_idx`` of every dataset row.
    alphabet : Alphabet
        Vocabulary of the checkpoint.

    Returns
    -------
    dict[int, list[int]]
        Reference tokens by dataset row. References outside the vocabulary are left out and counted in the log.
    """
    located = references.merge(
        stored_positions, on=["source_file", "source_input_position"], how="left", validate="one_to_one"
    )
    if located["spec_idx"].isna().any():
        missing = located.loc[located["spec_idx"].isna(), ["source_file", "source_input_position"]]
        raise ValueError(
            f"{len(missing)} references name no stored spectrum, e.g. {missing.head(3).to_dict('records')}"
        )
    located["spec_idx"] = located["spec_idx"].astype(identity["spec_idx"].dtype)
    rows = identity.reset_index(names="row").merge(located, on=SPECTRUM_IDENTITY, how="inner", validate="one_to_one")
    encoded: dict[int, list[int]] = {}
    unsupported = 0
    for row, sequence, mods, mod_sites in zip(
        rows["row"], rows["sequence"], rows["mods"], rows["mod_sites"], strict=True
    ):
        try:
            encoded[int(row)] = alphabet.encode(sequence, mods, str(mod_sites))
        except UnsupportedPeptideEncodingError:
            unsupported += 1
    logger.info(
        "References: {:,} kept, {:,} among the dataset spectra, {:,} encoded, {:,} outside the vocabulary.",
        len(references),
        len(rows),
        len(encoded),
        unsupported,
    )
    return encoded


def site_intensities(library: SpecLibFlat) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Matched intensity of every cleavage site of the annotated candidates.

    Parameters
    ----------
    library : SpecLibFlat
        Output of ``annotate_predictions(build_speclib=True)``. Candidate ``i`` owns the rows
        ``frag_start_idx:frag_stop_idx`` of its dense fragment tables, one row per cleavage site from the N terminus.

    Returns
    -------
    candidates : pd.DataFrame
        Candidate identity and the first site row of every candidate.
    all_ions, by_ions : np.ndarray
        Intensity of every site row, summed over ``CHARGED_FRAG_TYPES`` and over ``BY_FRAGMENT_TYPES``.

    Raises
    ------
    ValueError
        If the covered sites do not reproduce the annotation's ``sequence_coverage``.
    """
    intensity = library.fragment_intensity_df
    all_ions = intensity.to_numpy(dtype=np.float64).sum(axis=1)
    by_ions = intensity[list(BY_FRAGMENT_TYPES)].to_numpy(dtype=np.float64).sum(axis=1)
    candidates = library.precursor_df[[*CANDIDATE_IDENTITY, "frag_start_idx", "frag_stop_idx", "sequence_coverage"]]
    starts, stops = candidates["frag_start_idx"].to_numpy(), candidates["frag_stop_idx"].to_numpy()
    covered = np.concatenate(([0], np.cumsum(all_ions > 0)))
    sites = stops - starts
    coverage = np.divide(
        covered[stops] - covered[starts], sites, out=np.full(len(sites), np.nan), where=sites > 0, dtype=np.float64
    )
    if not np.allclose(coverage, candidates["sequence_coverage"].to_numpy(), rtol=0.0, atol=1e-9, equal_nan=True):
        raise ValueError("Covered sites differ from the sequence coverage of the fragment annotation.")
    return candidates[[*CANDIDATE_IDENTITY, "frag_start_idx"]], all_ions, by_ions


def flanking_site_intensities(
    residue_index: np.ndarray,
    n_residues: np.ndarray,
    first_site_row: np.ndarray,
    site_intensity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Intensity of the sites left (N-terminal) and right (C-terminal) of every residue.

    Parameters
    ----------
    residue_index : np.ndarray
        1-based position of every residue in its candidate.
    n_residues : np.ndarray
        Residue count of the candidate of every residue.
    first_site_row : np.ndarray
        Row of site 1 of the candidate of every residue in ``site_intensity``, NaN for candidates without annotation.
    site_intensity : np.ndarray
        Intensity of every site row.

    Returns
    -------
    left, right : np.ndarray
        Intensity of sites ``residue_index - 1`` and ``residue_index``, NaN where the site does not exist or the
        candidate has no annotation.
    """
    annotated = ~np.isnan(first_site_row)
    first = np.where(annotated, first_site_row, 0).astype(np.int64)

    def at_site(site: np.ndarray) -> np.ndarray:
        valid = annotated & (site >= 1) & (site <= n_residues - 1)
        values = site_intensity[np.where(valid, first + site - 1, 0)] if len(site_intensity) else np.zeros(len(site))
        return np.where(valid, values, np.nan)

    return at_site(residue_index - 1), at_site(residue_index)


def block_tables(
    outputs: HeadOutputs,
    spectrum_file: SpectrumFile,
    alphabet: Alphabet,
    label_config: ConfidenceHeadLabelConfig,
    workers: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Candidate and residue tables of one block of spectra.

    Returns
    -------
    candidates, residues : pd.DataFrame
        One row per scored candidate with at least one residue and no mask token, and one row per residue of
        those candidates.
    """
    residue_mask = residue_token_mask(outputs.tokens, alphabet)
    terminal_mask = np.isin(outputs.tokens, sorted(alphabet.unmapped_modification_indices))
    # Unconstrained decoding can emit the training-only mask token, which has no residue to annotate.
    masked = (outputs.tokens == alphabet.mask_idx).any(axis=-1)
    if masked.any():
        logger.warning("Leaving out {:,} candidates that hold a <mask> token.", int(masked.sum()))
    spectrum, rank = np.nonzero(residue_mask.any(axis=-1) & ~masked)
    tokens = outputs.tokens[spectrum, rank]
    mask = residue_mask[spectrum, rank]
    n_residues = mask.sum(axis=-1)
    identity = spectrum_file.identity.iloc[outputs.rows[spectrum]].reset_index(drop=True)
    predictions = identity.assign(
        beam_rank=rank,
        peptide_prediction=[row[row != alphabet.padding_idx].tolist() for row in tokens],
    )
    decoded = decode_prediction_table(predictions, alphabet)
    differ = decoded["sequence"].str.len().to_numpy() != n_residues
    if differ.any():
        examples = [
            (alphabet.decode(row), int(count), sequence)
            for row, count, sequence in zip(
                predictions.loc[differ, "peptide_prediction"].head(5),
                n_residues[differ][:5],
                decoded.loc[differ, "sequence"].head(5),
                strict=True,
            )
        ]
        raise ValueError(
            f"Residue tokens and decoded residues differ for {int(differ.sum())} candidates; "
            f"(tokens, residue tokens, decoded sequence) of the first: {examples}"
        )
    annotations, library = annotate_predictions(
        predictions=predictions, decoded=decoded, speclib_flat=spectrum_file.source, workers=workers, build_speclib=True
    )
    if library is None:
        site_rows, all_ions, by_ions = (
            pd.DataFrame(columns=[*CANDIDATE_IDENTITY, "frag_start_idx"]),
            np.empty(0),
            np.empty(0),
        )
    else:
        site_rows, all_ions, by_ions = site_intensities(library)

    labelled = np.array([row in spectrum_file.references for row in outputs.rows])
    residue_correct = np.zeros(outputs.tokens.shape, dtype=bool)
    correct = np.zeros(outputs.calibrated_score.shape, dtype=bool)
    if labelled.any():
        targets = [torch.tensor(spectrum_file.references[row]) for row in outputs.rows[labelled]]
        residue_correct[labelled], correct[labelled] = (
            labels.numpy()
            for labels in candidate_labels(
                alphabet,
                torch.from_numpy(outputs.tokens[labelled]),
                torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=alphabet.padding_idx),
                label_config=label_config,
            )
        )
    candidate_labelled = labelled[spectrum]
    uncalibrated_score = outputs.uncalibrated_score[spectrum, rank]
    candidates = predictions[CANDIDATE_IDENTITY].assign(
        tokens=predictions["peptide_prediction"],
        peptide=decoded[PREDICTION_COLUMN_PEPTIDE_MODIFIED].to_numpy(),
        sequence=decoded["sequence"].to_numpy(),
        mods=decoded["mods"].to_numpy(),
        mod_sites=decoded["mod_sites"].to_numpy(),
        n_residues=n_residues,
        n_terminal_modification_tokens=terminal_mask[spectrum, rank].sum(axis=-1),
        charge=outputs.charge[spectrum],
        calibrated_score=outputs.calibrated_score[spectrum, rank],
        uncalibrated_score=uncalibrated_score,
        # The head reads a candidate as matching its precursor where the decode did not lower its score.
        matches_precursor=uncalibrated_score > 0,
        generating_direction=np.asarray(DECODER_DIRECTIONS)[outputs.generating_direction[spectrum, rank]],
        candidate_correct=pd.arrays.BooleanArray(correct[spectrum, rank], ~candidate_labelled),
        reference=[
            alphabet.decode(spectrum_file.references[row]) if row in spectrum_file.references else None
            for row in outputs.rows[spectrum]
        ],
    )
    candidates = candidates.merge(
        annotations[[*CANDIDATE_IDENTITY, "sequence_coverage", "pif"]],
        on=CANDIDATE_IDENTITY,
        how="left",
        validate="one_to_one",
    )

    candidate, position = np.nonzero(mask)
    residue_index = np.cumsum(mask, axis=-1)[candidate, position]
    residue_n = n_residues[candidate]
    first_site_row = (
        predictions[CANDIDATE_IDENTITY]
        .merge(site_rows, on=CANDIDATE_IDENTITY, how="left", validate="one_to_one")["frag_start_idx"]
        .to_numpy(dtype=np.float64)[candidate]
    )
    spectrum_total = spectrum_file.total_intensity[outputs.rows[spectrum]][candidate]
    flanks = [
        side / spectrum_total
        for ions in (all_ions, by_ions)
        for side in flanking_site_intensities(residue_index, residue_n, first_site_row, ions)
    ]
    token_features = outputs.token_features[spectrum, rank][candidate, position]
    generating = outputs.generating_direction[spectrum, rank][candidate]
    vocabulary = np.asarray([alphabet.idx_to_tok[index] for index in range(alphabet.vocab_size)])
    residues = pd.DataFrame(
        {
            "source_file": predictions["source_file"].to_numpy()[candidate],
            "spec_idx": predictions["spec_idx"].to_numpy()[candidate],
            "beam_rank": rank[candidate],
            "residue_index": residue_index,
            "n_residues": residue_n,
            "residue": vocabulary[tokens[candidate, position]],
            "aa_score": outputs.aa_scores[spectrum, rank][candidate, position],
            **{name: token_features[:, index] for index, name in enumerate(TOKEN_FEATURE_NAMES)},
            "generating_log_probability": token_features[np.arange(len(candidate)), generating],
            **dict(zip(SITE_COLUMNS, flanks, strict=True)),
            "residue_correct": pd.arrays.BooleanArray(
                residue_correct[spectrum, rank][candidate, position], ~candidate_labelled[candidate]
            ),
        }
    )
    return candidates, residues


class ParquetParts:
    """Write blocks of one table into one Parquet file, with the schema of the first block."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._writer: pq.ParquetWriter | None = None

    def write(self, frame: pd.DataFrame) -> None:
        """Append one block."""
        if self._writer is None:
            table = pa.Table.from_pandas(frame, preserve_index=False)
            self._writer = pq.ParquetWriter(self.path, table.schema)
        else:
            table = pa.Table.from_pandas(frame, schema=self._writer.schema, preserve_index=False)
        self._writer.write_table(table)

    def close(self) -> None:
        """Finish the file."""
        if self._writer is None:
            raise RuntimeError(f"No block was written to {self.path}.")
        self._writer.close()


app = typer.Typer(add_completion=False)


@app.command()
def main(
    name: Annotated[str, typer.Argument(help="Spectra named in the configuration's spectra mapping.")],
    config_path: Annotated[Path, typer.Option("--config", help="Experiment configuration.")] = DEFAULT_CONFIG,
    override: Annotated[
        list[str] | None, typer.Option(help="Further Hydra override of config/inference.yaml; repeatable.")
    ] = None,
    annotation_workers: Annotated[int, typer.Option(help="CPU threads of the fragment annotation.")] = 1,
    block_spectra: Annotated[int, typer.Option(help="Spectra annotated and written together.")] = 2500,
) -> None:
    """Decode the spectra NAME with the configured checkpoint and write their candidate and residue tables."""
    config = load_config(config_path)
    output_dir = spectra_output_dir(config, name)
    configure_logging(output_dir / "residue_table.log")
    controller, dataset = load_model_and_spectra(config, name, override or [])
    inference = controller.config
    alphabet = controller.model.alphabet
    batches = controller.trainer.predict(
        HeadEvidence(controller.model), dataloaders=controller.datamodule.predict_dataloader(include_labels=False)
    )
    outputs = HeadOutputs.concat(batches, alphabet.padding_idx)
    batches.clear()

    identity = dataset.spectrum_identity(np.arange(len(dataset)))
    input_file = config["spectra"][name]["references_input_file"]
    references = pd.read_parquet(config["references"])
    references = references[references["input_file"] == input_file]
    if references.empty:
        raise ValueError(f"{config['references']} holds no reference for input_file {input_file!r}.")
    spectrum_file = SpectrumFile(
        source=dataset.speclib_flat,
        identity=identity,
        total_intensity=total_intensity(dataset.speclib_flat),
        references=reference_tokens(references, stored_positions(spectrum_paths(config, name)), identity, alphabet),
    )
    label_config = ConfidenceHeadLabelConfig.from_mapping(inference.confidence_head.labels)
    candidate_parts = ParquetParts(output_dir / "candidates.parquet")
    residue_parts = ParquetParts(output_dir / "residues.parquet")
    for start in range(0, len(outputs.rows), block_spectra):
        candidates, residues = block_tables(
            outputs.select(slice(start, start + block_spectra)),
            spectrum_file,
            alphabet,
            label_config,
            annotation_workers,
        )
        candidate_parts.write(candidates)
        residue_parts.write(residues)
        logger.info(
            "Spectra {:,} to {:,} of {:,}: {:,} candidates, {:,} residues.",
            start,
            min(start + block_spectra, len(outputs.rows)),
            len(outputs.rows),
            len(candidates),
            len(residues),
        )
    candidate_parts.close()
    residue_parts.close()
    logger.info("Wrote {} and {}.", candidate_parts.path, residue_parts.path)


if __name__ == "__main__":
    app()
