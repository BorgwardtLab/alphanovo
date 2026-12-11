"""In silico peak edits: how the head's per-residue probability changes when one cleavage site loses its peaks.

For a sample of spectra whose first candidate is right, the peaks matched to one cleavage site of that candidate are
removed from the model's input, or scaled, and the spectrum's candidate list, kept as decoded, is scored again. Every
site with matched peaks among the model's input peaks is edited once per variant:

- removal of all its matched peaks, of its b ions, of its y ions, or of both, without neutral losses (``ions``);
- scaling of all its matched peaks by each of ``FACTORS`` (``factor``; removal has factor 0).

As a control, as many input peaks that match no fragment of the candidate are edited the same way. A pass without
an edit is the baseline.

Peaks are edited after the dataset's peak selection and intensity scaling (square root, then unit L2 norm per
spectrum), and the spectrum is not normalised again, so the remaining peaks reach the model unchanged and a factor
applies to the model's input intensity. The candidates keep their decode score and rank, which the head reads among
its candidate features; the teacher-forced token probabilities and decoder states are those of the changed spectrum.
A second head pass gives the first candidate the decode score it would have on the changed spectrum, the geometric
mean of its generating decoder's teacher-forced token probabilities (``*_rescored`` columns).

Writes ``ablation.parquet`` next to the residue table of the spectrum file: one row per pass and residue of the first
candidate, with the residue's offset from the edited site (residues ``s`` and ``s + 1`` flank site ``s`` and have
offsets -1 and +1).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
import typer
from alphabase.peptide.fragment import FRAGMENT_TYPES, UNANNOTATED_TYPE
from loguru import logger
from torch.utils.data import DataLoader, Dataset

from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.confidence_head import scored_tokens
from alphanovo.runtime import ModelController
from alphanovo.tokenizers import Alphabet
from alphanovo.tokenizers.direction import DECODER_DIRECTIONS
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.prediction_speclib_writer import (
    CANDIDATE_IDENTITY,
    SPECTRUM_IDENTITY,
    annotate_predictions,
)
from experiments.aa_score_fragment_evidence.residue_table import (
    DEFAULT_CONFIG,
    load_config,
    load_model_and_spectra,
    residue_token_mask,
    spectra_output_dir,
)

FACTORS = (0.1, 0.25, 0.5, 2.0)
ION_SERIES = ("all", "b", "y", "by")
SERIES_IDS = {FRAGMENT_TYPES["b"].series_id: "b", FRAGMENT_TYPES["y"].series_id: "y"}
EMPTY_MZ = np.empty(0, dtype=np.float32)


def sampled_spectra(candidates: pd.DataFrame, n_candidates: int, spectra_max: int, seed: int) -> pd.DataFrame:
    """Spectra whose first candidate is right and whose list holds all ``n_candidates`` candidates, sampled.

    Returns
    -------
    pd.DataFrame
        All candidates of the sampled spectra, ranked within each spectrum.
    """
    lists = candidates.groupby(SPECTRUM_IDENTITY, sort=False)["beam_rank"].agg(["count", "max"])
    complete = lists[(lists["count"] == n_candidates) & (lists["max"] == n_candidates - 1)].index
    first = candidates[candidates["beam_rank"] == 0].set_index(SPECTRUM_IDENTITY)
    eligible = first.index[first["candidate_correct"].fillna(value=False).to_numpy()].intersection(complete)
    chosen = pd.DataFrame(index=eligible).sample(n=min(spectra_max, len(eligible)), random_state=seed).index
    logger.info(
        "{:,} of {:,} spectra have a right first candidate and a full list; {:,} sampled.",
        len(eligible),
        len(lists),
        len(chosen),
    )
    picked = candidates.set_index(SPECTRUM_IDENTITY).loc[chosen].reset_index()
    return picked.sort_values([*SPECTRUM_IDENTITY, "beam_rank"], ignore_index=True)


def matched_peaks(first: pd.DataFrame, dataset: InMemoryDataset, workers: int) -> pd.DataFrame:
    """Every stored peak of the spectra of ``first`` with the cleavage site and ion of the candidate it matches.

    Parameters
    ----------
    first : pd.DataFrame
        One candidate per spectrum with ``CANDIDATE_IDENTITY`` and its decoded ``sequence``, ``mods`` and
        ``mod_sites``.

    Returns
    -------
    pd.DataFrame
        ``SPECTRUM_IDENTITY``, ``mz`` as the model reads it (float32), ``site`` (1-based, 0 for unmatched peaks),
        ``ion`` (``b`` or ``y`` without neutral loss, ``other`` for the remaining matched ions) and ``charge``.
    """
    first = first.reset_index(drop=True)
    _, library = annotate_predictions(
        predictions=first[CANDIDATE_IDENTITY],
        decoded=first[["sequence", "mods", "mod_sites"]],
        speclib_flat=dataset.speclib_flat,
        workers=workers,
        build_speclib=True,
    )
    if library is None or len(library.precursor_df) != len(first):
        raise ValueError("Some sampled candidates fall outside the annotated peptide lengths.")
    peaks = library.fragment_df.merge(
        library.precursor_df[["precursor_idx", *SPECTRUM_IDENTITY]], on="precursor_idx", validate="many_to_one"
    )
    matched = peaks["type"].to_numpy() != UNANNOTATED_TYPE
    series = peaks["type"].map(SERIES_IDS).where(peaks["loss_type"] == 0)
    return peaks[SPECTRUM_IDENTITY].assign(
        mz=peaks["mz"].to_numpy(dtype=np.float32),
        site=np.where(matched, peaks["position"].to_numpy(dtype=np.int64) + 1, 0),
        ion=np.where(matched, series.fillna("other").to_numpy(), "none"),
        charge=peaks["charge"].to_numpy(dtype=np.int64),
    )


def peak_edit(  # noqa: PLR0913 # one argument per field of a pass
    kind: str,
    site: int,
    *,
    ions: str = "all",
    factor: float = 0.0,
    mz: np.ndarray = EMPTY_MZ,
    added_mz: np.ndarray = EMPTY_MZ,
    added_intensity: np.ndarray = EMPTY_MZ,
) -> dict[str, Any]:
    """Fields of one pass: the input peaks ``mz`` removed (factor 0) or scaled, and the peaks added."""
    return {
        "kind": kind,
        "site": site,
        "ions": ions,
        "factor": factor,
        "removed_mz": mz if factor == 0.0 else EMPTY_MZ,
        "scaled_mz": mz if factor != 0.0 else EMPTY_MZ,
        "added_mz": added_mz,
        "added_intensity": added_intensity,
    }


def site_ions(site_peaks: pd.DataFrame, ions: str) -> np.ndarray:
    """Distinct m/z of the peaks of one site that belong to the ion series ``ions``."""
    selected = {"all": site_peaks["ion"] != "none", "b": site_peaks["ion"] == "b", "y": site_peaks["ion"] == "y"}
    chosen = selected.get(ions, site_peaks["ion"].isin(["b", "y"]))
    return np.unique(site_peaks.loc[chosen, "mz"].to_numpy())


def ablation_passes(
    peaks: pd.DataFrame, rows: pd.Series, dataset: InMemoryDataset, rng: np.random.Generator
) -> pd.DataFrame:
    """One pass per spectrum without an edit, and per covered site one edit per variant and one control each.

    Parameters
    ----------
    peaks : pd.DataFrame
        Output of :func:`matched_peaks`.
    rows : pd.Series
        Dataset row of every spectrum, indexed by ``SPECTRUM_IDENTITY``.
    dataset : InMemoryDataset
        The spectra, whose items hold the peaks the model reads.
    rng : np.random.Generator
        Draws the unmatched peaks of the controls.

    Returns
    -------
    pd.DataFrame
        ``SPECTRUM_IDENTITY``, ``row`` and the fields of :func:`peak_edit`.
    """
    passes = []
    for identity, spectrum_peaks in peaks.groupby(SPECTRUM_IDENTITY, sort=False):
        row = int(rows.loc[identity])
        visible = spectrum_peaks[np.isin(spectrum_peaks["mz"], dataset[row]["mzs"])]
        unmatched = visible.loc[visible["ion"] == "none", "mz"].to_numpy()
        base = dict(zip(SPECTRUM_IDENTITY, identity, strict=True)) | {"row": row}
        passes.append(base | peak_edit("baseline", 0))
        for site, site_peaks in visible[visible["ion"] != "none"].groupby("site"):
            for ions in ION_SERIES:
                edited = site_ions(site_peaks, ions)
                if len(edited) == 0:
                    continue
                for factor in (0.0, *FACTORS) if ions == "all" else (0.0,):
                    passes.append(base | peak_edit("site", int(site), ions=ions, factor=factor, mz=edited))
                    if len(unmatched) >= len(edited):
                        control = rng.choice(unmatched, size=len(edited), replace=False)
                        passes.append(base | peak_edit("control", int(site), ions=ions, factor=factor, mz=control))
    return pd.DataFrame(passes)


class PeakEdit(Dataset):
    """Items of ``dataset`` with chosen input peaks removed, scaled or added; ``spec_idx`` holds the pass index.

    Added peaks are placed in m/z order among the remaining ones.

    Parameters
    ----------
    dataset : InMemoryDataset
        Spectra whose items already hold the selected and scaled peaks the model reads.
    passes : pd.DataFrame
        ``row`` and the fields of :func:`peak_edit` of every pass.
    """

    def __init__(self, dataset: InMemoryDataset, passes: pd.DataFrame) -> None:
        self.dataset = dataset
        self.rows = passes["row"].to_numpy()
        self.removed = passes["removed_mz"].tolist()
        self.scaled = passes["scaled_mz"].tolist()
        self.factor = passes["factor"].to_numpy()
        self.added_mz = passes["added_mz"].tolist()
        self.added_intensity = passes["added_intensity"].tolist()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.dataset[int(self.rows[index])])
        if item.get("peak_features") is not None:
            raise ValueError("Peak features would need recomputing after the edit; the checkpoint reads none.")
        mzs, intensities = item["mzs"], item["intensities"].copy()
        for name, chosen in (("removes", self.removed[index]), ("scales", self.scaled[index])):
            found = int(np.isin(mzs, chosen).sum())
            if found != len(chosen):
                raise ValueError(f"Pass {index} {name} {found} input peaks, not {len(chosen)}.")
        intensities[np.isin(mzs, self.scaled[index])] *= self.factor[index]
        keep = ~np.isin(mzs, self.removed[index])
        mzs = np.concatenate([mzs[keep], self.added_mz[index]]).astype(np.float32)
        intensities = np.concatenate([intensities[keep], self.added_intensity[index]]).astype(np.float32)
        order = np.argsort(mzs, kind="stable")
        item["mzs"], item["intensities"] = mzs[order], intensities[order]
        item["spec_idx"] = index
        return item


@dataclass
class CandidateLists:
    """Decoded candidate lists of ``S`` spectra: tokens ``(S, N, L)``, decode scores and decoders ``(S, N)``."""

    tokens: torch.Tensor
    uncalibrated_score: torch.Tensor
    generating_direction: torch.Tensor

    @classmethod
    def from_candidates(
        cls, candidates: pd.DataFrame, n_candidates: int, length: int, padding_idx: int
    ) -> "CandidateLists":
        """Lists of the spectra of ``candidates``, in their order, padded to ``length`` tokens."""
        n_spectra = candidates.groupby(SPECTRUM_IDENTITY, sort=False).ngroups
        tokens = np.full((n_spectra, n_candidates, length), padding_idx, dtype=np.int64)
        for index, (_, spectrum) in enumerate(candidates.groupby(SPECTRUM_IDENTITY, sort=False)):
            for rank, candidate in enumerate(spectrum["tokens"]):
                tokens[index, rank, : len(candidate)] = candidate
        shape = (n_spectra, n_candidates)
        return cls(
            torch.from_numpy(tokens),
            torch.from_numpy(candidates["uncalibrated_score"].to_numpy(dtype=np.float32).reshape(shape)),
            torch.from_numpy(
                candidates["generating_direction"].map(DECODER_DIRECTIONS.index).to_numpy().reshape(shape)
            ),
        )


class CandidateRescoring(pl.LightningModule):
    """Predict-only module that scores candidate lists on changed spectra with the confidence head.

    The list of a pass is its spectrum's decoded list with the first candidate replaced by the pass's own, which
    keeps the decode score and generating decoder of the decoded first candidate.

    Parameters
    ----------
    model : AlphaNovo
        Trained model with a confidence head.
    lists : CandidateLists
        Decoded candidate lists of the spectra.
    pass_spectrum : torch.Tensor
        Spectrum of every pass, an index into ``lists``, shape ``(P,)``.
    pass_first : torch.Tensor
        First candidate of every pass, shape ``(P, L)`` with ``L`` the token length of ``lists``.
    """

    def __init__(
        self, model: AlphaNovo, lists: CandidateLists, pass_spectrum: torch.Tensor, pass_first: torch.Tensor
    ) -> None:
        super().__init__()
        if model.confidence_head is None:
            raise ValueError("The checkpoint holds no confidence head.")
        if pass_first.shape[-1] != lists.tokens.shape[-1]:
            raise ValueError(f"First candidates of {pass_first.shape[-1]} tokens, lists of {lists.tokens.shape[-1]}.")
        self.model = model
        self.lists = lists
        self.pass_spectrum = pass_spectrum
        self.pass_first = pass_first

    def predict_step(self, batch: BatchDict, *_args: Any) -> dict[str, torch.Tensor]:
        """Score the list of every pass in the batch; return what the head and the decoders say of its first."""
        model = self.model
        head = model.confidence_head
        passes = batch["spec_idx"].cpu()
        spectra = self.pass_spectrum[passes]
        candidates = self.lists.tokens[spectra].clone()
        candidates[:, 0] = self.pass_first[passes]
        candidates = candidates.to(self.device)
        conf = self.lists.uncalibrated_score[spectra].to(self.device)
        direction = self.lists.generating_direction[spectra].to(self.device)
        evidence = model.score_candidates(
            {**batch, "gt_tokens": None}, candidates, log_probability_min=head.feature_config.log_probability_min
        )

        def confidence(score: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return head.confidence(
                evidence, candidates, score, direction, batch["precursors"], model.alphabet, model.isotope_error_range
            )

        calibrated_score, residue_probability = confidence(conf)
        # Decode score as the generating decoder would give the first candidate on this spectrum: the geometric mean
        # of its token probabilities after CLS, with the decoded candidate's precursor penalty.
        first_log_probability = evidence.token_features[:, 0, :, : len(DECODER_DIRECTIONS)].float()
        generating = first_log_probability.gather(
            -1, direction[:, :1, None].expand(-1, first_log_probability.size(1), 1)
        ).squeeze(-1)
        scored = scored_tokens(evidence.tokens[:, 0], model.alphabet.padding_idx).float()
        rescored_first = (generating * scored).sum(-1).div(scored.sum(-1)).exp() - (conf[:, 0] <= 0).float()
        rescored = conf.clone()
        rescored[:, 0] = rescored_first
        calibrated_rescored, residue_rescored = confidence(rescored)
        length = candidates.size(-1)
        return {
            "passes": passes,
            "aa_scores": residue_probability[:, 0].float().cpu(),
            "calibrated_score": calibrated_score[:, 0].float().cpu(),
            "aa_scores_rescored": residue_rescored[:, 0].float().cpu(),
            "calibrated_score_rescored": calibrated_rescored[:, 0].float().cpu(),
            "decode_score_rescored": rescored_first.float().cpu(),
            "log_probabilities": torch.nn.functional.pad(
                first_log_probability, (0, 0, 0, length - first_log_probability.size(1))
            ).cpu(),
            "generating_direction": direction[:, 0].cpu(),
        }


def rescore(
    controller: ModelController, dataset: InMemoryDataset, passes: pd.DataFrame, lists: CandidateLists
) -> pd.DataFrame:
    """Score every pass and return one row per pass and residue of its first candidate.

    Parameters
    ----------
    passes : pd.DataFrame
        ``row``, ``spectrum`` (an index into ``lists``), ``first_tokens`` and the fields of :func:`peak_edit`.

    Returns
    -------
    pd.DataFrame
        ``pass``, ``residue_index`` (1-based), ``n_residues``, ``residue`` (token), ``aa_score``,
        ``aa_score_rescored``, ``decoder_probability`` (generating decoder, teacher-forced), ``calibrated_score``,
        ``calibrated_score_rescored`` and ``decode_score_rescored``.
    """
    alphabet: Alphabet = controller.model.alphabet
    length = lists.tokens.shape[-1]
    first = np.full((len(passes), length), alphabet.padding_idx, dtype=np.int64)
    for index, tokens in enumerate(passes["first_tokens"]):
        first[index, : len(tokens)] = tokens
    module = CandidateRescoring(
        controller.model,
        lists,
        torch.from_numpy(passes["spectrum"].to_numpy()),
        torch.from_numpy(first),
    )
    loader = DataLoader(
        PeakEdit(dataset, passes),
        batch_size=controller.datamodule.eval_batch_size,
        collate_fn=controller.datamodule.predict_collate_fn,
        shuffle=False,
    )
    batches = controller.trainer.predict(module, dataloaders=loader)
    order = torch.cat([batch["passes"] for batch in batches]).argsort().numpy()

    def joined(name: str) -> np.ndarray:
        return torch.cat([batch[name] for batch in batches]).numpy()[order]

    mask = residue_token_mask(first, alphabet)
    pass_index, position = np.nonzero(mask)
    generating = joined("generating_direction")[pass_index]
    vocabulary = np.asarray([alphabet.idx_to_tok[index] for index in range(alphabet.vocab_size)])
    return pd.DataFrame(
        {
            "pass": pass_index,
            "residue_index": np.cumsum(mask, axis=-1)[pass_index, position],
            "n_residues": mask.sum(axis=-1)[pass_index],
            "residue": vocabulary[first[pass_index, position]],
            "aa_score": joined("aa_scores")[pass_index, position],
            "aa_score_rescored": joined("aa_scores_rescored")[pass_index, position],
            "decoder_probability": np.exp(joined("log_probabilities")[pass_index, position, generating]),
            "calibrated_score": joined("calibrated_score")[pass_index],
            "calibrated_score_rescored": joined("calibrated_score_rescored")[pass_index],
            "decode_score_rescored": joined("decode_score_rescored")[pass_index],
        }
    )


def residue_offset(residue_index: np.ndarray, site: np.ndarray) -> np.ndarray:
    """Offset of residues from cleavage sites: -1 and +1 for the residues on either side, 0 never."""
    return np.where(residue_index <= site, residue_index - site - 1, residue_index - site)


def sampled_lists(
    controller: ModelController, dataset: InMemoryDataset, output_dir: Path, spectra_max: int, seed: int
) -> tuple[pd.DataFrame, pd.Series, CandidateLists]:
    """The sampled spectra's first candidates, the dataset row of every spectrum and their candidate lists.

    The lists have one padding token more than the longest candidate, room for edits that add a residue.
    """
    alphabet = controller.model.alphabet
    n_candidates = int(controller.model.confidence_head.n_candidates)
    candidates = sampled_spectra(pd.read_parquet(output_dir / "candidates.parquet"), n_candidates, spectra_max, seed)
    first = candidates[candidates["beam_rank"] == 0].reset_index(drop=True)
    identity = dataset.spectrum_identity(np.arange(len(dataset)))
    rows = identity.reset_index(names="row").set_index(SPECTRUM_IDENTITY)["row"]
    length = int(candidates["tokens"].map(len).max()) + 1
    return first, rows, CandidateLists.from_candidates(candidates, n_candidates, length, alphabet.padding_idx)


def compare_baseline(residues: pd.DataFrame, output_dir: Path) -> None:
    """Log how far the baseline passes are from the decode's ``aa_score`` and ``uncalibrated_score``."""
    decoded = pd.read_parquet(
        output_dir / "residues.parquet",
        columns=[*SPECTRUM_IDENTITY, "beam_rank", "residue_index", "aa_score"],
        filters=[("beam_rank", "==", 0)],
    ).rename(columns={"aa_score": "aa_score_decode"})
    candidates = pd.read_parquet(
        output_dir / "candidates.parquet",
        columns=[*SPECTRUM_IDENTITY, "beam_rank", "uncalibrated_score"],
        filters=[("beam_rank", "==", 0)],
    )
    baseline = residues[residues["kind"] == "baseline"]
    joined = baseline.merge(decoded, on=[*SPECTRUM_IDENTITY, "residue_index"], validate="one_to_one")
    scores = baseline.drop_duplicates(SPECTRUM_IDENTITY).merge(candidates, on=SPECTRUM_IDENTITY, validate="one_to_one")
    difference = (scores["decode_score_rescored"] - scores["uncalibrated_score"]).abs()
    logger.info(
        "Baseline against the decode: largest difference in aa_score {:.2e} over {:,} residues; decode score "
        "recomputed from teacher forcing differs by median {:.2e}, 99th percentile {:.2e}, largest {:.2e}.",
        float((joined["aa_score"] - joined["aa_score_decode"]).abs().max()),
        len(joined),
        float(difference.median()),
        float(difference.quantile(0.99)),
        float(difference.max()),
    )


app = typer.Typer(add_completion=False)


@app.command()
def main(  # noqa: PLR0913 # one argument per CLI option
    name: Annotated[str, typer.Argument(help="Spectra named in the configuration, with their residue table.")],
    config_path: Annotated[Path, typer.Option("--config", help="Experiment configuration.")] = DEFAULT_CONFIG,
    override: Annotated[
        list[str] | None, typer.Option(help="Further Hydra override of config/inference.yaml; repeatable.")
    ] = None,
    spectra_max: Annotated[int, typer.Option(help="Spectra sampled for ablation.")] = 500,
    seed: Annotated[int, typer.Option(help="Seed of the spectrum sample and the control peaks.")] = 0,
    annotation_workers: Annotated[int, typer.Option(help="CPU threads of the fragment annotation.")] = 1,
) -> None:
    """Edit the peaks of one cleavage site at a time in the spectra NAME and score the candidates again."""
    config = load_config(config_path)
    output_dir = spectra_output_dir(config, name)
    configure_logging(output_dir / "peak_ablation.log")
    controller, dataset = load_model_and_spectra(config, name, override or [])
    first, rows, lists = sampled_lists(controller, dataset, output_dir, spectra_max, seed)
    peaks = matched_peaks(first, dataset, annotation_workers)
    passes = ablation_passes(peaks, rows, dataset, np.random.default_rng(seed))
    spectrum_index = pd.Series(np.arange(len(first)), index=pd.MultiIndex.from_frame(first[SPECTRUM_IDENTITY]))
    passes["spectrum"] = spectrum_index.loc[pd.MultiIndex.from_frame(passes[SPECTRUM_IDENTITY])].to_numpy()
    passes["first_tokens"] = first["tokens"].to_numpy()[passes["spectrum"].to_numpy()]
    logger.info("{:,} passes:\n{}", len(passes), passes.groupby(["kind", "ions", "factor"]).size().to_string())

    residues = rescore(controller, dataset, passes, lists)
    described = passes[[*SPECTRUM_IDENTITY, "kind", "site", "ions", "factor", "spectrum"]].assign(
        n_peaks_edited=(passes["removed_mz"].map(len) + passes["scaled_mz"].map(len)).to_numpy()
    )
    residues = described.iloc[residues["pass"].to_numpy()].reset_index(drop=True).join(residues.drop(columns="pass"))
    baseline = residues.loc[residues["kind"] == "baseline", [*SPECTRUM_IDENTITY, "residue_index", "aa_score"]]
    residues = residues.merge(
        baseline.rename(columns={"aa_score": "aa_score_baseline"}),
        on=[*SPECTRUM_IDENTITY, "residue_index"],
        how="left",
        validate="many_to_one",
    )
    residues["delta"] = residues["aa_score"] - residues["aa_score_baseline"]
    residues["offset"] = residue_offset(residues["residue_index"].to_numpy(), residues["site"].to_numpy())
    compare_baseline(residues, output_dir)
    residues.to_parquet(output_dir / "ablation.parquet", index=False)
    logger.info("Wrote {} ({:,} rows).", output_dir / "ablation.parquet", len(residues))


if __name__ == "__main__":
    app()
