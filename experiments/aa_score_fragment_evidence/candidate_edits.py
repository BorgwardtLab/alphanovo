"""In silico candidate edits: does the head mark the residues of a right candidate that an edit made wrong?

For the spectra that ``peak_ablation.py`` samples (right first candidate, full list, same seed), the first candidate
is edited in ways that keep its mass, and the list is scored again with the edited candidate in its place:

``swap``
    Two adjacent residues of different mass trade places. The site between them is the only one whose fragments
    tell the two orders apart.
``isobaric``
    One residue becomes two of the same mass within a tolerance, or two become one, such as N and GG or Q and AG.
``phospho``
    A phosphate moves from its residue to another serine, threonine or tyrosine of the candidate. The sites between
    the two residues tell the two positions apart.

The edited candidate keeps the decoded candidate's decode score and rank; the ``*_rescored`` columns give it the
decode score it would have from its generating decoder instead (see ``peak_ablation.py``). The residues of the
edited candidate are labelled against the decoded one, which is right, as the head's labels are.

For every swap whose site has b or y ions among the model's input peaks, the spectrum is also edited, and both the
decoded and the swapped candidate are scored on it (``spectrum_edit``):

``swap_peaks``
    Copies of those ions are added at the m/z the swapped order predicts, with the same model input intensity.
``flip``
    Those ions are moved to the m/z the swapped order predicts, so the spectrum supports the swap instead.
``random_peaks``
    As many peaks of the same intensities are added at m/z drawn uniformly over the spectrum's input peaks.

Writes ``candidate_edits.parquet`` next to the residue table: one row per pass and residue of the scored first
candidate, with the residue of the decoded candidate it stands for (``original_residue_index``) and whether it is
edited.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import torch
import typer
from loguru import logger

from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.model.confidence_head import ConfidenceHeadLabelConfig, candidate_labels
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.prediction_speclib_writer import SPECTRUM_IDENTITY
from experiments.aa_score_fragment_evidence.peak_ablation import (
    CandidateLists,
    compare_baseline,
    matched_peaks,
    peak_edit,
    rescore,
    sampled_lists,
)
from experiments.aa_score_fragment_evidence.residue_table import (
    DEFAULT_CONFIG,
    load_config,
    load_model_and_spectra,
    residue_token_mask,
    spectra_output_dir,
)

PHOSPHO_TOKENS = {"S": "[Phospho@S]", "T": "[Phospho@T]", "Y": "[Phospho@Y]"}


@dataclass(frozen=True)
class Edit:
    """One edit of a candidate's residues, 1-based and inclusive in the decoded (``start``, ``stop``) and the
    edited candidate (``new_start``, ``new_stop``); a phosphate move edits ``start`` and ``stop`` only."""

    kind: str
    residues: tuple[str, ...]
    start: int
    stop: int
    new_start: int
    new_stop: int
    detail: str


def isobaric_substitutions(masses: dict[str, float], tolerance: float) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Unmodified residues and residue pairs whose masses differ by at most ``tolerance`` Da, in both directions."""
    letters = sorted(token for token in masses if len(token) == 1)
    pairs = []
    for single in letters:
        for first in letters:
            for second in letters:
                if abs(masses[single] - masses[first] - masses[second]) <= tolerance:
                    pairs.extend([((single,), (first, second)), ((first, second), (single,))])
    return pairs


def candidate_edits(
    residues: list[str],
    masses: dict[str, float],
    substitutions: list[tuple[tuple[str, ...], tuple[str, ...]]],
    same_mass: float,
) -> list[Edit]:
    """Every swap of adjacent residues of different mass, isobaric substitution and phosphate move of a candidate."""
    edits = []
    n = len(residues)
    for index in range(n - 1):
        left, right = residues[index], residues[index + 1]
        if abs(masses[left] - masses[right]) > same_mass:
            swapped = (*residues[:index], right, left, *residues[index + 2 :])
            edits.append(
                Edit("swap", swapped, index + 1, index + 2, index + 1, index + 2, f"{left}{right}>{right}{left}")
            )
    for old, new in substitutions:
        for index in range(n - len(old) + 1):
            if tuple(residues[index : index + len(old)]) == old:
                changed = (*residues[:index], *new, *residues[index + len(old) :])
                edits.append(
                    Edit(
                        "isobaric",
                        changed,
                        index + 1,
                        index + len(old),
                        index + 1,
                        index + len(new),
                        f"{''.join(old)}>{''.join(new)}",
                    )
                )
    phosphorylated = {token: letter for letter, token in PHOSPHO_TOKENS.items() if token in masses}
    for source, token in enumerate(residues):
        if token not in phosphorylated:
            continue
        for target, letter in enumerate(residues):
            if letter in PHOSPHO_TOKENS and PHOSPHO_TOKENS[letter] in masses:
                moved = list(residues)
                moved[source], moved[target] = phosphorylated[token], PHOSPHO_TOKENS[letter]
                first, last = sorted((source + 1, target + 1))
                edits.append(Edit("phospho", tuple(moved), first, last, first, last, f"{source + 1}>{target + 1}"))
    return edits


def edited_tokens(tokens: list[int], edit: Edit, alphabet: Alphabet) -> list[int]:
    """Tokens of the decoded candidate with its residues replaced by those of ``edit``."""
    positions = np.flatnonzero(residue_token_mask(np.asarray(tokens), alphabet))
    return [
        *tokens[: positions[0]],
        *(alphabet.tok_to_idx[token] for token in edit.residues),
        *tokens[positions[-1] + 1 :],
    ]


def original_residue_index(edit: Edit, n_new: int) -> tuple[np.ndarray, np.ndarray]:
    """Residue of the decoded candidate every residue of the edited one stands for, and whether it is edited.

    Swaps and phosphate moves keep every position; the residues of an isobaric block stand for the first residue of
    the decoded block.
    """
    index = np.arange(1, n_new + 1)
    if edit.kind == "phospho":
        return index, np.isin(index, [edit.start, edit.stop])
    edited = (index >= edit.new_start) & (index <= edit.new_stop)
    if edit.kind == "swap":
        return index, edited
    shift = (edit.stop - edit.start) - (edit.new_stop - edit.new_start)
    return np.where(edited, edit.start, np.where(index > edit.new_stop, index + shift, index)), edited


def swap_peaks(
    site_peaks: pd.DataFrame, item_mzs: np.ndarray, item_intensities: np.ndarray, mass_shift: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Input b and y ions of the swapped site, and where the swapped order puts them.

    A swap of residues ``s`` and ``s + 1`` adds ``mass_shift``, the mass of ``s + 1`` less that of ``s``, to the b
    ion of site ``s`` and takes it from the y ion.

    Returns
    -------
    mz, moved_mz, intensity : np.ndarray
        Input m/z of the ions, their m/z under the swap and their model input intensity.
    """
    ions = site_peaks[site_peaks["ion"].isin(["b", "y"]) & np.isin(site_peaks["mz"], item_mzs)].drop_duplicates("mz")
    sign = np.where(ions["ion"] == "b", 1.0, -1.0)
    mz = ions["mz"].to_numpy(dtype=np.float32)
    moved = (mz + sign * mass_shift / ions["charge"].to_numpy()).astype(np.float32)
    intensity = np.array([item_intensities[np.flatnonzero(item_mzs == value)[0]] for value in mz], dtype=np.float32)
    return mz, moved, intensity


def edit_passes(  # noqa: PLR0913 # the sample, its peaks and the edit settings
    first: pd.DataFrame,
    rows: pd.Series,
    peaks: pd.DataFrame,
    dataset: InMemoryDataset,
    alphabet: Alphabet,
    substitutions: list[tuple[tuple[str, ...], tuple[str, ...]]],
    same_mass: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, list[Edit | None]]:
    """Passes of every sampled spectrum: the decoded candidate, every edit, and the spectrum edits of swaps.

    Returns
    -------
    passes : pd.DataFrame
        ``SPECTRUM_IDENTITY``, ``row``, ``spectrum``, ``first_tokens``, ``edit`` (index into the edits),
        ``candidate`` (original or edited), ``spectrum_edit`` and the fields of :func:`peak_edit`.
    edits : list[Edit | None]
        The edits, None for the pass of the decoded candidate.
    """
    masses = {alphabet.idx_to_tok[index]: alphabet.idx_to_mass[index] for index in range(alphabet.vocab_size)}
    vocabulary = np.asarray([alphabet.idx_to_tok[index] for index in range(alphabet.vocab_size)])
    peaks_by_spectrum = dict(list(peaks.groupby(SPECTRUM_IDENTITY, sort=False)))
    passes, edits = [], []
    for spectrum, candidate in first.iterrows():
        identity = tuple(candidate[SPECTRUM_IDENTITY])
        row = int(rows.loc[identity])
        item = dataset[row]
        tokens = list(candidate["tokens"])
        residues = vocabulary[np.asarray(tokens)[residue_token_mask(np.asarray(tokens), alphabet)]].tolist()
        base = dict(zip(SPECTRUM_IDENTITY, identity, strict=True)) | {"row": row, "spectrum": spectrum}

        def add(first_tokens: list[int], edit: Edit | None, scored: str, spectrum_edit: str, **fields: object) -> None:
            passes.append(
                base
                | peak_edit(spectrum_edit, 0, **fields)
                | {
                    "first_tokens": first_tokens,
                    "edit": len(edits),
                    "candidate": scored,
                    "spectrum_edit": spectrum_edit,
                }
            )
            edits.append(edit)

        add(tokens, None, "original", "none")
        spectrum_peaks = peaks_by_spectrum[identity]
        mz_range = (float(item["mzs"].min()), float(item["mzs"].max()))
        for edit in candidate_edits(residues, masses, substitutions, same_mass):
            changed = edited_tokens(tokens, edit, alphabet)
            add(changed, edit, "edited", "none")
            if edit.kind != "swap":
                continue
            site = edit.start
            shift = masses[residues[site]] - masses[residues[site - 1]]
            mz, moved, intensity = swap_peaks(
                spectrum_peaks[spectrum_peaks["site"] == site], item["mzs"], item["intensities"], shift
            )
            if len(mz) == 0:
                continue
            random_mz = rng.uniform(*mz_range, size=len(mz)).astype(np.float32)
            for scored, scored_tokens in (("original", tokens), ("edited", changed)):
                add(scored_tokens, edit, scored, "swap_peaks", added_mz=moved, added_intensity=intensity)
                add(scored_tokens, edit, scored, "flip", mz=mz, added_mz=moved, added_intensity=intensity)
                add(scored_tokens, edit, scored, "random_peaks", added_mz=random_mz, added_intensity=intensity)
    return pd.DataFrame(passes), edits


def edit_in_list(passes: pd.DataFrame, lists: CandidateLists, alphabet: Alphabet, same_mass: float) -> np.ndarray:
    """Rank of a lower-ranked candidate of the list with the edited candidate's residue masses, -1 if none."""
    masses = alphabet.token_masses.numpy()
    ranks = np.full(len(passes), -1)
    for index, (spectrum, tokens) in enumerate(zip(passes["spectrum"], passes["first_tokens"], strict=True)):
        listed = lists.tokens[spectrum, 1:].numpy()
        width = listed.shape[-1]
        edited = np.full(width, alphabet.padding_idx)
        edited[: len(tokens)] = tokens
        same = (np.abs(masses[listed] - masses[edited]) <= same_mass).all(axis=-1)
        same &= ((listed != alphabet.padding_idx) == (edited != alphabet.padding_idx)).all(axis=-1)
        if same.any():
            ranks[index] = int(np.argmax(same)) + 1
    return ranks


def edit_labels(
    passes: pd.DataFrame, first: pd.DataFrame, alphabet: Alphabet, label_config: ConfidenceHeadLabelConfig
) -> list[np.ndarray]:
    """Whether every residue of each pass's first candidate is right against the decoded candidate."""
    labels = []
    for tokens, spectrum in zip(passes["first_tokens"], passes["spectrum"], strict=True):
        residue_correct, _ = candidate_labels(
            alphabet,
            torch.tensor([[tokens]]),
            torch.tensor([list(first["tokens"].iloc[spectrum])]),
            label_config=label_config,
        )
        mask = residue_token_mask(np.asarray(tokens), alphabet)
        labels.append(residue_correct[0, 0].numpy()[mask])
    return labels


app = typer.Typer(add_completion=False)


@app.command()
def main(  # noqa: PLR0913 # one argument per CLI option
    name: Annotated[str, typer.Argument(help="Spectra named in the configuration, with their residue table.")],
    config_path: Annotated[Path, typer.Option("--config", help="Experiment configuration.")] = DEFAULT_CONFIG,
    override: Annotated[
        list[str] | None, typer.Option(help="Further Hydra override of config/inference.yaml; repeatable.")
    ] = None,
    spectra_max: Annotated[int, typer.Option(help="Spectra sampled, as for peak ablation.")] = 500,
    seed: Annotated[int, typer.Option(help="Seed of the spectrum sample and the random peaks.")] = 0,
    isobaric_tolerance: Annotated[float, typer.Option(help="Largest mass change of an isobaric edit, in Da.")] = 0.02,
    annotation_workers: Annotated[int, typer.Option(help="CPU threads of the fragment annotation.")] = 1,
) -> None:
    """Edit the right first candidates of the spectra NAME in ways that keep their mass and score them again."""
    config = load_config(config_path)
    output_dir = spectra_output_dir(config, name)
    configure_logging(output_dir / "candidate_edits.log")
    controller, dataset = load_model_and_spectra(config, name, override or [])
    alphabet = controller.model.alphabet
    same_mass = controller.model.confidence_head.feature_config.same_residue_mass_da
    first, rows, lists = sampled_lists(controller, dataset, output_dir, spectra_max, seed)
    peaks = matched_peaks(first, dataset, annotation_workers)
    masses = {alphabet.idx_to_tok[index]: alphabet.idx_to_mass[index] for index in range(alphabet.vocab_size)}
    substitutions = isobaric_substitutions(masses, isobaric_tolerance)
    logger.info("Isobaric substitutions within {} Da: {}", isobaric_tolerance, substitutions)
    passes, edits = edit_passes(
        first, rows, peaks, dataset, alphabet, substitutions, same_mass, np.random.default_rng(seed)
    )
    if passes["first_tokens"].map(len).max() > lists.tokens.shape[-1]:
        raise ValueError("An edit makes a candidate longer than the lists hold.")
    passes["edit_in_list"] = edit_in_list(passes, lists, alphabet, same_mass)
    kinds = pd.Series([edit.kind if edit else "none" for edit in edits])
    logger.info(
        "{:,} passes:\n{}\nEdited candidates already in the list: {:,}.",
        len(passes),
        passes.assign(kind=kinds).groupby(["kind", "candidate", "spectrum_edit"]).size().to_string(),
        int(((passes["candidate"] == "edited") & (passes["edit_in_list"] > 0)).sum()),
    )

    residues = rescore(controller, dataset, passes, lists)
    label_config = ConfidenceHeadLabelConfig.from_mapping(controller.config.confidence_head.labels)
    residues["residue_correct"] = np.concatenate(edit_labels(passes, first, alphabet, label_config))
    mapping, edited = [], []
    for edit, candidate, tokens in zip(passes["edit"], passes["candidate"], passes["first_tokens"], strict=True):
        n_new = int(residue_token_mask(np.asarray(tokens), alphabet).sum())
        if candidate == "original" or edits[edit] is None:
            mapping.append(np.arange(1, n_new + 1))
            edited.append(np.zeros(n_new, dtype=bool))
        else:
            index, flags = original_residue_index(edits[edit], n_new)
            mapping.append(index)
            edited.append(flags)
    residues["original_residue_index"] = np.concatenate(mapping)
    residues["edited"] = np.concatenate(edited)
    described = passes[[*SPECTRUM_IDENTITY, "spectrum", "candidate", "spectrum_edit", "edit_in_list"]].assign(
        kind=kinds,
        edit_start=[edit.start if edit else 0 for edit in edits],
        edit_stop=[edit.stop if edit else 0 for edit in edits],
        detail=[edit.detail if edit else "" for edit in edits],
        edit_id=passes["edit"].to_numpy(),
    )
    residues = described.iloc[residues["pass"].to_numpy()].reset_index(drop=True).join(residues)
    scores = ["aa_score", "aa_score_rescored", "decoder_probability"]
    baseline = residues.loc[residues["kind"] == "none", [*SPECTRUM_IDENTITY, "residue_index", *scores]].rename(
        columns={"residue_index": "original_residue_index"} | {score: f"{score}_baseline" for score in scores}
    )
    residues = residues.merge(
        baseline,
        on=[*SPECTRUM_IDENTITY, "original_residue_index"],
        how="left",
        validate="many_to_one",
    )
    compare_baseline(residues.assign(kind=residues["kind"].replace({"none": "baseline"})), output_dir)
    residues.to_parquet(output_dir / "candidate_edits.parquet", index=False)
    logger.info("Wrote {} ({:,} rows).", output_dir / "candidate_edits.parquet", len(residues))


if __name__ == "__main__":
    app()
