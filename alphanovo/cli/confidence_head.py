"""Fit the confidence head on predictions of labelled spectra written by ``scripts/inference.py``."""

import zlib
from pathlib import Path
from typing import Annotated

import pandas as pd
import torch
import typer
from loguru import logger
from torch.nn.utils.rnn import pad_sequence

from alphanovo.model.confidence_head import cut_list_features, fit
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import PREDICTION_COLUMN_SCORE
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.metrics import MassRecallAtFDR

# A candidate is right when every residue has the reference's mass within this tolerance, so lysine and
# glutamine, which differ by 0.036 Da, do not stand in for each other.
RESIDUE_MASS_TOLERANCE_DA = 0.001
# Spectra whose peptide hashes to 0 modulo this select the epoch.
VALIDATION_PEPTIDE_FOLDS = 5

app = typer.Typer()


def as_tensor(values: pd.Series, dtype: torch.dtype, padding_value: float) -> torch.Tensor:
    """Stack the lists of a predictions column, padded to the longest."""
    return pad_sequence(coerce_token_sequences(values, dtype=dtype), batch_first=True, padding_value=padding_value)


@app.command()
def main(  # noqa: PLR0913 # one argument per CLI option
    predictions: Annotated[list[Path], typer.Argument(help="Predictions CSVs of labelled spectra.")],
    output: Annotated[Path, typer.Option(help="File the fitted head is written to.")],
    n_candidates: Annotated[int, typer.Option(help="Most best candidates of a spectrum the head describes.")] = 4,
    isotope_min: Annotated[int, typer.Option(help="inference.isotope_error_range of the decode, lowest.")] = 0,
    isotope_max: Annotated[int, typer.Option(help="inference.isotope_error_range of the decode, highest.")] = 1,
    seed: int = 0,
) -> None:
    """Fit the confidence head on the candidate lists of labelled spectra cut to their first 1 to n candidates.

    ``n`` is ``n_candidates`` or the number of candidates the decode returned, whichever is smaller. Every spectrum
    must hold all candidates the decode returned. A fifth of the peptides, chosen by hash, selects the epoch.
    """
    configure_logging(output.with_suffix(".log"))
    alphabet = Alphabet()
    table = pd.concat([pd.read_csv(path).assign(source=str(path)) for path in predictions], ignore_index=True)
    spectrum = ["source", "source_file", "spec_idx"] if "source_file" in table else ["source", "spec_idx"]
    table = table.sort_values([*spectrum, "beam_rank"], kind="stable", ignore_index=True)
    n_returned = int(table.beam_rank.max()) + 1
    if not (table.groupby(spectrum).beam_rank.size() == n_returned).all():
        raise ValueError(f"Every spectrum must hold the {n_returned} candidates the decode returned.")
    if table.truth.isna().any():
        raise ValueError(
            "The head is fitted on labelled spectra only, and some predictions have no truth. "
            "Decode labelled spectra with inference.compute_metrics=true."
        )
    n_candidates = min(n_candidates, n_returned)
    table = table[table.beam_rank < n_candidates]
    first = table[table.beam_rank == 0]
    prediction = as_tensor(table.peptide_prediction, torch.long, alphabet.padding_idx).view(
        len(first), n_candidates, -1
    )
    features, rank = cut_list_features(
        prediction,
        torch.tensor(table[PREDICTION_COLUMN_SCORE].to_numpy()).view(len(first), n_candidates),
        as_tensor(table.aa_scores, torch.float32, 0.0).view(len(first), n_candidates, -1),
        torch.tensor(first.prec_charge.to_numpy()),
        torch.tensor(first.prec_mz.to_numpy()),
        alphabet,
        (isotope_min, isotope_max),
    )
    truth = coerce_token_sequences(first.truth)
    correct = MassRecallAtFDR(alphabet, ind_mass_threshold=RESIDUE_MASS_TOLERANCE_DA).get_peptide_matches(
        [reference for reference in truth for _ in range(n_candidates)], list(prediction.flatten(0, 1))
    )
    peptides = alphabet.decode(truth, remove_special_tokens=True, remove_modifications=True)
    validation = torch.tensor(
        [zlib.crc32(peptide.replace("I", "L").encode()) % VALIDATION_PEPTIDE_FOLDS == 0 for peptide in peptides]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head, validation_loss = fit(
        features.to(device),
        torch.tensor(correct).view(len(first), n_candidates)[:, rank].to(device),
        validation.to(device),
        n_candidates,
        seed,
    )
    torch.save(head.cpu().state_dict(), output)
    logger.info(
        "Fitted on {:,} spectra, {:,} of them select the epoch; validation loss {:.4f}; written to {}",
        len(first),
        int(validation.sum()),
        validation_loss,
        output,
    )


if __name__ == "__main__":
    app()
