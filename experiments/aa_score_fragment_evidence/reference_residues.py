"""Fragment evidence at the residues of the reference peptides, as ``residues.parquet`` gives it for candidates.

The residue table annotates the fragments of the candidates. Where a candidate is wrong, the sites that would have
told it from the reference are sites of the reference, so the reference peptides of the labelled spectra are
annotated against the same spectra in the same way.

Writes ``reference_residues.parquet`` next to the residue table: one row per residue of every reference peptide in
the model's vocabulary, with its token (``residue``), the peptide's terminal modification masses, and the matched
intensity of its flanking sites, over all ion types and over b and y ions without losses, relative to the spectrum's
total intensity.
"""

from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.prediction_speclib_writer import CANDIDATE_IDENTITY, annotate_predictions
from experiments.aa_score_fragment_evidence.error_blocks import terminal_masses
from experiments.aa_score_fragment_evidence.residue_table import (
    DEFAULT_CONFIG,
    SITE_COLUMNS,
    flanking_site_intensities,
    load_config,
    load_model_and_spectra,
    reference_tokens,
    residue_token_mask,
    site_intensities,
    spectra_output_dir,
    spectrum_paths,
    stored_positions,
    total_intensity,
)

app = typer.Typer(add_completion=False)


@app.command()
def main(
    name: Annotated[str, typer.Argument(help="Spectra named in the configuration's spectra mapping.")],
    config_path: Annotated[Path, typer.Option("--config", help="Experiment configuration.")] = DEFAULT_CONFIG,
    override: Annotated[
        list[str] | None, typer.Option(help="Further Hydra override of config/inference.yaml; repeatable.")
    ] = None,
    annotation_workers: Annotated[int, typer.Option(help="CPU threads of the fragment annotation.")] = 1,
) -> None:
    """Annotate the reference peptides of the spectra NAME and write their residues with their site evidence."""
    config = load_config(config_path)
    output_dir = spectra_output_dir(config, name)
    configure_logging(output_dir / "reference_residues.log")
    controller, dataset = load_model_and_spectra(config, name, override or [])
    alphabet = controller.model.alphabet
    identity = dataset.spectrum_identity(np.arange(len(dataset)))
    references = pd.read_parquet(config["references"])
    references = references[references["input_file"] == config["spectra"][name]["references_input_file"]]
    stored = stored_positions(spectrum_paths(config, name))
    encoded = reference_tokens(references, stored, identity, alphabet)
    rows = np.array(sorted(encoded))
    predictions = identity.iloc[rows].reset_index(drop=True).assign(beam_rank=0)
    located = references.merge(stored, on=["source_file", "source_input_position"], validate="one_to_one")
    located["spec_idx"] = located["spec_idx"].astype(predictions["spec_idx"].dtype)
    decoded = predictions.merge(
        located[["source_file", "spec_idx", "sequence", "mods", "mod_sites"]],
        on=["source_file", "spec_idx"],
        how="left",
        validate="one_to_one",
    )
    decoded["mod_sites"] = decoded["mod_sites"].astype(str)
    _, library = annotate_predictions(
        predictions=predictions[CANDIDATE_IDENTITY],
        decoded=decoded[["sequence", "mods", "mod_sites"]],
        speclib_flat=dataset.speclib_flat,
        workers=annotation_workers,
        build_speclib=True,
    )
    if library is None:
        raise ValueError(f"No reference of {name} could be annotated.")
    site_rows, all_ions, by_ions = site_intensities(library)

    vocabulary = np.asarray([alphabet.idx_to_tok[index] for index in range(alphabet.vocab_size)])
    tokens = [np.asarray(encoded[row]) for row in rows]
    residues_of = [token[residue_token_mask(token, alphabet)] for token in tokens]
    lengths = np.array([len(residues) for residues in residues_of])
    if not np.array_equal(lengths, decoded["sequence"].str.len().to_numpy()):
        raise ValueError("Reference residue tokens and reference sequences differ in length.")
    candidate = np.repeat(np.arange(len(rows)), lengths)
    residue_index = np.concatenate([np.arange(1, length + 1) for length in lengths])
    first_site_row = (
        predictions[CANDIDATE_IDENTITY]
        .merge(site_rows, on=CANDIDATE_IDENTITY, how="left", validate="one_to_one")["frag_start_idx"]
        .to_numpy(dtype=np.float64)[candidate]
    )
    spectrum_total = total_intensity(dataset.speclib_flat)[rows][candidate]
    flanks = [
        side / spectrum_total
        for ions in (all_ions, by_ions)
        for side in flanking_site_intensities(residue_index, lengths[candidate], first_site_row, ions)
    ]
    terminal = [
        terminal_masses(mods or "", sites) for mods, sites in decoded[["mods", "mod_sites"]].itertuples(index=False)
    ]
    table = pd.DataFrame(
        {
            "source_file": predictions["source_file"].to_numpy()[candidate],
            "spec_idx": predictions["spec_idx"].to_numpy()[candidate],
            "residue_index": residue_index,
            "n_residues": lengths[candidate],
            "residue": vocabulary[np.concatenate(residues_of)],
            "n_terminal_mass": np.array([mass[0] for mass in terminal])[candidate],
            "c_terminal_mass": np.array([mass[1] for mass in terminal])[candidate],
            **dict(zip(SITE_COLUMNS, flanks, strict=True)),
        }
    )
    logger.info("{:,} references, {:,} annotated; {:,} residues.", len(rows), len(site_rows), len(table))
    table.to_parquet(output_dir / "reference_residues.parquet", index=False)
    logger.info("Wrote {}.", output_dir / "reference_residues.parquet")


if __name__ == "__main__":
    app()
