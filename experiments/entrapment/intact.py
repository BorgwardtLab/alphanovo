"""Rerun the screened entrapment panels with intact appended peptides in their predicted forms.

Each rerun panel copies the receipt and FASTA files of an existing ``screened_*`` panel, so the
candidates, entrapment sequences and ratio are unchanged. Appended entries are searched intact
and only in the modified forms AlphaNovo predicted for them: candidates take the forms predicted
for their own sequence, foreign entrapment sequences the forms predicted for them in the donor
species, and shuffled entrapment sequences the forms of their parent with each modification
moved with its residue. Reference proteins keep the library's digestion and modification rules.

The DIA workflow generates its own library, so it can include the appended peptides as AlphaNovo
predicted them; the MPNST and plasma libraries also add appended peptides intact. Restricting
them to the predicted forms keeps the library's modification rules from treating every intact
appended peptide as a protein N-terminus with an acetylated form. ``prepare-dda`` sets up DDA
searches of the same panels, which digest the appended entries like proteins for the reason
``dda.py`` gives.
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.cli.dda_search import DDASearchStep, read_dda_files
from alphanovo.cli.search import submit_stages
from alphanovo.constants.search import APPENDED_PREFIX
from alphanovo.entrapment.panels import REFERENCE_FORMS_NAME, SEARCHABLE_MAX_LENGTH, SEARCHABLE_MIN_LENGTH
from alphanovo.utils.fasta_mapping import appended_records
from alphanovo.utils.io import read_fasta_records, write_fasta_records
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.build import INTACT_PANEL_PREFIX, PATHS, SCREENED_PANEL_PREFIX
from experiments.entrapment.dda import DDA_OUTPUT_ROOT, search_panel
from experiments.entrapment.dia import (
    DEFAULT_DATASET,
    _submit_workflows_and_reports,
    compose_workflow_configs,
    output_specs,
)
from experiments.entrapment.forms import (
    FORMS_NAME,
    REFERENCE_FORM_CONTROL_TAG,
    form_rows,
    predicted_forms,
    reference_form_targets,
    searchable_forms,
    transfer_forms,
    write_reference_form_pairs,
)

DEFAULT_PANEL_ROOT = PATHS["panel_root"]
DIA_FASTA_NAME = "extended_dia.fasta"
COPIED_FILES = ("entrapment_sets.json", "target_extended.fasta", "extended.fasta", REFERENCE_FORMS_NAME)
DIA_SEARCH_OVERRIDES = (
    f"speclib.appended_forms='${{paths.output_dir}}/{FORMS_NAME}'",
    f"speclib.reference_forms='${{paths.output_dir}}/{REFERENCE_FORMS_NAME}'",
    f"paths.extended_fasta='${{paths.output_dir}}/{DIA_FASTA_NAME}'",
    "diann.reannotate=false",
    "diann.individual_mass_acc=true",
    "diann.individual_windows=true",
    "diann.no_norm=true",
    "diann.qvalue=0.1",
)

app = typer.Typer(add_completion=False)


def panel_forms(receipt: dict) -> pd.DataFrame:
    """Build the predicted-forms table of one panel's appended sequences.

    Parameters
    ----------
    receipt : dict
        Validated ``entrapment_sets.json`` contents.

    Returns
    -------
    pandas.DataFrame
        Columns ``sequence``, ``mods``, ``mod_sites`` and ``side`` (``target`` or ``entrapment``).
    """
    targets = list(map(normalize_peptide_sequence, receipt["T_A"]))
    entrapments = list(map(normalize_peptide_sequence, receipt["E_A"]))
    target_forms = predicted_forms([Path(receipt["inputs"]["target_predictions"])], set(targets))
    if receipt["entrap"] == "shuffled":
        pairs = [(normalize_peptide_sequence(t), normalize_peptide_sequence(e)) for t, e in receipt["pairs"]]
        entrapment_forms = {shuffle: transfer_forms(parent, shuffle, target_forms[parent]) for parent, shuffle in pairs}
    else:
        entrapment_forms = predicted_forms([Path(receipt["inputs"]["entrap_predictions"])], set(entrapments))
    rows = form_rows(dict.fromkeys(targets, "target"), target_forms)
    rows += form_rows(dict.fromkeys(entrapments, "entrapment"), entrapment_forms)
    return pd.DataFrame(rows, columns=["sequence", "mods", "mod_sites", "side"])


def _prune_fasta(path: Path, removed: set[str]) -> None:
    records = list(read_fasta_records(path))
    write_fasta_records(
        path,
        [
            (header, sequence)
            for header, sequence in records
            if not (header.startswith(APPENDED_PREFIX) and normalize_peptide_sequence(sequence) in removed)
        ],
    )


def prune_panel(panel: Path, unsearchable: pd.DataFrame) -> dict:
    """Remove sequences without a searchable form from a copied panel's receipt and FASTA files.

    The panel then contains no sequence the DIA library leaves out for lack of a form; sequences
    longer than the library's length bound stay in the panel and are excluded when counting. A shuffle
    inherits its parent's forms, so a parent and its shuffle are always removed together;
    a broken pair fails loudly.

    Parameters
    ----------
    panel : pathlib.Path
        Intact panel directory with copies of the source receipt and FASTA files.
    unsearchable : pandas.DataFrame
        ``sequence`` and ``side`` of the sequences to remove, from :func:`searchable_forms`.

    Returns
    -------
    dict
        Rewritten receipt.
    """
    receipt_path = panel / "entrapment_sets.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    removed = {
        side: set(map(normalize_peptide_sequence, group["sequence"])) for side, group in unsearchable.groupby("side")
    }
    removed_targets, removed_entrapments = removed.get("target", set()), removed.get("entrapment", set())
    if receipt["entrap"] == "shuffled":
        pairs = [(normalize_peptide_sequence(t), normalize_peptide_sequence(e)) for t, e in receipt["pairs"]]
        broken = [(t, e) for t, e in pairs if (t in removed_targets) != (e in removed_entrapments)]
        if broken:
            raise ValueError(f"Unsearchable sequences split shuffle pairs in {panel}: {broken}")
        receipt["pairs"] = [[t, e] for t, e in receipt["pairs"] if normalize_peptide_sequence(t) not in removed_targets]
    receipt["T_A"] = [p for p in receipt["T_A"] if normalize_peptide_sequence(p) not in removed_targets]
    receipt["E_A"] = [p for p in receipt["E_A"] if normalize_peptide_sequence(p) not in removed_entrapments]
    receipt["n_target"], receipt["n_entrap"] = len(receipt["T_A"]), len(receipt["E_A"])
    receipt["r"] = receipt["n_entrap"] / receipt["n_target"]
    receipt["intact_removed"] = {"target": sorted(removed_targets), "entrapment": sorted(removed_entrapments)}
    receipt_path.write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    _prune_fasta(panel / "target_extended.fasta", removed_targets)
    _prune_fasta(panel / "extended.fasta", removed_targets | removed_entrapments)
    return receipt


def write_dia_fasta(panel: Path, reference_form_controls: list[str]) -> None:
    """Write the FASTA the DIA search reads: the panel FASTA and the reference-form controls.

    The DDA search reads ``extended.fasta`` without the reference-form controls, because its
    library holds no reference forms.

    Parameters
    ----------
    panel : pathlib.Path
        Prepared intact panel.
    reference_form_controls : list[str]
        Shuffles of the reference spellings, appended as ``entrap_reference_form`` records.
    """
    write_fasta_records(
        panel / DIA_FASTA_NAME,
        [
            *read_fasta_records(panel / "extended.fasta"),
            *appended_records(reference_form_controls, REFERENCE_FORM_CONTROL_TAG),
        ],
    )


@app.command()
def prepare(
    species: list[str] = typer.Option(..., help="Target species to prepare, foreign and shuffled panels."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
) -> None:
    """Copy screened panels into fresh intact directories and write their predicted forms.

    The shuffled panel also gets the controls of its reference forms, each carrying the forms of
    its reference spelling with every modification moved with its residue.
    """
    for target, entrap, output_dir in output_specs(panel_root, INTACT_PANEL_PREFIX, species=species):
        source = panel_root / target / f"{SCREENED_PANEL_PREFIX}_{entrap}"
        receipt = json.loads((source / "entrapment_sets.json").read_text(encoding="utf-8"))
        forms, unsearchable = searchable_forms(panel_forms(receipt))
        output_dir.mkdir(exist_ok=False)
        for name in COPIED_FILES:
            shutil.copy2(source / name, output_dir / name)
        prune_panel(output_dir, unsearchable)
        reference_form_controls: list[str] = []
        if entrap == "shuffled":
            reference_forms = reference_form_targets(
                output_dir / REFERENCE_FORMS_NAME, SEARCHABLE_MIN_LENGTH, SEARCHABLE_MAX_LENGTH
            )
            pairs = [(parent, shuffle) for parent, shuffle in receipt["reference_forms"]["pairs"]]
            control_forms = write_reference_form_pairs(output_dir, pairs, reference_forms)
            forms = pd.concat([forms, control_forms.assign(side="reference_form_control")], ignore_index=True)
            reference_form_controls = list(dict.fromkeys(control_forms["sequence"]))
        write_dia_fasta(output_dir, reference_form_controls)
        forms.to_csv(output_dir / FORMS_NAME, sep="\t", index=False)
        logger.info(
            "Prepared {} with {:,} appended forms and {:,} reference-form controls.",
            output_dir,
            len(forms),
            len(reference_form_controls),
        )


@app.command()
def submit(
    species: list[str] = typer.Option(..., help="Target species whose prepared panels are submitted."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
    cpu_partition: str = typer.Option("p.hpcl93"),
) -> None:
    """Submit library generation, DIA-NN search and analysis, then the FDP report."""
    configs = compose_workflow_configs(
        panel_root,
        DEFAULT_DATASET,
        cpu_partition,
        INTACT_PANEL_PREFIX,
        species=species,
        extra_overrides=DIA_SEARCH_OVERRIDES,
    )
    _submit_workflows_and_reports(configs, panel_root, INTACT_PANEL_PREFIX, SEARCHABLE_MAX_LENGTH)


@app.command("prepare-dda")
def prepare_dda(
    species: list[str] = typer.Option(..., help="Target species to prepare, foreign and shuffled panels."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
    output_root: Path = typer.Option(DDA_OUTPUT_ROOT),
    cpu_partition: str = typer.Option("p.hpcl93"),
) -> None:
    """Submit the DDA search of every intact panel.

    Each search runs ``dda.search_panel`` on the panel's protein FASTA and the target's DDA run
    from the ``cross_species`` profile of ``config/dda_search.yaml``, which searches neither
    protein N-terminal acetylation nor N-terminal methionine clipping, unlike the DIA library.
    Appended entries are digested like proteins and are not restricted to their predicted forms,
    as in the Figure 5 metaproteome search.
    """
    for target, entrap, panel in output_specs(panel_root, INTACT_PANEL_PREFIX, species=species):
        run = output_root / target / f"dda_{INTACT_PANEL_PREFIX}_{entrap}"
        run.mkdir(parents=True)
        shutil.copy2(panel / "entrapment_sets.json", run / "entrapment_sets.json")
        with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
            config = compose(
                config_name="dda_search",
                overrides=[
                    "dda_search/dataset=cross_species",
                    f"cross_species.species={target}",
                    f"paths.output_dir={run}",
                    f"workflow.hardware.cpu_partition={cpu_partition}",
                ],
            )
        stage_calls = {DDASearchStep.SEARCH.value: (search_panel, (panel / "extended.fasta", read_dda_files(config)))}
        job_ids = submit_stages(config, (DDASearchStep.SEARCH,), stage_calls, "dda_entrapment_submission.json")
        logger.info("{}: job {}", run, job_ids[DDASearchStep.SEARCH.value])


if __name__ == "__main__":
    app()
