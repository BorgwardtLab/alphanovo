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
from collections import defaultdict
from pathlib import Path

import pandas as pd
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from pyprojroot import here

from alphanovo.cli.dda_search import DDASearchStep, read_dda_files
from alphanovo.cli.dia_search import diann_library_accession
from alphanovo.cli.search import submit_stages
from alphanovo.constants.search import APPENDED_PREFIX
from alphanovo.entrapment.panels import REFERENCE_FORMS_NAME, SEARCHABLE_MAX_LENGTH, SEARCHABLE_MIN_LENGTH
from alphanovo.peptides import modification_metadata
from alphanovo.tokenizers.tokenizers import Alphabet, encode_predictions
from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_MODIFIED, PREDICTION_COLUMN_PEPTIDE_UNMODIFIED
from alphanovo.utils.io import read_fasta_records
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.build import INTACT_PANEL_PREFIX, PATHS, SCREENED_PANEL_PREFIX
from experiments.entrapment.dda import DDA_OUTPUT_ROOT, search_panel
from experiments.entrapment.dia import (
    DEFAULT_DATASET,
    _submit_workflows_and_reports,
    compose_workflow_configs,
    output_specs,
)
from experiments.entrapment.fdp_report import REFERENCE_FORM_PAIRS_NAME, side_forms
from scripts.dia_search.peptide_inputs import FORM_COLUMNS

DEFAULT_PANEL_ROOT = PATHS["panel_root"]
FORMS_NAME = "appended_forms.tsv"
DIA_FASTA_NAME = "extended_dia.fasta"
PAIR_SIDES = ("target", "control")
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
ALPHABET = Alphabet()

app = typer.Typer(add_completion=False)


def prediction_form(tokens: list[int]) -> tuple[str, tuple[tuple[int, str], ...]]:
    """Decode token IDs in the current alphabet into a peptide and AlphaBase modification sites."""
    sequence, mods, sites = ALPHABET.tokens_to_mod_annotations(tokens)
    names = [name for name in mods.split(";") if name]
    positions = [int(site) for site in sites.split(";") if site]
    return sequence, tuple(sorted(zip(positions, names, strict=True)))


def predicted_forms(
    prediction_paths: list[Path],
    sequences: set[str],
    *,
    use_exported_names: bool = False,
) -> dict[str, set[tuple[tuple[int, str], ...]]]:
    """Collect the union of predicted modification forms using the requested FASTA spellings.

    Parameters
    ----------
    prediction_paths : list[Path]
        Selected prediction tables containing the candidate observations.
    sequences : set[str]
        Literal FASTA sequences, unique after I/L normalization.
    use_exported_names : bool
        Parse exported token names for checkpoints with a different token order.

    Returns
    -------
    dict
        Distinct modification forms keyed by literal FASTA sequence.
    """
    targets = {normalize_peptide_sequence(sequence): sequence for sequence in sequences}
    token_column = PREDICTION_COLUMN_PEPTIDE_MODIFIED if use_exported_names else "peptide_prediction"
    columns = [token_column, PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
    forms = defaultdict(set)
    for path in prediction_paths:
        frame = pd.read_csv(path, usecols=columns, keep_default_na=False, na_values=[""]).dropna()
        normalized = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].map(normalize_peptide_sequence)
        selected = normalized.isin(targets)
        exported = frame.loc[selected, token_column]
        encoded = encode_predictions(exported, ALPHABET) if use_exported_names else exported.map(json.loads)
        for sequence, tokens in zip(normalized[selected], encoded, strict=True):
            parsed, modifications = prediction_form(tokens)
            if normalize_peptide_sequence(parsed) != sequence:
                raise ValueError(f"Prediction spells {parsed} but declares {sequence} in {path}")
            forms[targets[sequence]].add(modifications)
    missing = sequences - forms.keys()
    if missing:
        raise ValueError(f"{len(missing)} sequences lack a prediction, e.g. {sorted(missing)[:5]}")
    return dict(forms)


def requires_n_terminus(name: str) -> bool:
    """Return whether AlphaBase defines a modification only on the peptide's first residue.

    Example
    -------
    >>> from experiments.entrapment.intact import requires_n_terminus
    >>> requires_n_terminus("Gln->pyro-Glu@Q^Any_N-term"), requires_n_terminus("Acetyl@Any_N-term")
    (True, False)
    """
    return modification_metadata(name).position == 1


def transfer_forms(
    parent: str, shuffle: str, forms: set[tuple[tuple[int, str], ...]]
) -> set[tuple[tuple[int, str], ...]]:
    """Move each modification of a parent's forms with its residue into the shuffle.

    The shuffle permutes every residue but the C-terminal one. The permutation is not stored,
    so the k-th occurrence of a residue in the parent is taken to the k-th occurrence of the
    same residue in the shuffle, which is one permutation consistent with both sequences.
    Terminal modifications stay on their terminus. A modification of the N-terminal residue that
    requires the N-terminus moves only if the shuffle kept that residue first.

    Parameters
    ----------
    parent, shuffle : str
        I/L-normalized parent and shuffled sequences.
    forms : set[tuple[tuple[int, str], ...]]
        Parent forms as returned by :func:`predicted_forms`.

    Returns
    -------
    set[tuple[tuple[int, str], ...]]
        Forms of the shuffled sequence.

    Example
    -------
    >>> from experiments.entrapment.intact import transfer_forms
    >>> transfer_forms("MAMSK", "SMAMK", {((1, "Oxidation@M"), (4, "Phospho@S"))})
    {((1, 'Phospho@S'), (2, 'Oxidation@M'))}
    >>> transfer_forms("QAMSK", "QMSAK", {((1, "Gln->pyro-Glu@Q^Any_N-term"), (3, "Oxidation@M"))})
    {((1, 'Gln->pyro-Glu@Q^Any_N-term'), (2, 'Oxidation@M'))}
    """
    if sorted(parent[:-1]) != sorted(shuffle[:-1]) or parent[-1] != shuffle[-1]:
        raise ValueError(f"{shuffle} is not a C-terminus-preserving shuffle of {parent}")
    positions: defaultdict[str, list[int]] = defaultdict(list)
    for position, residue in enumerate(shuffle, start=1):
        positions[residue].append(position)
    seen: defaultdict[str, int] = defaultdict(int)
    site_map = {0: 0, -1: -1}
    for position, residue in enumerate(parent, start=1):
        site_map[position] = positions[residue][seen[residue]]
        seen[residue] += 1

    transferred = set()
    for form in forms:
        for _, name in form:
            if requires_n_terminus(name) and site_map[1] != 1:
                raise ValueError(f"{name} on {parent} depends on its N-terminal position and cannot move")
        transferred.add(tuple(sorted((site_map[site], name) for site, name in form)))
    return transferred


def form_rows(fasta_sequence: dict[str, str], forms: dict[str, set[tuple[tuple[int, str], ...]]]) -> list[dict]:
    """Write one record per peptide form with its panel side and AlphaBase modification sites."""
    return [
        {
            "sequence": sequence,
            "mods": ";".join(name for _, name in form),
            "mod_sites": ";".join(str(site) for site, _ in form),
            "side": side,
        }
        for sequence, side in fasta_sequence.items()
        for form in sorted(forms[sequence])
    ]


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
    target_forms = predicted_forms(
        [Path(receipt["inputs"]["target_predictions"])], set(targets), use_exported_names=True
    )
    if receipt["entrap"] == "shuffled":
        pairs = [(normalize_peptide_sequence(t), normalize_peptide_sequence(e)) for t, e in receipt["pairs"]]
        entrapment_forms = {shuffle: transfer_forms(parent, shuffle, target_forms[parent]) for parent, shuffle in pairs}
    else:
        entrapment_forms = predicted_forms(
            [Path(receipt["inputs"]["entrap_predictions"])], set(entrapments), use_exported_names=True
        )
    rows = form_rows(dict.fromkeys(targets, "target"), target_forms)
    rows += form_rows(dict.fromkeys(entrapments, "entrapment"), entrapment_forms)
    return pd.DataFrame(rows, columns=["sequence", "mods", "mod_sites", "side"])


def reference_form_targets(path: Path, min_length: int, max_length: int) -> dict[str, set[tuple[tuple[int, str], ...]]]:
    """Collect the reference forms within the library length bounds by I/L-normalized spelling.

    Parameters
    ----------
    path : pathlib.Path
        ``extended.reference_forms.tsv`` written by ``extend_fasta``, in AlphaBase notation.
    min_length, max_length : int
        Library peptide-length bounds.

    Returns
    -------
    dict[str, set[tuple[tuple[int, str], ...]]]
        Modification sets keyed by normalized spelling. Spellings that differ only by I and L
        share one target with the union of their forms.
    """
    table = pd.read_csv(path, sep="\t", usecols=FORM_COLUMNS, dtype=str, keep_default_na=False)
    forms = defaultdict(set)
    for row in table.itertuples(index=False):
        if min_length <= len(row.sequence) <= max_length:
            names = row.mods.split(";") if row.mods else []
            sites = [int(site) for site in row.mod_sites.split(";")] if row.mod_sites else []
            forms[normalize_peptide_sequence(row.sequence)].add(tuple(sorted(zip(sites, names, strict=True))))
    return dict(forms)


def reference_form_pairs(
    pairs: list[tuple[str, str]], forms: dict[str, set[tuple[tuple[int, str], ...]]]
) -> pd.DataFrame:
    """List every reference form beside the form its control carries.

    Parameters
    ----------
    pairs : list[tuple[str, str]]
        Normalized reference spellings and their shuffles.
    forms : dict[str, set[tuple[tuple[int, str], ...]]]
        Reference forms by normalized spelling, as :func:`reference_form_targets` returns them.

    Returns
    -------
    pandas.DataFrame
        One row per form, with ``sequence``, ``mods`` and ``mod_sites`` of the target and of the
        control, each prefixed by its side. A form whose modifications cannot move into the shuffle
        leaves both sides.
    """
    rows = [
        _form_values(target, form) + _form_values(control, moved)
        for target, control in pairs
        for form in sorted(forms[target])
        for moved in transfer_forms(target, control, {form})
    ]
    return pd.DataFrame(rows, columns=[f"{side}_{column}" for side in PAIR_SIDES for column in FORM_COLUMNS])


def _form_values(sequence: str, form: tuple[tuple[int, str], ...]) -> list[str]:
    return [sequence, ";".join(name for _, name in form), ";".join(str(site) for site, _ in form)]


def write_reference_form_pairs(
    output_dir: Path, pairs: list[tuple[str, str]], forms: dict[str, set[tuple[tuple[int, str], ...]]]
) -> pd.DataFrame:
    """Write the reference form pairs and return the distinct control forms."""
    table = reference_form_pairs(pairs, forms)
    table.to_csv(output_dir / REFERENCE_FORM_PAIRS_NAME, sep="\t", index=False)
    logger.info("Wrote {} reference forms of {} pairs", len(table), len(pairs))
    return side_forms(table, "control").drop_duplicates()


def searchable_forms(forms: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split forms into those DIA-NN can search and those with a modification it cannot.

    DIA-NN can search a modification to which AlphaBase assigns a UniMod accession
    (:func:`alphanovo.cli.dia_search.diann_library_accession`). Excluded forms are logged as a
    warning, by modification.

    Parameters
    ----------
    forms : pandas.DataFrame
        Table from :func:`panel_forms`.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Searchable forms, and the appended sequences (``sequence``, ``side``) left with none.
    """
    names = forms["mods"].str.split(";").explode()
    names = names[names.ne("")]
    unsupported = names[names.map(diann_library_accession).isna()]
    kept = forms.drop(index=unsupported.index.unique())
    sides = forms[["sequence", "side"]].drop_duplicates()
    unsearchable = sides.loc[~sides["sequence"].isin(kept["sequence"])].reset_index(drop=True)
    if not unsupported.empty:
        counts = ", ".join(f"{name} ({count:,})" for name, count in unsupported.value_counts().items())
        logger.warning(
            "Excluded {:,} forms with modifications DIA-NN cannot search, leaving {:,} sequences without a form: {}",
            len(forms) - len(kept),
            len(unsearchable),
            counts,
        )
    return kept.reset_index(drop=True), unsearchable


def _prune_fasta(path: Path, removed: set[str]) -> None:
    records = list(read_fasta_records(path))
    _write_fasta(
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
    records = list(read_fasta_records(panel / "extended.fasta"))
    records += [
        (f"{APPENDED_PREFIX}entrap_reference_form_{index}|entrap_reference_form_{index}", control)
        for index, control in enumerate(reference_form_controls, start=1)
    ]
    _write_fasta(panel / DIA_FASTA_NAME, records)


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


def _write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.write_text("".join(f">{header}\n{sequence}\n" for header, sequence in records), encoding="utf-8")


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
