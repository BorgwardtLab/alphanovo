"""Rerun the screened entrapment panels with intact appended peptides in their predicted forms.

Each rerun panel copies the receipt and FASTA files of an existing ``screened_*`` panel, so the
candidates, entrapment sequences and ratio are unchanged. Appended entries are searched intact
and only in the modified forms AlphaNovo predicted for them: candidates take the forms predicted
for their own sequence, foreign entrapment sequences the forms the donor species' predictions
carry, and shuffled entrapment sequences the forms of their parent with each modification moved
with its residue. Reference proteins keep the library's digestion and modification rules.
"""

import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import pandas as pd
import typer
from alphabase.spectral_library.translate import mod_to_unimod_dict
from loguru import logger
from pyteomics import fasta

from alphanovo.cli.dia_search import (
    select_steps,
    submit_dia_search_pipeline,
    validate_selected_steps,
)
from alphanovo.constants import MODIFICATION_ALIASES, normalize_mod_names
from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.build import INTACT_PANEL_PREFIX, MIN_SCORE, SEARCHABLE_MAX_LENGTH
from experiments.entrapment.dda import (
    CLUSTERS,
    DECOY_PREFIX,
    EXPERIMENT_NAME,
    MANUSCRIPT_ROUTE,
    _sbatch_script,
    _write_workflow,
)
from experiments.entrapment.workflow import (
    DEFAULT_DATASET,
    PAIRS,
    REPOSITORY_ROOT,
    compose_workflow_config,
    submit_fdp_reports,
)

DEFAULT_PANEL_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/dark/JBMR")
SOURCE_PREFIX = "screened"
FORMS_NAME = "appended_forms.tsv"
COPIED_FILES = ("entrapment_sets.json", "target_extended.fasta", "extended.fasta")
DIANN_OVERRIDES = (
    "diann.reannotate=false",
    "diann.individual_mass_acc=true",
    "diann.individual_windows=true",
    "diann.no_norm=true",
)
# Run q-value of the search, so the FDR threshold sweep extends past 1%.
SWEEP_QVALUE = 0.1
# Modifications DIA-NN 2.3.2 recognises in a library without unimod.obo in its installation
# folder, tested by loading a library carrying each accession the panels' predictions use.
# Forms with any other modification are left out: DIA-NN cannot recompute their masses.
DIANN_KNOWN_UNIMOD = frozenset(
    {"UniMod:1", "UniMod:4", "UniMod:21", "UniMod:35", "UniMod:121", "UniMod:312", "UniMod:888"}
)
ALPHABET = Alphabet()

app = typer.Typer(add_completion=False)


def _prediction_form(tokens: str) -> tuple[str, tuple[tuple[int, str], ...]]:
    sequence, mods, sites = ALPHABET.tokens_to_mod_annotations(json.loads(tokens))
    names = [normalize_mod_names(name, MODIFICATION_ALIASES) for name in mods.split(";") if name]
    positions = [int(site) for site in sites.split(";") if site]
    return sequence, tuple(sorted(zip(positions, names, strict=True)))


def predicted_forms(prediction_csv: Path, sequences: set[str]) -> dict[str, set[tuple[tuple[int, str], ...]]]:
    """Collect every form predicted at ``MIN_SCORE`` or above for each requested sequence.

    Parameters
    ----------
    prediction_csv : pathlib.Path
        AlphaNovo prediction table.
    sequences : set[str]
        I/L-normalized sequences whose forms are required.

    Returns
    -------
    dict[str, set[tuple[tuple[int, str], ...]]]
        Distinct modification sets per sequence, the union over all qualifying predictions.
    """
    frame = pd.read_csv(
        prediction_csv,
        usecols=["peptide_prediction", "peptide_prediction_detokenized_unmodified", "score"],
    ).dropna()
    frame = frame.loc[frame["score"] >= MIN_SCORE]
    normalized = frame["peptide_prediction_detokenized_unmodified"].map(normalize_peptide_sequence)
    forms: defaultdict[str, set[tuple[tuple[int, str], ...]]] = defaultdict(set)
    for sequence, tokens in zip(normalized, frame["peptide_prediction"], strict=True):
        if sequence not in sequences:
            continue
        parsed_sequence, modifications = _prediction_form(tokens)
        if normalize_peptide_sequence(parsed_sequence) != sequence:
            raise ValueError(f"Prediction {tokens} does not spell {sequence}")
        forms[sequence].add(modifications)
    missing = sequences - forms.keys()
    if missing:
        raise ValueError(f"{len(missing)} sequences lack a prediction in {prediction_csv}, e.g. {sorted(missing)[:5]}")
    return dict(forms)


def transfer_forms(
    parent: str, shuffle: str, forms: set[tuple[tuple[int, str], ...]]
) -> set[tuple[tuple[int, str], ...]]:
    """Move each modification of a parent's forms with its residue into the shuffle.

    The shuffle permutes every residue but the C-terminal one. The permutation is not stored,
    so the k-th occurrence of a residue in the parent is taken to the k-th occurrence of the
    same residue in the shuffle, which is one permutation consistent with both sequences.
    Terminal modifications stay on their terminus.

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
        for site, name in form:
            if site == 1 and "^" in name:
                raise ValueError(f"{name} on {parent} depends on its N-terminal position and cannot move")
        transferred.add(tuple(sorted((site_map[site], name) for site, name in form)))
    return transferred


def _form_rows(fasta_sequence: dict[str, str], forms: dict[str, set[tuple[tuple[int, str], ...]]]) -> list[dict]:
    rows = []
    for sequence, side in fasta_sequence.items():
        for form in sorted(forms[sequence]):
            for _, name in form:
                if name not in mod_to_unimod_dict:
                    raise ValueError(f"{name} on {sequence} has no UniMod accession")
            rows.append(
                {
                    "sequence": sequence,
                    "mods": ";".join(name for _, name in form),
                    "mod_sites": ";".join(str(site) for site, _ in form),
                    "side": side,
                }
            )
    return rows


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
    target_forms = predicted_forms(Path(receipt["inputs"]["target_predictions"]), set(targets))
    if receipt["entrap"] == "shuffled":
        pairs = [(normalize_peptide_sequence(t), normalize_peptide_sequence(e)) for t, e in receipt["pairs"]]
        entrapment_forms = {shuffle: transfer_forms(parent, shuffle, target_forms[parent]) for parent, shuffle in pairs}
    else:
        entrapment_forms = predicted_forms(Path(receipt["inputs"]["entrap_predictions"]), set(entrapments))
    rows = _form_rows(dict.fromkeys(targets, "target"), target_forms)
    rows += _form_rows(dict.fromkeys(entrapments, "entrapment"), entrapment_forms)
    return pd.DataFrame(rows, columns=["sequence", "mods", "mod_sites", "side"])


def searchable_forms(forms: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split forms into those DIA-NN can search and those carrying an unknown modification.

    Parameters
    ----------
    forms : pandas.DataFrame
        Table from :func:`panel_forms`.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Searchable forms, and the appended sequences (``sequence``, ``side``) left with none.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.entrapment.intact import searchable_forms
    >>> forms = pd.DataFrame(
    ...     {
    ...         "sequence": ["AMK", "AMK", "VKR"],
    ...         "mods": ["Oxidation@M", "Crotonyl@K", "Nitro@Y"],
    ...         "mod_sites": ["2", "3", "2"],
    ...         "side": ["target", "target", "entrapment"],
    ...     }
    ... )
    >>> kept, unsearchable = searchable_forms(forms)
    >>> kept["mods"].tolist(), unsearchable["sequence"].tolist()
    (['Oxidation@M'], ['VKR'])
    """
    known = forms["mods"].map(
        lambda mods: all(mod_to_unimod_dict[name] in DIANN_KNOWN_UNIMOD for name in mods.split(";") if name)
    )
    kept = forms.loc[known]
    sides = forms[["sequence", "side"]].drop_duplicates()
    unsearchable = sides.loc[~sides["sequence"].isin(kept["sequence"])].reset_index(drop=True)
    return kept.reset_index(drop=True), unsearchable


def _prune_fasta(path: Path, removed: set[str]) -> None:
    records = _read_fasta(path)
    _write_fasta(
        path,
        [
            (header, sequence)
            for header, sequence in records
            if not (header.startswith("a|") and normalize_peptide_sequence(sequence) in removed)
        ],
    )


def prune_panel(panel: Path, unsearchable: pd.DataFrame) -> dict:
    """Remove sequences without a searchable form from a copied panel's receipt and FASTA files.

    The panel then holds no sequence the DIA library leaves out for lack of a form; sequences
    longer than the library's length bound stay in the panel and are excluded when counting. A shuffle
    inherits its parent's forms, so a parent and its shuffle are always removed together;
    a broken pair fails loudly.

    Parameters
    ----------
    panel : pathlib.Path
        Intact panel directory holding copies of the source receipt and FASTA files.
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


def _specs(panel_root: Path, species: list[str], prefix: str) -> list[tuple[str, str, Path]]:
    unknown = set(species) - {target for target, _ in PAIRS}
    if unknown:
        raise typer.BadParameter(f"Unknown species: {sorted(unknown)}")
    specs = []
    for target, donor in PAIRS:
        if target in species:
            specs.extend((target, entrap, panel_root / target / f"{prefix}_{entrap}") for entrap in (donor, "shuffled"))
    return specs


@app.command()
def prepare(
    species: list[str] = typer.Option(..., help="Target species to prepare, foreign and shuffled panels."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
) -> None:
    """Copy screened panels into fresh intact directories and write their predicted forms."""
    for target, entrap, output_dir in _specs(panel_root, species, INTACT_PANEL_PREFIX):
        source = panel_root / target / f"{SOURCE_PREFIX}_{entrap}"
        receipt = json.loads((source / "entrapment_sets.json").read_text(encoding="utf-8"))
        output_dir.mkdir(exist_ok=False)
        for name in COPIED_FILES:
            shutil.copy2(source / name, output_dir / name)
        forms, unsearchable = searchable_forms(panel_forms(receipt))
        prune_panel(output_dir, unsearchable)
        forms.to_csv(output_dir / FORMS_NAME, sep="\t", index=False)
        logger.info("Prepared {} with {:,} appended forms.", output_dir, len(forms))


@app.command()
def submit(
    species: list[str] = typer.Option(..., help="Target species whose prepared panels are submitted."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
    cpu_partition: str = typer.Option("p.hpcl93"),
) -> None:
    """Submit library generation, DIA-NN search and analysis, then the FDP report."""
    configs = []
    for target, _, output_dir in _specs(panel_root, species, INTACT_PANEL_PREFIX):
        if (output_dir / "dia_search_submission.json").exists():
            raise FileExistsError(f"{output_dir} was already submitted")
        config = compose_workflow_config(
            target,
            output_dir,
            DEFAULT_DATASET,
            cpu_partition,
            extra_overrides=[
                f"speclib.appended_forms={output_dir / FORMS_NAME}",
                *DIANN_OVERRIDES,
                f"diann.qvalue={SWEEP_QVALUE}",
            ],
        )
        validate_selected_steps(config, select_steps(config))
        configs.append((output_dir, config))
    analysis_jobs = []
    for output_dir, config in configs:
        job_ids = submit_dia_search_pipeline(config, REPOSITORY_ROOT)
        logger.info("Submitted {}: {}", output_dir, job_ids)
        analysis_jobs.append(job_ids["analysis"])
    submit_fdp_reports(configs[0][1], tuple(analysis_jobs), panel_root, INTACT_PANEL_PREFIX, SEARCHABLE_MAX_LENGTH)


def protein_decoys(records: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Decoys of a protein FASTA: reversed reference proteins, pseudo-reversed appended entries.

    Reference proteins are reversed whole, as Philosopher does, and digested by the search.
    Appended entries (``a|`` headers) are reversed except for their C-terminal residue, so a
    decoy keeps its target's length, composition and C terminus. Internal K or R move with
    the reversal, so a decoy of an entry with internal cleavage sites digests into pieces of
    other lengths than its target's. Only appended decoys identical to an appended target
    are dropped.

    Parameters
    ----------
    records : list[tuple[str, str]]
        Header (without ``>``) and sequence of each target record.

    Returns
    -------
    list[tuple[str, str]]
        Decoy header, prefixed with ``DECOY_PREFIX``, and sequence of each kept decoy,
        reference decoys first.

    Example
    -------
    >>> from experiments.entrapment.intact import protein_decoys
    >>> protein_decoys([("sp|P1|REF", "MAAKGGR"), ("a|alphanovo_1|alphanovo_1", "PEPTIDEK")])
    [('rev_sp|P1|REF', 'RGGKAAM'), ('rev_a|alphanovo_1|alphanovo_1', 'EDITPEPK')]
    """
    reference = [
        (f"{DECOY_PREFIX}{header}", sequence[::-1]) for header, sequence in records if not header.startswith("a|")
    ]
    appended = [(header, sequence) for header, sequence in records if header.startswith("a|")]
    targets = {sequence for _, sequence in appended}
    decoys = [(f"{DECOY_PREFIX}{header}", fasta.reverse(sequence, keep_cterm=True)) for header, sequence in appended]
    return reference + [(header, sequence) for header, sequence in decoys if sequence not in targets]


def _read_fasta(path: Path) -> list[tuple[str, str]]:
    records = []
    for block in path.read_text(encoding="utf-8").split(">")[1:]:
        header, *lines = block.splitlines()
        records.append((header, "".join(lines)))
    return records


def _write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.write_text("".join(f">{header}\n{sequence}\n" for header, sequence in records), encoding="utf-8")


def _write_dda_database(run: Path, panel: Path) -> Path:
    shutil.copy2(panel / "extended.fasta", run / "extended.fasta")
    records = _read_fasta(run / "extended.fasta")
    target_decoy = run / "extended_target_decoy.fasta"
    _write_fasta(target_decoy, records + protein_decoys(records))
    return target_decoy


@app.command("prepare-dda")
def prepare_dda(
    species: list[str] = typer.Option(..., help="Target species to prepare, foreign and shuffled panels."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
    output_root: Path = typer.Option(MANUSCRIPT_ROUTE),
    cluster: str = typer.Option("hpcl10", help=f"One of {sorted(CLUSTERS)}."),
) -> None:
    """Build and submit the DDA search of every intact panel.

    Each search runs on the panel's protein FASTA with the decoys of :func:`protein_decoys` and
    the workflow of ``dda._write_workflow``, which searches neither protein N-terminal acetylation
    nor N-terminal methionine clipping, unlike the DIA library. Appended entries are digested
    like proteins and are not restricted to their predicted forms.
    """
    for target, entrap, panel in _specs(panel_root, species, INTACT_PANEL_PREFIX):
        run = output_root / target / f"dda_{INTACT_PANEL_PREFIX}_{entrap}"
        run.mkdir(parents=True)
        target_decoy = _write_dda_database(run, panel)
        shutil.copy2(panel / "entrapment_sets.json", run / "entrapment_sets.json")
        (mzml,) = (panel_root / target / "mzML").glob("*_DDA.mzML")
        (run / mzml.name).symlink_to(mzml)
        (run / "search.fp-manifest").write_text(f"{run / mzml.name}\t{EXPERIMENT_NAME}\t\tDDA\n", encoding="utf-8")
        _write_workflow(target_decoy, run / "search.workflow")
        script = run / "run.sbatch"
        script.write_text(_sbatch_script(run, CLUSTERS[cluster]), encoding="utf-8")
        login = CLUSTERS[cluster]["login_host"]
        command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", login, f"sbatch --parsable {script}"]
        submitted = subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603
        logger.info("{}: job {}", run, submitted.stdout.strip())


if __name__ == "__main__":
    app()
