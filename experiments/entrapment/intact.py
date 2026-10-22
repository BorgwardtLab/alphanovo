"""Rerun the screened entrapment panels with intact appended peptides in their predicted forms.

Each rerun panel copies the receipt and FASTA files of an existing ``screened_*`` panel, so the
candidates, entrapment sequences and ratio are unchanged. Appended entries are searched intact
and only in the modified forms AlphaNovo predicted for them: candidates take the forms predicted
for their own sequence, foreign entrapment sequences the forms the donor species' predictions
carry, and shuffled entrapment sequences the forms of their parent with each modification moved
with its residue. Reference proteins keep the library's digestion and modification rules.
"""

import hashlib
import json
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import pandas as pd
import typer
from alphabase.spectral_library.translate import mod_to_unimod_dict
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.cli.dda_search import submit_dda_search
from alphanovo.cli.dia_search import (
    select_steps,
    submit_dia_search_pipeline,
    submitit_executor,
    validate_selected_steps,
)
from alphanovo.constants import MODIFICATION_ALIASES, normalize_mod_names
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.build import MIN_SCORE
from experiments.entrapment.dda import (
    CLUSTERS,
    DECOY_PREFIX,
    EXPERIMENT_NAME,
    FDR_LEVELS,
    FRAGPIPE_ROOT,
    _filter_level,
    _philosopher,
    _sbatch_script,
)
from experiments.entrapment.workflow import (
    DEFAULT_DATASET,
    PAIRS,
    REPOSITORY_ROOT,
    _archive_submission_manifest,
    _compose_workflow_config,
    _submit_fdp_reports,
    validate_panel_sets,
)

DEFAULT_PANEL_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/dark/JBMR")
SOURCE_PREFIX = "screened"
PANEL_PREFIX = "intact_screened"
FORMS_NAME = "appended_forms.tsv"
FORMS_RECEIPT_NAME = "appended_forms.json"
COPIED_FILES = ("entrapment_sets.json", "target_extended.fasta", "extended.fasta")
# Plasma run settings.
DIANN_OVERRIDES = (
    "diann.reannotate=false",
    "diann.individual_mass_acc=true",
    "diann.individual_windows=true",
    "diann.no_norm=true",
)
Q01 = 0.01
# Run q-value of the search behind the FDR threshold sweep, which extends past 1%.
SWEEP_QVALUE = 0.1
DDA_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/entrapment_intact/JBMR")
# The Fig. 5 intact searches' frozen workflow; only the reference chemistry shared with the
# DIA library and the database shard count are changed.
FROZEN_WORKFLOW = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/outputs/"
    "fig5_intact_searches_20260930T093128Z/inputs/pooled_augmented/search.workflow"
)
# ``shared`` is the reference chemistry of the DIA library; ``original`` keeps the frozen
# workflow's digestion to separate the chemistry change from intact searching.
WORKFLOW_OVERRIDES = {
    "shared": {
        "msfragger.allowed_missed_cleavage_1": "1",
        "msfragger.digest_min_length": "7",
        "msfragger.digest_max_length": "30",
        "msfragger.max_variable_mods_per_peptide": "1",
        "msfragger.misc.slice-db": "1",
    },
    "original": {"msfragger.misc.slice-db": "1"},
}
# Longest peptide the libraries and searches hold, and so the longest counted panel member.
SEARCHABLE_MAX_LENGTH = 30
DDA_PEPTIDE_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/entrapment_intact/JBMR_dda_peptides")
# Each entry is one library peptide, kept whole by an enzyme cutting only at J, which no
# entry contains; FragPipe writes FragPipe's own "nocleavage" enzyme with an empty cut site,
# which MSFragger digests. Protein N-terminal acetylation and methionine clipping would
# otherwise apply to every peptide entry.
PEPTIDE_WORKFLOW_OVERRIDES = {
    "msfragger.search_enzyme_name_1": "custom",
    "msfragger.search_enzyme_cut_1": "J",
    "msfragger.search_enzyme_nocut_1": "",
    "msfragger.allowed_missed_cleavage_1": "0",
    "msfragger.clip_nTerm_M": "false",
    "msfragger.digest_min_length": "7",
    "msfragger.digest_max_length": str(SEARCHABLE_MAX_LENGTH),
    "msfragger.max_variable_mods_per_peptide": "1",
    "msfragger.misc.slice-db": "1",
}
PROTEIN_NTERM_ACETYL = "42.0106,[^,true,1"
JAVA_HOME = Path("/fs/pool/pool-apps-rzg/system/SLE_15/packages/x86_64/jdk/17.0.10")
DDA_CPUS = 16
DDA_MEM_GB = 64
DDA_HEAP_GB = 48
DDA_TIMEOUT_MIN = 360
# Modifications DIA-NN 2.3.2 recognises in a library without unimod.obo in its installation
# folder, tested by loading a library carrying each accession the panels' predictions use.
# Forms with any other modification are left out: DIA-NN cannot recompute their masses.
DIANN_KNOWN_UNIMOD = frozenset(
    {"UniMod:1", "UniMod:4", "UniMod:21", "UniMod:35", "UniMod:121", "UniMod:312", "UniMod:888"}
)
TOKEN = re.compile(r"\[([^\]]+)\]|([A-Z])")

app = typer.Typer(add_completion=False)


def parse_modified_sequence(modified: str) -> tuple[str, tuple[tuple[int, str], ...]]:
    """Split a detokenized AlphaNovo prediction into its sequence and modifications.

    A residue-specific token stands for its residue; terminal tokens carry no residue.
    Sites follow AlphaBase: ``0`` for the N terminus, ``-1`` for the C terminus, and the
    one-based residue position otherwise.

    Parameters
    ----------
    modified : str
        Detokenized prediction such as ``[Acetyl@Any_N-term]PEP[Oxidation@M]K``.

    Returns
    -------
    tuple[str, tuple[tuple[int, str], ...]]
        Unmodified sequence and ``(site, modification)`` pairs sorted by site.

    Example
    -------
    >>> from experiments.entrapment.intact import parse_modified_sequence
    >>> parse_modified_sequence("[Acetyl@Any_N-term]PEP[Oxidation@M][Carbamidomethyl@C]K")
    ('PEPMCK', ((0, 'Acetyl@Any_N-term'), (4, 'Oxidation@M'), (5, 'Carbamidomethyl@C')))
    """
    residues: list[str] = []
    modifications: list[tuple[int, str]] = []
    end = 0
    for match in TOKEN.finditer(modified):
        if match.start() != end:
            raise ValueError(f"Unparsable prediction {modified!r}")
        end = match.end()
        name, residue = match.groups()
        if residue is not None:
            residues.append(residue)
            continue
        name = normalize_mod_names(name, MODIFICATION_ALIASES)
        location = name.rsplit("@", 1)[1]
        if len(location.split("^", 1)[0]) == 1:
            residues.append(location[0])
            modifications.append((len(residues), name))
        elif "N-term" in location:
            modifications.append((0, name))
        elif "C-term" in location:
            modifications.append((-1, name))
        else:
            raise ValueError(f"Unknown modification location in {modified!r}")
    if end != len(modified):
        raise ValueError(f"Unparsable prediction {modified!r}")
    return "".join(residues), tuple(sorted(modifications))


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
        usecols=["peptide_prediction_detokenized", "peptide_prediction_detokenized_unmodified", "score"],
    ).dropna()
    frame = frame.loc[frame["score"] >= MIN_SCORE]
    normalized = frame["peptide_prediction_detokenized_unmodified"].map(normalize_peptide_sequence)
    forms: defaultdict[str, set[tuple[tuple[int, str], ...]]] = defaultdict(set)
    for sequence, modified in zip(normalized, frame["peptide_prediction_detokenized"], strict=True):
        if sequence not in sequences:
            continue
        parsed_sequence, modifications = parse_modified_sequence(modified)
        if normalize_peptide_sequence(parsed_sequence) != sequence:
            raise ValueError(f"Prediction {modified!r} does not spell {sequence}")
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
        entrapment_forms = {
            shuffle: transfer_forms(parent, shuffle, target_forms[parent])
            for parent, shuffle in zip(targets, entrapments, strict=True)
        }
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
    kept: list[str] = []
    record: list[str] = []
    for line in [*path.read_text(encoding="utf-8").splitlines(keepends=True), ">"]:
        if line.startswith(">") and record:
            sequence = normalize_peptide_sequence("".join(part.strip() for part in record[1:]))
            if not (record[0].startswith(">a|") and sequence in removed):
                kept.extend(record)
            record = []
        record.append(line)
    path.write_text("".join(kept), encoding="utf-8")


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _specs(panel_root: Path, species: list[str], prefix: str) -> list[tuple[str, str, Path]]:
    unknown = set(species) - {target for target, _ in PAIRS}
    if unknown:
        raise typer.BadParameter(f"Unknown species: {sorted(unknown)}")
    specs = []
    for target, donor in PAIRS:
        if target in species:
            specs.extend((target, entrap, panel_root / target / f"{prefix}_{entrap}") for entrap in (donor, "shuffled"))
    return specs


def _modification_summary(forms: pd.DataFrame) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for side, group in forms.groupby("side"):
        names = group["mods"].str.split(";").explode()
        summary[str(side)] = {
            "sequences": int(group["sequence"].nunique()),
            "forms": len(group),
            **{f"mod:{name}": int(count) for name, count in names[names != ""].value_counts().items()},
        }
    return summary


@app.command()
def prepare(
    species: list[str] = typer.Option(..., help="Target species to prepare, foreign and shuffled panels."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
) -> None:
    """Copy screened panels into fresh intact directories and write their predicted forms."""
    for target, entrap, output_dir in _specs(panel_root, species, PANEL_PREFIX):
        source = panel_root / target / f"{SOURCE_PREFIX}_{entrap}"
        receipt = validate_panel_sets(target, entrap, source)
        output_dir.mkdir(exist_ok=False)
        copies = {}
        for name in COPIED_FILES:
            shutil.copy2(source / name, output_dir / name)
            source_hash, copy_hash = _sha256(source / name), _sha256(output_dir / name)
            if source_hash != copy_hash:
                raise OSError(f"Copy of {source / name} differs from its source")
            copies[name] = {"source": str(source / name), "sha256": source_hash}
        forms, unsearchable = searchable_forms(panel_forms(receipt))
        prune_panel(output_dir, unsearchable)
        validate_panel_sets(target, entrap, output_dir)
        forms.to_csv(output_dir / FORMS_NAME, sep="\t", index=False)
        payload = {
            "source_panel": str(source),
            "copied_files": copies,
            "min_score": MIN_SCORE,
            "shuffle_site_mapping": "k-th occurrence of a residue in the parent to its k-th occurrence in the shuffle",
            "searchable_unimod": sorted(DIANN_KNOWN_UNIMOD),
            "unsearchable_sequences": unsearchable.to_dict("records"),
            "summary": _modification_summary(forms),
        }
        (output_dir / FORMS_RECEIPT_NAME).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        logger.info("Prepared {} with {:,} appended forms.", output_dir, len(forms))


@app.command()
def submit(
    species: list[str] = typer.Option(..., help="Target species whose prepared panels are submitted."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
    cpu_partition: str = typer.Option("p.hpcl93"),
) -> None:
    """Submit library generation, DIA-NN search and analysis, then the FDP report."""
    configs = []
    for target, _, output_dir in _specs(panel_root, species, PANEL_PREFIX):
        if (output_dir / "dia_search_submission.json").exists():
            raise FileExistsError(f"{output_dir} was already submitted")
        config = _compose_workflow_config(
            target,
            output_dir,
            DEFAULT_DATASET,
            cpu_partition,
            extra_overrides=[f"speclib.appended_forms={output_dir / FORMS_NAME}", *DIANN_OVERRIDES],
        )
        validate_selected_steps(config, select_steps(config))
        configs.append((output_dir, config))
    analysis_jobs = []
    for output_dir, config in configs:
        job_ids = submit_dia_search_pipeline(config, REPOSITORY_ROOT)
        logger.info("Submitted {}: {}", output_dir, job_ids)
        analysis_jobs.append(job_ids["analysis"])
    _submit_fdp_reports(configs[0][1], tuple(analysis_jobs), panel_root, PANEL_PREFIX, SEARCHABLE_MAX_LENGTH)


@app.command("submit-sweep")
def submit_sweep(
    species: list[str] = typer.Option(..., help="Target species whose searched panels are swept."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
    cpu_partition: str = typer.Option("p.hpcl93"),
) -> None:
    """Search the existing libraries again at a run q-value of 0.1 for the FDR threshold sweep.

    The q-value 0.01 search and its analysis report move under a ``q01_`` prefix, as in the
    ``screened_*`` panels, so the sweep search takes the pipeline's default location.
    """
    configs = []
    for target, _, output_dir in _specs(panel_root, species, PANEL_PREFIX):
        (search_dir,) = output_dir.glob("search_*_diann")
        if f"--qvalue {Q01}" not in (search_dir / "report.log.txt").read_text(encoding="utf-8"):
            raise ValueError(f"{search_dir} is not a q-value {Q01} search")
        q01_dir = search_dir.with_name(f"q01_{search_dir.name}")
        if q01_dir.exists():
            raise FileExistsError(q01_dir)
        config = _compose_workflow_config(
            target,
            output_dir,
            DEFAULT_DATASET,
            cpu_partition,
            extra_overrides=[
                f"speclib.appended_forms={output_dir / FORMS_NAME}",
                *DIANN_OVERRIDES,
                f"diann.qvalue={SWEEP_QVALUE}",
                "workflow.from_stage=search",
            ],
        )
        validate_selected_steps(config, select_steps(config))
        configs.append((output_dir, search_dir, q01_dir, config))
    analysis_jobs = []
    for output_dir, search_dir, q01_dir, config in configs:
        search_dir.rename(q01_dir)
        (output_dir / "dia_search_report.txt").rename(output_dir / "q01_dia_search_report.txt")
        _archive_submission_manifest(output_dir)
        job_ids = submit_dia_search_pipeline(config, REPOSITORY_ROOT)
        logger.info("Submitted sweep search for {}: {}", output_dir, job_ids)
        analysis_jobs.append(job_ids["analysis"])
    _submit_fdp_reports(configs[0][3], tuple(analysis_jobs), panel_root, PANEL_PREFIX, SEARCHABLE_MAX_LENGTH)


def _dda_paths(dda_root: Path, target: str, entrap: str) -> tuple[Path, Path, Path]:
    run = dda_root / target / f"dda_{PANEL_PREFIX}_{entrap}"
    return run, run.with_name(run.name + "_inputs"), run.with_name(run.name + "_submitit")


def _write_dda_workflow(destination: Path, chemistry: str) -> None:
    overrides = WORKFLOW_OVERRIDES[chemistry]
    lines = FROZEN_WORKFLOW.read_text(encoding="utf-8").splitlines()
    keys = [line.split("=", 1)[0] for line in lines]
    missing = overrides.keys() - set(keys)
    if missing:
        raise ValueError(f"{FROZEN_WORKFLOW} lacks {sorted(missing)}")
    rewritten = [f"{key}={overrides[key]}" if key in overrides else line for key, line in zip(keys, lines, strict=True)]
    destination.write_text("\n".join(rewritten) + "\n", encoding="utf-8")


def _dda_config(run: Path, inputs: Path, submitit: Path, target_decoy: Path, cpu_partition: str) -> dict:
    return {
        "paths": {
            "target_decoy_fasta": str(target_decoy),
            "fragpipe_workflow": str(inputs / "search.workflow"),
            "fragpipe_manifest": str(inputs / "search.fp-manifest"),
            "output_dir": str(run),
        },
        "tools": {
            "fragpipe": str(FRAGPIPE_ROOT / "bin" / "fragpipe"),
            "tools_folder": str(FRAGPIPE_ROOT / "tools"),
            "msfragger": str(FRAGPIPE_ROOT / "tools" / "MSFragger-4.1.jar"),
            "java_home": str(JAVA_HOME),
            "ram_gb": DDA_HEAP_GB,
        },
        "native_inventory": {"workers": 1, "heap_gb": 8, "native_threads": 1},
        "workflow": {
            "launcher": {
                "_target_": "hydra_plugins.hydra_submitit_launcher.submitit_launcher.SlurmLauncher",
                "partition": cpu_partition,
                "nodes": 1,
                "tasks_per_node": 1,
                "cpus_per_task": DDA_CPUS,
                "mem_gb": DDA_MEM_GB,
                "timeout_min": DDA_TIMEOUT_MIN,
                "gpus_per_node": 0,
                "gpus_per_task": 0,
                "name": f"dda-{run.parent.name}-{run.name}",
                "submitit_folder": str(submitit / "%j"),
                "max_num_timeout": 0,
                "setup": ["export SLURM_CPU_BIND=none"],
            }
        },
    }


def sweep_dda(run: Path, receipt: Path) -> None:
    """Rerun Philosopher's filter at every FDR level on one completed intact DDA search.

    Parameters
    ----------
    run : pathlib.Path
        Completed ``dda_search`` output directory.
    receipt : pathlib.Path
        Panel ``entrapment_sets.json``, copied into the run for ``dda analyze``.
    """
    if not (run / "COMPLETE.json").is_file():
        raise FileNotFoundError(f"{run} has no completed DDA search")
    shutil.copy2(receipt, run / "entrapment_sets.json")
    for level in FDR_LEVELS:
        _filter_level(run, run / "database" / "target_decoy.faa", level)


@app.command("prepare-dda")
def prepare_dda(
    species: list[str] = typer.Option(..., help="Target species to prepare, foreign and shuffled panels."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
    dda_root: Path = typer.Option(DDA_ROOT, help="Outside pool-mann-projects, which dda_search refuses to write."),
    cpu_partition: str = typer.Option("p.hpcl93"),
    chemistry: str = typer.Option("shared", help=f"Reference digestion: one of {sorted(WORKFLOW_OVERRIDES)}."),
) -> None:
    """Write the target/decoy database, workflow, manifest and configuration of each intact DDA search."""
    for target, entrap, panel in _specs(panel_root, species, PANEL_PREFIX):
        run, inputs, submitit = _dda_paths(dda_root, target, entrap)
        validate_panel_sets(target, entrap, panel)
        inputs.mkdir(parents=True, exist_ok=False)
        shutil.copy2(panel / "extended.fasta", inputs / "extended.fasta")
        shutil.copy2(panel / "entrapment_sets.json", inputs / "entrapment_sets.json")
        _philosopher(["workspace", "--init", "--nocheck"], inputs)
        _philosopher(["database", "--custom", str(inputs / "extended.fasta"), "--prefix", DECOY_PREFIX], inputs)
        _philosopher(["workspace", "--clean", "--nocheck"], inputs)
        (target_decoy,) = inputs.glob("*-decoys-extended.fasta.fas")
        (mzml,) = (panel_root / target / "mzML").glob("*_DDA.mzML")
        (inputs / "search.fp-manifest").write_text(f"{mzml}\t{EXPERIMENT_NAME}\t\tDDA\n", encoding="utf-8")
        _write_dda_workflow(inputs / "search.workflow", chemistry)
        config = _dda_config(run, inputs, submitit, target_decoy, cpu_partition)
        OmegaConf.save(OmegaConf.create(config), inputs / "dda_search.yaml")
        logger.info("Prepared {}", inputs)


@app.command("submit-dda")
def submit_dda(
    species: list[str] = typer.Option(..., help="Target species whose prepared DDA searches are submitted."),
    dda_root: Path = typer.Option(DDA_ROOT),
) -> None:
    """Submit each prepared intact DDA search and its dependent Philosopher sweep."""
    for target, entrap, _ in _specs(dda_root, species, PANEL_PREFIX):
        run, inputs, _ = _dda_paths(dda_root, target, entrap)
        config = OmegaConf.load(inputs / "dda_search.yaml")
        job_id = submit_dda_search(config)
        launcher = OmegaConf.merge(
            config.workflow.launcher,
            {"name": f"sweep-{target}-{entrap}", "cpus_per_task": 2, "mem_gb": 16, "timeout_min": 120},
        )
        sweep = submitit_executor(launcher, (job_id,)).submit(sweep_dda, run, inputs / "entrapment_sets.json")
        logger.info("Submitted {} as {} with sweep {}", run, job_id, sweep.job_id)


def peptide_fasta_records(library: pd.DataFrame) -> list[tuple[str, str]]:
    """One FASTA record per peptide of a DIA library, named by the side its proteins fall on.

    A peptide of any reference protein is named as a reference entry; the others keep their
    appended accessions, joined with ``+`` so that a peptide shared by a target and an
    entrapment entry still carries both markers.

    Parameters
    ----------
    library : pd.DataFrame
        ``StrippedPeptide`` and semicolon-delimited ``ProteinID`` columns of the library.

    Returns
    -------
    list[tuple[str, str]]
        Header (without ``>``) and sequence of each record, in sequence order.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.entrapment.intact import peptide_fasta_records
    >>> library = pd.DataFrame(
    ...     {
    ...         "StrippedPeptide": ["PEPTIDEK", "AAAAAAAK", "CCCCCCCK", "PEPTIDEK"],
    ...         "ProteinID": ["P1;alphanovo_3", "entrap_2", "alphanovo_1;entrap_5", "P1;alphanovo_3"],
    ...     }
    ... )
    >>> peptide_fasta_records(library)
    [('a|entrap_2|pep0', 'AAAAAAAK'), ('a|alphanovo_1+entrap_5|pep1', 'CCCCCCCK'), ('sp|P1|pep2', 'PEPTIDEK')]
    """
    proteins = library.groupby("StrippedPeptide")["ProteinID"].agg(lambda ids: sorted(set(";".join(ids).split(";"))))
    records = []
    for index, (sequence, accessions) in enumerate(proteins.items()):
        reference = [accession for accession in accessions if not accession.startswith(("alphanovo_", "entrap_"))]
        header = f"sp|{reference[0]}|pep{index}" if reference else f"a|{'+'.join(accessions)}|pep{index}"
        records.append((header, sequence))
    return records


def pseudo_reversed_decoys(records: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Decoy of each peptide record, reversed except for its C-terminal residue.

    Reversing a whole tryptic peptide moves its K or R to the N terminus, so decoys of a
    peptide database would differ from targets at the C terminus and the search could tell
    them apart. Keeping the C-terminal residue preserves it, the length and the composition.
    A decoy identical to any target sequence is dropped.

    Parameters
    ----------
    records : list[tuple[str, str]]
        Header (without ``>``) and sequence of each target record.

    Returns
    -------
    list[tuple[str, str]]
        Decoy header, prefixed with ``DECOY_PREFIX``, and sequence of each kept decoy.

    Example
    -------
    >>> from experiments.entrapment.intact import pseudo_reversed_decoys
    >>> pseudo_reversed_decoys([("sp|P1|pep0", "PEPTIDEK"), ("a|alphanovo_1|pep1", "ABAK"), ("sp|P2|pep2", "BAAK")])
    [('rev_sp|P1|pep0', 'EDITPEPK'), ('rev_sp|P2|pep2', 'AABK')]
    """
    targets = {sequence for _, sequence in records}
    decoys = [(f"{DECOY_PREFIX}{header}", sequence[-2::-1] + sequence[-1]) for header, sequence in records]
    return [(header, sequence) for header, sequence in decoys if sequence not in targets]


def _write_peptide_workflow(destination: Path, target_decoy: Path) -> None:
    lines = FROZEN_WORKFLOW.read_text(encoding="utf-8").splitlines()
    overrides = {**PEPTIDE_WORKFLOW_OVERRIDES, "database.db-path": str(target_decoy)}
    keys = [line.split("=", 1)[0] for line in lines]
    missing = overrides.keys() - set(keys)
    if missing:
        raise ValueError(f"{FROZEN_WORKFLOW} lacks {sorted(missing)}")
    rewritten = [f"{key}={overrides[key]}" if key in overrides else line for key, line in zip(keys, lines, strict=True)]
    (var_mods,) = [index for index, key in enumerate(keys) if key == "msfragger.table.var-mods"]
    if PROTEIN_NTERM_ACETYL not in rewritten[var_mods]:
        raise ValueError(f"{FROZEN_WORKFLOW} does not enable protein N-terminal acetylation as expected")
    rewritten[var_mods] = rewritten[var_mods].replace(
        PROTEIN_NTERM_ACETYL, PROTEIN_NTERM_ACETYL.replace("true", "false")
    )
    destination.write_text("\n".join(rewritten) + "\n", encoding="utf-8")


@app.command("prepare-dda-peptides")
def prepare_dda_peptides(
    species: list[str] = typer.Option(..., help="Target species to prepare, foreign and shuffled panels."),
    panel_root: Path = typer.Option(DEFAULT_PANEL_ROOT),
    dda_root: Path = typer.Option(DDA_PEPTIDE_ROOT),
    cluster: str = typer.Option("hpcl10", help=f"One of {sorted(CLUSTERS)}."),
) -> None:
    """Search each panel's DIA library peptides as whole FASTA entries in the DDA run and submit it.

    Every library peptide becomes its own entry and MSFragger does not cleave, so the DDA
    search holds the same peptide sequences as the DIA library without modifying MSFragger.
    Decoys are pseudo-reversed peptides, written here instead of by Philosopher.
    """
    for target, entrap, panel in _specs(panel_root, species, PANEL_PREFIX):
        validate_panel_sets(target, entrap, panel)
        run = dda_root / target / f"dda_{PANEL_PREFIX}_{entrap}"
        run.mkdir(parents=True)
        library = pd.read_csv(
            panel / "speclib.tsv", sep="\t", usecols=["StrippedPeptide", "ProteinID"]
        ).drop_duplicates()
        records = peptide_fasta_records(library)
        if any("J" in sequence for _, sequence in records):
            raise ValueError(f"{panel} library holds a peptide containing J, the residue the DDA enzyme cuts at")
        (run / "extended.fasta").write_text(
            "".join(f">{header}\n{sequence}\n" for header, sequence in records), encoding="utf-8"
        )
        decoys = pseudo_reversed_decoys(records)
        target_decoy = run / "extended_target_decoy.fasta"
        target_decoy.write_text(
            "".join(f">{header}\n{sequence}\n" for header, sequence in records + decoys), encoding="utf-8"
        )
        shutil.copy2(panel / "entrapment_sets.json", run / "entrapment_sets.json")
        (mzml,) = (panel_root / target / "mzML").glob("*_DDA.mzML")
        (run / mzml.name).symlink_to(mzml)
        (run / "search.fp-manifest").write_text(f"{run / mzml.name}\t{EXPERIMENT_NAME}\t\tDDA\n", encoding="utf-8")
        _write_peptide_workflow(run / "search.workflow", target_decoy)
        script = run / "run.sbatch"
        script.write_text(_sbatch_script(run, CLUSTERS[cluster]), encoding="utf-8")
        login = CLUSTERS[cluster]["login_host"]
        command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", login, f"sbatch --parsable {script}"]
        submitted = subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603
        logger.info(
            "{}: {:,} peptide entries, {:,} decoys, job {}", run, len(records), len(decoys), submitted.stdout.strip()
        )


if __name__ == "__main__":
    app()
