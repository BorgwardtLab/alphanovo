"""Prepare matched nonspecific MPNST target/decoy databases and run the two DDA searches."""

import json
import os
from enum import StrEnum
from pathlib import Path
from typing import cast

import typer
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.cli.dda_search import read_workflow, run_dda_search, workflow_fields
from alphanovo.constants.search import APPENDED_PREFIX, DECOY_PREFIX
from alphanovo.utils.io import read_fasta_records
from alphanovo.utils.peptides import normalize_peptide_sequence

app = typer.Typer()
LEBEDEV = Path("/fs/pool/pool-mann-projects/Lebedev")
HISTORICAL = LEBEDEV / "dark/HumanP1/fair_rebuild/dda_adjudication"
MANIFEST = HISTORICAL / "manifests/humanp1_dda_8wells.fp-manifest"
WORKFLOW = HISTORICAL / "workflows/humanp1_combined_fdr01_phos.workflow"
EXTENDED = LEBEDEV / "inference_861759_fig6_beam10_ret20_20261112/figure6_20261119/fdr_0.01/search/extended.fasta"
OUTPUT = here() / "output/dda_reassignment/mpnst_dda"


class Arm(StrEnum):
    REFERENCE = "reference"
    EXTENDED = "extended"


def write_matched_databases(source: Path, reference_path: Path, extended_path: Path) -> tuple[int, int, int]:
    """Add whole-sequence decoys to reference proteins and nonspecific HLA peptides.

    Parameters
    ----------
    source : pathlib.Path
        Target FASTA with appended AlphaNovo peptides identified by the ``a|`` prefix.
    reference_path, extended_path : pathlib.Path
        New target/decoy FASTAs for the reference arm and the arm with the appended peptides.

    Returns
    -------
    tuple of int
        Counts of reference targets, appended targets and omitted appended decoys.
        An appended decoy is omitted if it is I/L-equivalent to an appended target.
    """
    appended = set()
    for header, sequence in read_fasta_records(source):
        if header.startswith(DECOY_PREFIX):
            raise ValueError(f"Pre-existing decoy in the target FASTA: {header}")
        if header.startswith(APPENDED_PREFIX):
            appended.add(normalize_peptide_sequence(sequence))
    if reference_path.exists() or extended_path.exists():
        raise FileExistsError("The matched target/decoy output paths must both be new")
    reference_targets = appended_targets = skipped_decoys = 0
    with reference_path.open("x") as reference, extended_path.open("x") as extended:
        for header, sequence in read_fasta_records(source):
            is_appended = header.startswith(APPENDED_PREFIX)
            record = f">{header}\n{sequence}\n"
            decoy = sequence[::-1]
            if is_appended and normalize_peptide_sequence(decoy) in appended:
                skipped_decoys += 1
            else:
                record += f">{DECOY_PREFIX}{header}\n{decoy}\n"
            extended.write(record)
            if is_appended:
                appended_targets += 1
            else:
                reference_targets += 1
                reference.write(record)
    return reference_targets, appended_targets, skipped_decoys


@app.command()
def prepare(output: Path = OUTPUT) -> None:
    """Keep identical reference targets and decoys in both arms and reverse HLA peptides whole."""
    output.mkdir(exist_ok=True, parents=True)
    reference_targets, appended_targets, skipped_decoys = write_matched_databases(
        EXTENDED, output / "reference.fasta", output / "extended.fasta"
    )
    write_mpnst_workflow(output / "mpnst.workflow")
    (output / "fasta_counts.json").write_text(
        json.dumps(
            {
                "reference_targets": reference_targets,
                "appended_targets": appended_targets,
                "appended_decoys_omitted_due_to_il_equivalent_target": skipped_decoys,
            },
            indent=2,
        )
        + "\n"
    )


def write_mpnst_workflow(destination: Path) -> None:
    """Retain historical search chemistry and fit the MSFragger 4.1 peptide index limit."""
    contents = read_workflow(WORKFLOW)
    overrides = {
        "phi-report.print-decoys": ("false", "true"),
        "msfragger.misc.slice-db": ("32", "128"),
    }
    settings = workflow_fields(contents)
    for key, (historical, matched) in overrides.items():
        if settings[key] != historical:
            raise ValueError(f"Unexpected historical value for {key}: {settings[key]}")
        contents = contents.replace(f"{key}={historical}\n", f"{key}={matched}\n")
    with destination.open("x") as handle:
        handle.write(contents)


@app.command()
def run(arm: Arm, scratch: Path, output: Path = OUTPUT) -> None:
    """Run one search in a job-private node-local workspace using the shared FragPipe worker."""
    tools = cast("DictConfig", OmegaConf.load(here() / "config/dda_search.yaml")).tools
    threads = int(os.environ["SLURM_CPUS_PER_TASK"])
    memory_gb = int(os.environ["SLURM_MEM_PER_NODE"]) // 1024
    config = OmegaConf.create(
        {
            "tools": tools,
            "paths": {
                "target_decoy_fasta": str(output / f"{arm}.fasta"),
                "fragpipe_workflow": str(output / "mpnst.workflow"),
                "fragpipe_manifest": str(MANIFEST),
                "output_dir": str(scratch / arm),
            },
            "msfragger": {"ram_gb": memory_gb - 32},
            "workflow": {"stages": {"search": {"mem_gb": memory_gb, "cpus_per_task": threads}}},
        }
    )
    run_dda_search(config, scratch_root=scratch)


if __name__ == "__main__":
    app()
