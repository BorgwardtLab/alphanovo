"""Run a historical plasma FragPipe search from its searched FASTA and settings.

The reference search used UniProt and contaminants. The expanded search added
plasma candidates generated with a fixed prediction score cutoff of 0.9. Each
archived search directory contains its target-decoy FASTA, acquisition manifest
and resolved FragPipe workflow. The shared search runner stages these inputs in
a fresh destination. The accepted PSM report is written under `dda/psm.tsv`.

Submit both searches from the repository root::

    archive=/fs/pool/pool-mann-projects/Lebedev/plasma_dda_search_20261109
    search=experiments.plasma.dda_search.search_historical_database
    for database in uniprot_contaminants uniprot_contaminants_an; do
        output=output/plasma/historical_dda/$database
        sbatch --job-name="plasma-dda-$database" --partition=p.hpcl94c \\
            --cpus-per-task=32 --mem=64G --time=08:00:00 \\
            --wrap="srun --cpu-bind=threads uv run python -m $search $archive/$database $output"
    done
"""

from pathlib import Path

import typer
from hydra import compose, initialize_config_dir
from pyprojroot import find_root

from alphanovo.cli.dda_search import run_dda_search


def search_historical_database(archive: Path, output: Path) -> None:
    """Run one historical DDA search in a new output directory.

    Parameters
    ----------
    archive : pathlib.Path
        Directory containing target_decoy.fasta, search.workflow and search.fp-manifest.
    output : pathlib.Path
        Fresh destination for FragPipe and its PSM report.
    """
    root = find_root("pyproject.toml", start=Path(__file__).parent)
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "config")):
        config = compose(config_name="dda_search")
    config.paths.target_decoy_fasta = str(archive / "target_decoy.fasta")
    config.paths.fragpipe_workflow = str(archive / "search.workflow")
    config.paths.fragpipe_manifest = str(archive / "search.fp-manifest")
    config.paths.output_dir = str(output)
    run_dda_search(config)


if __name__ == "__main__":
    typer.run(search_historical_database)
