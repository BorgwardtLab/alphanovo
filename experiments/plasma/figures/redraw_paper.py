"""Redraw the 18-donor plasma figures and export Supplementary Data 1.

Run from the repository root with the completed cohort inputs::

    uv run python -m experiments.plasma.figures.redraw_paper \
        --output-dir output/plasma/paper_redraw
"""

from pathlib import Path

import typer
from omegaconf import OmegaConf

from experiments.plasma.figures import (
    prepare_figure_data,
    prepare_supplementary_data,
    render_figure_4,
    render_framework_null,
    render_s10,
)
from experiments.plasma.figures.framework_rate_annotation import write_framework_annotation


def main(
    output_dir: Path = typer.Option(..., file_okay=False),
    config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"), exists=True, dir_okay=False),
) -> None:
    """Write Figure 4, both data-driven supplementary figures and the seven data tables.

    Parameters
    ----------
    output_dir : Path
        New directory for the redraw and its resolved figure settings.
    config_path : Path
        Plasma analysis configuration selecting the completed cohort inputs.
    """
    config = OmegaConf.load(config_path)
    output_dir = output_dir.resolve()
    figure_dir = output_dir / "figure_data"
    config.figure4.output_dir = str(figure_dir)
    config.figure4_layout.source_dir = str(figure_dir)
    config.figure4_layout.output_dir = str(output_dir / "figure4")
    settings = {
        key: OmegaConf.to_container(config[key], resolve=True)
        for key in ("figure4", "figure4_layout", "supplementary_data")
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    settings_path = output_dir / "figure_settings.yaml"
    OmegaConf.save(OmegaConf.create(settings), settings_path)
    prepare_figure_data.main(settings_path)
    render_figure_4.main(settings_path)
    render_s10.render(figure_dir / "supplementary")
    render_framework_null.main(Path(config.figure4_layout.framework_null_summary), figure_dir / "supplementary")
    tables_dir = output_dir / "supp_data_1"
    prepare_supplementary_data.main(settings_path, tables_dir)
    write_framework_annotation(
        tables_dir / "framework_match_rates.tsv", figure_dir / "supplementary" / "framework_match_rates.tex"
    )


if __name__ == "__main__":
    typer.run(main)
