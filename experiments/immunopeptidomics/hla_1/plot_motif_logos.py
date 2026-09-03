"""Mirror sequence-logo grid: AlphaNovo 9-mer binder motifs vs NetMHCpan reference.

For each A375 allele this renders the NetMHCpan/DTU reference motif above the axis and
the AlphaNovo de novo 9-mer binder motif below it (information content, bits), and
reports the information-content-weighted Spearman similarity with a bootstrap 95% CI
plus a background-null floor diagnostic.

Consistency-check framing (important): the AlphaNovo motif is built only from peptides
NetMHCpan accepted as binders (EL %rank <= 2) and assigned to that allele, and the
reference derives from the same NetMHC/NNAlign eluted-ligand model family. High
agreement is therefore largely guaranteed by construction; this figure demonstrates
internal consistency (accepted de novo binders carry the canonical allele motif), not
independent motif recovery. See ``motif_logo_caption.txt`` written alongside the panels.
"""

import concurrent.futures
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.config import apply_style
from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.hla_1.reference_binder_counts_data import (
    A375_ALLELES,
    BINDER_RECOVERY_DIR,
    FIGURE_DATA_DIR,
    REFERENCE_DIR,
    display_allele,
    reference_information_matrix,
)
from experiments.immunopeptidomics.shared.logo import (
    AXIS_LINE_COLOR,
    FONT_LABEL,
    FONT_TICK,
    draw_logo_stack,
    style_axes,
)
from experiments.immunopeptidomics.shared.motifs import (
    AMINO_ACIDS,
    DEFAULT_PSEUDOCOUNT,
    background_null_sanity,
    bootstrap_similarity_ci,
    compare_pfms,
    find_reference_mat,
    load_reference_pssm,
    observed_probability_matrix,
    probability_to_information_matrix,
)

app = typer.Typer()

GRADIENTS = ("10ms", "3ms")
PEPTIDE_LENGTH = 9
TSV_COLUMNS = (
    "gradient",
    "allele",
    "n",
    "spearman_ic",
    "spearman_ic_lo",
    "spearman_ic_hi",
    "spearman_unweighted",
    "jsd_ic",
    "jsd_ic_lo",
    "jsd_ic_hi",
    "jsd_unweighted",
    "null_mean_r",
    "null_sd_r",
    "obs_minus_null",
    "obs_minus_null_lo",
    "obs_minus_null_hi",
)


def load_nine_mer_binders(gradient: str, predictions_root: Path) -> pd.DataFrame:
    """Load length-9 AlphaNovo binders for a gradient as a (peptide, allele) frame.

    Parameters
    ----------
    gradient : str
        ``"10ms"`` or ``"3ms"``.
    predictions_root : pathlib.Path
        Directory holding ``alphanovo/<gradient>/binding_predictions.tsv``.

    Returns
    -------
    pandas.DataFrame
        Rows with columns ``peptide`` and ``allele``, restricted to 9-mers over
        the standard 20 amino acids.
    """
    path = predictions_root / "alphanovo" / gradient / "binding_predictions.tsv"
    if not path.exists():
        raise FileNotFoundError(f"Missing binding predictions: {path}")
    frame = pd.read_csv(path, sep="\t", usecols=["peptide", "allele"])
    frame["peptide"] = frame["peptide"].astype(str)
    frame = frame[frame["peptide"].str.len() == PEPTIDE_LENGTH]
    valid = set(AMINO_ACIDS)
    standard = frame["peptide"].apply(lambda peptide: set(peptide) <= valid)
    dropped = int((~standard).sum())
    if dropped:
        logger.warning(f"{gradient}: dropped {dropped} 9-mers with non-standard amino acids")
    return frame[standard]


def compute_cell(task: tuple) -> dict:
    """Compute the motif comparison for one (gradient, allele) cell.

    Defined at module level so it can run under :class:`ProcessPoolExecutor`.

    Parameters
    ----------
    task : tuple
        ``(gradient, allele, peptides, reference_prob, seed_sequence, n_bootstrap,
        n_null, pseudocount)``.

    Returns
    -------
    dict
        Scalar statistics for the TSV plus the observed probability matrix
        (``observed_prob``) used to render the logo.
    """
    gradient, allele, peptides, reference_prob, seed_sequence, n_bootstrap, n_null, pseudocount = task
    rng = np.random.default_rng(seed_sequence)
    observed_prob = observed_probability_matrix(peptides, pseudocount=pseudocount)
    if observed_prob.shape[0] != reference_prob.shape[0]:
        raise ValueError(
            f"{gradient}/{allele}: observed {observed_prob.shape[0]} vs reference {reference_prob.shape[0]} positions"
        )
    comparison = compare_pfms(observed_prob, reference_prob)
    boot = bootstrap_similarity_ci(peptides, reference_prob, rng=rng, n_boot=n_bootstrap, pseudocount=pseudocount)
    null = background_null_sanity(reference_prob, len(peptides), rng=rng, n_null=n_null, pseudocount=pseudocount)
    null_mean = null["null_mean_r"]
    return {
        "gradient": gradient,
        "allele": allele,
        "n": len(peptides),
        "spearman_ic": comparison["spearman_ic"],
        "spearman_ic_lo": boot["spearman_ic_lo"],
        "spearman_ic_hi": boot["spearman_ic_hi"],
        "spearman_unweighted": comparison["spearman_unweighted"],
        "jsd_ic": comparison["jsd_ic"],
        "jsd_ic_lo": boot["jsd_ic_lo"],
        "jsd_ic_hi": boot["jsd_ic_hi"],
        "jsd_unweighted": comparison["jsd_unweighted"],
        "null_mean_r": null_mean,
        "null_sd_r": null["null_sd_r"],
        "obs_minus_null": comparison["spearman_ic"] - null_mean,
        "obs_minus_null_lo": boot["spearman_ic_lo"] - null_mean,
        "obs_minus_null_hi": boot["spearman_ic_hi"] - null_mean,
        "observed_prob": observed_prob,
    }


def render_grid(gradient: str, cells: dict[str, dict], output_dir: Path, reference_dir: Path) -> None:
    """Render the 2x3 mirror-logo grid for one gradient and save PDF + PNG."""
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.6))
    for ax, allele in zip(axes.flat, A375_ALLELES, strict=True):
        cell = cells[allele]
        observed_info = pd.DataFrame(
            probability_to_information_matrix(cell["observed_prob"]), columns=list(AMINO_ACIDS)
        )
        reference_info = reference_information_matrix(allele, reference_dir)
        reference_max = draw_logo_stack(ax, reference_info, baseline=0.0, direction=1)
        observed_max = draw_logo_stack(ax, observed_info, baseline=0.0, direction=-1)
        y_limit = max(reference_max, observed_max, 1.0) * 1.25
        ax.set_xlim(0.5, 9.5)
        ax.set_ylim(-y_limit, y_limit)
        ax.axhline(0.0, color=AXIS_LINE_COLOR, linewidth=plot_settings.linewidths["medium"])
        ax.set_xticks(range(1, PEPTIDE_LENGTH + 1))
        ax.set_xticklabels([str(position) for position in range(1, PEPTIDE_LENGTH + 1)])
        ticks = [tick for tick in (-4, -2, 0, 2, 4) if abs(tick) <= y_limit]
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(abs(tick)) for tick in ticks])
        style_axes(ax)
        ax.set_title(
            f"{display_allele(allele)}  (n = {cell['n']:,})\n"
            f"r = {cell['spearman_ic']:.2f} [{cell['spearman_ic_lo']:.2f}, {cell['spearman_ic_hi']:.2f}]",
            fontsize=FONT_TICK,
        )
        label_box = {"facecolor": "white", "alpha": 0.6, "edgecolor": "none", "pad": 0.5}
        ax.text(
            0.02, 0.97, "NetMHCpan", transform=ax.transAxes, ha="left", va="top", fontsize=FONT_TICK, bbox=label_box
        )
        ax.text(
            0.02, 0.03, "AlphaNovo", transform=ax.transAxes, ha="left", va="bottom", fontsize=FONT_TICK, bbox=label_box
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("bits", fontsize=FONT_LABEL)
    fig.suptitle(
        f"AlphaNovo {gradient} 9-mer binder motifs vs NetMHCpan reference (consistency check)",
        fontsize=FONT_LABEL + 1,
    )
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        out_path = output_dir / f"motif_logo_grid.{extension}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        logger.info(f"wrote {out_path}")
    plt.close(fig)


def write_caption(output_dir: Path) -> None:
    """Write the suggested figure caption (with circularity caveats) alongside the panels."""
    caption = (
        "Supplementary Figure. Sequence logos of AlphaNovo de novo 9-mers classified as HLA-I "
        "binders by NetMHCpan-4.2 (EL %rank <= 2), per A375 allele. In each panel the NetMHCpan / "
        "DTU MHCMotifViewer reference motif is drawn above the axis and the AlphaNovo binder motif "
        "below it (information content, bits; isoleucine and leucine merged). r is the "
        "information-content-weighted per-position Spearman correlation between the AlphaNovo and "
        "reference amino-acid distributions over the 19 mass-bearing residue classes, with a 95% "
        "bootstrap confidence interval. Caveats: the AlphaNovo motif is built only from peptides "
        "NetMHCpan accepted as binders and assigned to that allele, and the reference derives from "
        "the same NetMHC/NNAlign eluted-ligand model family, so this is an internal consistency "
        "check (accepted de novo binders carry the canonical allele motif), not independent "
        "evidence of motif recovery. The bootstrap CI treats peptides as independent and is "
        "therefore anti-conservative.\n"
    )
    out_path = output_dir / "motif_logo_caption.txt"
    out_path.write_text(caption)
    logger.info(f"wrote {out_path}")


@app.command()
def main(  # noqa: PLR0913
    gradient: str = typer.Option("all", "--gradient", help="Gradient to render: 10ms, 3ms, or all."),
    n_bootstrap: int = typer.Option(1000, "--n-bootstrap", help="Bootstrap resamples for the similarity CI."),
    n_null: int = typer.Option(1000, "--n-null", help="Background-null replicates for the floor diagnostic."),
    min_peptides: int = typer.Option(20, "--min-peptides", help="Raise if any allele has fewer 9-mer binders."),
    seed: int = typer.Option(42, "--seed", help="Base seed; one independent stream is spawned per cell."),
    jobs: int = typer.Option(1, "--jobs", help="Worker processes over (gradient, allele) cells."),
    pseudocount: float = typer.Option(
        DEFAULT_PSEUDOCOUNT, "--pseudocount", help="Background-proportional pseudocount."
    ),
    predictions_root: Path = typer.Option(
        BINDER_RECOVERY_DIR, "--predictions-root", help="Root holding alphanovo/<gradient>/binding_predictions.tsv."
    ),
    reference_dir: Path = typer.Option(
        REFERENCE_DIR, "--reference-dir", help="Directory with DTU reference .mat files."
    ),
    output_dir: Path = typer.Option(
        FIGURE_DATA_DIR / "figures" / "hla_1" / "a375" / "motif_logos", "--output-dir", help="Output directory."
    ),
) -> None:
    """Render the mirror-logo grids and write the motif-comparison TSV."""
    apply_style()
    gradients = list(GRADIENTS) if gradient == "all" else [gradient]
    invalid = [g for g in gradients if g not in GRADIENTS]
    if invalid:
        raise typer.BadParameter(f"unknown gradient(s) {invalid}; choose from {GRADIENTS} or 'all'")

    seed_sequences = np.random.SeedSequence(seed).spawn(len(gradients) * len(A375_ALLELES))
    tasks = []
    cursor = 0
    for gradient_name in gradients:
        binders = load_nine_mer_binders(gradient_name, predictions_root)
        for allele in A375_ALLELES:
            peptides = sorted(set(binders.loc[binders["allele"] == allele, "peptide"]))
            if len(peptides) < min_peptides:
                raise ValueError(f"{gradient_name}/{allele}: only {len(peptides)} 9-mers (< {min_peptides})")
            reference_mat = find_reference_mat(allele, reference_dir)
            if reference_mat is None:
                raise FileNotFoundError(f"No DTU reference .mat for {allele} in {reference_dir}")
            reference_prob = load_reference_pssm(reference_mat)
            tasks.append(
                (
                    gradient_name,
                    allele,
                    peptides,
                    reference_prob,
                    seed_sequences[cursor],
                    n_bootstrap,
                    n_null,
                    pseudocount,
                )
            )
            cursor += 1
            logger.info(f"{gradient_name}/{allele}: {len(peptides):,} unique 9-mer binders")

    if jobs > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as executor:
            results = list(executor.map(compute_cell, tasks))
    else:
        results = [compute_cell(task) for task in tasks]

    cells_by_gradient: dict[str, dict[str, dict]] = defaultdict(dict)
    for result in results:
        cells_by_gradient[result["gradient"]][result["allele"]] = result

    output_dir.mkdir(parents=True, exist_ok=True)
    for gradient_name in gradients:
        render_grid(gradient_name, cells_by_gradient[gradient_name], output_dir / gradient_name, reference_dir)

    table = pd.DataFrame([{column: result[column] for column in TSV_COLUMNS} for result in results])
    tsv_path = output_dir / "motif_comparison.tsv"
    table.to_csv(tsv_path, sep="\t", index=False, float_format="%.4f")
    logger.info(f"wrote {tsv_path}")
    write_caption(output_dir)


if __name__ == "__main__":
    app()
