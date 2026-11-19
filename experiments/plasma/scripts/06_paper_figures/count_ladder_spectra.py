"""Count unexplained plasma DDA spectra at three minimum fragment ladder lengths.

The scan table records the longest chain of mass differences between fragment
peaks for amino-acid masses and shifted control masses. For each minimum peak
count, compare the same residue-ladder scans against the accepted peptide-spectrum
matches from each FragPipe search. The control percentage uses all measured scans.

After running ``02_dda_search.measure_fragment_ladders``, build the table with
the archived historical reference and expanded PSM reports::

    uv run python -m experiments.plasma.scripts.06_paper_figures.count_ladder_spectra

To replay the table from the archived per-scan calls alone, pass
``--ladder-table /fs/pool/pool-mann-projects/Lebedev/plasma_dda_search_20261109/peptide_like/scan_ladders.parquet``.
After rerunning the searches, pass their ``dda/psm.tsv`` files with
``--reference-psms`` and ``--expanded-psms``.
"""

from pathlib import Path

import pandas as pd
import typer

SEARCH_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/plasma_dda_search_20261109")
SCAN_KEY = ["run", "scan"]


def count_ladder_spectra(
    ladder_table: Path = Path("output/plasma/ladder_spectra/scan_ladders.parquet"),
    reference_psms: Path = SEARCH_ROOT / "uniprot_contaminants/dda/psm.tsv",
    expanded_psms: Path = SEARCH_ROOT / "uniprot_contaminants_an/dda/psm.tsv",
    output: Path = Path("output/plasma/ladder_spectra/counts.tsv"),
) -> None:
    """Write scan counts and percentages for five-, six- and seven-peak ladders.

    Parameters
    ----------
    ladder_table : pathlib.Path
        Parquet with one row per acquisition and scan. Both ladder columns count mass differences.
    reference_psms, expanded_psms : pathlib.Path
        Accepted target PSM reports for the reference and AlphaNovo-expanded searches.
    output : pathlib.Path
        Destination TSV with one row per minimum peak count.
    """
    scans = pd.read_parquet(ladder_table, columns=[*SCAN_KEY, "ladder", "control_ladder"]).set_index(
        SCAN_KEY, verify_integrity=True
    )
    for column, report in (("reference_unexplained", reference_psms), ("expanded_unexplained", expanded_psms)):
        identified = _identified_scans(report)
        missing = identified.difference(scans.index)
        if len(missing):
            raise ValueError(f"{report} contains {len(missing)} scans absent from {ladder_table}")
        scans[column] = ~scans.index.isin(identified)

    rows = []
    for peaks_min in (5, 6, 7):
        steps_min = peaks_min - 1
        selected = scans.loc[scans["ladder"].ge(steps_min)]
        control = scans["control_ladder"].ge(steps_min)
        rows.append(
            {
                "peaks_min": peaks_min,
                "mass_steps_min": steps_min,
                "total_scans": len(scans),
                "residue_ladder_scans": len(selected),
                "shifted_control_scans": control.sum(),
                "shifted_control_pct_of_all_scans": 100 * control.mean(),
                "reference_unexplained": selected["reference_unexplained"].sum(),
                "reference_unexplained_pct": 100 * selected["reference_unexplained"].mean(),
                "expanded_unexplained": selected["expanded_unexplained"].sum(),
                "expanded_unexplained_pct": 100 * selected["expanded_unexplained"].mean(),
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, sep="\t", index=False, float_format="%.6f")


def _identified_scans(report: Path) -> pd.MultiIndex:
    spectra = pd.read_csv(report, sep="\t", usecols=["Spectrum"])["Spectrum"]
    fields = spectra.str.extract(r"^(?P<run>.+)\.(?P<scan>\d+)\.\d+\.\d+$")
    return pd.MultiIndex.from_frame(fields.astype({"scan": int})).unique()


if __name__ == "__main__":
    typer.run(count_ladder_spectra)
