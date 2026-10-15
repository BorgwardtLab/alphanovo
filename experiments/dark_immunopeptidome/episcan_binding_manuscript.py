"""Integrate the completed presentation comparison into a reviewable manuscript snapshot."""

import hashlib
import json
import shutil
from pathlib import Path

import typer

METHODS_INSERTION = r"""\paragraph{Allele-specific presentation predictions.}
To contextualize the HLA-A*02:01 screen, we predicted presentation for all 370 screened sequences using NetMHCpan 4.2b in EL presentation mode~\cite{netmhcpan}.
Predictions used the actual assay-encoded sequences, preserving their I/L identities and any alternatives to DIA assignments, and no prediction-rank filter was applied.
Lower EL percentile ranks indicate stronger predicted presentation.
We summarized ranks by the original assay outcome and sequence correspondence, retaining the mean weighted $\log_2$ fold-change $>0.3$ criterion, and displayed the two supplied screening replicates.
Supplementary Data~2 contains all per-sequence responses, predictions and compatible DIA assignments.

"""

FIGURE_TEMPLATE = r"""\begin{breakablefigure}
\centering
\begin{artwork}
\includegraphics{figures/fig_supp/episcan_binding/episcan_binding.pdf}
\end{artwork}
\caption{\textbf{Predicted HLA-A*02:01 presentation and EpiScan responses.}
\textbf{a}, NetMHCpan 4.2b EL percentile rank for each actual assay-encoded sequence versus the supplied mean weighted $\log_2$ fold change, retaining all 370 screened sequences compatible with the accepted noncanonical DIA population.
The rank axis is logarithmic; lower ranks indicate stronger predicted presentation.
No prediction-rank cutoff was applied.
Median EL ranks were @@POS@@\% among the 37 positive responses and @@NEG@@\% among the 333 nonpositive responses.
\textbf{b}, Supplied scores from the two screening replicates; the solid line denotes equality.
Blue and grey indicate the original positive criterion, mean weighted $\log_2$ fold change $>0.3$, and nonpositive responses, respectively.
Dotted lines show this same mean-response boundary; the diagonal in b satisfies $x+y=0.6$.
Circles mark 307 I/L-identical correspondences to DIA assignments, and triangles mark 63 correspondences requiring additional mass-equivalent substitutions.
Predictions preserve the screened sequence spelling, including isoleucine and leucine.
Full responses, predictions and sequence correspondences are in Supplementary Data~2.}
\label{fig:supp-episcan-binding}
\end{breakablefigure}
\clearpage
"""

SUPPLEMENT_TEMPLATE = r"""\paragraph{Interpretation of the screen.}
The DIA identifications arose from W6/32 enrichment of HLA class~I complexes from four MPNST cell lines; EpiScan tested stabilization in engineered HLA-A*02:01 cells.
The 37/370 positive-response fraction describes the selected DIA-compatible screening subset and does not estimate identification accuracy or assay sensitivity.
A nonpositive response leaves presentation by other HLA alleles unresolved.
Signal-peptide delivery of the encoded sequence and surface complex stabilization assess compatibility in the engineered assay.
EpiScan does not test generation of the screened sequence from its proposed native source or T cell recognition~\cite{Bruno2023}.

\paragraph{Predicted HLA-A*02:01 compatibility.}
We predicted presentation of the actual encoded sequences for all 370 screened peptides, preserving the original assay classifications and applying no prediction-rank cutoff.
Positive and nonpositive responses had median NetMHCpan EL ranks of @@POS@@\% and @@NEG@@\%, respectively (\hyperref[fig:supp-episcan-binding]{Supplementary Fig.~\ref*{fig:supp-episcan-binding}}).
The I/L-identical subset showed the same direction: @@EXACTPOS@@\% for 32 positives and @@EXACTNEG@@\% for 275 nonpositive responses.
These descriptive comparisons support compatibility with the assayed allele; they do not assign other presenting alleles, explain each nonpositive response or calibrate assay sensitivity.
EL ranks are predictions of presentation, not measured affinities, and were not used to reclassify assay outcomes or individual MS identifications.

\paragraph{Replicate scores and sequence correspondence.}
The two supplied screening scores are shown individually, with classification based on their original mean weighted $\log_2$ fold-change $>0.3$ criterion (\hyperref[fig:supp-episcan-binding]{Supplementary Fig.~\ref*{fig:supp-episcan-binding}b}).
No additional per-replicate response threshold was imposed.
Supplementary Data~2 contains 370 screened-sequence records and 381 compatible sequence--DIA assignment pairs, including both supplied replicate scores, encoded-sequence predictions and all recorded source-cell detections.
The source-cell fields record MS detections and do not assign the presenting HLA allele.
The 32 I/L-identical positive correspondences and five isobaric-only positive alternatives remain distinguished throughout; stabilization of an alternative sequence does not resolve the sequence identity of the corresponding DIA assignment.

"""

IDENTITY_TABLE_ORIGINAL = r"""\begin{tabular}{lrr}
\toprule
Match to a DIA assignment & Screened & Positive\\
\midrule
Identical after I/L normalization & 307 & 32\\
Other isobaric substitutions only & 63 & 5\\
\midrule
Total & 370 & 37\\
\bottomrule
\end{tabular}"""

IDENTITY_TABLE_REVISED = r"""\begin{tabular}{lrrr}
\toprule
Match to a DIA assignment & Screened & Positive & Nonpositive\\
\midrule
Identical after I/L normalization & 307 & 32 & 275\\
Other isobaric substitutions only & 63 & 5 & 58\\
\midrule
Total & 370 & 37 & 333\\
\bottomrule
\end{tabular}"""

app = typer.Typer()


def digest(path: Path) -> str:
    """Fingerprint a manuscript input or finished artifact."""
    assert path.is_file(), path
    assert not path.is_dir(), path
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_rank(summary: dict, identity: str, *, positive: bool) -> float:
    """Select the existing descriptive group summary without changing membership."""
    matches = [
        row
        for row in summary["groups"]
        if row["sequence_correspondence"] == identity and row["positive_response"] == positive
    ]
    assert len(matches) == 1
    assert matches[0]["n"] > 0
    return float(matches[0]["median_rank_el_percent"])


def edits(summary: dict) -> dict[str, list[tuple[str, str]]]:
    """Define scoped manuscript changes using the measured rank summaries."""
    assert summary["screened_sequences"] == 370
    assert summary["positive_responses"] == 37
    positive = f"{group_rank(summary, 'all', positive=True):.3g}"
    negative = f"{group_rank(summary, 'all', positive=False):.3g}"
    exact_positive = f"{group_rank(summary, 'I/L-identical', positive=True):.3g}"
    exact_negative = f"{group_rank(summary, 'I/L-identical', positive=False):.3g}"
    result_anchor = "Negative responses in this HLA-A*02:01 assay do not exclude presentation by other HLA alleles."
    result = (
        "Positive responses had a median predicted HLA-A*02:01 eluted-ligand (EL) rank of "
        + positive
        + r"\%, compared with "
        + negative
        + r"\% for nonpositive responses, consistent with allele-specific stabilization "
        + r"(\hyperref[fig:supp-episcan-binding]{Supplementary Fig.~\ref*{fig:supp-episcan-binding}})."
        + "\n"
    )
    method_anchor = "Synthetic ILWPVEITL was tested by pulsing EpiScan cells with 100"
    method = METHODS_INSERTION
    figure_anchor = "\\label{fig:supp-episcan-gating}\n\\end{breakablefigure}\n\\clearpage\n"
    figure = FIGURE_TEMPLATE
    figure = figure.replace("@@POS@@", positive).replace("@@NEG@@", negative)
    supplement_anchor = r"\subsection{Metaproteomics cohort design and descriptive similarity between peptide sets}"
    supplement = SUPPLEMENT_TEMPLATE
    supplement = (
        supplement.replace("@@POS@@", positive)
        .replace("@@NEG@@", negative)
        .replace("@@EXACTPOS@@", exact_positive)
        .replace("@@EXACTNEG@@", exact_negative)
    )
    data_anchor = r"\todo{Supply the accessions"
    data = "Per-sequence EpiScan responses, NetMHCpan predictions and DIA sequence correspondences are provided in Supplementary Data~2.\n"
    return {
        "sections/02_results.tex": [(result_anchor, result + result_anchor)],
        "sections/04_methods.tex": [
            (method_anchor, method + method_anchor),
            (
                "Deposit the checked sequence correspondence table distinguishing I/L-equivalent from other isobaric matches among the 370 tested sequences and 37 positives, together with screened control outcomes.",
                "Provide the identities and outcomes of screened control peptides.",
            ),
        ],
        "sections/08_supplementary.tex": [
            (figure_anchor, figure_anchor + figure),
            (supplement_anchor, supplement + supplement_anchor),
            (IDENTITY_TABLE_ORIGINAL, IDENTITY_TABLE_REVISED),
        ],
        "sections/06_data_availability.tex": [(data_anchor, data + data_anchor)],
    }


def snapshot(source: Path, target: Path) -> None:
    """Freeze the manuscript source tree while excluding previous build products."""
    assert source.is_dir()
    assert not target.exists()
    ignored = shutil.ignore_patterns(
        ".git",
        ".DS_Store",
        "*.aux",
        "*.log",
        "*.fls",
        "*.fdb_latexmk",
        "*.synctex.gz",
        "*.out",
        "*.bbl",
        "*.blg",
        "*.toc",
        "*.bcf",
        "sn-article.pdf",
    )
    shutil.copytree(source, target, ignore=ignored)


def integrate(run_root: Path, paper_root: Path) -> None:
    """Preserve before/after manuscript sources and copy the completed evidence."""
    assert (run_root / "analysis/summary.json").is_file()
    assert (run_root / "figures/episcan_binding.pdf").is_file()
    summary = json.loads((run_root / "analysis/summary.json").read_text())
    original = run_root / "manuscript_inputs"
    updated = run_root / "manuscript"
    snapshot(paper_root, original)
    shutil.copytree(original, updated)
    records = []
    for filename, replacements in edits(summary).items():
        target = updated / filename
        text = target.read_text()
        for before, after in replacements:
            assert text.count(before) == 1, (filename, before)
            assert after not in text, (filename, after)
            text = text.replace(before, after, 1)
        target.write_text(text)
        records.append({"file": filename, "before_sha256": digest(original / filename), "after_sha256": digest(target)})
    figure_dir = updated / "figures/fig_supp/episcan_binding"
    figure_dir.mkdir(exist_ok=False)
    for extension in ("pdf", "svg", "png"):
        shutil.copy2(run_root / f"figures/episcan_binding.{extension}", figure_dir)
    data_dir = updated / "supplementary_data/supp_data_2"
    data_dir.mkdir(exist_ok=False)
    for filename in ("screened_peptides.tsv", "screened_to_DIA.tsv", "group_summary.tsv", "episcan_binding.xlsx"):
        shutil.copy2(run_root / "analysis" / filename, data_dir)
    (run_root / "manuscript_edits.json").write_text(json.dumps(records, indent=2) + "\n")
    print(updated)


def install_manuscript(run_root: Path, paper_root: Path) -> None:
    """Install only the reviewed edits if every original source still matches."""
    updated = run_root / "manuscript"
    records = json.loads((run_root / "manuscript_edits.json").read_text())
    assert updated.is_dir()
    assert len(records) == 4
    for record in records:
        assert digest(paper_root / record["file"]) == record["before_sha256"], record["file"]
        assert digest(updated / record["file"]) == record["after_sha256"], record["file"]
    artifacts = ["figures/fig_supp/episcan_binding", "supplementary_data/supp_data_2"]
    assert all(not (paper_root / name).exists() for name in artifacts)
    for name in artifacts:
        shutil.copytree(updated / name, paper_root / name)
    for record in records:
        shutil.copy2(updated / record["file"], paper_root / record["file"])
    receipt = {"paper_root": str(paper_root), "source_edits": records, "artifact_directories": artifacts}
    (run_root / "manuscript_installation.json").write_text(json.dumps(receipt, indent=2) + "\n")


def revise_supplement(run_root: Path, paper_root: Path) -> None:
    """Expand the reviewed supplement while guarding the installed source hashes."""
    records = json.loads((run_root / "manuscript_edits.json").read_text())
    assert len(records) == 4
    for record in records:
        assert digest(paper_root / record["file"]) == record["after_sha256"], record["file"]
        assert digest(run_root / "manuscript" / record["file"]) == record["after_sha256"], record["file"]
    filename = "sections/08_supplementary.tex"
    summary = json.loads((run_root / "analysis/summary.json").read_text())
    original = run_root / "manuscript_inputs" / filename
    text = original.read_text()
    for before, after in edits(summary)[filename]:
        assert text.count(before) == 1, before
        assert after not in text, after
        text = text.replace(before, after, 1)
    updated = run_root / "manuscript" / filename
    assert text != updated.read_text()
    revision = run_root / "manuscript_revisions" / ("supplement_" + digest(updated)[:12])
    revision.mkdir(parents=True, exist_ok=False)
    shutil.copy2(updated, revision / "before.tex")
    shutil.copy2(run_root / "manuscript_edits.json", revision / "previous_edits.json")
    shutil.copy2(run_root / "manuscript_installation.json", revision / "previous_installation.json")
    (revision / "after.tex").write_text(text)
    before_digest = digest(updated)
    after_digest = digest(revision / "after.tex")
    shutil.copy2(revision / "after.tex", updated)
    shutil.copy2(updated, paper_root / filename)
    matching = [record for record in records if record["file"] == filename]
    assert len(matching) == 1
    matching[0]["after_sha256"] = after_digest
    (run_root / "manuscript_edits.json").write_text(json.dumps(records, indent=2) + "\n")
    installation = json.loads((run_root / "manuscript_installation.json").read_text())
    installation["source_edits"] = records
    (run_root / "manuscript_installation.json").write_text(json.dumps(installation, indent=2) + "\n")
    receipt = {"file": filename, "before_sha256": before_digest, "after_sha256": after_digest}
    (revision / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


@app.command()
def main(
    *,
    run_root: Path = typer.Option(..., exists=True, file_okay=False),
    paper_root: Path = typer.Option(..., exists=True, file_okay=False),
    install_only: bool = typer.Option(default=False),
    revise_supplement_only: bool = typer.Option(default=False),
) -> None:
    """Create the updated manuscript within the shared analysis bundle."""
    assert run_root.resolve() != paper_root.resolve()
    assert not run_root.resolve().is_relative_to(paper_root.resolve())
    assert not (install_only and revise_supplement_only)
    if revise_supplement_only:
        revise_supplement(run_root.resolve(), paper_root.resolve())
    elif install_only:
        install_manuscript(run_root.resolve(), paper_root.resolve())
    else:
        integrate(run_root.resolve(), paper_root.resolve())


if __name__ == "__main__":
    app()
