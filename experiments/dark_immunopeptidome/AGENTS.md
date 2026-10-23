# Figure 6 presentation

Use the latest Overleaf manuscript as the starting point for local figure revisions.
Do not push manuscript or code changes without a new explicit request.

Panel j shows the positive 9-mer logo at the right of the third row. Panel k shows
ILWPVEITL pulsing at the left of the bottom row; move the plots themselves when
swapping their positions, with captions and references following the new letters. Display the source label as “genome/transcriptome”,
without “mapped”. Align plot edges within rows, keep labels clear of plot borders,
and check the final assembled artwork after resizing. Match Figure 4g's peptide
cleavage marks and Figure 4's spectrum and chromatogram stroke widths.

Panel b shows absolute counts of ORFs with peptide evidence by evidence tier. Do not
present those counts as fractions or percentages of the catalogue, or put catalogue
totals in the bar labels or the accompanying Results and caption wording.

Use “no prior” / “peptide evidence” on two lines for the ORFs without peptide
support recorded in the GENCODE annotation. Keep the cell-line labels at 6 pt. Keep the two panel-c y-labels horizontally aligned despite
the different widths of their numeric tick labels.

## Flow cytometry reporting

Use the Nature Portfolio flow-cytometry reporting checklist when reviewing the
artwork, captions and Methods:
https://www.nature.com/documents/nr-reporting-summary-flat.pdf#page=6.
Check marker/fluorochrome labels, visible scales, contour plots with outliers or
pseudocolour plots, numerical cell counts or percentages with statistics, Methods
details and supplementary gating. Distinguish these requirements from axis-border
styling; the checklist does not prescribe boxed axes. Describe one-dimensional
fluorescence distributions explicitly rather than claiming they are contour plots.

Keep this experiment focused on reproducible Figure 6 outputs. Retain the code
that regenerates its scientific tables; use the existing repository peptide
normalization. Keep separate binding analyses, presentation/screening audits,
RNA transcript/sample diagnostics and manuscript/LaTeX automation out of the
figure workflow. Store fixed editable artwork with provenance instead of
reconstructing it during every render.

Use the fixed measured layout for this figure. Keep the assembled PDF,
all scientific table calculations, RNA exclusion reasons and supplementary gating.
DIA evidence remains in the assembled figure; standalone DIA and legend exports
are unnecessary. Keep compact numerical tests for scientific behavior and compare
complete renders for appearance. Record input/code/font hashes and source links
without repeating full source records or prose descriptions of constants. Treat
the whole-branch line target as a goal, preserving readable reproducible behavior.

Use `alphanovo.utils.figures.defaults.plot_settings` as the styling authority.
The Figure 6 baseline uses Arimo at 6 pt for body text, titles, axis labels,
ticks, annotations, fragment labels and legends; dense contour labels and the
C-terminal residue-class key explicitly use 5 pt. Panel letters consume
`panel_label` directly: 7 pt, bold and upright. Use shared compact legend metrics,
outward ticks and fixed-canvas exports at the shared DPI. Chromatogram fragments
sample the complete shared colour ramp in m/z order. Keep the measured canvas
and panel coordinates explicit; assess caption fit separately using the shared,
caption-dependent guidance, without a universal combined height limit. Captions
remain outside plotting code. Other figure families can adopt this baseline
separately.

Use the recorded NetMHCpan HLA-A02:01 EL rank <0.5% subset for the response and
replicate plots, with the experimental response cutoff unchanged. Match predictions
to exact assay spellings; retain the complete screen for the positive nonamer logo.
Keep the thin connectors without arrowheads. Panel h has the same 29 mm plot width
as panel i; omit the printed "EL rank <0.5%" label.

Apply source exclusions before noncanonical population counts, ORF annotation,
EpiScan overlap and binder selection. Expand each excluded merged group to all
recorded member and predicted sequences; checking only its representative is
insufficient. Preserve I/L equivalence and canonical precedence. Retain accepted
MS detections and assay measurements with their source flags, and exclude these
source matches from novel-hit claims. A remaining peptide is not automatically
attributed to human translation. Evaluate bacterial exclusion genera across all
retained qualifying subjects, not only the selected best subject.
