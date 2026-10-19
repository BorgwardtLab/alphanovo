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
