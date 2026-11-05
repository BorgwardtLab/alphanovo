# Figure 6

Keep the four-row arrangement and current labels. Put paths and scientific settings
in `figures.yaml`, and the page size, row height and cell width weights, letter rows,
schematic and legend offsets in `figure_layouts.yaml`, both in this experiment directory;
`figure6._layout` places the boxes around the measured decorations. Use shared
figure typography, colours, strokes and spectrum drawing. Export editable PDF and
300 dpi PNG; keep the fixed schematic and gating artwork as editable PDFs.

Preserve scientific tables, RNA associations and exclusion reasons, measured flow
counts and transformations, logo weights, frequencies and heights, and the selected
DIA extraction. Do not add runtime hashes or build receipts. Test transformations;
verify appearance through complete renders and native-resolution inspection.

Expand source exclusions to every recorded group member and predicted sequence
before counts, ORF attribution and EpiScan overlap. Retain accepted detections and
assay measurements with their source flags. Evaluate bacterial genera across all
retained qualifying subjects. A remaining peptide is not automatically human.

Use directional D→N and E→Q explanations through depth two: prediction toward
searched reference, MS sequence toward source reference or assay peptide. Keep
whole-sequence peptide comparisons and substring protein searches. Any canonical
explanation at an allowed depth rejects an ORF assignment; otherwise select earliest
depth, then deterministic spelling. Binding predictions join exact assay spellings.
Stop an affected rebuild when required evidence is missing and report coverage.

Keep ORF recovery as absolute counts. Keep flow condition legends beside their data,
all biological replicates and their measured counts in the scientific outputs.
The response and replicate plots use the recorded HLA-A02:01 EL rank <0.5% subset;
the experimental response cutoff remains >0.3. The nonamer logo uses the complete
reidentified screen with I-to-L normalization before background and weighting.
Retain the signed KL logo, pooled assay background and Hobohm1 sequence weighting;
do not replace them with the benchmark logo calculation.
Manuscript edits, additional searches and review-thread replies are separate work.

For Figure 6 pipeline entrapment, start from the original DDA predictions and candidate/library construction. Add shuffled controls before the first DIA search. Do not restrict targets to peptides already accepted by DIA or PEP filtering. Removing PEP filtering later does not undo that selection. Reuse the Figure 3 shuffle/estimation functions and preserve the original pre-DIA candidate and reference populations.

Reuse includes the existing entry points and orchestration. Do not create separate
Python wrappers for each stage, standalone validation scripts, or new receipt and
hashing infrastructure for this rerun. Use configuration and direct calls to the
existing functions. If an existing interface cannot preserve the required population,
identify that specific limitation before proposing any code change.

For rerunning the completed entrapment experiment, the user explicitly accepts
reusing the saved pre-search candidates and shuffle pairs, with library prediction
and DIA search repeated. Keep the rerun near twenty lines using existing commands
and functions. Do not regenerate candidate selection or shuffles for this scope.
