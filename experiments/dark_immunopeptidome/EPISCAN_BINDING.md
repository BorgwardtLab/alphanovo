# EpiScan prediction and response analysis

This analysis keeps the supplied screen population and positivity rule: 370 encoded sequences, 37 positive responses, and original mean weighted log2FC > 0.3. NetMHCpan 4.2b predicts HLA-A*02:01 presentation for the actual encoded sequences, preserving I/L spelling and retaining every EL percentile rank. Lower ranks indicate stronger predicted presentation; these ranks are not measured affinities or identification error probabilities.

The median EL rank is 0.055% for 37 positives and 15.795% for 333 nonpositive responses. Among the 307 I/L-identical sequence correspondences, the medians are 0.0525% for 32 positives and 14.624% for 275 nonpositive responses. The remaining 63 encoded sequences require other mass-equivalent substitutions to match a DIA assignment. Group medians are descriptive; no correlation statistic or additional response/rank cutoff was introduced.

## Code and execution

Editable, uncommitted producers are in the remote feat/hanjun_figures_repro worktree:

- episcan_binding.py: validates frozen inputs and runs all-sequence NetMHCpan predictions.
- episcan_binding_analysis.py: joins original responses, encoded predictions, sequence correspondence and source-cell detections.
- episcan_binding_plot.py: renders the prediction-response and supplied-replicate panels.
- episcan_binding_manuscript.py: creates before/after manuscript snapshots and installs scoped edits after checking the original hashes.

Each module exposes a Typer CLI with --help. Exact submitted commands and SLURM logs are preserved in prediction_jobs, analysis_jobs, plot_jobs and manuscript_jobs. Run compute jobs with sbatch on p.hpcl94c. Use a fresh output directory for a new run; do not overwrite the archived evidence.

NetMHCpan's legacy executable aborts on long runtime paths on this cluster. The producer extracts the checksummed model archive to a short node-local directory and runs with short input, temporary and -rdir paths. This changes paths only, preserving the model bytes. The raw command and runtime layout are recorded.

## Shared evidence

Canonical run:

    /fs/pool/pool-mann-borgwardt/alphanovo/mpnst/episcan_binding/20261008_20261008T153936Z

| Path | Contents |
|---|---|
| inputs/ | Frozen screen, encoded library, correspondence tables, source-cell detections and source hashes |
| tool_archive/ | NetMHCpan archive and model-file checksums |
| binding_predictions.csv; raw/; receipt.json | All predictions, original tool output, exact command and execution provenance |
| analysis/ | 370 screened-sequence records, 381 sequence-DIA pairs, group summaries and workbook |
| figures/ | Editable PDF/SVG, PNG, plotted data, caption and render receipt |
| render_inputs/ | Copies and checksums of the actual Arimo regular/bold font inputs |
| code/; analysis_code/; plot_code_final/; manuscript_code*/ | Frozen producer generations and checksums |
| manuscript_inputs/; manuscript/ | Before and updated manuscript source snapshots |
| manuscript_edits.json; manuscript_installation.json | Scoped edit hashes and remote installation record |
| manuscript_pdf/; latex_env/ | Compiled review PDF and portable TeX environment, when the build completes |

Source-cell fields describe recorded MS detections and their union across compatible assignments. They do not assign a presenting allele. The three workbook sheets contain screened peptides, sequence-DIA pairs and descriptive group summaries.

Inputs and outputs are readable by lebedev. Shared contributor input files remain unchanged. No Git commits were made.

## Evidence still needed

Matched HLA calls for the four original MPNST stocks; original EpiScan barcode map and input/bin counts; scoring implementation; labelled control-peptide identities/outcomes and confirmation of replicate provenance. Accessible VCFs and the separate three-line public WGS analysis do not supply those missing records.

## Completed manuscript review

The full paper compiled remotely with three pdfLaTeX passes and BibTeX, without unresolved references or citations. The added figure is Supplementary Figure S12 (PDF page 44); the expanded sequence-identity table is Supplementary Table S10 and the explanation is in section S4 (pages 51--52). The PDF, table and text were visually inspected. The final PDF is preserved in manuscript_pdf/attempt_3/sn-article.pdf, with a stable review copy in manuscript_pdf/sn-article.pdf.
