# Figure 5: DDA search methods and provenance

This is the starting reference for the Figure 5 search Methods section. The
[DDA workflow guide](dda_search_workflow.md) describes the reusable implementation;
the [experiment README](../experiments/metaproteomics_explorations/README.md)
describes discovery, screening, reporting and the individual figure populations.
The corresponding [DIA workflow](dia_search_workflow.md) follows the same
intact-AlphaNovo input principle, with its own library generation and chemistry.

## Search generation and existing artwork

The pre-correction intact-input search generation is
`fig5_intact_searches_20260930T093128Z`. Its native indexes offered whole AlphaNovo
targets and decoys while preserving the reference database, frozen candidates,
acquisitions, grouping, chemistry and complete confidence/report populations. A subsequent
native protein-lookup bug attached unsupported AlphaNovo substring owners to
scored reference peptides, including decoy peptides, and could change PIN target/
decoy labels before confidence estimation. Its augmented accepted reports and
derived report/validation lineage are unsuitable for publication. A report-level
source audit after filtering cannot repair the affected FDR population.

The correction preserves native scores and offered search space, verifies source
ownership before MSBooster/Percolator, and estimates confidence again over each
full original batch. The designated replacement evaluation generation is
`outputs/fig5_native_assignments_20261001T041457Z/`, with producer bindings in
the matching `provenance/` directory. The preceding correction attempt,
`fig5_native_assignments_20260930T235750Z`, failed a technical PIN/XML join
assertion and has no accepted confidence completion. The subsequent
`fig5_native_assignments_20261001T021130Z` pilot preserved its raw populations and
refitted Percolator, but misplaced global metadata in converted pepXML caused
Philosopher to read zero PSMs and emit empty reports. Its scheduler completion is
not scientific completion. Both attempts remain preserved for audit.
The replacement repairs that serialization boundary and preserves the independently
selected native hits in both formats. This generation preserves all eleven original batches:
two 48-acquisition pools and nine four-acquisition groups, and requires independent
confidence estimation for each. Candidate discovery and historical screening
retain their original qualification and are not rerun or recertified by this
correction.

The corrected source results retain the nine reinjection batches and
their validation from that generation. The two pools use
`outputs/fig5_parallel_searches_20261001T103422Z/`, which preserves the scientific
definitions while correcting execution and I/O. Its `reporting/summary/COMPLETE.json`
binds the eleven-search join to both completed producer lineages. These source
reports precede the inclusive reported-PSM probability filter. Their counts and
taxonomic denominators must not be reused as filtered results.

The probability-refresh workflow preserves those corrected confidence estimates
and their original producers, then rebuilds every report under the shared
entrapment acceptance predicate. Qualifying PSMs supply literal peptide support
and constituent forms before peptide attribution and mass grouping. Taxonomy
is reaggregated from exact retained owner-local mappings; validation retains
completed owner-local evidence while recomputing comparison support against
the filtered reference-only owners. Reuse requires bound historical identities
and exact observation-field equality. Incomplete search or assessment states
remain explicit; neither a removed observation nor a resource limit establishes
reference absence. The current bundle's reporting and taxonomy certificates
provide the resulting counts and denominators.

The filtered publication generation is
`outputs/fig5_probability099_20261015T052800Z/`. Its matching provenance directory
records the frozen source, executed commands, independent scientific audits,
export checks and visual approval for the main figure and both supplements.
The canonical bundle was installed on 2026-10-15; its cutover receipt links the
verified replacement to the archived previous bundle.

Publication requires completed scientific certificates, export checks and visual
review of the main figure and both supplements. `summary/CUTOVER.json` and
`summary/FIGURE_LAYOUT_PROVENANCE.json` identify the published bundle and its
fresh producer bindings; previous artwork is preserved separately during cutover.
The original launch, pilot and index proofs remain evidence of native execution
and offered inputs, rather than certification of corrected scientific outcomes.

All generated artifacts use this shared root:

```text
/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/
```

Paths below are relative to that root. Original external reference inputs remain
in place, with their identities recorded in the preparation and source catalog.

## Cohorts and comparison design

The pooled comparison searches the same 48 acquisitions against reference-only
and reference-plus-AlphaNovo databases. The cohort comprises 12 technical
injections, 15 workflow runs, 11 intra-individual runs and 10 inter-individual
runs. These are distinct experimental groups; the twelve technical injections
are repeated injections of one digest.

The reinjection comparison uses three disjoint four-injection search groups:

| Split | Search injections | Eight-injection discovery set |
|---|---|---|
| A | 1, 4, 7, 10 | B and C |
| B | 2, 5, 8, 11 | A and C |
| C | 3, 6, 9, 12 | A and B |

Each four-injection group is searched independently in three conditions:
reference-only, an extension discovered from the other eight injections, and
an extension discovered from all twelve injections. The all-twelve condition
uses one common extension with private search workspaces for A, B and C. It
includes the evaluation injections in discovery. Retention is recomputed over
all discovery observations rather than taking the union of retained fold FASTAs;
additional observations can exclude a candidate.

There are eleven search batches: two pooled batches and nine four-injection
batches. Each batch independently executes its frozen confidence/report graph
over its complete acquisition population.
The four-injection conditions are compared on exactly the same acquisitions;
the historical 48-acquisition search is not their matched all-twelve denominator.
Fold peptide sets are unions across the four acquisitions, not sums of individual
run counts. Technical folds do not provide independent biological replication.

Exact acquisition identities, manifest order and experiment grouping are in
`outputs/fig5_intact_searches_20260930T093128Z/PREPARED.json` under `searches`,
`historical_acquisitions` and `acquisition_relocation`. The correction generation's
`PREPARED.json` binds that original preparation, the same full populations and
their original native-search completions.

## Reference databases and retained AlphaNovo inputs

The reference combines UHGP-90 v2.0.2, human UniProt UP000005640 and cRAP.
The reference target/decoy component is unchanged across the matched conditions.
Its identities and the certificates for reconstructed plain AlphaNovo databases
are recorded in `PREPARED.json` under `common_reference` and
`prepared_databases`.

Discovery eligibility uses an AlphaNovo score threshold of 0.9, peptide length
of at least nine residues and at least nine resolved positions. Eligibility
does not restrict saved predictions to a particular beam rank. These prediction
selection limits are distinct from the native engine's peptide length limits.
Pooled and reinjection candidate construction have different historical screening
definitions; use their bound construction records rather than a generic
`extend_fasta` default or the README's separate depth-two pooled experiment.

For the canonical pooled extension, the executed package filter used I/L-normalized
exact matching and mass equivalence with at most one substitution; anchor-bag
matching was disabled and the subsequent custom depth-two screen was not applied.
The measured construction is bound by
`outputs/uhgp_clustering_mechanism_20260927T095422Z/population/INPUTS.json`
under `candidate_construction`, and by the original search launch record.
The upstream preflight's `mass_equiv_depth=2` describes a planned later stage;
it is not evidence that this canonical extension underwent that screen.

For reinjection extensions, historical retention required every eligible discovery
observation of an I/L-normalized candidate to have recorded `complete_no_hit`;
a recorded reference hit, incomplete comparison or invalid observation excluded
the candidate. Literal forms, modified observations and acquisition ownership
remain in separate provenance tables. The observation-specific screen uses the
frozen allowed chemistry, precursor/isotope and fragment constraints. These
historical recorded statuses are not a new certification under the current
exhaustive reference policy. The all-twelve extension applies the retention rule
again over all physical observations, with repeated fold owners reconciled.

The intact rerun retains the exact frozen candidate parents. Historical inventories
of digested AlphaNovo products and historical full-length-searchability flags do
not remove parents from the new inputs. Retained-parent counts are input counts;
native-searchable parent and peptidoform counts are separate measurements.

| Input extension | Frozen retained AlphaNovo targets |
|---|---:|
| Pooled | 305,336 |
| Eight-injection discovery for A | 75,785 |
| Eight-injection discovery for B | 76,436 |
| Eight-injection discovery for C | 75,030 |
| All-twelve discovery | 96,318 |

The reinjection extensions preserve the audited common reference target and
target/decoy components and append matched candidate-only targets and decoys.
Candidate-only Philosopher decoys are generated before the same `XK` transport
prefix is applied to both targets and decoys. The current rerun reuses their
exact original sequences. Reconstruction certificates establish equivalence to
the frozen encoded databases; decoy generation is not repeated during the rerun.

## Source-specific peptide input and native search

DDA searches use MSFragger 4.1 through FragPipe 22.0 with a version-pinned
peptide-index adapter. Reference proteins retain native strict tryptic digestion,
missed-cleavage rules and terminal chemistry. AlphaNovo additions and their
decoys are already peptides: the adapter replaces their native digest occurrences
with eligible whole-parent occurrences, then uses native deduplication,
modification expansion, index serialization and spectrum scoring.

Intact replacement applies to `a|alphanovo` targets and `rev_a|alphanovo` decoys.
AlphaNovo input sequences are restricted to the twenty canonical uppercase
amino-acid letters; reference U/O handling remains native.

Internal K/R sites do not split AlphaNovo parents or make them exceed a
missed-cleavage limit. Leading methionines are retained. The actual AlphaNovo
peptide starts after the synthetic `XK` prefix, so it receives neither artificial
protein-N-terminal acetylation nor initiator-methionine clipping. Protein-C-terminal
modifications are unsupported because a synthetic entry does not establish that
biological context; the frozen workflow enables none. Native peptide-level and
residue modification rules still apply to the intact sequence.

Both sources retain the native peptide length and digest-mass eligibility rules.
The digest-mass interval applies to the native **bare residue-mass sum**, before
water, fixed carbamidomethylation or variable modifications, with an exclusive
lower and inclusive upper bound. Final modified neutral mass is not subjected to
that digest interval a second time. Reference U/O residues remain part of the
native reference alphabet.

These are the frozen Figure 5 settings, taken from executed `fragger.params`
and the bound workflow, rather than inferred from a GUI preset:

| Setting | Frozen value |
|---|---|
| Acquisition/search mode | DDA, `data_type=0` |
| Reference cleavage | C-terminal K/R, two enzymatic termini, two missed cleavages; empty proline no-cut rule (`stricttrypsin`, Trypsin/P) |
| Peptide length | 7–50 residues |
| Native bare digest-mass interval | (500, 5000] Da |
| Precursor tolerance | −20 to +20 ppm; true tolerance 20 ppm |
| Fragment tolerance | 20 ppm |
| Isotope errors | 0, 1, 2, 3 |
| Fragment ions | b/y; maximum fragment charge 2 |
| Charge guessing range | 1–4 with `override_charge=false`; positive known native charges remain authoritative |
| Fixed modification | C carbamidomethylation, +57.02146 Da |
| Variable modifications | M oxidation, +15.9949 Da; protein-N-terminal acetylation, +42.0106 Da, on eligible reference occurrences |
| Variable modification limits | Three per peptide; maximum 5,000 combinations |
| Reference initiator-M clipping | Enabled; AlphaNovo leading M remains intact |
| Mass calibration | Disabled, `calibrate_mass=0` |
| Database slicing | Eight parts per search |

The adapter is an interface to private engine index construction. MSFragger has
no public source-specific digestion setting. The unchanged engine JAR is pinned
by SHA-256, and each search compiles a private adapter. Every actual database
shard must pass native index readback and reuse the identical prepared cache
during scoring. `intact_index_proofs.json` binds the per-shard evidence. A
successful engine exit alone does not certify this input behavior.

The implementation is documented in the
[DDA workflow guide](dda_search_workflow.md), with source in
[peptide_inputs.py](../scripts/dda_search/peptide_inputs.py) and
[IntactPeptideMSFragger.java](../scripts/dda_search/IntactPeptideMSFragger.java).

## Rescoring, acceptance and source attribution

Source ownership is validated on the complete native PIN and pepXML population
before MSBooster or Percolator, including all reported ranks. An offered reference
source requires native digestion and modification expansion of its complete
protein, preserving reference termini and initiator-M handling. An offered
AlphaNovo target or decoy requires its whole parent. Support additionally requires
the same I/L-equivalent sequence, localized methionine oxidation sites and
protein-N-terminal acetylation state. Synthetic AlphaNovo termini do not establish
protein-N-terminal acetylation eligibility. The installed splitter uses separate
equal-score tie-breakers for PIN and XML, so their exported peptide choices need
not coincide. Each PIN row and XML hit is independently source-validated.
Annotations are united only at the exact intersection of run, scan, rank, charge
and full chemical form. Unmatched rows and hits retain their own native choices;
neither population is substituted for the other. All AlphaNovo parents are
inventoried so valid whole-form owners omitted by lookup can be restored.

Each format is checked against its own original census and protected scores;
equal PIN/XML hit counts or identical selected peptidoforms are not required.

Normalized pepXML retains physical container boundaries required by FragPipe 22's
line-based Percolator converter. The converted global Percolator metadata must
appear directly under `msms_pipeline_analysis`, before the spectrum queries, for
Philosopher to recognize them. The Figure 5 pilot release gate checks that header
in every acquisition before adopting reports or submitting more batches. An
installed FragPipe-to-Philosopher regression verifies metadata and probability
transport independently of scientific confidence estimation.

Normalization corrects ownership, target/decoy labels and source-derived
enzyme/flank fields. Every PIN row and XML hit, peptide chemical form, native
score, mass, rank and charge is retained, including unmatched hits. A hit without
an offered source fails validation rather
than being dropped or assigned from substring membership. The audit binds the
complete input and normalized populations and their protected score fingerprints.

Fresh generic FragPipe execution separates native search from confidence
estimation: search-only execution finishes and FragPipe moves all raw outputs,
the complete merged PIN/XML population is normalized, and the frozen confidence
phase runs with MSFragger disabled. Direct Java and private standalone splitter
guards provide the same source check. FragPipe 22 does not select its installed
splitter through the private tools-folder override, so the generic path requires
this explicit phase boundary.

MSBooster supplies predicted spectral and retention-time features using the
workflow's DIA-NN models; Percolator performs native target/decoy rescoring.
The bound runtime includes MSBooster 1.2.31, Percolator 3.6.5 and Philosopher
5.1.1. Each search condition is processed separately over its full batch: 48
acquisitions for each pooled search and exactly four for each reinjection search.
The executed FragPipe graph uses one MSBooster invocation listing all native PINs
in that batch, a separate Percolator fit for each acquisition's edited PIN, and
Philosopher filtering and reporting over the batch's shared experiment group.
The original search-stage `msbooster_params.txt` and `fragpipe.log` record this
graph. The correction retains these boundaries and reruns every constituent stage
using the full native population, rather than an accepted-only subset.
Using a DIA-NN prediction model for rescoring does not make this a DIA search.
The reinjection workflows retain Percolator TSV files, enable peptide-level
summaries and print decoys for audits; the pooled workflows do not. These report
settings are preserved per batch rather than made identical across experiments.

Philosopher filters PSM, ion and peptide reports at nominal global 1% FDR
(`--psm 0.01 --pep 0.01 --ion 0.01`); protein-level FDR filtering is not required
by this endpoint. Subsequent metaproteomics ingestion applies the entrapment
filter to reported `psm.tsv` `Probability >= 0.99`, inclusive, for every search
condition and target class before peptide deduplication or aggregation.
The shared predicate is `alphanovo.utils.entrapment`; raw PEP and peptide-report
probabilities do not replace the reported PSM value. Candidate-selection
confidence and nominal global FDR remain separate. Peptide endpoints require
a qualifying supporting PSM. Reinjection acceptance additionally requires
literal peptide membership in `peptide.tsv`, and matching
`(Peptide, Modified Peptide, Charge)` membership in `ion.tsv`. I/L normalization
is applied after that literal acceptance intersection.

Reinjection source attribution uses corrected primary and alternative protein
accessions resolved against the bound offered-form inventory. Any valid reference
assignment gives the
reference/shared category precedence. Explicit AlphaNovo-only assignment requires
an AlphaNovo source with no reference or unresolved accession; unresolved cases
remain separate. An AlphaNovo accession can also be reported for a reference
substring. Its presence alone does not establish intact peptide support:
AlphaNovo attribution and candidate recovery additionally require an actually
offered whole-parent sequence and localized chemical form. Rejected short-product
assignments remain in the audit while valid reference assignments are retained.
This endpoint-level attribution check complements the earlier native ownership
guard; it is not a substitute for corrected confidence estimation.

Report-derived I/L-normalized sequences, sequence ambiguity groups, modified ions,
PSMs and spectra are distinct units. Reinjection's common sequence grouping uses
symmetric unmodified single-/di-residue mass-equivalence rules among observed
sequences, without directional deamidation. Within a reinjection population, a reference/shared
or unresolved member excludes the entire group from AlphaNovo-only assignment.
The recorded pooled panel b definition counts independently accepted PSMs by their
primary `Protein` source and independently accepted peptide-report groups with
source flags aggregated from those primary assignments. Its categories do not use
`Mapped Proteins`. The recorded pooled panels c–f use accepted-PSM-derived
I/L-normalized sequences and give any appended primary assignment across runs
appended precedence, including sequences also assigned to reference proteins.
These populations and source definitions differ from the reinjection endpoint;
their denominators must not be interchanged. New reports must bind the completed
intact searches and audit offered forms while retaining explicit endpoint definitions.

Yield ratios compare identification counts. The all-twelve condition is not a
guaranteed upper bound, and its denominator is not an accuracy or sensitivity
reference. Global 1% filtering does not establish 1% FDR within AlphaNovo-only
or mass-equivalence groups. Separately fitted rescoring and acceptance thresholds
can change reference identification counts even when raw spectrum matches do not
change. Historical incomplete reference assessment remains qualified; incomplete
coverage cannot certify absence or non-recovery.

## Reproducibility and primary records

Searches run from a frozen shared source snapshot, with source, input and tool
identities bound before submission. Private acquisition copies and Java temporary
files use node-local `/scratch` when capacity permits. Reports, databases, native
proofs and provenance remain in shared storage. Removing the private scratch
copies after execution does not remove the original acquisition bindings.

Ownership inventories may process fixed-size FASTA chunks concurrently with
explicit worker, JVM heap and native thread budgets. Each worker still completes
native reference digestion, intact AlphaNovo insertion, deduplication and chemical
expansion before filtering its exported rows to the exact forms requested by the
complete PIN and pepXML populations. The accompanying audit retains the full
native census. Reference form/owner eligibility and the complete AlphaNovo parent
coverage remain unchanged, and chunks merge in their original order. Qualifying
an accelerated producer requires a complete representative population, byte-identical
ownership inventory and normalized native files, preserved score fingerprints,
matching chunk/census records, and measured memory and runtime; a small prefix or
successful scheduler exit is insufficient.

| Record, relative to the shared root | Use |
|---|---|
| `provenance/fig5_intact_searches_20260930T093128Z/PLAN.json` | Scientific change and preserved definitions |
| `provenance/fig5_intact_searches_20260930T093128Z/source_catalog.json` | Exact historical inputs and canonical figure lineage |
| `provenance/fig5_intact_searches_20260930T093128Z/SOURCE.json` and `source/` | Source identities and the code actually launched |
| `outputs/fig5_intact_searches_20260930T093128Z/PREPARED.json` | Frozen cohorts, configurations, database certificates and original screening qualification |
| `outputs/fig5_intact_searches_20260930T093128Z/configs/` and `inputs/` | Resolved configurations, preserved workflows and relocated manifests |
| `outputs/fig5_intact_searches_20260930T093128Z/pilot/PROFILE.json` | Technical full-shard memory, native readback and cache-reuse validation |
| `outputs/fig5_intact_searches_20260930T093128Z/searches/<name>/COMPLETE.json` | Original native execution and input/index bindings; not corrected confidence certification |
| `outputs/fig5_intact_searches_20260930T093128Z/searches/<name>/MATCHED_COMPLETE.json` | Equality to frozen scientific settings, excluding database path and thread count |
| `provenance/fig5_intact_searches_20260930T093128Z/native_source_audit_20260930T225311Z/PIN_AUDIT.json` and `OWNERSHIP_CASES.json` | Complete representative PIN audit and actual native decoy hits carrying false AlphaNovo target labels |
| `provenance/fig5_native_assignments_20260930T235750Z/` and matching `outputs/` directory | Failed technical PIN/XML-join attempt; no accepted confidence completion |
| `provenance/fig5_native_assignments_20261001T021130Z/ISSUE_20261001T041104Z.json` and matching `outputs/` directory | Raw ownership correction succeeded, but converted metadata invalidated Philosopher reports; no usable scientific completion |
| `provenance/fig5_native_assignments_20261001T041457Z/SOURCE.json`, `source/` and `worker.py` | Required bound replacement producer and execution wrapper |
| `outputs/fig5_native_assignments_20261001T041457Z/PREPARED.json` | Required `fig5_intact_search_preparation/v1`; original preparation, all eleven full populations, frozen inputs and native-hit reuse policy |
| `outputs/fig5_native_assignments_20261001T041457Z/searches/<name>/COMPLETE.json` | Required fresh `dda_native_hit_reuse/v1` completion, with original native inputs, independent PIN/XML ownership proof and new confidence/report identities |
| `outputs/fig5_native_assignments_20261001T041457Z/searches/<name>/MATCHED_COMPLETE.json` | Required fresh wrapper certificate binding preparation, correction completion and unchanged native scientific settings except database path and thread count |
| `provenance/fig5_native_assignments_20261001T041457Z/release_20261001T041559Z/PLAN.json`, `PREFLIGHT.json` and `VALIDATED.json` | Bound release producer, real-manifest and XML-metadata regressions, resources and original submission plan |
| `provenance/fig5_native_assignments_20261001T041457Z/release_20261001T041559Z/GATE_COMPLETE.json` | Required successful pilot science, converted metadata, native-score/census, scheduler-resource and local-scratch checks before fan-out |
| `provenance/fig5_native_assignments_20261001T041457Z/parallel_pool_20261001T061954Z/PLAN.json`, `RESOURCE_QUALIFICATION.json`, `PREFLIGHT.json` and `VALIDATED.json` | Independent pooled-augmented submission with unchanged producers and science; replaces the original operational wait for the first pool with a separately measured NVMe allocation |
| `provenance/fig5_native_assignments_20261001T041457Z/parallel_pool_20261001T061954Z/PROBE_COMPLETE.json`, `START_GUARD.json`, `SUBMITTED.json` and `EFFECTIVE_LIMITS.json` | Measured free scratch, actual allocation affinity, submission identity and effective scheduler limits for the concurrent second pool |
| `provenance/fig5_native_assignments_20261001T041457Z/reports_20261001T064436Z/SOURCE.json`, `PLAN.json`, `PREFLIGHT.json`, `VALIDATED.json` and `SUBMITTED.json` | Fresh reporting producers, tested frozen closure, per-search corrected-confidence dependencies and effective allocations for eleven reports and three reductions |
| `provenance/fig5_native_assignments_20261001T041457Z/reports_20261001T064436Z/PILOT_VERIFIED.json` | Successful actual four-run report, corrected-search lineage, artifact and producer hashes, source-support counts and sampled scheduler resources |
| `provenance/fig5_native_assignments_20261001T041457Z/postsearch_20261001T070855Z/SOURCE.json`, `PLAN.json`, `PREFLIGHT.json`, `VALIDATED.json` and `SUBMITTED.json` | Fresh downstream producer closure, executed scientific oracles and consumer regressions, scoped report dependencies, reference adoption, validation branches and taxonomy/artwork release gates |
| `provenance/fig5_parallel_acquisitions_20261001T100910Z/BENCHMARK_COMPLETE.json` and `RESOURCE_SIZING_AUDIT_20261001T103013Z.json` | Complete representative ownership/PIN/XML equivalence and measured operational resource sizing for concurrent inventory and acquisition processing |
| `provenance/fig5_parallel_searches_20261001T103422Z/SOURCE.json`, `SUBMITTED.json` and matching `outputs/` preparation | Accelerated pooled corrections; the nine certified reinjection searches retain their original lineage |
| `summary/MAIN_CAPTION.md` and figure manifests | Existing artwork's population definitions and original result lineage |

Completion files in `searches/` are written after validation. Their absence is
unfinished work, not a measured zero. Scientific reports and final artwork must
subsequently bind corrected confidence populations and intact-form attribution;
pre-correction execution completion alone does not update Figure 5.
The pooled standard and augmented corrections have independent inventories,
temporary workspaces and confidence populations. They can run concurrently on
separate qualified local-scratch nodes; neither consumes the other pool's results.
Full corrected pooled resource profiles remain to be measured. The concurrent
submission retains the successful original full-cohort allocation and bounds
scratch planning from the complete corrected pilot and all original raw files.
For the correction evaluation, each fresh `COMPLETE.json` and
`MATCHED_COMPLETE.json` must certify completion before its reports are consumed.
All accepted-population reductions, taxonomy, validation and publication artwork
must then be regenerated or explicitly verified against those fresh bindings;
the evaluation directory or a completed preparation is not publication approval.

Native-hit reuse has the distinct schema `dda_native_hit_reuse/v1`. It binds the
original loaded indexes and raw native scores, verified private native-file and
acquisition copies, corrected ownership/labels/source features, and freshly
estimated confidence and reports over the full original cohort. Scoring is not
recomputed and no newly loaded scoring index is claimed. The original search
files remain read-only; old accepted reports are not used as the input population.
The source guard and reuse producers are
[`protein_assignments.py`](../scripts/dda_search/protein_assignments.py) and
[`native_hits.py`](../scripts/dda_search/native_hits.py), respectively.

## Reporting the intact-search generation

The report consumer is
[`figure5_search_results.py`](../experiments/metaproteomics_explorations/figure5_search_results.py).
The completed corrected `crossfit_A_augmented` search qualifies the first full
report. Every other report requires both that successful report and its own
completed corrected search. Reinjection, pooled and combined reductions require
their corresponding complete report certificates. This lets each population
advance as soon as its scientific prerequisites finish.
It validates the actual generic search completion, matched settings, native
index proofs and report bytes, then rebuilds the candidate-only offered-form
inventory with the pinned native engine. It keeps independently accepted report
rows and records unsupported AlphaNovo accessions explicitly. Reinjection and
pooled reductions publish separate completion records under `reporting/`; the
combined `reporting/summary/` binds both populations for artwork.

Reports and validation already produced under the pre-correction augmented
generation remain historical audit artifacts. Corrected downstream consumers
must bind the new confidence completion and ownership proof, rather than treating
these old reports as repaired because their offered-form audit rejected false AN
assignments.

Philosopher's peptide and ion summary reports can combine assigned modification
sites from several constituent PSMs. That union is not a single localized
peptidoform. The offered-form audit checks constituent forms against the native
inventory; it does not relax the frozen modification cap or remove accepted
peptide rows because their summary combines different localizations. A literal
modified-ion join remains literal for reinjection acceptance.

[`figure5_taxonomy.py`](../experiments/metaproteomics_explorations/figure5_taxonomy.py)
rebuilds the canonical `package_sequence_composition/v1` queries from the new
pooled accepted observations and their own raw spectra. Taxonomy retains the
canonical exact, mass-equivalent, modified and observation-specific anchor/bag
query definitions. Cached query/reference results are reused only for identical
explicit query kind, value and searchable state, identical reference content,
and matching scanner producers. Every uncovered query receives a complete
reference scan; the resource profile supplies no absence certificate. LCA,
source contribution and frozen-catalogue food counts are reduced again for the
new cohort. The original full cache remains a read-only input at its bound
location; its historical completion records are not rewritten to create a new
lineage.

Historical preparation relocation is authenticated by its SHA-256, size and
modification time while preserving the original WORK/SCAN binding and all model,
policy, reference, database, query-census and scanner-producer checks. The taxonomy
`profile` command accepts
`--profile-output` for a fresh directory beneath the same run root, so a failed
profile can be replaced while reusing the completed preparation. Its technical
profile and reference-content receipts are written in that new directory; failed
workspaces and historical manifests remain unchanged.

[`figure5_artwork.py`](../experiments/metaproteomics_explorations/figure5_artwork.py)
prepares fresh reinjection and pooled clustering validation populations, checks
complete cached native-reference indexes before reuse, and reconstructs
observation-owned spectral assessments. Native report candidate IDs are FASTA
accessions; validation joins them to frozen discovery candidate IDs through the
unique protein accession and preserves both IDs for auditing. Literal peptide
spellings are restored from the bound original discovery observations before
measuring literal and I/L-normalized recovery. Historical observation negatives are
not reused as measurements of new accepted observations. Invalid or incomplete
assessments remain explicit.

New assessment plans use
[`figure5_assessments.py`](../experiments/metaproteomics_explorations/figure5_assessments.py)
to supervise bounded, isolated child processes inside each allocation. Each child
uses one CPU worker and executes an unchanged full owner block. Worker concurrency
and owner blocks per job are configurable; the defaults are eight workers and
sixteen full blocks per allocation. Compatible allocations share a Submitit array
with an explicit concurrency cap. A complete middle owner block first qualifies
the single-block execution. A complete fresh parallel batch then measures concurrent
execution before the remaining batched work can be released. Its sampled aggregate
proportional set size (PSS), CPU time, wall time and allocated CPU topology inform
resource sizing. The final partial batch receives a smaller allocation sized to
its actual block count.

Each owner block retains its individual scientific outputs, completion certificate
and explicit invalid or incomplete states. Completed units are reused only after
their plan, command, native coverage and artifact identities validate. An
interrupted batch can therefore recover through an explicitly scoped retry while
retaining validated unit completions. Batch completion records technical execution;
it does not turn incomplete scientific states into absence claims. No measured
speedup has yet been established for this batching workflow.

[`figure5_pipeline.py`](../experiments/metaproteomics_explorations/figure5_pipeline.py)
freezes each tested producer closure. New plans use Submitit-managed SLURM jobs
through `sbatch` and successful-job dependencies. Compatible sibling assessment
batches share one array submission; profile gates, smaller tail allocations and
other stages retain their own jobs. The serialized stage command runs from the
frozen source and Python environment, streams its output and disables automatic
requeue.
Run-specific `PLAN.json`, `SOURCE.json` and `SUBMITTED.json` records beneath shared
`provenance/` identify the actual code, allocations, dependencies and outputs.
The submission journal binds each native Submitit submission script and serialized
payload for every returned task before effective-allocation verification. Per-stage
receipts retain each array task's identity and dependencies. Submitit logs merge
stdout and stderr.
Existing frozen runs, source snapshots and submitted jobs retain their original
execution and provenance. New artwork is staged under the corrected generation's
`artwork/` for verification. Main and supplementary families publish together to
the canonical `summary/` only after scientific, export and visual verification;
the complete previous bundle is preserved under shared `outputs/`.
The search-yield panel distributes both endpoint rows across its preserved canvas
and verifies room for labels, bars and scales before export. A layout repair reuses
completed scientific inputs in a new artwork generation and retains the ink-fill,
font, stroke, canvas and clipping checks.
The fresh downstream plan lets reinjection validation consume its own completed
reduction independently of the pools. Pooled validation and taxonomy consume the
pooled reduction, and main artwork also requires the combined summary. Reference
adoption certifies the complete immutable occurrence and catalogue indexes for
fresh consumers; native-engine chemistry export, scientific oracles and complete
owner assessments run again within each validation branch. The frozen artwork
source includes the oracle tests and their native-digest fixture.
The independent validation branches register their final scientific report jobs
against the same immutable producer manifest. The second registration queues
one validation artwork job with successful-job dependencies on both reports.
This join reserves no compute node while waiting for the other branch.

When a performance correction replaces only pooled searches, the nine certified
reinjection searches and their validation retain their original producer lineage.
The `join-results` command in `figure5_search_results.py` checks both complete
reporting scopes against their own frozen preparations, chemistry, candidates,
acquisitions and ownership proofs before writing the combined eleven-search
summary. It rejects incomplete scopes, changed scientific definitions, duplicate
searches and altered native scores or owner inventories.
[`figure5_publication.py`](../experiments/metaproteomics_explorations/figure5_publication.py)
then binds each validation report to its exact original coordinator plan, fan-out
receipt, source manifest and submitted report job. A separate publication plan
revalidates both scientific reports and the joined summary before rendering the
validation supplement with explicit paths to the two validation workspaces.
A report-only recovery can reuse a completed assessment merge through its bound
completion wrapper. It freezes a new consumer, writes the report to its unused
summary directory, and registers the replacement report's actual plan, producer
and job before preparing fresh publication. The failed report's execution record
remains intact. The pooled report is a single-command Typer CLI, invoked with
`--root` directly; regression checks parse the planned arguments with that actual
command.
Pooled validation preparation also carries the original predeclared
`EXAMPLE_CRITERIA.json` into its workspace. The input provenance binds both
the original and copied declarations; a missing or undeclared policy fails
preparation before the new population is written. Report recovery preserves
the same policy and completed owner assessments.
Taxonomy preparation and profiling require one allocated physical CPU per worker;
the pipeline rejects a plan that under-allocates them before submission.
Producer freezing and submission also import every scheduled module and exercise
its CLI in the frozen environment. All imported local dependencies and the native
mapping source must be declared in the immutable source manifest before submission.

Prediction model/checkpoint settings, mzML conversion and wet-lab sample
preparation must be sourced from the original inference and acquisition records.
This search generation consumes existing predictions and acquisitions and does
not establish those upstream Methods from filenames or search configuration.
