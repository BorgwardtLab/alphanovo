# DDA search with intact AlphaNovo peptides

The DDA search stage lives alongside the DIA workflow. It digests reference proteins
with the supplied FragPipe settings and searches each AlphaNovo entry as one intact
peptide. Internal cleavage sites and the reference missed-cleavage limit do not split
AlphaNovo entries. Native length, bare-residue mass and modification limits still apply.
AlphaNovo entries preserve their leading methionine and do not acquire protein-terminal
chemistry from their artificial FASTA boundaries.

This stage consumes three prepared inputs: a plain target/decoy FASTA, a frozen
FragPipe `.workflow`, and an existing `.fp-manifest`. Candidate generation,
screening, inference, decoy generation and scientific acceptance remain in the
calling workflow. The supplied report filters and rescoring population are preserved.

## Prepare the inputs

Generate decoys upstream using the same definition as the reference search. Reference
targets and decoys retain their original records byte-for-byte. Use `a|alphanovo...` for intact AN
targets and `rev_a|alphanovo...` for their supplied decoys. Pass their unencoded peptide
sequences; the search stage applies the same `XK` boundary to AN targets and decoys in
its private FASTA. It does not generate or replace decoy sequences.
AN sequences must contain only the standard uppercase amino-acid letters
`ACDEFGHIKLMNPQRSTVWY`, and AN target and decoy counts must agree. Decoy pairing and
sequence construction remain the caller's responsibility.

The adapter is pinned to the validated MSFragger 4.1 JAR with SHA-256
`9a16aa5a9963b26b6a9f60e54a84c19cc08377068e0c062d0825b1418a227ef5`.
Both Python preflight and the Java adapter reject another engine binary. Its supported
search uses regular DDA input, `calibrate_mass=0`, fully specific strict trypsin/P
(`search_enzyme_cut_1=KR`, empty `search_enzyme_nocut_1`), no second enzyme, and
`labile_search_mode=off`. X must have no fixed modification, and protein C-terminal
modifications are unsupported. The frozen workflow must already express these
settings. Preflight rejects incompatible values before submission. The private
workflow points `database.db-path` to the encoded FASTA. Execution phases gate
which tools run while preserving the supplied scientific settings and confidence
filters.

Every manifest row must have four tab-separated fields, without a header:

```text
/absolute/path/sample.mzML<TAB>experiment<TAB>group<TAB>DDA
```

Use actual tab characters. Empty experiment/group fields follow the caller's existing
FragPipe definition. Acquisition paths must be absolute existing regular files;
directory acquisitions are unsupported by this entry point. The manifest and raw
files remain at their supplied paths. Each acquisition must occur once, and its
basename without the extension must be unique across the manifest. Input files are
hashed before execution or
submission and checked again after the search; queued jobs also check their frozen
inputs before starting.

## Search space and source attribution

The adapter runs native reference digestion, removes every native digest occurrence
belonging to an AN target or decoy, and supplies one full occurrence for each eligible
AN parent. Reference targets and decoys keep their native digest occurrences,
including configured missed cleavages and initiator-methionine handling. Native
deduplication, modification expansion, index serialization and spectrum scoring then
process the combined population. The `XK` prefix is excluded from the offered AN
peptide and prevents it from being treated as a biological protein N terminus.

AN length bounds are inclusive. The native digestion mass gate uses the bare residue
mass sum before water and fixed or variable modifications: the lower bound is strict
and the upper bound is inclusive. Native modification limits apply afterward. An
ineligible full AN parent is excluded; the adapter never substitutes a shorter
fragment or a methionine-clipped form. Reference protein-N-terminal modifications
retain their native eligibility. These DDA terminal rules differ from the DIA tryptic
library's existing AN protein-terminal eligibility; intact sequence handling does not
make the two engines' modification definitions identical.

Raw MSFragger protein lists do not establish offered source ownership. Its later
protein lookup can attach an AN accession containing a scored reference peptide as
a shorter substring, including a reference-decoy hit. An unsupported AN target can
then make the native PIN `Label` positive before MSBooster or Percolator. Checking
only accepted reports cannot repair confidence estimation from that population.

The ownership guard operates on the complete native PIN and pepXML populations,
including every reported rank, before confidence estimation. The installed splitter
uses separate equal-score tie-breakers for the two formats, so their selected
peptides need not be identical. Each PIN row and XML hit is source-validated
independently. Annotations are united only for hits present in both formats with
the same run, scan, rank, charge and full chemical form. Unmatched rows and hits
retain their own native choices; neither format substitutes its population for the
other. Reference support requires
an actual native digest occurrence from the complete reference protein. AN targets
and decoys require an offered whole parent. Both require an I/L-equivalent sequence,
the same localized methionine oxidation sites and the same protein-N-terminal
acetylation state. Acetylation requires an eligible native reference terminus; AN
synthetic termini do not qualify. All AN parents are inventoried so valid whole-form
owners can be restored even when omitted from the raw annotations.

Validation compares each format against its own original census and protected
scores. It does not require PIN and XML hit counts or selected peptidoforms to agree.

The XML serializer also preserves physical container-opening and closing lines.
FragPipe 22's line-based Percolator converter relies on those boundaries to place
global `analysis_summary` metadata at the document root. Nesting that metadata
inside `sample_enzyme` makes Philosopher ignore the converted spectrum queries.
The installed-tool regression in
[`test_dda_confidence_xml.py`](../tests/test_dda_confidence_xml.py) checks metadata,
probability transport and actual Philosopher reports. Its synthetic posteriors
test serialization and consumer behavior; they do not certify confidence estimates.

The guard corrects protein ownership, target/decoy `Label` and source-derived
enzyme/flank fields. It preserves every PIN row and XML hit, peptide chemical form,
native score, mass, rank and charge, including unmatched hits. A hit with no offered
owner fails validation; it is never
silently dropped. Report acceptance and endpoint-specific source categories remain
the caller's responsibility.

For a fresh generic FragPipe run, the required boundary is:

1. Execute native search only and let FragPipe move all raw outputs into the private stage.
2. Normalize and certify the complete merged PIN and pepXML files.
3. Run the frozen confidence/report phase with MSFragger disabled.

Direct Java searches and the private standalone splitter also guard native outputs.
Pinned FragPipe 22 resolves its installed splitter independently of the private
tools-folder override, so that override alone cannot enforce the boundary for split
FragPipe searches. The generic orchestration explicitly separates the phases.

## Configure and submit

Run Hydra commands from the repository root. All input paths, installed tools and
CPU resources are required; the configuration supplies no search thresholds.
Provide `tools.ram_gb` separately from the job's total `mem_gb`, leaving explicit
headroom for FragPipe, Python and downstream tools. Outside SLURM, thread count comes
from `cpus_per_task`; inside SLURM it uses the actual CPU affinity mask. The launcher
exports `SLURM_CPU_BIND=none` so the search can use both hardware threads of each
allocated Hyde core.

The ownership inventory has explicit computational settings under `native_inventory`:
`workers`, `heap_gb` per Java worker, and `native_threads` per worker. Workers process
independent, fixed-size FASTA chunks and merge their complete occurrences in input
order. Their combined CPU and heap requests must fit the allocation with memory
headroom. Start with a complete representative population and measured peak memory
before increasing workers. The default is one worker; larger allocations should set
these values explicitly to keep their CPUs busy.

Each worker performs the complete native digestion and modification expansion, then
exports only exact chemical forms requested by the full PIN and pepXML populations.
The same bounded worker count parses and normalizes independent acquisitions in
separate phases. Each acquisition owns private typed files; workers read
the completed global offered inventory without modifying it. Bounded, ordered
merges preserve distinct requests, per-acquisition joins, scores and row counts.
Every worker must succeed before publishing corrected native files and their
offered inventory. The export audit retains the complete native census. Reference
owners still require their requested form/owner pair; every intact AN parent remains
eligible for each globally requested form. Filtering reduces temporary output without changing search
coverage, source ownership, normalized scores, or the confidence population.

Ownership relations use typed Parquet files, mapped Arrow payloads and exact
composite-key indexes built with the existing Arrow and NumPy dependencies.
Duplicate keys retain every occurrence. Key, payload and source coverage must
validate before normalization, and content hashes guard the inputs and private
sidecars at phase boundaries before completion.

Each normalization worker has a shared 1 GiB limit for complete resident consumer
columns, including conservative reservations during construction. If a complete
index does not fit, lookups read the full mapped payload instead. Sorting has a
separate 2 GiB budget; mapped payload batches are bounded to 4 MiB. Parsing state
and other workers require additional allocation headroom. Inventory workers keep
one private request reader per thread and close all readers before publishing
completion. Their total 1 GiB cache budget is divided across the configured workers.

```bash
uv run --no-sync python -m scripts.dda_search \
  paths.target_decoy_fasta=/path/to/inputs/target_decoy.faa \
  paths.fragpipe_workflow=/path/to/inputs/frozen.workflow \
  paths.fragpipe_manifest=/path/to/inputs/acquisitions.fp-manifest \
  paths.output_dir=/path/to/outputs/new_dda_search \
  tools.fragpipe=/path/to/fragpipe/bin/fragpipe \
  tools.tools_folder=/path/to/fragpipe/tools \
  tools.java_home=/path/to/jdk \
  tools.msfragger=/path/to/fragpipe/tools/MSFragger-4.1.jar \
  tools.ram_gb=160 \
  resources.cpus_per_task=64 \
  resources.mem_gb=200 \
  resources.timeout_min=360 \
  workflow.launcher.submitit_folder=/path/to/logs/new_dda_search/%j
```

These resource values illustrate explicit sizing; size each allocation from its
database, acquisition population and measured workload. The default CPU partition
is `p.hpcl94c`. Configure the launcher for another site as needed. Submission uses
the same Submitit executor as DIA and submits one CPU task on one node.
Scientific settings come from the supplied workflow, not these examples or DIA
defaults. The [Figure 5 Methods guide](figure5_search_methods.md) describes the
study design and frozen configuration. Use that run's `.workflow`, actual
`fragger.params`, preparation records and completion proofs for concrete settings.

Add `--cfg job --resolve` to the Hydra command to print the composed YAML without
submitting. Save that YAML as `search.yaml` to use the standalone Typer interface:

```bash
uv run --no-sync python -m alphanovo.cli.dda_search run --config search.yaml
uv run --no-sync python -m alphanovo.cli.dda_search submit --config search.yaml
```

Choose one execution mode for each output directory. The Typer commands consume a
fully specified YAML mapping; they do not compose Hydra defaults from a YAML file.

To stage acquisitions and temporary files on a compute node's local NVMe filesystem,
pass its existing scratch directory explicitly:

```bash
uv run --no-sync python -m alphanovo.cli.dda_search run \
  --config search.yaml --scratch-root /scratch
```

The Python `run_dda_search` and `submit_dda_search` functions accept the same optional
`scratch_root` keyword, and Typer `submit` accepts `--scratch-root`. Submission checks
the path's isolation before queuing; the worker checks that the directory exists on
its compute node. There is no automatic scratch selection or fallback. Choose this
option only for an allocation where local scratch is available and large enough for
the complete acquisition population and temporary files.

## Outputs and completion

Use a new output directory outside all input and installed-tool directories. Outputs
cannot enter the shared read-only `pool-mann-projects` tree. For metaproteomics, keep
search outputs in the canonical shared `explorations_anchor_mapping/outputs/<run>/`
root and Submitit logs under its `logs/` root. Submitit logs must be outside the new
search directory because Submitit creates them before the worker starts.

FragPipe creates intermediate peptide reports beside each acquisition before moving
them into its workdir. The stage therefore streams verified acquisition copies into
`inputs/` and writes `search.fp-manifest` with private paths; experiment, group and
DDA fields retain their supplied values. The copies use bounded memory and separate
inodes so FragPipe can write beside them without changing the original input tree.
Both supplied inputs and searched copies are bound in the completion record. Plan
shared output storage for the acquisition copies as well as the search results when
running without `scratch_root`.

With `scratch_root`, each search instead creates a new private temporary directory
there. `search.fp-manifest` stays in the shared stage and records the temporary raw
paths used during execution. Acquisitions are checked against their original hashes
while copying and checked again before completion. The temporary directory is removed
on success or failure; shared reports, logs, databases and native index proofs remain
in the search stage. Java's `java.io.tmpdir`, supplied through `JDK_JAVA_OPTIONS`, and
`TMPDIR` both use the private execution workspace.

The stage writes its encoded FASTA under `database/`, builds an isolated adapter JAR
under `intact_adapter/`, and keeps its private Java user-home directory and native
index proofs inside the search directory. Temporary files use that directory by
default. The installed JDK, engines and inputs are accessed read-only.
FragPipe 22 selects the wrapper through `--config-tools-folder=tools/`. This private
tools view exposes `MSFragger-4.1.jar` as a symlink to the compiled adapter, excludes
the installed MSFragger JARs, and links the remaining installed tools. The adapter's
manifest points to the original pinned engine for scoring. The installed tools
directory retains its original contents.

The private splitter guard applies when that splitter is invoked directly. The
generic FragPipe path uses the explicit phase boundary above because the pinned
FragPipe splitter selection does not follow this tools view.

FragPipe 22 identifies MSFragger tools by a class entry inside the JAR. A tiny
`MSFragger` launcher class forwards to the intact-peptide adapter and lets FragPipe
discover the wrapper through its supported tool interface. The original engine
remains an external, unchanged dependency. Both Java source files, the preparation
helper and the orchestration source are bound to the run's provenance.

`LAUNCH.json` records frozen inputs and execution commands. `fragpipe.log` contains
the tool output; `dda_search.log` records stage messages, which also go to stdout.
`intact_index_proofs.json` binds every searched shard to the supplied database,
adapter and actual `fragger.params`. Each native `.pepindex.json` must report
`status=complete`, `native_readback_identical=true` and `engine_index_reused=true`.
Preparation verifies the serialized native arrays through the native reader; after
scoring, the cache's SHA-256, size and modification time must match its prepared
identity, with no replacement or extra index. Existing indexes are refused.

For split searches, the adapter preserves verified hard links to each shard FASTA,
parameters and cache under `intact_indices/` before the original FragPipe splitter
deletes its temporary directory. Validation requires every expected shard and checks
that their ordered bytes reproduce the complete private database. `COMPLETE.json`
is written only after these proofs, unchanged inputs and pre-confidence source
ownership validate. `NATIVE_ASSIGNMENTS.json` (`dda_native_assignments/v1`) binds
the original and normalized populations, protected score fingerprints, label
counts and the offered ownership inventory in `native_assignment_inventory.jsonl`.
A successful FragPipe exit alone does not establish completion.
The guard is implemented in
[`protein_assignments.py`](../scripts/dda_search/protein_assignments.py).

`COMPLETE.json.inputs` retains the original input identities.
`COMPLETE.json.execution_inputs` records copied acquisition identities, keyed by
`acquisition_0`, `acquisition_1`, and so on. `execution_inputs_retained` is false for
scratch execution: these paths describe verified inputs used by the completed search
and are removed afterward. Without scratch, the copies remain under `inputs/` and
the flag is true. `outputs` records the durable private manifest, database, adapter,
workflow, parameters and index-proof manifest.

Submission records live beside the search directory as `<run>.submission.json`.
Existing search directories and submission records are never reused or overwritten
by another invocation. Failed runs retain their shared logs and intermediate files;
scratch execution inputs and temporary files are cleaned up. Choose a new output
directory for another run.

The experiment-specific reinjection workflows reuse `FragPipeRuntime`,
`fragpipe_command` and `fragpipe_environment`, while retaining their own candidate
selection, matched search comparisons, acceptance and provenance checks.

## Reuse native hits with corrected confidence estimation

Native-hit reuse is a separate execution mode for an already completed, bound
native search. It verifies the original loaded index proofs and copies the full
native PIN/pepXML population into a new private workspace. It applies the same
ownership guard, then reruns the supplied MSBooster, Percolator and report stages
over the full original acquisition cohort with MSFragger disabled. Accepted-only
subsets and changes to the workflow's confidence grouping are not substitutes for
the original full-cohort execution. The frozen Figure 5 graph runs MSBooster over
all PINs in a batch, Percolator separately for each acquisition's edited PIN, and
Philosopher filtering/reporting over their shared experiment group; reuse retains
those boundaries.

```bash
uv run --no-sync python -m alphanovo.cli.dda_search reuse-native-hits \
  --config corrected_search.yaml --original-search /path/to/completed_native_search
```

The configuration must preserve the original scientific inputs and settings and
select a fresh output directory. Private acquisition copies can use the same
explicit `--scratch-root` option. Original native files and indexes remain read-only.
The mode binds preserved raw scores, original loaded indexes, private copies,
corrected labels and source-derived features, and newly estimated confidence and
reports. `REUSED_NATIVE_SEARCH.json` and the completion record use
`dda_native_hit_reuse/v1` with `scoring_recomputed=false`; they certify native-hit
reuse, without claiming a newly scored search or a newly loaded scoring index.
The producer is [`native_hits.py`](../scripts/dda_search/native_hits.py).

The designated replacement Figure 5 correction evaluation uses
`outputs/fig5_native_assignments_20261001T041457Z/` beneath the shared
metaproteomics root, with its producer bindings in the matching `provenance/`
directory. The preceding `fig5_native_assignments_20260930T235750Z` attempt failed
a technical PIN/XML join assertion and has no accepted confidence completion.
The subsequent `fig5_native_assignments_20261001T021130Z` pilot preserved the raw
populations and refitted Percolator, but misplaced converted XML metadata made
Philosopher produce empty reports. Its successful scheduler exit and completion
files do not certify usable confidence reports. That attempt remains read-only.
The replacement preserves independently selected native hits in both formats;
validation and full completion remain required. `PREPARED.json`
(`fig5_intact_search_preparation/v1`) binds the original
preparation and native completions, frozen inputs and all eleven full confidence
populations. Each search requires a fresh `COMPLETE.json`
(`dda_native_hit_reuse/v1`) and `MATCHED_COMPLETE.json` binding the ownership
proof, new confidence reports and preserved scientific settings. The preparation
record does not certify finished confidence estimates or final artwork. The
Figure 5 release gate additionally requires root-level Percolator metadata before
spectra in each converted acquisition, validates the real manifest's ordered
population and bound acquisition paths, and checks measured scheduler and scratch
headroom before submitting additional batches. The
pre-correction augmented accepted/report/validation lineage is unsuitable for
publication; fresh downstream scientific and artwork verification remains
required. See [Figure 5 search Methods](figure5_search_methods.md) for the exact
provenance paths and retained screening qualifications.

## Native audits and verification

The adapter also exposes `--prepare-index PARAMS` and
`--export-forms PARAMS OUTPUT_JSONL [--native] [--partial N]` for isolated audits.
`--prepare-index` produces a prepared proof, without certifying an actual search.
The exporter records native forms and eligible source occurrences; `--native` uses
ordinary native digestion for comparison. Its chemical-form export currently
supports methionine oxidation and protein-N-terminal acetylation and has a bounded
occurrence-owner budget. It is intended for small or candidate-only inventories,
not an unrestricted full-reference export.

Portable configuration, input and reuse checks run with:

```bash
uv run --no-sync python -m pytest \
  tests/unit/test_dda_search_hydra.py tests/unit/test_dda_peptide_inputs.py \
  tests/test_metaproteomics_intact_inputs.py tests/test_dda_search_reuse.py
```

The native integration lane is opt-in: set `MSFRAGGER_JAR` and
`MSFRAGGER_JAVA_HOME` for `tests/test_metaproteomics_intact_msfragger.py`;
also set `MSFRAGGER_SPLITTER` for `tests/test_dda_search_splitter.py`. Set
`FRAGPIPE_BIN` and `FRAGPIPE_TOOLS` for `tests/test_dda_search_fragpipe.py`,
which runs this entry point through actual FragPipe with one and two database
slices. These tiny fixtures verify intact hits, native reference chemistry,
unchanged inputs and durable cache proofs after splitter cleanup.
