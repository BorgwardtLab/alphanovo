# Benchmark overview

**AlphaNovo (AN) and the comparison models run independently on the same prepared
benchmark entries.** Each model produces predictions for one shared evaluation.
A **baseline** is a comparison model; a **campaign** is a configured set of
benchmark runs and saved results.

| Find an answer | Go to |
| --- | --- |
| What runs in parallel, and what depends on what? | [Workflow](#workflow) |
| How are cohorts selected and HDF/MGF files converted? | [Preparation and conversion](#preparation-and-conversion) |
| What do `SEQ`, `SCAN`, `SCANS`, and `spec_idx` mean? | [Labels](#labels-and-seq) · [Identifiers](#identifiers-and-scans) |
| How can models with different formats and vocabularies be compared? | [Compatibility and prediction formatting](#compatibility-and-prediction-formatting) |
| What is scored, and what happens to missing predictions? | [Metrics and uncertainty](#metrics-and-uncertainty) |
| Which files are read, written, preserved, or regenerated? | [Files and reruns](#files-and-reruns) |
| Where are commands, configurations, and campaign results? | [Run the workflow](#run-the-workflow) · [Benchmark variants](#benchmark-variants) |

## Workflow

```mermaid
flowchart TD
    P["Shared preparation<br/>Labeled HDF / MGF + entry mapping"]
    P --> A["AlphaNovo inference"]
    P --> C["Casanovo inference"]
    P --> O["Other model inference"]
    A --> F["Format each model's native predictions<br/>Entry IDs + residue masses + confidence"]
    C --> F
    O --> F
    P -. "entry mapping" .-> F
    P --> R["Reference labels<br/>references.parquet"]
    F --> S["Shared scoring + uncertainty"]
    R --> S
    S --> V["Saved scores and curves → figures"]
```

- **Prepare once per cohort.** Save equivalent inputs and the complete reference
  population before model execution.
- **Run models in any order or concurrently.** AlphaNovo has no dependency on a
  baseline finishing, and baselines have no dependency on AlphaNovo finishing.
- **Format each completed run independently.** Native outputs become prediction
  tables with a common schema. Every model, including AlphaNovo, takes this step.
- **Score the configured comparison.** Load its references and standardized
  predictions, then calculate the same metrics for every selected model.
- **Render saved analysis products.** Figure layout changes reuse scores,
  bootstrap results, and confidence curves.

<details>
<summary>Repository responsibilities and model environments</summary>

| Responsibility | Implementation |
| --- | --- |
| Common cohorts, exclusions, acquisition reconstruction, and input conversion | This repository: [`experiments/benchmark/`](../experiments/benchmark/) |
| AlphaNovo training and native inference | This repository: [`scripts/inference.py`](../scripts/inference.py), [`alphanovo/runtime/`](../alphanovo/runtime/) |
| External model source, environments, model-specific preparation, and launchers | Private [`BorgwardtLab/alphanovo_baselines`](https://github.com/BorgwardtLab/alphanovo_baselines) repository |
| Native prediction adapters, including AlphaNovo's adapter | Private [formatting workflow](https://github.com/BorgwardtLab/alphanovo_baselines/blob/fix/hla-acquisition/integration/experiments/benchmark/FORMATTING.md) |
| Shared metrics, uncertainty, reports, and figures | This repository: [`evaluation.py`](../experiments/benchmark/evaluation.py), [`analysis.py`](../experiments/benchmark/analysis.py), and [rendering commands](../experiments/benchmark/README.md#figures) |

- The repository split assigns implementation responsibilities. It does not
  define a model execution order or a different metric for AlphaNovo.
- Native model dependencies and checkpoints are needed for inference. Public
  scoring and rendering consume saved standardized inputs without importing
  private prediction adapters.
- Private orchestration can select this checkout through `ALPHANOVO_CHECKOUT`.
  Data, checkpoints, and results have separately configured paths.

</details>

## Preparation and conversion

- **Declare the population:** dataset, species or stratum, input paths, output
  names, retention-time units, and training-exclusion files.
- **Apply exclusions once:** match the reference peptide backbone after I/L
  normalization. The private runners consume this selected cohort.
- **Deduplicate exact PSMs once:** within each dataset/species, retain the first
  occurrence of `(source_file, source_spectrum_id, sequence, mods, mod_sites)`.
- **Retain different labels for the same spectrum:** each peptide-spectrum match
  (PSM) receives its own prepared entry and prediction. PSM counts and unique
  acquisition-spectrum counts are reported separately.
- **Write both native formats from the retained entries:** preserve labels and
  peaks, assign entry IDs, and save the HDF/MGF mapping. A source file with no
  retained entries produces no native input; each requested cohort needs at
  least one retained PSM.

| Conversion | What happens | Code pointer |
| --- | --- | --- |
| Materialized Arrow split → HDF | Reconstruct precursor metadata and flattened peak arrays; validate complete labels. Use this before shared preparation when starting from Arrow. | [`convert_hdf_arrow.py`](../scripts/preprocessing/convert_hdf_arrow.py), `arrow_to_hdf` |
| Source MGF → HDF | Read peaks, precursor fields, identities, and `SEQ`; parse labels into `sequence`, `mods`, `mod_sites`, and `nAA`. | [`mgf_to_speclib.py`](../alphanovo/utils/converters/mgf_to_speclib.py), `MGFParser.process_single_file` |
| Selected HDF → prepared HDF/MGF pair | Rebuild fragment offsets for retained PSMs; write the HDF and export the same entries to MGF. | [`prepare.py`](../experiments/benchmark/prepare.py), `write_prepared_inputs`; [`speclib_to_mgf.py`](../alphanovo/utils/converters/speclib_to_mgf.py), `convert_speclib_to_mgf` |

<details>
<summary>Precursor fields, retention time, and RAW/mzML reconstruction</summary>

- **Precursor m/z:** MGF `PEPMASS` maps to HDF `precursor_mz`.
- **Charge:** MGF `CHARGE` maps to HDF `charge`. Supply acquisition charge
  upstream; a search-engine charge assignment can differ. Unknown charge is
  represented as zero on import and omitted from MGF export. These PSMs remain
  in the references; a model's missing prediction remains a recall miss.
- **Retention time:** the MGF importer reads `RTINSECONDS`, or converts
  `RTINMINUTES` to seconds. Preparation uses the configured HDF `rt_unit` and
  converts minutes to seconds for MGF export while retaining the HDF's units.
- **Isolation windows:** the converters preserve the canonical window fields
  when available. The benchmark AlphaNovo preset sets
  `inference.precursor_match_mode=window`; acquisition preparation supplies the
  required metadata.
- **Reconstruction:** [`rebuild_inputs.py`](../experiments/benchmark/rebuild_inputs.py)
  joins curated references to configured RAW/mzML acquisitions, validates peaks
  at reference storage precision and retention time, and writes complete files.
  [`curated_inputs.py`](../experiments/benchmark/curated_inputs.py) checks labeled
  acquisition HDFs, including observed precursor fields and isolation windows.
- **Nine Species:** [`prepare_nine_species.py`](../experiments/benchmark/prepare_nine_species.py)
  uses the explicit source map and ThermoRawFileParser 1.3.4 to validate acquisition
  fields. Release MGF peaks remain the peak source; original one-based Thermo
  scans remain metadata. Peptide labels are not used to identify acquisitions.

Configuration examples: [shared preparation](../experiments/benchmark/preparation.md).

</details>

## Labels and `SEQ`

| Representation | Meaning and handling |
| --- | --- |
| MGF `SEQ` | Complete reference peptide annotation, including modifications. MGF export reconstructs it from the HDF label columns. |
| HDF `sequence` | Unmodified amino-acid sequence. |
| HDF `mods`, `mod_sites` | Paired semicolon-separated modification annotations and sites. Residue sites are one-based; terminal sites use `0` for N-term and `-1` for C-term. |
| HDF `nAA` | Reference residue count, derived from `sequence`. |
| Reference `target_masses` | One chemical mass per residue, derived in memory from independent reference annotations; not persisted during preparation. |

- **Labels stay attached throughout preparation, conversion, and inference.**
  Benchmark files use the converters' default `labeled` mode, which requires
  valid labels for every entry. The generic `spectra-only` mode discards labels
  and is outside this labeled benchmark workflow.
- **Chemistry is independent of a model's vocabulary.** A chemically valid
  reference modification can remain in the benchmark even if a model cannot
  encode it as a training target.
- **Source import has an explicit normalization policy:** MGF/mzML numeric deltas
  resolve to compatible default modifications within 0.02 Da. Unmatched deltas
  and stored HDF/Arrow annotations retain their supplied precision. MGF export
  uses UniMod accessions or signed deltas and retains repeated annotations.
  Producer predictions always retain their own exact masses.
- **AlphaNovo prediction excludes targets from loading.** `predict()` uses
  `include_targets=False`; evaluation does the same when
  `inference.compute_metrics=false`, as in the benchmark preset. Target
  tokenization, target-length filtering, and target-coverage selection are
  bypassed. The collator returns `gt_tokens=None`; the decoder's length limit
  still applies. The stored input labels remain intact.
- **External inference must likewise ignore reference labels.** Model-specific
  input handling belongs to the private runners. Benchmark reference labels
  remain available for the shared scoring step.
- **Training and metrics-enabled evaluation use targets.** Their target
  filtering and vocabulary requirements still apply.

Code: [`labels.py`](../alphanovo/utils/converters/labels.py),
[`parsing.py`](../alphanovo/peptides/parsing.py),
[`formatting.py`](../alphanovo/peptides/formatting.py),
[`masses.py`](../alphanovo/peptides/masses.py), and
[target loading during inference](dataset_pipeline.md#targets-during-inference).

## Identifiers and `SCANS`

**Prediction alignment uses `(dataset, species, input_file, input_entry_id)`.**
The MGF header used here is **`SCANS`**, plural; acquisition tables can also
contain a `scan` column. Keep prepared entry IDs and acquisition IDs distinct.

| Identifier | Meaning | Scope or numbering |
| --- | --- | --- |
| `input_file` | Canonical prepared HDF basename, even for predictions made from its MGF counterpart | Within dataset/species |
| `input_entry_id` | String form of prepared HDF `spec_idx` | Zero-based within each prepared file |
| HDF `spec_idx` | ID assigned after cohort selection | `0, 1, 2, …` |
| Prepared MGF `TITLE`, `SCANS` | Aliases set to the prepared entry ID | Same zero-based ID as HDF `spec_idx` |
| MGF mapping `native_id` | Position of the spectrum block for producers that report block numbers | **One-based**: `1, 2, 3, …` |
| Benchmark `source_file`, `source_spectrum_id` | Acquisition metadata assembled during preparation | Preserve string values, including leading zeros; IDs can repeat across different source files |
| MGF `SOURCE_FILE` | Source filename | Original spectrum IDs remain in the benchmark reference and mapping tables |

- `input_mapping.parquet` records one HDF mapping and one MGF mapping per
  retained PSM, including `native_path`, `native_file`, `native_id`,
  `native_title`, and `native_scans`.
- Run inference separately for each prepared file and pass that filename to the
  formatter. Native IDs can overlap across files; a scan number alone cannot
  identify a benchmark entry.
- The formatter uses the identifier convention of the producing model and the
  saved mapping. Scoring joins the resulting entry keys and retains reference
  order, regardless of prediction order.
- AlphaNovo native CSVs contain `(source_file, spec_idx)` and `beam_rank`.
  In-memory prediction temporarily uses dataset positions, then restores the
  stored identifiers before saving predictions.

<details>
<summary>Example: two labels for one acquisition spectrum</summary>

Assume all entries belong to the same dataset/species:

| Prepared entry | Acquisition identity | Reference label | MGF `TITLE` / `SCANS` | MGF block position |
| --- | --- | --- | --- | --- |
| `first.hdf`, `"0"` | `first.raw`, `"0007"` | `PEPTIDE` | `0` | `1` |
| `first.hdf`, `"1"` | `first.raw`, `"0007"` | `ACDE` | `1` | `2` |
| `second.hdf`, `"0"` | `second.raw`, `"0007"` | `PEPTIDE` | `0` | `1` |

- This is **three PSM entries from two acquisition spectra**.
- The two labels for `first.raw`/`0007` each receive a prediction and a score.
- `second.hdf` can reuse entry `0` because `input_file` is part of the key.
- `SCANS=0` in the prepared MGF describes an entry. The original acquisition ID
  remains in `references.parquet` and `input_mapping.parquet`.

</details>

<details>
<summary>How source MGF identifiers are imported</summary>

- The MGF importer stores `source_file` from `SOURCE_FILE` or the input filename.
- Its integer `spec_idx` comes from `SCANS`, then `TITLE`, then the zero-based
  block position. It parses numeric scans or `Index=…` titles, using the block
  position for opaque identifiers. The mzML importer similarly extracts numeric
  scans into `spec_idx`.
- Benchmark preparation reads original MGF identities or acquisition maps
  separately. HDF inputs without acquisition metadata use their stored `spec_idx`.
- Shared preparation subsequently assigns fresh entry IDs. Recovering a RAW
  scan requires the acquisition metadata or source map.
- Exact content comparison belongs in shared benchmark preparation; its proposed
  duplicate rule is [pending user review](../experiments/benchmark/preparation.md).

Code: [`MGFParser`](../alphanovo/utils/converters/mgf_to_speclib.py),
[`spectrum_identity.py`](../experiments/benchmark/spectrum_identity.py), and
[`prepare.py`](../experiments/benchmark/prepare.py).

</details>

## Compatibility and prediction formatting

| Difference between models | Shared handling |
| --- | --- |
| HDF/MGF input requirements and native output IDs | Equivalent prepared inputs plus an explicit mapping back to benchmark entry keys |
| Native token alphabets and modification spellings | Private adapters decode with the producing model's vocabulary and preserve its exact residue masses |
| Multiple beams or candidates | The adapter selects the configured candidate; scoring accepts at most one prediction per model and entry |
| Different confidence scores | Preserve native confidence for ranking that model's predictions; raw accuracy does not depend on a confidence cutoff |
| Supported benchmark datasets | Configure the comparison explicitly using canonical model names and the [model registry](../experiments/benchmark/config/models.yaml) |

**Standardized prediction table:** CSV, Parquet, or a Parquet shard directory.

| Field | Required content |
| --- | --- |
| `dataset`, `species`, `input_file`, `input_entry_id` | The four nonempty string entry keys from preparation |
| `pred_masses` | One numeric mass per emitted residue; `[]` for abstention; `null` for an unresolved emitted residue. CSV stores the list as a JSON array. |
| `score` | Optional native confidence; missing confidence is distinct from a low score |
| `emitted` | Optional flag; when supplied, it must agree with whether `pred_masses` is nonempty |

- **AlphaNovo uses the same contract.** Its adapter selects the configured beam
  and obtains exact masses from native token IDs and the saved checkpoint
  vocabulary.
- **Known masses outside AlphaNovo's vocabulary can be scored.** Predictions
  do not need to be re-encoded into AlphaNovo tokens.
- **References are independent inputs.** A target column in a prediction file
  cannot replace the configured reference labels or reduce the population.
- **Model identities come from configuration keys.** Use canonical names such as
  `AlphaNovo`, `InstaNovo+`, and `RNoVA` for consistent display names and colours;
  native filenames can retain their original names.
- **Model settings remain explicit.** A common format and metric do not imply
  identical decoder settings, vocabulary coverage, or checkpoint training data.

Pointers: private [prediction formatting](https://github.com/BorgwardtLab/alphanovo_baselines/blob/fix/hla-acquisition/integration/experiments/benchmark/FORMATTING.md);
public [`evaluation.py`](../experiments/benchmark/evaluation.py),
`read_table`, `load_references`, and `align_predictions`.

## Metrics and uncertainty

**Every model uses the same residue-mass matching implementation:**
[`mass_metrics.py`](../alphanovo/utils/mass_metrics.py).
AlphaNovo's model metrics also call this core after converting tokens to masses.

| Metric | Numerator | Denominator |
| --- | --- | --- |
| Peptide recall | Correctly predicted reference PSMs | All retained reference PSMs |
| Peptide precision | Correctly predicted reference PSMs | Emitted peptide predictions, counted once per retained PSM |
| Amino-acid recall | Matched residues | All reference residues |
| Amino-acid precision | Matched residues | All emitted residues, including unresolved ones |

- **Residue match:** cumulative mass difference is below **0.5 Da**, and the
  aligned residue mass difference is below **0.1 Da**.
- **Peptide match:** both sequences have equal nonzero residue counts, and all
  residues match. Terminal mass shifts fold into the adjacent residue.
- **Interpretation:** these are mass-agreement metrics. I/L are mass-equivalent;
  exact modification chemistry and experimental site localization need separate
  evidence.

| Input or output condition | Scoring behavior |
| --- | --- |
| A reference entry has no prediction, or `pred_masses=[]` | Retain it as a recall miss; it contributes no emitted peptide or residues to precision denominators |
| A prediction contains an unresolved residue | Retain its `null`/NaN mass and count the emission; a resolved prefix can receive amino-acid credit before cumulative masses become unresolved |
| A prediction has no usable confidence | Retain accuracy results; save curve availability explicitly rather than treating missing confidence as a low score |
| Duplicate predictions or entries outside the declared reference population | Stop alignment |
| Missing configured prediction file | Fail input loading; an absent file is not an empty prediction table |
| Missing or chemically invalid reference labels | Stop scoring |

- Precision is `1` when nothing is emitted. Recall is `0` when a nonempty
  reference population has no matches; the shared metric returns NaN for an
  empty reference denominator.
- [`scoring.py`](../experiments/benchmark/scoring.py) saves per-PSM match counts
  and reduces those counts into rates. It does not average per-PSM precision.
- [`analysis.py`](../experiments/benchmark/analysis.py) runs scoring, uncertainty,
  and confidence-curve calculations for the configured models and populations.

<details>
<summary>Bootstrap units, pooled comparisons, and confidence curves</summary>

- **Primary estimates are PSM-weighted.** Paired backbone-cluster bootstrap
  draws apply the same multiplicities to every model in a comparison.
- **Clusters use the original reference backbone with I/L collapsed.** N/Q are
  retained before mass-equivalent canonicalization. Two labels on one physical
  spectrum can belong to different clusters.
- **Settings are explicit in `scoring.yaml`.** The documented configuration uses
  5,000 replicates, seed 42, and 95% percentile intervals.
- **Pooled groups combine PSM counts before calculating rates.** Macro summaries
  average the same declared species or strata for each model; they are separate
  endpoints.
- **Overlapping PTM strata share backbone draws.** One acquisition can appear in
  several strata, so summed stratum populations exceed the number of unique
  spectra when strata overlap.
- **Confidence curves rank each model by native score.** Their intervals use
  the species-stratified entry bootstrap, conditional on the prepared entries.
  Saved products include settings, availability, and reference denominators.
- **Unavailable or degenerate intervals retain their reason.** Percentile bounds
  are not clipped to contain the point estimate.

Methods: [evaluation methods](../experiments/benchmark/methodology.md).
Code: [`bootstrap_metrics.py`](../experiments/benchmark/bootstrap_metrics.py),
[`ptm_holdout_bootstrap.py`](../experiments/benchmark/ptm_holdout_bootstrap.py), and
[`curve_products.py`](../experiments/benchmark/curve_products.py).

</details>

## Files and reruns

| Artifact | Contents | Next consumer |
| --- | --- | --- |
| Prepared `.hdf` / `.mgf` pairs | Selected labeled PSMs, peaks, precursor metadata, and entry IDs | Native model inference |
| `references.parquet` | Entry keys, complete peptide labels, acquisition identity, and available cohort annotations | Shared scoring; HLA analyses |
| `input_mapping.parquet` | HDF/MGF paths and native aliases for every prepared entry | Native runners and prediction formatters |
| `references.yaml`, `summary.json` | Reference cohort declarations; retained PSM and unique acquisition-spectrum counts | Scoring configuration and preparation review |
| Native model outputs | Predictions in the producing model's format | That model's private formatter |
| Standardized prediction tables, `scoring.yaml` | Entry keys, residue masses, confidence; configured references, model paths, and analysis settings | Shared analysis |
| `master_table.csv` / `.parquet`, `psm/` | Aggregate accuracy and per-PSM match counts | Reports, uncertainty calculations, and downstream analyses |
| `bootstrap/`, `curves/`, optional `regime_curves/`, PTM `metrics/` | Saved uncertainty, confidence curves, and their metadata | Figure rendering |
| HLA `psm/<model>.parquet`, `metrics.csv`, and `deleaked/` | Saved full/held-out mass-match counts with sample and allele metadata | HLA accuracy and recovery panels |
| PDF and PNG figures | Editable vector figures and raster previews | Manuscript assembly and review |

- **Resolve paths from the configuration:** preparation/scoring YAML paths are
  relative to the YAML; HLA and Nine Species figure paths are relative to their
  JSON. Acquisition-manifest paths resolve beside the manifest as documented in
  [preparation](../experiments/benchmark/preparation.md).
- **Use fresh output roots:** shared preparation and analysis reject an existing
  destination. Preparation writes in a temporary sibling directory, then
  renames it into place when complete. Analysis writes `analysis.log` under its
  output root and also logs to standard output.
- **Keep mapped files at their configured locations:** `native_path` records
  absolute prepared-file paths. Moving inputs requires updating the configured
  paths and mapping used by runners and formatters.
- **Preserve sources and completed campaigns:** raw data, prepared inputs,
  checkpoints, native predictions, and results are local artifacts. Generated
  outputs normally belong under ignored directories such as `outputs/`.
- **Validate scientific contracts:** entry identity, labels, acquisition fields,
  and populations. The workflow trusts explicitly configured artifact paths.

| What changed? | What needs to run again? |
| --- | --- |
| Figure layout or styling | Render from saved analysis products |
| Bootstrap or confidence-curve settings | Recalculate analysis in a fresh output root, then render |
| Prediction formatting | Re-export standardized predictions, rescore, recalculate uncertainty, and render |
| Reference labels or cohort selection | Regenerate complete prepared files and references; reconcile predictions with the new entry mapping, then repeat analysis and rendering |
| Peaks, acquisition fields, checkpoint, or decoding settings | Regenerate affected inputs where needed, rerun affected model inference, format, analyze, and render |

Reuse native predictions only when their inference inputs and settings still
apply. Refresh figure-data caches explicitly when scientific inputs change at
the same paths. Regenerate complete inputs through the supported converters.

## Run the workflow

Run commands from the repository root after `uv sync --extra dev`. Replace the
example paths with the campaign's configured paths.

- **Prepare a common cohort:** [preparation configuration](../experiments/benchmark/preparation.md#curated-inputs).

  ```bash
  uv run python -m experiments.benchmark.prepare /path/to/prepare.yaml
  ```

- **Run models independently and format their predictions:** AlphaNovo uses
  [native inference](../experiments/benchmark/README.md#alphanovo-inference) with
  [`run_alphanovo.yaml`](../experiments/benchmark/run_alphanovo.yaml). External
  models and prediction formatters use the
  [private execution workflow](https://github.com/BorgwardtLab/alphanovo_baselines/blob/fix/hla-acquisition/integration/experiments/benchmark/README.md).
- **Score the configured models:** [scoring configuration](../experiments/benchmark/README.md#model-inputs).

  ```bash
  uv run python -m experiments.benchmark.score /path/to/scoring.yaml
  ```

- **Render saved results:** [Species/HLA, PTM, and Nine Species commands](../experiments/benchmark/README.md#figures).

<details>
<summary>Additional commands: Arrow, acquisition reconstruction, Nine Species, and one-species scoring</summary>

- **Restore an Arrow source split to HDF:**

  ```bash
  uv run python scripts/preprocessing/convert_hdf_arrow.py arrow-to-hdf \
    --input /path/to/arrow --output outputs/curated.hdf
  ```

- **Rebuild acquisition metadata:**

  ```bash
  uv run python -m experiments.benchmark.rebuild_inputs /path/to/rebuild.yaml \
    --output-dir outputs/rebuilt
  ```

- **Prepare Nine Species:**

  ```bash
  uv run python -m experiments.benchmark.prepare_nine_species /path/to/nine_species.yaml
  ```

- **Score one species from the configured comparison:**

  ```bash
  uv run python -m experiments.benchmark.score /path/to/scoring.yaml \
    --dataset nine_species --species mus_musculus
  ```

</details>

## Benchmark variants

| Comparison | Additional preparation or analysis |
| --- | --- |
| Species | Shared training exclusions; explicitly configured pooled groups such as the non-tryptic comparison |
| Nine Species | Curated acquisition source map; full and strict cohorts; [`nine_species.json`](../experiments/benchmark/config/nine_species.json) selects saved analysis products |
| PTM holdout | [`build_ptm_holdout.py`](../experiments/benchmark/build_ptm_holdout.py) constructs the configured strata; overlapping strata share bootstrap draws |
| HLA | Full and held-out labeled references, sample/allele metadata, separate inference-population membership, and prepared binding annotations; [`hla.json`](../experiments/benchmark/config/hla.json) selects inputs for length, motif, and recovery analyses |

- HLA discovery inputs are separate from labeled accuracy cohorts. Motif and
  search-recovery comparisons describe their explicitly conditioned populations.
- [Campaign products and figure configuration](../experiments/benchmark/README.md#figures)
  identify the selected acquisition campaign. Existing campaign artifacts remain
  in their configured locations; refreshed analyses use fresh output roots.
- Original checkpoint training and initialization histories remain incomplete,
  limiting claims about historical training exposure.
