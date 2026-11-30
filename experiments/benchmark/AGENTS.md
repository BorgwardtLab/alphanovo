# Benchmark agent instructions

- Keep common preparation, scoring, uncertainty estimates, reports and figures here. Keep external-model source, preparation, launchers and prediction adapters in the private `BorgwardtLab/alphanovo_baselines` repository. Public scoring and rendering must not import private adapters.
- Prepared entries use `(dataset, species, input_file, input_entry_id)`; acquisition identities remain metadata. Select cohorts once during preparation and deduplicate exact PSMs there, retaining distinct labels for one spectrum as separate entries. Model runners consume those prepared inputs without selecting another cohort.
- Preserve complete reference labels through preparation, conversion and inference. Prediction ignores labels without stripping them from saved inputs. Reference chemistry and external-model predictions are independent of AlphaNovo's training alphabet.
- Trust explicitly configured source and artifact paths. Validate scientific data contracts; do not add file-authenticity inventories, source seals, hash-bound receipts or historical execution-proof gates.
- Regenerate complete benchmark inputs with supported converters rather than metadata-column backfills or parallel converters.
- Keep documentation focused on current workflows and the latest campaign results. Use Git history for superseded campaigns and implementations.
- Use "benchmark" for benchmark datasets and evaluations; avoid the vague term "cell".
- Keep every benchmark figure, table and product the manuscript needs in the shared suite `/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite`. A worktree's ignored `outputs/` holds scratch renders only and never the sole copy, and is no substitute for a suite copy. Remove nothing from the suite without the user's approval of each item.
- Shared benchmark recipes must accept the caller's repository paths and use their installed environment. Do not hard-code another user's home paths or account-specific SLURM QoS.
