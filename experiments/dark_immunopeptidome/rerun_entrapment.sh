#!/usr/bin/env bash
set -euo pipefail
export MPNST_INPUTS=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/mpnst_dda_entrapment_20261105
export MPNST_OUTPUT=${1:?Pass a fresh absolute output directory under /fs/pool/pool-mann-projects/Lebedev/}
[[ "$MPNST_OUTPUT" == /fs/pool/pool-mann-projects/Lebedev/* ]]
source "$MPNST_INPUTS/environment.sh"
mkdir "$MPNST_OUTPUT"
# The existing library command recognizes appended sequences by "alphanovo" in their headers.
sed '/^>a|entrap_/s/entrap_/entrap_alphanovo_/g' "$MPNST_INPUTS/extended.fasta" > "$MPNST_OUTPUT/extended.fasta"
sbatch --wait --partition=p.hpcl93 --gres=gpu:l40s:1 --cpus-per-task=8 --mem=200G --time=04:00:00 --output="$MPNST_OUTPUT/library-%j.log" --wrap='uv run --no-project --python /fs/home/lebedev/.cache/uv/environments-v2/generate-speclib-92c3fcae19e0bc70/bin/python python -B /fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/scripts/dia_search/generate_speclib.py --fasta "$MPNST_OUTPUT/extended.fasta" --output-dir "$MPNST_OUTPUT" --output-format parquet --mode hla --hla-threshold 0.9 --min-len 8 --max-len 14 --charge-min 1 --charge-max 3 --ref-binders "$MPNST_INPUTS/reference_binders.parquet"'
uv --directory /fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo run --no-sync python scripts/dia_search.py --config-path "$MPNST_INPUTS" --config-name search_config "paths.output_dir=$MPNST_OUTPUT" "paths.speclib=$MPNST_OUTPUT/speclib.parquet" "paths.search_dir=$MPNST_OUTPUT/search_mpnst_dia_files_diann" "workflow.stages.search.launcher.submitit_folder=$MPNST_OUTPUT/logs/submitit/%j" workflow.stages.search.launcher.partition=p.hpcl92 workflow.stages.search.launcher.qos=null
sbatch --wait --kill-on-invalid-dep=yes --dependency="afterok:$(jq -r .job_ids.search "$MPNST_OUTPUT/dia_search_submission.json")" --partition=p.hpcl92 --cpus-per-task=2 --mem=16G --time=00:30:00 --output="$MPNST_OUTPUT/entrapment.out" --chdir=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/main-figures-20261029 <<'BATCH'
#!/usr/bin/env bash
uv run --no-project --python /fs/pool/pool-mann-projects/Lebedev/hla_classII_recovery/.venv-main/bin/python python -B - <<'PY'
from os import environ
import pandas as pd
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.estimators import estimate_panel
pairs = pd.read_csv(f"{environ['MPNST_INPUTS']}/shuffle_pairs.csv", usecols=["target", "shuffle"])
targets, controls = map(set, (pairs.target, pairs.shuffle))
hits = pd.read_parquet(f"{environ['MPNST_OUTPUT']}/search_mpnst_dia_files_diann/report.parquet", columns=["Stripped.Sequence", "PEP", "Q.Value"])
hits["peptide"] = hits["Stripped.Sequence"].map(normalize_peptide_sequence)
hits = hits.loc[hits.peptide.str.len().ge(9) & hits["Q.Value"].le(0.01)].assign(is_novel=lambda frame: frame.peptide.isin(targets), is_entrap=lambda frame: frame.peptide.isin(controls))
for label, accepted in (("pre_pep", hits), ("post_pep", hits.loc[hits.PEP.lt(0.01)])):
    print(label, estimate_panel(accepted, targets, controls, list(pairs.itertuples(index=False, name=None)), "PEP", higher_is_better=False))
PY
BATCH
