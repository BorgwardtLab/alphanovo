#!/usr/bin/env bash
# Clone + patch ContraNovo source and fetch its checkpoint.
#
# ContraNovo (https://github.com/BEAM-Labs/ContraNovo) is NOT pip-installable
# (no setup.py / pyproject) and ships a BROKEN denovo path: ContraNovo.py hardcodes
# `writer = None` and then calls `writer.save()`, and there is no writer module in
# the repo, so the model cannot emit a predictions CSV unmodified. This script
# clones the repo in-place next to the pixi env and injects a minimal CSV writer
# (one row per spectrum, `prediction` column, ordered by spectrum index) so that
# `--mode=denovo --output=<species>.csv` produces a file the benchmark can score.
#
# Usage: setup.sh [DEST_DIR]
#   DEST_DIR: where the checkpoint is downloaded (default: <env>/src).
#             The source tree is always cloned to <env>/src so the run_cmd
#             (`cd .../src && python -m ContraNovo.ContraNovo ... --model=ContraNovo.ckpt`)
#             resolves the package and the relative checkpoint.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
DEST_DIR="${1:-${SRC_DIR}}"
REPO_URL="https://github.com/BEAM-Labs/ContraNovo.git"

# ContraNovo.ckpt on Google Drive (from upstream README). Upstream publishes
# neither an exact byte count nor a cryptographic digest for this file.
# NOTE: this is a large Drive file behind the virus-scan interstitial. gdown 6.x
# handles the confirm token automatically (see GDOWN below), but Drive quota/scan
# limits can still force a MANUAL download. If gdown fails, open the link below in
# a browser, download ContraNovo.ckpt, and place it at
# "${DEST_DIR}/ContraNovo.ckpt.partial" before rerunning this setup.
CKPT_FILE_ID="1knNUqSwPf98j388Ds2E6bG8tAXx8voWR"
CKPT_URL="https://drive.google.com/uc?id=${CKPT_FILE_ID}"
# Optional tiny annotated test spectra (bacillus.10k.mgf) for a real smoke run.
TEST_MGF_FILE_ID="1HqfCETZLV9ZB-byU0pqNNRXbaPbTAceT"

# gdown is pinned to 6.1.0 via uvx. The bare `uvx gdown --fuzzy` in the original
# build resolved to gdown 6.x, which removed the `--fuzzy` flag (fuzzy URL parsing
# became the default), so it died with "unrecognized arguments: --fuzzy". Worse,
# the older gdown 4.7.1 cannot actually fetch this checkpoint: Google's current
# large-file confirm/virus-scan flow (the `&confirm=t&uuid=...` redirect) is only
# handled correctly by gdown >=5. gdown 6.1.0 downloads the 275 MB ckpt cleanly,
# and the `uc?id=` URLs below do not need `--fuzzy`. (This is independent of the
# env's own gdown==4.7.1 pypi pin, which mirrors the upstream environment.yml.)
GDOWN=(uvx --from "gdown==6.1.0" gdown)

mkdir -p "${DEST_DIR}"

if [[ ! -d "${SRC_DIR}/.git" ]]; then
  git clone --depth 1 "${REPO_URL}" "${SRC_DIR}"
else
  echo "Source already present at ${SRC_DIR}, skipping clone."
fi

# Inject a minimal CSV writer module.
cat > "${SRC_DIR}/ContraNovo/contranovo_csv_writer.py" <<'PYEOF'
"""Minimal CSV prediction writer injected for the benchmark suite.

Upstream ContraNovo has no working output writer. on_predict_epoch_end appends
PSM tuples (peptide, spectrum_id, peptide_score, charge, precursor_mz, calc_mz,
aa_scores) to ``out_writer.psms`` and the CLI then calls ``out_writer.save()``.

Rows are emitted in insertion order, which IS the input MGF file order: the
predict path builds a single-process, single-GPU DataLoader with a
SequentialSampler (sampler=None, shuffle unset) over a map-style LMDB dataset
whose integer keys are the MGF file positions (parser append order), and
Lightning appends predictions in dataloader -> batch -> row order with no
cross-rank gather. The benchmark scorer pairs predictions to ground truth
positionally, so this order is what it requires.

Do NOT sort by ``spectrum_id``. For denovo the spectrum_id is the raw MGF TITLE,
which carries a non-monotonic ``scan=N`` (nine-species cells) or an ``Index=N``
(five-species cells). ``scan=N`` is not the file position, so sorting by it
reorders rows away from MGF order (e.g. H.-sapiens.mgf scans 12386, 17653,
10562, ... would be re-sorted ascending). Colliding/duplicate scans across cells
make the key non-unique on top of that. Insertion order sidesteps all of it.
"""
import csv


class CsvPredictionWriter:
    def __init__(self, path):
        self.path = path
        self.psms = []

    def save(self):
        with open(self.path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["spectrum_id", "prediction", "score", "charge", "precursor_mz", "calc_mz", "aa_scores"]
            )
            for peptide, spectrum_id, score, charge, prec_mz, calc_mz, aa_scores in self.psms:
                writer.writerow([spectrum_id, peptide, score, charge, prec_mz, calc_mz, aa_scores])
PYEOF

# Patch the broken denovo branch in ContraNovo.py to use the injected writer.
python - "${SRC_DIR}/ContraNovo/ContraNovo.py" <<'PYEOF'
import sys

path = sys.argv[1]
with open(path) as handle:
    text = handle.read()

# Idempotent: the build harness skips the clone when src/ already exists, so
# setup.sh may run against an already-patched tree. Bail out cleanly if so.
if "from .contranovo_csv_writer import CsvPredictionWriter" in text:
    print("ContraNovo.py already patched; skipping.")
    raise SystemExit(0)

needle = (
    "        writer = None\n"
    "        # writer.set_metadata(\n"
    "        #     config, peak_path=peak_path, model=model, config_filename=config_fn\n"
    "        # )\n"
    "        model_runner.predict(peak_path, model, config, writer)\n"
    "        writer.save()"
)
replacement = (
    "        from .contranovo_csv_writer import CsvPredictionWriter\n"
    "        writer = CsvPredictionWriter(output + \".csv\")\n"
    "        model_runner.predict(peak_path, model, config, writer)\n"
    "        writer.save()"
)
if needle not in text:
    raise SystemExit(
        "Could not find the expected broken denovo block in ContraNovo.py; "
        "upstream layout changed and the patch must be revisited."
    )
with open(path, "w") as handle:
    handle.write(text.replace(needle, replacement, 1))
print("Patched ContraNovo.py denovo writer wiring.")
PYEOF

# Fetch the checkpoint (Google Drive). Without a trustworthy published size or
# digest, an existing final cannot be verified and is deliberately refreshed.
CKPT_PATH="${DEST_DIR}/ContraNovo.ckpt"
CKPT_PARTIAL="${CKPT_PATH}.partial"
if [[ -e "$CKPT_PARTIAL" && ( ! -f "$CKPT_PARTIAL" || -L "$CKPT_PARTIAL" ) ]]; then
  echo "FATAL: checkpoint partial is not a regular file: $CKPT_PARTIAL" >&2
  exit 1
fi
echo "WARNING: ContraNovo publishes no trustworthy checkpoint checksum or exact size; refreshing the checkpoint." >&2
echo "Downloading ContraNovo.ckpt via gdown into ${CKPT_PARTIAL}..."
"${GDOWN[@]}" --continue "${CKPT_URL}" -O "${CKPT_PARTIAL}" || {
  echo "gdown failed. Download manually from:" >&2
  echo "  https://drive.google.com/file/d/${CKPT_FILE_ID}/view" >&2
  echo "and place it at ${CKPT_PARTIAL}, then rerun setup." >&2
  exit 1
}
if [[ ! -s "$CKPT_PARTIAL" || -L "$CKPT_PARTIAL" ]]; then
  echo "FATAL: gdown did not produce a non-empty regular checkpoint at $CKPT_PARTIAL" >&2
  exit 1
fi
mv -f -- "$CKPT_PARTIAL" "$CKPT_PATH"

# Ensure the relative checkpoint name used by run_cmd resolves inside src/.
if [[ "${DEST_DIR}" != "${SRC_DIR}" ]]; then
  checkpoint_link="${SRC_DIR}/ContraNovo.ckpt"
  if [[ -L "$checkpoint_link" ]]; then
    ln -sfn "$CKPT_PATH" "$checkpoint_link"
  elif [[ -e "$checkpoint_link" ]]; then
    echo "FATAL: refusing to replace non-symlink checkpoint at $checkpoint_link" >&2
    exit 1
  else
    ln -s "$CKPT_PATH" "$checkpoint_link"
  fi
fi

# Optional: tiny annotated test spectra for a real end-to-end smoke run.
if [[ ! -s "${DEST_DIR}/bacillus.10k.mgf" ]]; then
  "${GDOWN[@]}" "https://drive.google.com/uc?id=${TEST_MGF_FILE_ID}" \
    -O "${DEST_DIR}/bacillus.10k.mgf" || echo "Optional test MGF download skipped." >&2
fi

echo "ContraNovo source patched at ${SRC_DIR}; checkpoint at ${DEST_DIR}/ContraNovo.ckpt"
