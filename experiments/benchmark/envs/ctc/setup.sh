#!/usr/bin/env bash
# Build/setup for the `ctc` env (pi-PrimeNovo + RefineNovo share this env).
#
# Run AFTER `pixi install --manifest-path <envs>/pixi.toml -e ctc`. This does the
# from-source work that pixi cannot express declaratively:
#   1. clone pi-PrimeNovo (run via `python -m PrimeNovo.PrimeNovo`; it has no setup.py/pyproject,
#      so it is NOT pip-installable and must live on disk and be run from its repo root)
#   2. install the upstream pinned stack from requirements.txt into the pixi env (pip reproduces
#      upstream's exact, tested resolution)
#   3. compile ctcdecode (the CTC beam-search decoder) from the WayenVan fork (recursive submodules)
#   4. fetch model_massive.ckpt into $1
#
# Usage: bash setup.sh <checkpoint_dest_dir>
set -euo pipefail

ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:?usage: setup.sh <checkpoint_dest_dir>}"
mkdir -p "$DEST"

PIXI_RUN=(pixi run --manifest-path "$ENV_DIR/../pixi.toml" -e ctc)

# 1. pi-PrimeNovo source. Path must match the run_cmd ($PIXI_PROJECT_ROOT/pi-PrimeNovo).
REPO="$ENV_DIR/pi-PrimeNovo"
if [[ ! -d "$REPO/.git" ]]; then
  git clone --depth 1 https://github.com/PHOENIXcenter/pi-PrimeNovo.git "$REPO"
fi

# 1b. Use the authors' recommended CTC beam width. The shipped config.yaml ships
#     `n_beams: 5 # No beam search`, but the upstream README "Model Settings" says
#     "We recommend a value of 40". Patch the cloned (gitignored) config so the
#     benchmark runs PiPrimeNovo at its recommended setting, not the bundled default.
sed -i -E 's/^n_beams: .*/n_beams: 40  # benchmark: paper-recommended CTC beam width (README Model Settings)/' \
  "$REPO/PrimeNovo/config.yaml"

# 2. Upstream pinned stack (casanovo==3.2.0, depthcharge-ms==0.1.0, pytorch-lightning==1.8.6, ...).
"${PIXI_RUN[@]}" pip install -r "$REPO/requirements.txt"

# 3. ctcdecode: compiled C++ CTC decoder. WayenVan fork per upstream README; its exact
#    commit and recursively pinned submodules make the decoder source reproducible.
#    --no-build-isolation is REQUIRED: ctcdecode has no pyproject build-system and its setup.py
#    imports torch at module top, so an isolated PEP517 build cannot see the torch installed above.
CTC_REPO_URL="https://github.com/WayenVan/ctcdecode.git"
CTCDECODE_COMMIT="121bda68d33e4b19bee8668feadc4427a198facf"
CTC="$ENV_DIR/ctcdecode"
if [[ ! -e "$CTC" ]]; then
  echo "cloning $CTC_REPO_URL at pinned commit $CTCDECODE_COMMIT -> $CTC"
  git clone --no-checkout "$CTC_REPO_URL" "$CTC"
  git -C "$CTC" checkout --detach "$CTCDECODE_COMMIT"
else
  if ! source_root="$(git -C "$CTC" rev-parse --show-toplevel 2>/dev/null)" \
    || [[ "$(realpath "$source_root")" != "$(realpath "$CTC")" ]] \
    || ! actual_commit="$(git -C "$CTC" rev-parse HEAD 2>/dev/null)"; then
    echo "FATAL: existing ctcdecode source at $CTC is not a self-contained verifiable git checkout" >&2
    exit 1
  fi
  if [[ "$actual_commit" != "$CTCDECODE_COMMIT" ]]; then
    echo "FATAL: $CTC is at $actual_commit, expected pinned $CTCDECODE_COMMIT" >&2
    echo "Remove or relocate the source tree before rebuilding it." >&2
    exit 1
  fi
  echo "ctcdecode source already present at pinned commit $CTCDECODE_COMMIT"
fi
git -C "$CTC" submodule update --init --recursive
( cd "$CTC" && "${PIXI_RUN[@]}" pip install . --no-build-isolation )

# 4. Checkpoint: prefer an existing local copy, else gdown from Google Drive.
#    NOTE: large Drive files can hit the virus-scan interstitial and need a MANUAL browser click.
#    If gdown fails, download model_massive.ckpt by hand (file id 12IZgeGP3ae3KksI5_82yuSTbk_M9sKNY):
#      https://drive.google.com/file/d/12IZgeGP3ae3KksI5_82yuSTbk_M9sKNY/view
CKPT="$DEST/model_massive.ckpt"
LOCAL_CKPT="/fs/pool/pool-mann-borgwardt/alphanovo/models/piprimenovo/model_massive.ckpt"
if [[ -f "$CKPT" ]]; then
  echo "checkpoint already present: $CKPT"
elif [[ -f "$LOCAL_CKPT" ]]; then
  cp "$LOCAL_CKPT" "$CKPT"
else
  # Pass the bare Drive file id (the env's gdown 6.1.0 CLI does not accept --fuzzy).
  "${PIXI_RUN[@]}" gdown "12IZgeGP3ae3KksI5_82yuSTbk_M9sKNY" -O "$CKPT"
fi

echo "PiPrimeNovo ready. checkpoint at: $CKPT"

# 5. RefineNovo shares this env. BEAM-Labs/denovo is a MONOREPO; RefineNovo lives at
#    denovo/RefineNovo/ and the importable package is nested one level deeper at
#    denovo/RefineNovo/RefineNovo/. Its run_cmd (`python -m RefineNovo.RefineNovo`) must run
#    from denovo/RefineNovo (the dir that CONTAINS the RefineNovo/ package), per its README
#    ("perform under the main directory RefineNovo; do NOT cd RefineNovo"). So models.yaml's
#    RefineNovo run_cmd needs `cd "$PIXI_PROJECT_ROOT/denovo/RefineNovo"` prepended.
DENOVO_REPO_URL="https://github.com/BEAM-Labs/denovo.git"
DENOVO_COMMIT="aa663be52b01005612ad90869c2b7aca013eb6fb"
DENOVO="$ENV_DIR/denovo"
if [[ ! -e "$DENOVO" ]]; then
  echo "cloning $DENOVO_REPO_URL at pinned commit $DENOVO_COMMIT -> $DENOVO"
  git clone --no-checkout "$DENOVO_REPO_URL" "$DENOVO"
  git -C "$DENOVO" checkout --detach "$DENOVO_COMMIT"
else
  if ! source_root="$(git -C "$DENOVO" rev-parse --show-toplevel 2>/dev/null)" \
    || [[ "$(realpath "$source_root")" != "$(realpath "$DENOVO")" ]] \
    || ! actual_commit="$(git -C "$DENOVO" rev-parse HEAD 2>/dev/null)"; then
    echo "FATAL: existing BEAM-Labs/denovo source at $DENOVO is not a self-contained verifiable git checkout" >&2
    exit 1
  fi
  if [[ "$actual_commit" != "$DENOVO_COMMIT" ]]; then
    echo "FATAL: $DENOVO is at $actual_commit, expected pinned $DENOVO_COMMIT" >&2
    echo "Remove or relocate the source tree before rebuilding it." >&2
    exit 1
  fi
  echo "BEAM-Labs/denovo source already present at pinned commit $DENOVO_COMMIT"
fi
REFINE="$DENOVO/RefineNovo"

# 5b. Same paper-recommended CTC beam width as PiPrimeNovo (README "Model Settings": 40).
#     Keep PMC_enable/mass_control_tol as shipped (True / 0.1 Da).
sed -i -E 's/^n_beams: .*/n_beams: 40  # benchmark: paper-recommended CTC beam width (README Model Settings)/' \
  "$REFINE/RefineNovo/config.yaml"

# 5c. RefineNovo's requirements.txt is byte-identical to pi-PrimeNovo's (installed in step 2),
#     but model.py imports `torch_imputer` at module top (CTC-curriculum alignment). That
#     package is the bundled imputer-pytorch (NOT in requirements.txt); install it editable.
#     setup.py is pure-python (find_packages); the C++/CUDA op is JIT-compiled by
#     torch.utils.cpp_extension.load at RUNTIME on a GPU node (needs nvcc/CUDA there), so
#     nothing compiles at install time. --no-build-isolation reuses the env's pinned setuptools.
( cd "$REFINE/imputer-pytorch" && "${PIXI_RUN[@]}" pip install -e . --no-build-isolation )

# 5c-i. RefineNovo ships its OWN CTC-customized components package at RefineNovo/components/
#     (a fork of depthcharge.components whose PeptideDecoder adds `max_pep_len`, `get_blank_idx`,
#     `get_pad_idx`, `get_mask_idx`; this is the architecture the refineNovo_massivekb checkpoint
#     was trained with). But denovo/model.py:25 imports PeptideDecoder from the STOCK
#     `depthcharge.components` (depthcharge-ms==0.1.0, whose PeptideDecoder lacks `max_pep_len`),
#     so `Spec2Pep().load_from_checkpoint` dies with
#     `TypeError: PeptideDecoder.__init__() got an unexpected keyword argument 'max_pep_len'`.
#     pi-PrimeNovo (which shares this env and the same vendored components) imports from `..components`
#     and works. Repoint RefineNovo's import to its own vendored package to match — no env/dependency
#     change, so PiPrimeNovo's stack is untouched.
sed -i -E 's/^from depthcharge\.components import /from ..components import /' \
  "$REFINE/RefineNovo/denovo/model.py"

# 5c-ii. RefineNovo's model.py imports two pure-python packages at module top that upstream
#     forgot to list in requirements.txt: captum (IntegratedGradients) and lion-pytorch (Lion
#     optimizer). Both are torch-2.1-compatible at these pins and pull no numpy/torch upgrades
#     (verified: captum 0.7.0 keeps numpy==1.23.5 / torch==2.1.0). Without them `python -m
#     RefineNovo.RefineNovo` dies at import with `ModuleNotFoundError: No module named 'captum'`.
"${PIXI_RUN[@]}" pip install "captum==0.7.0" "lion-pytorch==0.1.2"

# 5c-iii. RefineNovo's model.py imports four modules that upstream BEAM-Labs/denovo references
#     but NEVER committed (all 404 on main): denovo/{ctc_customized_mass_control,ctc_mass_control,
#     customized_ctc}.py and the package-level data/ms_io.py. The symbols they provide are dead in
#     denovo inference: CTCMassControl and CTCScopeSearchCharLengthControlDecoder are constructed in
#     __init__ but never called (every call site is commented out); custom_ctc_loss is training-only
#     and shadowed by an __init__ param; ms_io.MztabWriter is only a type annotation (out_writer is
#     None in denovo mode). Denovo decoding uses CTCBeamSearchDecoder + mass_con.knapDecode (PMC),
#     which DO exist. Regenerate the missing modules so the top-level import resolves: no-op stubs
#     whose methods raise if ever called (fail loudly), and a faithful re-export of casanovo 3.2.0's
#     MztabWriter (RefineNovo is casanovo-derived and pins casanovo==3.2.0).
RDENOVO="$REFINE/RefineNovo/denovo"
RDATA="$REFINE/RefineNovo/data"
mkdir -p "$RDATA"
cat > "$RDENOVO/ctc_customized_mass_control.py" <<'PY'
"""Benchmark stub for a module upstream BEAM-Labs/denovo never committed.

``denovo/model.py`` imports ``CTCMassControl`` from here and constructs
``self.ctc_customized_mass_control`` in ``__init__``, but every call site is commented out:
denovo inference decodes with ``CTCBeamSearchDecoder`` + ``mass_con.knapDecode`` (PMC).
Upstream ``main`` is missing this file (raw URL returns 404). This no-op stub lets the model
construct; any real use raises so a re-enabled call site fails loudly instead of mis-decoding.
"""


class CTCMassControl:
    def __init__(self, *args, **kwargs):
        pass

    def decode(self, *args, **kwargs):
        raise NotImplementedError(
            "CTCMassControl is a benchmark stub; upstream BEAM-Labs/denovo never shipped "
            "ctc_customized_mass_control.py. RefineNovo denovo inference uses "
            "CTCBeamSearchDecoder + mass_con.knapDecode instead."
        )
PY
cat > "$RDENOVO/ctc_mass_control.py" <<'PY'
"""Benchmark stub for a module upstream BEAM-Labs/denovo never committed.

``denovo/model.py`` imports ``CTCScopeSearchCharLengthControlDecoder`` from here and constructs
``self.ctc_length_control_decoder`` in ``__init__``, but the attribute is never used elsewhere;
denovo inference decodes with ``CTCBeamSearchDecoder`` + ``mass_con.knapDecode`` (PMC). Upstream
``main`` is missing this file (raw URL returns 404). This no-op stub lets the model construct;
any real use raises so a re-enabled call site fails loudly instead of mis-decoding.
"""


class CTCScopeSearchCharLengthControlDecoder:
    def __init__(self, *args, **kwargs):
        pass

    def decode(self, *args, **kwargs):
        raise NotImplementedError(
            "CTCScopeSearchCharLengthControlDecoder is a benchmark stub; upstream "
            "BEAM-Labs/denovo never shipped ctc_mass_control.py. RefineNovo denovo "
            "inference uses CTCBeamSearchDecoder + mass_con.knapDecode instead."
        )
PY
cat > "$RDENOVO/customized_ctc.py" <<'PY'
"""Benchmark stub for a module upstream BEAM-Labs/denovo never committed.

``denovo/model.py`` imports ``ctc_loss`` from here (aliased ``custom_ctc_loss``), referenced only
in commented-out training loss code; the ``__init__`` ``custom_ctc_loss`` parameter shadows it
elsewhere. Upstream ``main`` is missing this file (raw URL returns 404). This stub satisfies the
import; calling it raises (training-only custom CTC loss, never used in denovo inference).
"""


def ctc_loss(*args, **kwargs):
    raise NotImplementedError(
        "customized_ctc.ctc_loss is a benchmark stub; upstream BEAM-Labs/denovo never shipped "
        "customized_ctc.py. It is a training-only custom CTC loss, not used in denovo inference."
    )
PY
cat > "$RDATA/__init__.py" <<'PY'
"""Benchmark shim package for ``RefineNovo.data`` (upstream never committed it).

Upstream references ``RefineNovo.data.ms_io`` from ``denovo/model.py`` but ``main`` ships no
``data/`` package (raw URL returns 404). See ``ms_io`` for details.
"""
PY
cat > "$RDATA/ms_io.py" <<'PY'
"""Benchmark shim for ``RefineNovo.data.ms_io`` (upstream never committed it).

``denovo/model.py`` uses ``ms_io.MztabWriter`` only as a type annotation; in denovo mode
``out_writer`` is ``None`` and every live use is commented out. RefineNovo is casanovo-derived
and pins ``casanovo==3.2.0``, so re-export casanovo's authentic mzTab writer. Upstream ``main``
ships no ``data/ms_io.py`` (raw URL returns 404), so without this shim the model import fails.
"""

from casanovo.data.ms_io import MztabWriter  # noqa: F401
PY

# 5c-iv. RefineNovo's denovo forward() (model.py) derives an isotope correction from
#     `mass_cal(true_peps[i])`. In `--mode=denovo`, `true_peps[i]` is the spectrum TITLE,
#     not a peptide label. Make the correction a no-op from the measured precursor mass,
#     unconditionally: no title parsing and no ground-truth-derived correction.
#
#     The same pinned source calls mass_con.knapDecode without its required tolerance argument.
#     Keep the intended PMC path and the benchmark's 0.1 Da tolerance by patching both call sites.
#     This also recognizes and replaces the previous try/except setup patch on an existing pinned
#     checkout, so rerunning setup produces the same direct, label-free code as a fresh checkout.
python - "$REFINE/RefineNovo/denovo/model.py" <<'PY'
import sys

path = sys.argv[1]
src = open(path).read()
changed = False

original_mass = "                    cal_mass, seq= mass_cal(true_peps[i])\n"
legacy_guard = (
    "                    try:\n"
    "                        cal_mass, seq= mass_cal(true_peps[i])\n"
    "                    except Exception:\n"
    "                        cal_mass = mass_true  # denovo: title not a peptide; skip GT isotope correction\n"
)
label_free_mass = "                    cal_mass = mass_true\n"

if legacy_guard in src:
    src = src.replace(legacy_guard, label_free_mass, 1)
    changed = True
elif original_mass in src:
    src = src.replace(original_mass, label_free_mass, 1)
    changed = True
elif label_free_mass not in src:
    raise SystemExit(
        "5c-iv: could not find the pinned RefineNovo precursor-mass correction in model.py; "
        "re-verify the unconditional label-free patch."
    )

if "mass_cal(true_peps[i])" in src:
    raise SystemExit("5c-iv: RefineNovo model.py still derives precursor mass from denovo titles")

original_knap = "mass_con.knapDecode(logits, mass)"
pinned_knap = "mass_con.knapDecode(logits, mass, 0.1)"
if original_knap in src:
    src = src.replace(original_knap, pinned_knap)
    changed = True
if original_knap in src or src.count(pinned_knap) != 2:
    raise SystemExit(
        "5c-iv: expected exactly two RefineNovo knapDecode calls with the pinned 0.1 Da tolerance"
    )

if changed:
    open(path, "w").write(src)
    print("5c-iv: patched RefineNovo model.py for label-free denovo PMC at 0.1 Da")
else:
    print("5c-iv: RefineNovo model.py already has the label-free denovo PMC patch")
PY

# 5d. RefineNovo checkpoint (separate from PiPrimeNovo's). Google Drive file id
#     1NtEIdrm1lccZRWOeO20-2c3Ekop-BhCJ (RefineNovo README "Download Required Files":
#     https://drive.google.com/file/d/1NtEIdrm1lccZRWOeO20-2c3Ekop-BhCJ/view). Large Drive
#     files can hit the virus-scan interstitial and need a MANUAL browser click; if gdown
#     fails, download by hand from that URL into $DEST/refineNovo_massivekb.ckpt.
REFINE_CKPT="$DEST/refineNovo_massivekb.ckpt"
REFINE_CKPT_SIZE=387545278
REFINE_CKPT_SHA256="d695d72900d757247343223b630e1d6fe50121f6e80778cd517658e11b16c297"

verify_refinenovo_checkpoint() {
  local checkpoint="$1"
  local actual_size actual_sha256

  if [[ ! -f "$checkpoint" ]]; then
    echo "FATAL: RefineNovo checkpoint is missing: $checkpoint" >&2
    return 1
  fi

  actual_size="$(stat -c '%s' "$checkpoint")"
  if [[ "$actual_size" != "$REFINE_CKPT_SIZE" ]]; then
    echo "FATAL: RefineNovo checkpoint size mismatch for $checkpoint: got $actual_size, expected $REFINE_CKPT_SIZE" >&2
    return 1
  fi

  actual_sha256="$(sha256sum "$checkpoint")"
  actual_sha256="${actual_sha256%% *}"
  if [[ "$actual_sha256" != "$REFINE_CKPT_SHA256" ]]; then
    echo "FATAL: RefineNovo checkpoint SHA-256 mismatch for $checkpoint: got $actual_sha256, expected $REFINE_CKPT_SHA256" >&2
    return 1
  fi
}

if [[ -f "$REFINE_CKPT" ]]; then
  echo "RefineNovo checkpoint already present: $REFINE_CKPT"
else
  # Pass the bare Drive file id (the env's gdown 6.1.0 CLI does not accept --fuzzy).
  if ! "${PIXI_RUN[@]}" gdown "1NtEIdrm1lccZRWOeO20-2c3Ekop-BhCJ" -O "$REFINE_CKPT"; then
    echo "FATAL: RefineNovo checkpoint fetch failed; download the pinned file from the URL above." >&2
    exit 1
  fi
fi
verify_refinenovo_checkpoint "$REFINE_CKPT"
echo "verified RefineNovo checkpoint size and SHA-256: $REFINE_CKPT"

# 5e. RefineNovo's run_cmd cds into denovo/RefineNovo and references the checkpoint by the bare
#     name `refineNovo_massivekb.ckpt` (models.yaml convention for tier-2/3 models). Symlink the
#     canonical checkpoint into that working dir so the bare name resolves after the cd.
ln -sf "$REFINE_CKPT" "$REFINE/refineNovo_massivekb.ckpt"

echo "ctc env setup complete. PiPrimeNovo ckpt: $CKPT ; RefineNovo ckpt: $REFINE_CKPT"
