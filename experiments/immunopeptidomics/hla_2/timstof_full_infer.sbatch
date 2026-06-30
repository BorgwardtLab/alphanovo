#!/bin/bash
# timsTOF A375 HLA-II: external de novo tools (Casanovo timsTOF model + InstaNovo(+) + Modanovo +
# pi-PrimeNovo) on the same 27 runs AlphaNovo used. One array task per run: convert HDF->MGF, then
# all four tools. RNovA excluded (asserts on high-charge precursors, as on A375).
#SBATCH -J tt_inf
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --nice=10000
#SBATCH -p p.hpcl91,p.hpcl93,p.hpcl94g
#SBATCH --array=0-26%8
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/timstof_bench/logs/ttinf_%A_%a.out
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
cd "$REPO"
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
W=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/timstof_bench
mapfile -t F < <(sed 's#.*/##; s/\.d$//' "$W/hlaII_d.txt")
stem=${F[$SLURM_ARRAY_TASK_ID]:-}; [ -z "$stem" ] && exit 0
hdf=$W/hdf/$stem.hdf; mgf=$W/mgf/$stem.mgf
mkdir -p $W/mgf $W/casanovo $W/instanovo $W/modanovo $W/primenovo $W/_pntmp/$stem $W/logs
CAS=/fs/pool/pool-hartout/.cache/casanovo/casanovo_timstof_v5-2-0.ckpt
MODCFG=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/modanovo_config.yaml
MODCKPT=/fs/pool/pool-hartout/tools/weights/modanovo/modanovo_model.ckpt
PNCKPT=/fs/pool/pool-hartout/tools/weights/model_massive.ckpt

[ -s "$mgf" ] || uv run python $SHARED/hdf_to_mgf.py "$hdf" "$mgf"
echo "[casanovo-timstof] $stem $(date +%T)"
[ -s $W/casanovo/$stem.mztab ] || /fs/pool/pool-hartout/venvs/casanovo/bin/casanovo sequence -d $W/casanovo -o "$stem" -f --model "$CAS" "$mgf"
echo "[instanovo+] $(date +%T)"
[ -s $W/instanovo/$stem.csv ] || /fs/pool/pool-hartout/venvs/instanovo/bin/instanovo predict --data-path "$mgf" --output-path $W/instanovo/$stem.csv --instanovo-model instanovo-v1.2.0 --denovo
echo "[modanovo] $(date +%T)"
[ -s $W/modanovo/$stem.mztab ] || /fs/pool/pool-hartout/venvs/modanovo/bin/python "$SHARED/modanovo_wrapper.py" sequence -c "$MODCFG" -m "$MODCKPT" -o $W/modanovo/$stem.mztab "$mgf"
echo "[primenovo] $(date +%T)"
export PYTHONPATH=/fs/pool/pool-hartout/tools/pi-PrimeNovo
out=$W/primenovo/$stem.tsv
if [ ! -s "$out" ]; then
  cd $W/_pntmp/$stem; rm -f denovo.tsv
  /fs/pool/pool-hartout/venvs/primenovo/bin/python -m PrimeNovo.PrimeNovo --mode=denovo --peak_path="$mgf" --model="$PNCKPT" || echo "PN failed $stem"
  [ -f denovo.tsv ] && mv denovo.tsv "$out"; cd "$REPO"
fi
echo "TIMSTOF INFER $stem DONE $(date)"
