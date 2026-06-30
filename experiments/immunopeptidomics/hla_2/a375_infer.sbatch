#!/bin/bash
# A375 HLA-I: Casanovo + InstaNovo(+) + Modanovo + π-PrimeNovo on the 2 A375 MGFs (one GPU job).
#SBATCH -J a375inf
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 14:00:00
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
cd "$REPO"
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
W=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/a375_hlai
MGF=$W/mgf
mkdir -p $W/{casanovo,instanovo,modanovo,primenovo,_pntmp}
CAS_CKPT=/fs/pool/pool-hartout/.cache/casanovo/casanovo_orbitrap_v5-2-0.ckpt
MODCFG=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/modanovo_config.yaml
MODCKPT=/fs/pool/pool-hartout/tools/weights/modanovo/modanovo_model.ckpt
PNCKPT=/fs/pool/pool-hartout/tools/weights/model_massive.ckpt

echo "[casanovo] $(date +%T)"
[ -s $W/casanovo/all.mztab ] || /fs/pool/pool-hartout/venvs/casanovo/bin/casanovo sequence -d $W/casanovo -o all -f --model "$CAS_CKPT" $MGF/*.mgf
echo "[instanovo+] $(date +%T)"
[ -s $W/instanovo/all.csv ] || /fs/pool/pool-hartout/venvs/instanovo/bin/instanovo predict --data-path "$MGF/*.mgf" --output-path $W/instanovo/all.csv --instanovo-model instanovo-v1.2.0 --denovo
echo "[modanovo] $(date +%T)"
[ -s $W/modanovo/all.mztab ] || /fs/pool/pool-hartout/venvs/modanovo/bin/python "$SHARED/modanovo_wrapper.py" sequence -c "$MODCFG" -m "$MODCKPT" -o $W/modanovo/all.mztab $MGF/*.mgf
echo "[primenovo] $(date +%T)"
export PYTHONPATH=/fs/pool/pool-hartout/tools/pi-PrimeNovo
for mgf in $MGF/*.mgf; do
  base=$(basename "$mgf" .mgf); out=$W/primenovo/$base.tsv
  [ -s "$out" ] && continue
  cd $W/_pntmp; rm -f denovo.tsv
  /fs/pool/pool-hartout/venvs/primenovo/bin/python -m PrimeNovo.PrimeNovo --mode=denovo --peak_path="$mgf" --model="$PNCKPT" || echo "PN failed $base"
  [ -f denovo.tsv ] && mv denovo.tsv "$out"; cd "$REPO"
done
echo "A375 INFER DONE $(date)"
