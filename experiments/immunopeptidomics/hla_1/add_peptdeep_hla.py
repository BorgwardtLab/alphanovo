"""Add AlphaPeptDeep HLA-I presentation probability (peptdeep ``HLA1_Binding_Classifier``, IEDB-trained).

The model is AlphaPeptDeep's class-I binding classifier (``HLA_Class_I_LSTM``: CNN + 4-layer LSTM +
sigmoid) with the pretrained ``HLA1_IEDB.pt`` weights (trained on IEDB eluted-ligand data). It is
allele-agnostic, so every unique peptide gets one presentation probability, joined on ``peptide``.
The DIA-NN focused-library workflow uses this same model to filter its search space
(``scripts/dia_search/generate_speclib.py``: ``HLA1_Binding_Classifier.predict_from_proteins``).

Runs in the peptdeep pixi environment (no repo deps):
    pixi run --manifest-path experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml -e peptdeep python \\
        experiments/immunopeptidomics/hla_1/add_peptdeep_hla.py [in.parquet] [out.parquet] [device]
"""

import sys

import pandas as pd
from peptdeep.hla.hla_class1 import HLA1_Binding_Classifier

BENCH = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench"
DEFAULT_IN = f"{BENCH}/classI_predictors.parquet"
DEFAULT_OUT = f"{BENCH}/peptdeep_prob.parquet"


def main() -> None:
    in_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IN
    out_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    device = sys.argv[3] if len(sys.argv) > 3 else "cpu"

    peptides = pd.read_parquet(in_path)["peptide"].astype(str).unique()
    model = HLA1_Binding_Classifier(device=device)
    model.load_pretrained_hla_model()
    pred = model.predict(pd.DataFrame({"sequence": peptides}))
    out = pd.DataFrame({"peptide": pred["sequence"].astype(str), "peptdeep_prob": pred["HLA_prob_pred"].to_numpy()})
    out.to_parquet(out_path, index=False)
    print(f"scored {len(peptides):,} unique peptides -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
