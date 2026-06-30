"""No-ground-truth de-novo comparison for the in-house A375 HLA-I dataset.

No search engine GT exists, so models are compared by: (1) confident-prediction count, (2) fraction of
confident predictions that are A375 class-I binders (NetMHCpan-4.2 best %Rank_EL over the 6 alleles)
vs a shuffled decoy, (3) cross-model agreement on the same spectra. A model whose confident predictions
are more often real A375 ligands -- and that agrees with the others -- is producing better HLA-I calls.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
import binder_classI as bc  # noqa: E402
import eval as ev  # noqa: E402

EXT = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/a375_hlai"
MODELS = ["alphanovo", "casanovo", "instanovo", "instanovoplus", "modanovo", "primenovo", "rnova"]
CONF_Q = 0.75  # "confident" = top 25% by each model's own score
CAP = 5000  # cap unique peptides sent to NetMHCpan per model


def load(model: str) -> pd.DataFrame | None:
    d = f"{EXT}/predictions/{model}"
    fs = glob.glob(f"{d}/*_predictions.csv")
    if not fs:
        return None
    frames = []
    for f in fs:
        x = pd.read_csv(f)
        x["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        frames.append(x)
    p = pd.concat(frames, ignore_index=True)
    pep_col = next(c for c in p.columns if "detokenized_unmodified" in c)
    p = p.rename(columns={"spec_idx": "scan"})
    if "beam_rank" in p:
        p = p[p["beam_rank"] == 0]
    p["pep"] = p[pep_col].astype(str).str.upper().str.replace("I", "L")
    p["score"] = pd.to_numeric(p["score"], errors="coerce")
    return p.dropna(subset=["scan"]).drop_duplicates(["rawbase", "scan"])


def main() -> None:
    preds = {m: load(m) for m in MODELS}
    preds = {m: p for m, p in preds.items() if p is not None and len(p)}
    rows = []
    for m, p in preds.items():
        hlai = p[p["pep"].str.len().between(8, 11) & p["pep"].str.isalpha()]
        thr = p["score"].quantile(CONF_Q)
        conf = p[p["score"] >= thr]
        conf_hlai = conf[conf["pep"].str.len().between(8, 14) & conf["pep"].str.isalpha()]
        uniq = conf_hlai["pep"].drop_duplicates().tolist()[:CAP]
        ranks = bc.best_rank(uniq)
        bf = bc.binder_fracs(ranks)
        decoy = bc.shuffle_decoy(uniq, seed=abs(hash(m)) % (2**31))
        dbf = bc.binder_fracs(bc.best_rank(decoy))
        n_binders = int((ranks <= 2).sum()) if len(ranks) else 0
        rows.append(
            {
                "model": m,
                "n_pred": len(p),
                "n_pred_8_11": len(hlai),
                "frac_8_11": round(len(hlai) / max(1, len(p)), 3),
                "n_confident": len(conf),
                "n_uniq_conf_peptides": conf_hlai["pep"].nunique(),
                "confident_binder_le2": bf["binder_le2"],
                "confident_strong_le0.5": bf["strong_le0.5"],
                "decoy_binder_le2": dbf["binder_le2"],
                "n_confident_unique_binders": n_binders,
                "n_scored_by_netmhcpan": bf["n"],
            }
        )
        print(
            f"  {m:14s} n_pred={len(p):7d} 8-11mer={len(hlai):7d} | confident binder%={bf['binder_le2']} "
            f"strong%={bf['strong_le0.5']} decoy={dbf['binder_le2']} (#binders={n_binders})",
            flush=True,
        )

    summ = pd.DataFrame(rows)
    summ.to_csv(f"{EXT}/a375_summary.csv", index=False)

    # cross-model agreement on shared spectra (I/L-merged exact)
    wide = None
    for m, p in preds.items():
        s = p[["rawbase", "scan", "pep"]].rename(columns={"pep": m})
        wide = s if wide is None else wide.merge(s, on=["rawbase", "scan"], how="outer")
    if wide is not None and "alphanovo" in wide:
        ag = []
        for m in preds:
            if m == "alphanovo":
                continue
            both = wide.dropna(subset=["alphanovo", m])
            agree = (both["alphanovo"] == both[m]).mean() if len(both) else float("nan")
            ag.append({"model": m, "n_shared_with_alphanovo": len(both), "agreement_with_alphanovo": round(agree, 3)})
        pd.DataFrame(ag).to_csv(f"{EXT}/a375_agreement.csv", index=False)
        print("\nAGREEMENT vs AlphaNovo:\n", pd.DataFrame(ag).to_string(index=False))
    print(f"\nsummary -> {EXT}/a375_summary.csv")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
