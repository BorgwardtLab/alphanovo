"""Aggregate isolation-window ablation summaries into a tidy comparison table."""

from __future__ import annotations

import glob
import os
import sys

import pandas as pd


def _f(x: object) -> float:
    """Coerce a possibly-``tensor(...)``-wrapped scalar to float."""
    if isinstance(x, (int, float)):
        return float(x)
    return float(eval(str(x), {"tensor": float, "__builtins__": {}}))  # noqa: S307


def _dict(x: object) -> dict:
    if isinstance(x, dict):
        return x
    return eval(str(x), {"tensor": float, "__builtins__": {}})  # noqa: S307


def load_rows(base: str) -> pd.DataFrame:
    rows = []
    pattern = os.path.join(base, "*", "*", "isolation_window_ablation", "full_decoding", "*", "*_summary.csv")
    for f in sorted(glob.glob(pattern)):
        parts = f.split(os.sep)
        dataset, species = parts[-6], parts[-5]
        mode = parts[-2]
        r = pd.read_csv(f).iloc[0].to_dict()
        pr = _dict(r["test/mass_precision_recall"])
        rows.append(
            {
                "dataset": dataset,
                "species": species,
                "mode": mode,
                "runtime_s": round(_f(r["runtime_seconds"]), 0),
                "pep_acc": round(_f(r["test/pep_acc"]), 4),
                "aa_f1": round(_f(r["test/f1"]), 4),
                "mass_pep_recall": round(_f(pr["pep_recall"]), 4),
                "mass_pep_precision": round(_f(pr["pep_precision"]), 4),
                "match_rate_ppm": round(_f(r["test/match_rate_ppm"]), 4),
                "match_rate_window": round(_f(r["test/match_rate_window"]), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    base = sys.argv[1]
    df = load_rows(base)
    if df.empty:
        print("(no summaries yet)")
        return
    df = df.sort_values(["dataset", "species", "mode"])
    out = os.path.join(base, "aggregated_observed.csv")
    df.to_csv(out, index=False)

    n_cells = len(df)
    print(f"# {n_cells} (species x mode) cells complete\n")
    for dataset, sub in df.groupby("dataset"):
        print(f"### {dataset}")
        piv = sub.pivot_table(index="species", columns="mode", values=["pep_acc", "mass_pep_precision"])
        print(piv.to_string())
        macro = (
            sub.groupby("mode")[
                ["pep_acc", "mass_pep_recall", "mass_pep_precision", "match_rate_ppm", "match_rate_window"]
            ]
            .mean()
            .round(4)
        )
        print("\n  macro-avg over species:")
        print(macro.to_string())
        print()
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
