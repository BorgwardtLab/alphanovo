"""Evidence that the resolved-position floor separates signal from chance.

The analysis discards predictions with fewer spectrum-resolved residue positions than the
floor (pattern letters outside bag brackets; ``PredictionFilter.min_resolved``). This
script measures why the floor sits where it does, from primary artifacts rather than the
match table, so it can be re-run
after the floor is applied: it reloads the predictions WITHOUT the floor, removes the
exact layer, and asks how often the anchor-bag sweep matched the remaining patterns in
the real catalogue versus the size-matched shuffled decoy catalogue, per resolved count.

A decoy/target ratio near 1 means a match at that evidence level is chance; the floor
belongs at the smallest count where the ratio collapses.

Inputs (all written by the pipeline before ``fold-bags``):
  <predictions_dir>/*_predictions.csv                    the unfiltered predictions
  <output_root>/matches/rust/*_hits.tsv                  the exact layer to subtract
  <output_root>/matches/anchor_bag/hits/bag_shard_*.tsv        target-arm sweep hits
  <output_root>/matches/anchor_bag/hits/bag_decoy_shard_*.tsv  decoy-arm sweep hits

Outputs, under <output_root>/summary/:
  resolved_floor_evidence.csv   per-bin and cumulative-threshold rows
  resolved_floor_evidence.png   the per-bin bar chart
  resolved_floor_evidence.md    this explanation with the measured table filled in

Run:
  uv run python -m experiments.metaproteomics_explorations.resolved_floor_evidence \
      --output-root /fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_jbd_epoch08 \
      --predictions-dir /fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/inference_jbd_epoch08
"""

from datetime import UTC, datetime
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.predictions import count_resolved_positions
from experiments.metaproteomics_explorations.cli import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PREDICTIONS_DIR,
    _matched_norm_peptides,
    expected_bag_shards,
    load_predictions,
)

app = typer.Typer(add_completion=False, help=__doc__)

# The reporting ladder. The sweep only holds searchable patterns (anchor >= 4), so no
# residual pattern resolves fewer than 4 positions; past 14 every decoy bin is empty.
RESOLVED_LADDER = range(4, 15)
BELOW_FLOOR = "#d62728"
AT_OR_ABOVE_FLOOR = "#2ca02c"


def _resolved(pattern: str) -> int:
    """Spectrum-resolved residue positions, exactly as the loader's floor counts them."""
    return count_resolved_positions(pattern)


def _hit_patterns(output_root: Path, tag: str) -> set[str]:
    """Every pattern the sweep matched in one arm's catalogue."""
    shards = sorted((output_root / "matches" / "anchor_bag" / "hits").glob(f"{tag}_shard_*.tsv"))
    assert shards, f"no {tag!r} sweep hits under {output_root}; run the anchor-bag fanout first"
    expected = expected_bag_shards(output_root, tag)
    assert len(shards) == expected, (
        f"{tag!r} sweep holds {len(shards)} shard hit tables but the catalogue has {expected} "
        f"shards; a partial array is a silent undercount, rerun the fanout"
    )
    return {p for shard in shards for p in pd.read_csv(shard, sep="\t", usecols=["pattern"])["pattern"].astype(str)}


def _residual_rows(output_root: Path, predictions_dir: Path, min_score: float, min_length: int) -> pd.DataFrame:
    """Non-exact PSM rows per pattern, loaded WITHOUT the resolved floor.

    The floor cannot be measured from a table it has already been applied to, so this
    reloads the predictions the way ``merge`` did before the floor existed and subtracts
    the exact layer the same way ``merge`` does.
    """
    preds = load_predictions(predictions_dir, min_score, min_length, min_resolved=0)
    exact = _matched_norm_peptides(output_root)
    exact_any = preds["norm"].isin(set.union(*exact.values()))
    residual = preds.loc[~exact_any, "pattern"].astype(str).value_counts()
    frame = pd.DataFrame({"rows": residual})
    frame["resolved"] = [_resolved(p) for p in frame.index]
    return frame


def _evidence_table(rows: pd.DataFrame, target: set[str], decoy: set[str]) -> pd.DataFrame:
    """Target and decoy row counts per resolved bin, and cumulatively per threshold."""
    rows = rows.assign(target=rows.index.isin(target), decoy=rows.index.isin(decoy))
    records = []
    for view, admit in (("per_bin", rows["resolved"].eq), ("threshold", rows["resolved"].ge)):
        for r in RESOLVED_LADDER:
            kept = admit(r)
            t = int(rows.loc[kept & rows["target"], "rows"].sum())
            d = int(rows.loc[kept & rows["decoy"], "rows"].sum())
            records.append(
                {
                    "view": view,
                    "resolved": r,
                    "target_rows": t,
                    "decoy_rows": d,
                    "entrapment": d / t if t else float("nan"),
                }
            )
    return pd.DataFrame(records)


def _draw_chart(per_bin: pd.DataFrame, floor: int, out_png: Path) -> None:
    """Per-bin decoy/target rate with the floor marked; a diagnostic, not manuscript artwork."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rates = 100.0 * per_bin["decoy_rows"] / per_bin["target_rows"]
    colors = [BELOW_FLOOR if r < floor else AT_OR_ABOVE_FLOOR for r in per_bin["resolved"]]
    ax.bar(per_bin["resolved"], rates, color=colors)
    for x, y, n in zip(per_bin["resolved"], rates, per_bin["target_rows"], strict=True):
        label = f"{y:.1f}%" if y else "0 decoy"
        ax.annotate(f"{label}\nn={n:,}", xy=(x, y), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.axvline(floor - 0.5, color="black", linestyle="--", linewidth=1)
    ax.text(floor - 0.4, 0.8 * rates.max(), f"cut: keep >= {floor} resolved", fontsize=9)
    ax.set_xlabel("Spectrum-resolved residue positions in the peptide")
    ax.set_ylabel("Shuffled-catalogue match rate\n(decoy rows / target rows, %)")
    ax.set_title("Bag-pattern matches are chance below the resolved floor\n(non-exact residual PSM rows)")
    ax.set_xticks(list(per_bin["resolved"]))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _write_report(table: pd.DataFrame, floor: int, output_root: Path, out_md: Path) -> None:
    """One self-contained page: what was measured, the numbers, and how to re-measure."""
    per_bin = table[table["view"] == "per_bin"]
    threshold = table[table["view"] == "threshold"]
    at = threshold.set_index("resolved")

    def fmt(frame: pd.DataFrame) -> str:
        lines = ["| resolved | target rows | decoy rows | decoy/target |", "|---:|---:|---:|---:|"]
        lines += [
            f"| {r.resolved} | {r.target_rows:,} | {r.decoy_rows:,} | "
            + (f"{100 * r.entrapment:.1f}% |" if r.target_rows else "n/a |")
            for r in frame.itertuples(index=False)
        ]
        return "\n".join(lines)

    out_md.write_text(
        f"""# Why the analysis floor is {floor} resolved positions

Measured {datetime.now(UTC).strftime("%Y-%m-%d")} on `{output_root}`.

The analysis discards predictions whose spectrum resolved fewer than {floor} residue
positions (pattern letters outside bag brackets). This page is the measurement behind
that number.

Every non-exact residual pattern was swept against the real catalogue (target arm) and a
composition-preserving shuffled catalogue of the same size (decoy arm). The decoy arm
bounds how often a pattern with that much evidence matches by coincidence: a
decoy/target ratio near 1 means a "match" at that evidence level says nothing.

## Per resolved-position bin

{fmt(per_bin)}

## Cumulative: admit everything at or above a threshold

{fmt(threshold)}

## Reading

Matches below the floor are close to chance. At the floor the per-bin rate is
{100 * per_bin.set_index("resolved").loc[floor, "entrapment"]:.1f}%, and the whole admitted set at
>= {floor} sits at {100 * at.loc[floor, "entrapment"]:.1f}%, versus
{100 * at.loc[floor - 1, "entrapment"]:.1f}% one step lower.

Zero decoy rows bound entrapment rather than measure it.

## Reproduce

```bash
uv run python -m experiments.metaproteomics_explorations.resolved_floor_evidence \\
    --output-root {output_root} --predictions-dir <predictions_dir>
```
"""
    )


@app.command()
def main(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    min_score: float = 0.9,
    min_length: int = 9,
    floor: int = 9,
) -> None:
    """Measure sweep entrapment per resolved count and write the table, chart and report."""
    rows = _residual_rows(output_root, predictions_dir, min_score, min_length)
    table = _evidence_table(rows, _hit_patterns(output_root, "bag"), _hit_patterns(output_root, "bag_decoy"))

    summary = output_root / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    table.to_csv(summary / "resolved_floor_evidence.csv", index=False)
    _draw_chart(
        table[table["view"] == "per_bin"].reset_index(drop=True), floor, summary / "resolved_floor_evidence.png"
    )
    _write_report(table, floor, output_root, summary / "resolved_floor_evidence.md")
    for name in ("resolved_floor_evidence.csv", "resolved_floor_evidence.png", "resolved_floor_evidence.md"):
        logger.info(f"Wrote {summary / name}")


if __name__ == "__main__":
    app()
