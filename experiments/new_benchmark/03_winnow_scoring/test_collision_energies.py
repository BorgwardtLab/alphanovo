#!/usr/bin/env python3
"""Test different collision energies to find optimal setting."""

import bisect
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests
from rich.console import Console
from rich.table import Table

console = Console()

DATA_DIR = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis")


def predict_prosit(sequences, charges, collision_energy, koina_url):
    """Predict MS2 spectra using Prosit via Koina."""
    url = f"{koina_url}/Prosit_2020_intensity_HCD/infer"

    inputs = [
        {"name": "peptide_sequences", "shape": [len(sequences), 1], "datatype": "BYTES", "data": sequences},
        {"name": "precursor_charges", "shape": [len(charges), 1], "datatype": "INT32", "data": charges},
        {
            "name": "collision_energies",
            "shape": [len(charges), 1],
            "datatype": "FP32",
            "data": [collision_energy] * len(charges),
        },
    ]

    try:
        resp = requests.post(url, json={"inputs": inputs}, timeout=120)
        if resp.status_code != 200:
            console.print(f"    [red]API error: {resp.status_code}[/red]")
            return None

        result = resp.json()
        outputs = {o["name"]: np.array(o["data"]).reshape(o["shape"]) for o in result["outputs"]}

        predictions = []
        for i in range(len(sequences)):
            mz = outputs["mz"][i]
            intensity = outputs["intensities"][i]
            mask = intensity > 0.01
            predictions.append((mz[mask], intensity[mask]))

        return predictions
    except Exception as e:
        console.print(f"    [red]Exception: {e}[/red]")
        return None


def compute_spectral_angle(pred_mz, pred_int, exp_mz, exp_int, tolerance=0.02):
    """Compute spectral angle between predicted and experimental spectra."""
    if len(pred_mz) == 0 or len(exp_mz) == 0:
        return 0.0, 0

    matched_pred = []
    matched_exp = []

    for i, mz in enumerate(pred_mz):
        idx = bisect.bisect_left(exp_mz, mz)
        for j in [idx - 1, idx]:
            if 0 <= j < len(exp_mz) and abs(exp_mz[j] - mz) < tolerance:
                matched_pred.append(pred_int[i])
                matched_exp.append(exp_int[j])
                break

    if len(matched_pred) < 3:
        return 0.0, len(matched_pred)

    pred_vec = np.array(matched_pred)
    exp_vec = np.array(matched_exp)

    pred_norm = np.linalg.norm(pred_vec)
    exp_norm = np.linalg.norm(exp_vec)

    if pred_norm < 1e-10 or exp_norm < 1e-10:
        return 0.0, len(matched_pred)

    dot = np.dot(pred_vec / pred_norm, exp_vec / exp_norm)
    dot = np.clip(dot, 0.0, 1.0)
    spectral_angle = 1.0 - (2.0 * np.arccos(dot) / np.pi)

    return spectral_angle, len(matched_pred)


def test_collision_energies(koina_url, n_samples=500, batch_size=100):
    """Test different collision energies on a sample of data."""

    # Load sample data
    pred_file = DATA_DIR / "koina_prosit_2020_intensity_hcd" / "scored_file_0.csv"
    df = pd.read_csv(pred_file).head(n_samples)

    hdf_file = sorted((DATA_DIR / "hdf").glob("*.hdf"))[0]

    sequences = df["peptide_prediction_detokenized_unmodified"].tolist()
    charges = df["prec_charge"].astype(int).tolist()
    spec_indices = df["spec_idx"].values

    # Load experimental spectra
    with h5py.File(hdf_file, "r") as f:
        frag_mz = f["library"]["fragment_df"]["mz"][:]
        frag_int = f["library"]["fragment_df"]["intensity"][:]
        prec_df = f["library"]["precursor_df"]
        start_idx = prec_df["flat_frag_start_idx"][:]
        stop_idx = prec_df["flat_frag_stop_idx"][:]

    # Test collision energies
    collision_energies = [20, 25, 27, 30, 32, 35, 40]
    results = []

    console.print(f"\n[bold]Testing {len(collision_energies)} collision energies on {n_samples} samples[/bold]\n")

    for ce in collision_energies:
        console.print(f"  Testing CE={ce}...")

        # Process in batches
        all_predictions = []
        failed = False
        for batch_start in range(0, len(sequences), batch_size):
            batch_end = min(batch_start + batch_size, len(sequences))
            batch_seqs = sequences[batch_start:batch_end]
            batch_charges = charges[batch_start:batch_end]

            batch_preds = predict_prosit(batch_seqs, batch_charges, ce, koina_url)
            if batch_preds is None:
                failed = True
                break
            all_predictions.extend(batch_preds)

        if failed:
            console.print("    [red]Failed[/red]")
            continue

        predictions = all_predictions

        angles = []
        matches = []

        for i, (pred_mz, pred_int) in enumerate(predictions):
            if len(pred_mz) == 0:
                angles.append(0.0)
                matches.append(0)
                continue

            spec_idx = int(spec_indices[i])
            start = start_idx[spec_idx]
            stop = stop_idx[spec_idx]

            exp_mz = frag_mz[start:stop]
            exp_int = frag_int[start:stop]

            sort_idx = np.argsort(exp_mz)
            exp_mz = exp_mz[sort_idx]
            exp_int = exp_int[sort_idx]

            sa, n_match = compute_spectral_angle(pred_mz, pred_int, exp_mz, exp_int)
            angles.append(sa)
            matches.append(n_match)

        mean_sa = np.mean(angles)
        pct_gt0 = np.mean(np.array(angles) > 0) * 100
        pct_gt05 = np.mean(np.array(angles) > 0.5) * 100

        results.append(
            {"CE": ce, "Mean SA": mean_sa, "SA > 0": pct_gt0, "SA > 0.5": pct_gt05, "Mean Matches": np.mean(matches)}
        )

        console.print(f"    Mean SA: {mean_sa:.4f}, SA>0: {pct_gt0:.1f}%")

    # Print summary table
    console.print("\n")
    table = Table(title="Collision Energy Comparison")
    table.add_column("CE", justify="right")
    table.add_column("Mean SA", justify="right")
    table.add_column("SA > 0", justify="right")
    table.add_column("SA > 0.5", justify="right")
    table.add_column("Mean Matches", justify="right")

    best_ce = max(results, key=lambda x: x["Mean SA"])

    for r in results:
        style = "bold green" if r["CE"] == best_ce["CE"] else None
        table.add_row(
            str(r["CE"]),
            f"{r['Mean SA']:.4f}",
            f"{r['SA > 0']:.1f}%",
            f"{r['SA > 0.5']:.1f}%",
            f"{r['Mean Matches']:.1f}",
            style=style,
        )

    console.print(table)
    console.print(
        f"\n[bold green]Best collision energy: {best_ce['CE']} (Mean SA: {best_ce['Mean SA']:.4f})[/bold green]"
    )

    return results


if __name__ == "__main__":
    import sys

    # Read server info
    server_info = DATA_DIR / "koina_server" / "server_info.txt"
    if not server_info.exists():
        console.print("[red]Server info not found. Start Koina server first.[/red]")
        sys.exit(1)

    with open(server_info) as f:
        for line in f:
            if line.startswith("KOINA_URL="):
                koina_url = line.strip().split("=", 1)[1]
                break

    console.print(f"Using Koina server: {koina_url}")

    test_collision_energies(koina_url, n_samples=500, batch_size=100)
