"""Load ablation study sources and select aligned training and inference panels."""

from pathlib import Path

from experiments.ablations.figures.inference_results import InferenceSelection


def panel_groups(study: dict) -> list[tuple[str, str, list[str], dict, str]]:
    """Select training ablations, matched-beam directions, and beam-search settings."""
    panels = [
        (f"Validation: {study['validation_dataset'].replace('_', ' ')}", "validation", [study["validation_dataset"]])
    ]
    panels.append(("Test: all four species", "test", study["test_datasets"]))
    panels.extend((f"Test: {name.replace('_', ' ')}", "test", [name]) for name in study["test_datasets"])
    groups = []
    for name, split, datasets in panels:
        training = {}
        for variant, sources in study["models"].items():
            training[variant] = InferenceSelection(
                Path(sources[f"{split}_manifest"]), variant=sources.get("prediction_variant", variant)
            )
        groups.append(("training", name, datasets, training, "baseline"))
        baseline_sources = study["models"]["baseline"]
        baseline = Path(baseline_sources[f"{split}_manifest"])
        # Each decoder alone ranks its own 20 beams from the joint 20-beam run.
        directions = {
            "pooled": InferenceSelection(baseline, variant="baseline", profile="holdouts"),
            **{
                f"direction_{decoder}": InferenceSelection(
                    baseline, variant="baseline", profile="joint_beams_20", decoder=decoder
                )
                for decoder in ("n_to_c", "c_to_n")
            },
        }
        groups.append(("decoder_direction", name, datasets, directions, "pooled"))
        search = {
            "baseline": InferenceSelection(baseline, variant="baseline", profile="holdouts"),
            "no_beam_search": InferenceSelection(
                baseline,
                variant="baseline",
                profile="no_beam_search",
            ),
        }
        groups.append(("beam_search", name, datasets, search, "baseline"))
    return groups
