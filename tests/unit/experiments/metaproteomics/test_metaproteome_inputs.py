"""Scientific candidate cuts and independent Figure 5 search populations."""

import pandas as pd
import pytest

from alphanovo.utils.data import PREDICTION_COLUMN_CALIBRATED_SCORE
from alphanovo.utils.io import json2dict
from experiments.metaproteomics_explorations import metaproteome_inputs as inputs


def test_exact_discovery_folds_and_eleven_independent_search_populations(cohort_path, metaproteome_config):
    cohort = inputs.read_cohort(cohort_path)
    folds = inputs.cohort_folds(cohort, metaproteome_config["folds"])
    assert folds == {
        fold: {
            "heldout": [f"Technical_{number}" for number in heldout],
            "discovery": [f"Technical_{number}" for number in range(1, 13) if number not in heldout],
        }
        for fold, heldout in metaproteome_config["folds"].items()
    }
    all_samples = [row["sample"] for row in cohort]
    expected = {
        "pooled_standard": (all_samples, None, "pooled", "pooled_standard", "standard"),
        "pooled_augmented": (all_samples, "pooled", "pooled", "pooled_augmented", "augmented"),
    }
    for fold, split in folds.items():
        expected.update(
            {
                f"crossfit_{fold}_standard": (split["heldout"], None, fold, "baseline", "standard"),
                f"crossfit_{fold}_augmented": (split["heldout"], fold, fold, "heldout_augmented", "augmented"),
                f"all12_{fold}": (split["heldout"], "all12", fold, "all_injection_discovery", "augmented"),
            }
        )
    searches = inputs.search_populations(cohort, metaproteome_config["folds"])
    assert len(searches) == 11
    keys = ("run_stems", "candidates", "fold", "condition", "search")
    assert {row["name"]: tuple(row[key] for key in keys) for row in searches} == expected


@pytest.mark.parametrize("reused", [False, True])
def test_reference_prepare_links_the_searches_of_an_earlier_run_when_configured(
    tmp_path, cohort_path, metaproteome_config, search_names, reused
):
    references = {}
    for name in ("microbial", "human", "contaminant"):
        references[name] = tmp_path / f"{name}.faa"
        references[name].write_text(f">sp|{name}|PROTEIN\nMPEPTIDEKAAAR\n")
    template = tmp_path / "Default.workflow"
    template.write_text("")
    earlier = tmp_path / "earlier" / "searches"
    names = search_names[False]
    for name in names:
        (earlier / name).mkdir(parents=True)
    root = tmp_path / "run"
    config = {
        **metaproteome_config,
        "cohort": str(cohort_path),
        "paths": {"output_dir": str(root)},
        "reference_searches": str(earlier) if reused else None,
        "references": {name: str(path) for name, path in references.items()},
        "msfragger": {"workflow_template": str(template), "database_slices": 1, "experiment": "figure5", "ram_gb": 2},
        "workflow": {"stages": {"reference-search": {"cpus_per_task": 2, "mem_gb": 4}}},
    }

    record = json2dict(inputs.prepare_reference_searches(config))

    assert [search["name"] for search in record["searches"]] == names
    if reused:
        assert {path.name: path.resolve() for path in (root / "searches").iterdir()} == {
            name: (earlier / name).resolve() for name in names
        }
    else:
        assert not (root / "searches").exists()


def test_eligibility_keeps_repeated_predictions_at_length_and_bag_boundaries(metaproteome_config: dict):
    original = {
        inputs.PREDICTION_COLUMN_PEPTIDE_UNMODIFIED: "PEPTIDELK",
        inputs.PREDICTION_COLUMN_PEPTIDE_MODIFIED: "PEPTIDELK",
        inputs.PREDICTION_COLUMN_BAGS: "PEPTIDELK",
        inputs.PREDICTION_COLUMN_UNCALIBRATED_SCORE: 0.95,
        "raw_name": "sample",
    }
    rows = [
        original,
        dict(original),
        {**original, inputs.PREDICTION_COLUMN_PEPTIDE_UNMODIFIED: "PEPTIDEK"},
        {**original, inputs.PREDICTION_COLUMN_BAGS: "PEPTIDE[L]K"},
        {**original, inputs.PREDICTION_COLUMN_PEPTIDE_UNMODIFIED: None},
        {**original, inputs.PREDICTION_COLUMN_BAGS: None},
        {
            **original,
            inputs.PREDICTION_COLUMN_PEPTIDE_UNMODIFIED: "PEPTIDELKK",
            inputs.PREDICTION_COLUMN_PEPTIDE_MODIFIED: "PEPTIDELKK",
            inputs.PREDICTION_COLUMN_BAGS: "PEPTIDE[L]KK",
        },
    ]
    actual = inputs.extract_observations(pd.DataFrame(rows), metaproteome_config["selection"])
    assert actual.index.tolist() == [0, 1, 6]
    assert actual.normalized_sequence.tolist() == ["PEPTIDEIK"] * 2 + ["PEPTIDEIKK"]
    assert actual.sequence.tolist() == ["PEPTIDELK"] * 2 + ["PEPTIDELKK"]


def test_inputs_filter_each_acquisition_at_its_own_calibrated_score_cutoff(tmp_path, metaproteome_config):
    predictions = {
        "Technical_1": [(1, 0.99, "EPPTIDELK"), (2, 0.97, "ACDEFGHIK")],
        "Inter_1": [(1, 0.99, "PEPTIDELK"), (2, 0.98, "AAAAAAAAK"), (3, 0.8, "ACDEFGHIK")],
    }
    labelled = {"Technical_1": [1], "Inter_1": [1, 2]}
    cohort = []
    for sample, rows in predictions.items():
        frame = pd.DataFrame(rows, columns=["spec_idx", PREDICTION_COLUMN_CALIBRATED_SCORE, "sequence"])
        frame[inputs.PREDICTION_COLUMN_UNCALIBRATED_SCORE] = 0.5
        frame["prec_mz"] = 500.0 + frame.spec_idx
        frame["beam_rank"] = 0
        for column in inputs.PREDICTION_COLUMNS - {inputs.PREDICTION_COLUMN_UNCALIBRATED_SCORE}:
            frame[column] = frame.sequence
        path = tmp_path / f"{sample}.csv"
        frame.drop(columns="sequence").to_csv(path, index=False)
        group = sample.split("_")[0]
        cohort.append(
            {
                "sample": sample,
                "group": group,
                "injection": "1" if group == "Technical" else "",
                "prediction_csv": str(path),
                "mzml": f"{sample}.mzML",
            }
        )
    pd.DataFrame(cohort).to_csv(tmp_path / "cohort.csv", index=False)
    report = tmp_path / "output" / "searches" / "pooled_standard" / "figure5" / "psm.tsv"
    report.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            (f"{sample}.{scan}.{scan}.2", "PEPTIDELK", "", 500.0 + scan, 0.99, "ref", "")
            for sample, scans in labelled.items()
            for scan in scans
        ],
        columns=[
            "Spectrum",
            "Peptide",
            "Assigned Modifications",
            "Observed M/Z",
            "Probability",
            "Protein",
            "Mapped Proteins",
        ],
    ).to_csv(report, sep="\t", index=False)
    config = {
        **metaproteome_config,
        "cohort": str(tmp_path / "cohort.csv"),
        "configuration": "metaproteome.yaml",
        "paths": {"output_dir": str(tmp_path / "output")},
        "references": {},
        "taxonomy": {},
        "linkage": {},
        "food_catalogue": "food.json",
        "search": {"workflow": "Default.workflow"},
    }
    complete = json2dict(inputs.prepare_inputs(config))
    thresholds = pd.read_csv(
        tmp_path / "output" / "inputs" / "candidate_selection" / "thresholds.csv", index_col="group"
    )
    assert thresholds.threshold[list(predictions)].tolist() == [0.97, 0.98]
    observations = {run["sample"]: pd.read_parquet(run["observations"]) for run in complete["runs"]}
    assert {sample: frame.normalized_sequence.tolist() for sample, frame in observations.items()} == {
        "Inter_1": ["PEPTIDEIK"],
        "Technical_1": ["EPPTIDEIK", "ACDEFGHIK"],
    }
