"""Scientific candidate cuts and independent Figure 5 search populations."""

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from experiments.metaproteomics_explorations import metaproteome_inputs as inputs


@pytest.fixture(scope="module")
def metaproteome_config() -> dict:
    config = OmegaConf.load(Path(inputs.__file__).with_name("metaproteome.yaml"))
    return OmegaConf.to_container(OmegaConf.masked_copy(config, ["folds", "selection", "discovery"]), resolve=True)


@pytest.fixture
def cohort_path(tmp_path: Path) -> Path:
    cohort = [
        {"sample": f"{group}_{number}", "group": group, "injection": str(number) if group == "Technical" else ""}
        for group, count in (("Technical", 12), ("Workflow", 15), ("Intra", 11), ("Inter", 10))
        for number in range(1, count + 1)
    ]
    for row in cohort:
        for kind, suffix in (("prediction_csv", "csv"), ("mzml", "mzML")):
            path = tmp_path / f"{row['sample']}.{suffix}"
            path.write_text("input\n")
            row[kind] = str(path)
    path = tmp_path / "cohort.csv"
    pd.DataFrame(cohort).to_csv(path, index=False)
    return path


def test_exact_discovery_folds_and_eleven_independent_search_populations(cohort_path, metaproteome_config):
    cohort = inputs.read_cohort(cohort_path)
    folds = inputs.cohort_folds(cohort, metaproteome_config["folds"])
    assert folds == {
        fold: {
            "heldout": [f"Technical_{number}" for number in heldout],
            "discovery": [f"Technical_{number}" for number in range(1, 13) if number not in heldout],
        }
        for fold, heldout in {"A": (1, 4, 7, 10), "B": (2, 5, 8, 11), "C": (3, 6, 9, 12)}.items()
    }
    all_samples = [row["sample"] for row in cohort]
    expected = {"pooled_standard": (all_samples, None), "pooled_augmented": (all_samples, "pooled")}
    for fold, split in folds.items():
        expected.update(
            {
                f"crossfit_{fold}_standard": (split["heldout"], None),
                f"crossfit_{fold}_augmented": (split["heldout"], fold),
                f"all12_{fold}": (split["heldout"], "all12"),
            }
        )
    searches = inputs.search_populations(cohort, metaproteome_config["folds"])
    assert len(searches) == 11
    assert {row["name"]: (row["run_stems"], row["candidates"]) for row in searches} == expected


@pytest.mark.parametrize("reused", [False, True])
def test_reference_searches_of_an_earlier_run_are_linked_instead_of_searched(
    tmp_path, cohort_path, metaproteome_config, reused
):
    references = {}
    for name in ("microbial", "human", "contaminant"):
        references[name] = tmp_path / f"{name}.faa"
        references[name].write_text(f">sp|{name}|PROTEIN\nMPEPTIDEKAAAR\n")
    template = tmp_path / "Default.workflow"
    template.write_text("")
    earlier = tmp_path / "earlier" / "searches"
    names = ["pooled_standard", "crossfit_A_standard", "crossfit_B_standard", "crossfit_C_standard"]
    for name in names:
        (earlier / name).mkdir(parents=True)
    root = tmp_path / "run"
    config = {
        **metaproteome_config,
        "cohort": str(cohort_path),
        "output_root": str(root),
        "reference_searches": str(earlier) if reused else None,
        "references": {name: str(path) for name, path in references.items()},
        "search": {"workflow": str(template), "database_slices": 1, "experiment": "figure5"},
        "tools": {name: str(tmp_path / name) for name in ("fragpipe", "tools_folder", "java_home")},
        "resources": {"ram_gb": 4, "stages": {"reference-search": {"cpus": 2, "memory_gb": 4, "timeout_minutes": 5}}},
    }

    record = inputs.read_json(inputs.prepare_reference_searches(config))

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
        inputs.PREDICTION_COLUMN_SCORE: 0.95,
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
    assert actual.candidate_id.tolist() == actual.normalized_sequence.tolist()
    assert actual.sequence.tolist() == ["PEPTIDELK"] * 2 + ["PEPTIDELKK"]


def test_inputs_filter_each_acquisition_at_its_own_pseudo_fdr_cutoff(tmp_path, metaproteome_config):
    predictions = {
        "Technical_1": [(1, 0.6, "EPPTIDELK"), (2, 0.8, "ACDEFGHIK")],
        "Inter_1": [(1, 0.9, "PEPTIDELK"), (2, 0.7, "AAAAAAAAK"), (3, 0.8, "ACDEFGHIK")],
    }
    labelled = {"Technical_1": [1], "Inter_1": [1, 2]}
    cohort = []
    for sample, rows in predictions.items():
        frame = pd.DataFrame(rows, columns=["spec_idx", inputs.PREDICTION_COLUMN_SCORE, "sequence"])
        frame["prec_mz"] = 500.0 + frame.spec_idx
        frame["beam_rank"] = 0
        for column in inputs.PREDICTION_COLUMNS - {inputs.PREDICTION_COLUMN_SCORE}:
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
        "output_root": str(tmp_path / "output"),
        "references": {},
        "taxonomy": {},
        "linkage": {},
        "food_catalogue": "food.json",
        "search": {"workflow": "Default.workflow"},
    }
    complete = inputs.read_json(inputs.prepare_inputs(config))
    thresholds = pd.read_csv(tmp_path / "output" / "inputs" / "pseudo_fdr" / "thresholds.csv", index_col="group")
    assert thresholds.threshold[list(predictions)].tolist() == [0.6, 0.9]
    observations = {run["sample"]: pd.read_parquet(run["observations"]) for run in complete["runs"]}
    assert {sample: frame.normalized_sequence.tolist() for sample, frame in observations.items()} == {
        "Inter_1": ["PEPTIDEIK"],
        "Technical_1": ["EPPTIDEIK", "ACDEFGHIK"],
    }
