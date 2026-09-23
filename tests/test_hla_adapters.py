import json
import math
import sys

import h5py
import pandas as pd
import pytest

from alphanovo.constants import AMINO_ACIDS, MODIFICATIONS, SMILES_EQUIVALENCES
from alphanovo.tokenizers import Alphabet
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared import external_to_predictions as adapters
from experiments.immunopeptidomics.shared import hla_baselines, novor, search_recovery
from experiments.immunopeptidomics.shared.deleak import Benchmark
from experiments.immunopeptidomics.shared.input_evidence import freeze_cohort
from experiments.immunopeptidomics.shared.PXD006939 import build_gt


@pytest.mark.parametrize(
    "raw",
    [
        "128.05857750584 R A G K L R H L",
        "128.05857750584RAGKLRHL",
        "AAAA<MASK>",
        "<UNK>GHVVLK",
        "1522.8728547252097",
        "PEP[not-a-modification]TIDE",
        "PEP[+15.99TIDE",
    ],
)
def test_unresolved_emissions_never_become_matchable_backbones(raw):
    retained, backbone, emitted, valid = adapters.normalize_prediction(raw)
    assert retained == raw
    assert (backbone, emitted, valid) == ("", True, False)


@pytest.mark.parametrize(
    ("raw", "backbone"),
    [("AC[UNIMOD:4]M[Oxidation]K", "ACMK"), ("AK[GlyGly]", "AK"), ("+42.010565PEPTIDE", "PEPTIDE")],
)
def test_resolved_modification_aliases_preserve_unmodified_endpoint(raw, backbone):
    assert adapters.normalize_prediction(raw) == (raw, backbone, True, True)


@pytest.mark.parametrize("raw", [None, float("nan"), "", "  "])
def test_blank_rows_are_abstentions_not_nan_peptides(raw):
    assert adapters.normalize_prediction(raw)[1:] == ("", False, False)


def test_native_ids_override_lossy_detokenized_columns():
    alphabet = Alphabet()
    valid = alphabet.encode("AAAA", "", "")
    native = pd.DataFrame(
        {
            "rawbase": ["run"] * 3,
            "spec_idx": [1, 2, 3],
            "score": [0.9, 0.8, 0.0],
            "predicted_0": [valid, [*valid[:-1], alphabet.mask_idx, valid[-1]], []],
            "predicted_0_detokenized": ["CCCC", "AAAA<MASK>", "CCCC"],
            "predicted_0_detokenized_unmodified": ["CCCC", "AAAAMASK", "CCCC"],
        }
    )
    normalized = ds._normalise_top_beam(native, alphabet=alphabet)
    assert normalized["pep_pred"].tolist() == ["AAAA", "", ""]
    assert normalized["emitted"].tolist() == [True, True, False]


def test_adapter_roundtrip_keeps_invalid_emissions_and_blank_rows(tmp_path):
    frame = pd.DataFrame(
        {"rawbase": ["run"] * 3, "spec_idx": [1, 2, 3], "pep": ["AAAA", "AAAA<MASK>", ""], "score": [3, 2, 1]}
    )
    assert adapters.write_predictions_direct(frame, str(tmp_path)) == 3
    normalized = ds._normalise_top_beam(ds._read_prediction_csvs([str(tmp_path / "run_predictions.csv")]))
    assert normalized["emitted"].tolist() == [True, True, False]
    assert normalized["valid"].tolist() == [True, False, False]
    raw = pd.read_csv(tmp_path / "run_predictions.csv", keep_default_na=False)
    assert raw["prediction_raw"].tolist() == ["AAAA", "AAAA<MASK>", ""]


def test_adapted_validity_claim_cannot_rescue_invalid_content():
    frame = adapters.prediction_frame(pd.DataFrame({"spec_idx": [1], "score": [1], "pep": ["AAAA<MASK>"]}))
    frame["rawbase"] = "run"
    frame["prediction_valid"] = True
    with pytest.raises(ValueError, match="disagrees with parsed prediction content"):
        ds._normalise_top_beam(frame)


def test_rnova_native_vectors_keep_ranking_ties_invalid_errors_and_abstentions(tmp_path):
    path = tmp_path / "run_rnova_denovo_seq.csv"
    pd.DataFrame(
        {
            "title": [1, 2, 3, 4, 5],
            "sequence": ["A A", "CC", "DD", "128.05857750584 R A G K L R H L", ""],
            "score": ["0.1;0.2", "0.15;0.15", "2;3", "1;2;3", ""],
        }
    ).to_csv(path, index=False)
    parsed = adapters.parse_rnova(str(path))
    assert parsed["score"].iloc[:4].tolist() == [0.3, 0.3, 5.0, 6.0]
    assert math.isnan(parsed["score"].iloc[4])
    adapted = adapters.prediction_frame(parsed).assign(rawbase="run")
    normalized = ds._normalise_top_beam(adapted)
    assert normalized["pep_pred"].tolist() == ["AA", "CC", "DD", "", ""]
    assert normalized["emitted"].tolist() == [True, True, True, True, False]
    assert adapted["prediction_source_raw"].iloc[0] == "A A"
    assert adapted["prediction_source_raw"].iloc[3] == "128.05857750584 R A G K L R H L"
    with pytest.raises(ValueError, match="raw stage-five"):
        adapters.parse_rnova(str(tmp_path / "run_rnova_denovo_seq001fdr.csv"))


def test_instanovo_blank_rows_do_not_shift_scores_and_serialized_content_survives(tmp_path):
    path = tmp_path / "insta.csv"
    pd.DataFrame(
        {
            "experiment_name": ["run", "run", "run"],
            "scan_number": [0, 1, 2],
            "prediction": ["", "['A', 'C[UNIMOD:4]']", "['A', '<MASK>']"],
            "confidence": [0.1, 0.9, 0.8],
        }
    ).to_csv(path, index=False)
    parsed = adapters.parse_instanovo(str(path), "prediction", "confidence", listcol=True)
    parsed["spec_idx"] = parsed["pos"]
    adapted = adapters.prediction_frame(parsed)
    assert adapted["prediction_emitted"].tolist() == [False, True, True]
    assert adapted["prediction_valid"].tolist() == [False, True, False]
    assert adapted["score"].tolist() == [0.1, 0.9, 0.8]
    assert adapted["prediction_source_raw"].iloc[1] == "['A', 'C[UNIMOD:4]']"


def test_reference_backbone_recovery_requires_correct_spectrum_chemistry():
    swapped = pd.DataFrame(
        {
            "pep_gt": ["ACDEFGHK", "LMNPQRST"],
            "pep_pred": ["LMNPQRST", "ACDEFGHK"],
            "novor_match": [False, False],
        }
    )
    counts = search_recovery.recovery_counts({"swapped": swapped}).loc["swapped"]
    assert counts["gt_peptides"] == 2
    assert counts["correctly_assigned_unique_peptides"] == 0
    assert counts["reference_backbone_recall"] == 0


def test_normalized_cache_refresh_replaces_prior_predictions(tmp_path, monkeypatch):
    source = tmp_path / "predictions"
    source.mkdir()
    path = source / "run_predictions.csv"
    path.write_text("spec_idx,score,prediction_raw\n1,1,AAAA\n")
    monkeypatch.setattr(ds, "CACHE_ROOT", tmp_path / "cache")
    assert ds.load_top_beam(str(source))["pep_pred"].tolist() == ["AAAA"]
    path.write_text(path.read_text().replace("AAAA", "CCCC"))
    assert ds.load_top_beam(str(source), refresh=True)["pep_pred"].tolist() == ["CCCC"]


@pytest.fixture
def saved_alphabet(tmp_path):
    alphabet = Alphabet()
    path = tmp_path / "alphabet.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "amino_acids": AMINO_ACIDS,
                "modifications": MODIFICATIONS,
                "smiles_equivalences": SMILES_EQUIVALENCES,
                "tokens": alphabet.tokens,
            }
        )
    )
    return alphabet, path


@pytest.mark.parametrize(
    ("sequence", "modifications", "sites", "external"),
    [
        ("ACMK", "Carbamidomethyl@C;Oxidation@M", "2;3", "AC[UNIMOD:4]M[Oxidation]K"),
        ("PEPTIDE", "Acetyl@Any_N-term", "0", "[Acetyl]-PEPTIDE"),
        ("QVHPDTGISSK", "Gln->pyro-Glu@Q^Any_N-term", "1", "Q[Gln->pyro-Glu]VHPDTGISSK"),
        ("AK", "GlyGly@K", "2", "AK[GlyGly]"),
    ],
)
def test_native_modified_tokens_match_external_backbone_endpoint(
    saved_alphabet, sequence, modifications, sites, external
):
    alphabet, _ = saved_alphabet
    token_ids = alphabet.encode(sequence, modifications, sites)
    native = adapters.normalize_alphanovo_prediction(str(token_ids), alphabet)
    assert native[1:] == adapters.normalize_prediction(external)[1:] == (sequence, True, True)


def test_native_invalid_emissions_and_framing_only_abstentions(saved_alphabet):
    alphabet, _ = saved_alphabet
    prefix = alphabet.encode("AAAA", "", "")
    rows = [
        prefix,
        [*prefix[:-1], alphabet.unk_idx, prefix[-1]],
        [alphabet.mask_idx],
        [alphabet.cls_idx, alphabet.eos_idx],
        [],
    ]
    frame = pd.DataFrame({"rawbase": ["run"] * 5, "spec_idx": range(5), "score": [1] * 5, "peptide_prediction": rows})
    normalized = ds._normalise_top_beam(frame, alphabet=alphabet)
    assert normalized["pep_pred"].tolist() == ["AAAA", "", "", "", ""]
    assert normalized["emitted"].tolist() == [True, True, True, False, False]
    assert normalized["valid"].tolist() == [True, False, False, False, False]


@pytest.mark.parametrize("value", ["[999999]", "[1.0]", "[True]", "not IDs", "[[1]]"])
def test_malformed_or_unknown_native_ids_fail_loudly(saved_alphabet, value):
    alphabet, _ = saved_alphabet
    with pytest.raises((TypeError, ValueError)):
        adapters.normalize_alphanovo_prediction(value, alphabet)


def test_native_contract_and_saved_ids_are_both_required(saved_alphabet):
    alphabet, _ = saved_alphabet
    frame = pd.DataFrame({"rawbase": ["run"], "spec_idx": [1], "score": [1], "peptide_prediction": [[1]]})
    with pytest.raises(ValueError, match="saved alphabet contract"):
        ds._normalise_top_beam(frame)
    frame = frame.drop(columns="peptide_prediction").assign(peptide_prediction_detokenized="A[Oxidation@M]")
    with pytest.raises(ValueError, match="native token IDs"):
        ds._normalise_top_beam(frame, alphabet=alphabet)
    with pytest.raises(ValueError, match="prediction_raw"):
        ds._normalise_top_beam(frame)


def test_refreshed_native_predictions_reject_incompatible_saved_chemistry(saved_alphabet, tmp_path, monkeypatch):
    alphabet, contract = saved_alphabet
    source = tmp_path / "predictions"
    source.mkdir()
    pd.DataFrame(
        {"spec_idx": [1], "score": [1], "peptide_prediction": [alphabet.encode("M", "Oxidation@M", "1")]}
    ).to_csv(source / "run_predictions.csv", index=False)
    monkeypatch.setattr(ds, "CACHE_ROOT", tmp_path / "cache")
    assert ds.load_top_beam(str(source), alphabet_contract=contract)["pep_pred"].tolist() == ["M"]
    payload = json.loads(contract.read_text())
    payload["modifications"]["[Oxidation@M]"] = 99.0
    contract.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="mass differs"):
        ds.load_top_beam(str(source), alphabet_contract=contract, refresh=True)


def test_configured_campaign_cannot_fall_back_to_historical_model_roots(tmp_path):
    path = tmp_path / "campaign.json"
    config = {
        "mgf_dir": str(tmp_path / "mgf"),
        "pred_dirs": {model: str(tmp_path / "pred" / model) for model in hla_baselines.REGISTRY_NAME},
        "native_dirs": {model: str(tmp_path / "raw" / model) for model in hla_baselines.REGISTRY_NAME},
    }
    path.write_text(json.dumps({"hla1_pxd6939": config}))
    benches = hla_baselines._configured_benches(str(path))
    assert set(benches) == {"hla1"}
    assert hla_baselines.raw_output(benches["hla1"], "adanovo", "run") == tmp_path / "raw/adanovo/run.mztab"
    del config["native_dirs"]["adanovo"]
    path.write_text(json.dumps({"hla1_pxd6939": config}))
    with pytest.raises(ValueError, match="all HLA baseline models"):
        hla_baselines._configured_benches(str(path))


def _score_hla_novor(tmp_path, monkeypatch, model, destination, contract, labels, modifications, sites):
    """Bind tiny source chemistry and the frozen cohort to the current figure scorer."""
    source = tmp_path / "source"
    source.mkdir()
    samples = source / "samples.csv"
    pd.DataFrame({"ms_run_name": ["run"], "hdf_file": ["run.hdf"], "hla_class": ["I"]}).to_csv(samples, index=False)
    with h5py.File(source / "run.hdf", "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=labels["peptide_unmod"].tolist(), dtype=h5py.string_dtype())
        precursor.create_dataset("mods", data=modifications, dtype=h5py.string_dtype())
        precursor.create_dataset("mod_sites", data=sites, dtype=h5py.string_dtype())
        precursor.create_dataset("spec_idx", data=labels["scan"].to_numpy() - build_gt.SCAN_OFFSET)
    reference = tmp_path / "chemistry_reference.parquet"
    labels.to_parquet(reference)
    runs = tmp_path / "runs.txt"
    runs.write_text("run\n")
    cohort = tmp_path / "cohort.json"
    freeze_cohort(reference, runs, cohort)
    benchmark = Benchmark(
        "I",
        str(reference),
        str(tmp_path / "eval"),
        {model: str(destination)},
        cohort_path=str(cohort),
        alphabet_contracts={model: str(contract)} if model == "alphanovo" else {},
    )
    monkeypatch.setitem(novor.BENCHMARKS, "hla1_pxd6939", benchmark)
    monkeypatch.setattr(build_gt, "SAMPLES_CSV", samples)
    monkeypatch.setattr(build_gt, "REPRO_DIR", source)
    return novor.load_scored_frames("hla1_pxd6939", str(reference), [model])[model]


def _write_hla_mztab(path, peptides, scans, *, direct):
    lines = ["MTD\tms_run[1]-location\tfile:///run.mgf"]
    for position in reversed(range(len(peptides))):
        identity = f"Index={scans[position]}" if direct else str(position)
        reference = "run.mgf" if direct else f"ms_run[1]:index={position}"
        row = ["PSM", peptides[position], identity, *["null"] * 5, str(0.9 - position / 100)]
        lines.append("\t".join([*row, *["null"] * 5, reference]))
    path.write_text("\n".join(lines) + "\n")


def _adapt_hla_model(tmp_path, monkeypatch, model, peptides, scans, native_ids=None):
    """Exercise the real per-family entrypoint, including spectrum addressing and CSV persistence."""
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "run.mgf").write_text(
        "".join(f"BEGIN IONS\nTITLE=Index={scan}\nPEPMASS=500\nCHARGE=2+\n100 10\nEND IONS\n" for scan in scans)
    )
    destination = tmp_path / "predictions"
    if model == "alphanovo":
        destination.mkdir()
        pd.DataFrame(
            {
                "spec_idx": scans,
                "score": [0.9 - position / 100 for position in range(len(scans))],
                "peptide_prediction": native_ids,
                # Deliberately contradictory: neither decoration can rescue an invalid ID sequence.
                "peptide_prediction_detokenized": ["ACMLLKST"] * len(scans),
                "peptide_prediction_detokenized_unmodified": ["ACMLLKST"] * len(scans),
            }
        ).iloc[::-1].to_csv(destination / "run_predictions.csv", index=False)
        return destination

    if model in {"casanovo", "modanovo", "adanovo"}:
        source = tmp_path / "run.mztab"
        _write_hla_mztab(source, peptides, scans, direct=model == "modanovo")
        args = [model, str(source)]
        if model == "casanovo":
            args.append(str(mgf_dir))
        args.append(str(destination))
    elif model in {"instanovo", "instanovoplus"}:
        source = tmp_path / "run.csv"
        plus = model == "instanovoplus"
        peptide_column = "instanovoplus_predictions" if plus else "instanovo_predictions_beam_0"
        score_column = "instanovoplus_prediction_log_probability" if plus else "instanovo_prediction_log_probability"
        pd.DataFrame(
            {
                "experiment_name": ["run"] * len(scans),
                "scan_number": range(len(scans)),
                peptide_column: peptides,
                score_column: [-position - 1 for position in range(len(scans))],
            }
        ).iloc[::-1].to_csv(source, index=False)
        args = ["instanovo", str(source), str(mgf_dir), str(destination), peptide_column, score_column]
        if plus:
            args.append("list")
    elif model == "primenovo":
        source = tmp_path / "run.tsv"
        pd.DataFrame(
            {"label": [f"Index={scan},SourceFile=run" for scan in scans], "prediction": peptides, "score": 0.9}
        ).iloc[::-1].to_csv(source, sep="\t", index=False)
        args = [model, str(source), str(destination), "run"]
    elif model == "rnova":
        source = tmp_path / "run_rnova_denovo_seq.csv"
        pd.DataFrame(
            {"title": scans, "sequence": peptides, "score": [";".join(["0.1"] * 8) if p else "" for p in peptides]}
        ).iloc[::-1].to_csv(source, index=False)
        args = [model, str(source), str(destination)]
    else:
        source = tmp_path / "run.csv"
        title_column = "spectrum_id" if model == "contranovo" else "title"
        score_column = "log_probs" if model == "helixnovo" else "score"
        pd.DataFrame(
            {"prediction": peptides, title_column: [f"Index={scan}" for scan in scans], score_column: 0.9}
        ).iloc[::-1].to_csv(source, index=False)
        args = []

    if model in hla_baselines.REGISTRY_NAME:
        bench = hla_baselines.HlaBench(
            mgf_dir, tmp_path, "", prediction_dirs={model: destination}, native_dirs={model: tmp_path}
        )
        monkeypatch.setitem(hla_baselines.BENCHES, "tiny", bench)
        hla_baselines.adapt_one("tiny", model, "run")
    else:
        monkeypatch.setattr(sys, "argv", ["external_to_predictions.py", *args])
        adapters.main()
    return destination


@pytest.mark.parametrize(
    ("model", "modified"),
    [
        ("alphanovo", None),
        ("casanovo", "AC+57.021M+15.995ILKST"),
        ("instanovo", "AC[UNIMOD:4]M[UNIMOD:35]ILKST"),
        ("instanovoplus", "['A', 'C[UNIMOD:4]', 'M[UNIMOD:35]', 'I', 'L', 'K', 'S', 'T']"),
        ("modanovo", "AC[Carbamidomethyl]M[Oxidation]ILKST"),
        ("primenovo", "AC+57.021M+15.995ILKST"),
        ("rnova", "A C+57.021 M+15.995 I L K S T"),
        ("adanovo", "AC+57.021M+15.995ILKST"),
        ("contranovo", "AC+57.021M+15.995ILKST"),
        ("refinenovo", "AC+57.021M+15.995ILKST"),
        ("helixnovo", "AC+57.021M+15.995ILKST"),
        ("helixnovo2", "AC+57.021M+15.995ILKST"),
    ],
)
def test_hla_model_dispatch_preserves_chemistry_errors_and_denominators(
    tmp_path, monkeypatch, saved_alphabet, model, modified
):
    # These are the twelve HLA families in deleak.BENCHMARKS, not a claim that
    # every checkpoint supports every PTM. The two phospho specialists are PTM-holdout-only.
    alphabet, contract = saved_alphabet
    scans = [41, 7, 93, 18, 65, 3, 82]
    peptides = [modified, "ACMILKST", "ACMILKSA", "ACM<MASK>ILKST", "ACM[unknown]ILKST", "", "ACM+12.345ILKST"]
    if model == "instanovoplus":
        peptides[1:] = [
            "['A', 'C', 'M', 'I', 'L', 'K', 'S', 'T']",
            "['A', 'C', 'M', 'I', 'L', 'K', 'S', 'A']",
            "['A', 'C', 'M', '<MASK>', 'I', 'L', 'K', 'S', 'T']",
            "['A', 'C', 'M[unknown]', 'I', 'L', 'K', 'S', 'T']",
            "",
            "['A', 'C', 'M+12.345', 'I', 'L', 'K', 'S', 'T']",
        ]
    plain = alphabet.encode("ACMILKST", "", "")
    native_ids = [
        alphabet.encode("ACMILKST", "Carbamidomethyl@C;Oxidation@M", "2;3"),
        plain,
        alphabet.encode("ACMILKSA", "", ""),
        [*plain[:3], alphabet.mask_idx, *plain[3:]],
        [*plain[:3], alphabet.unk_idx, *plain[3:]],
        [],
        [alphabet.unk_idx, *plain],
    ]
    destination = _adapt_hla_model(tmp_path, monkeypatch, model, peptides, scans, native_ids)
    monkeypatch.setattr(ds, "CACHE_ROOT", tmp_path / "cache")
    predictions = ds._normalise_top_beam(
        ds._read_prediction_csvs([str(destination / "run_predictions.csv")]),
        alphabet=alphabet if model == "alphanovo" else None,
    )
    predictions = predictions.set_index("scan").loc[scans]
    labels_path = tmp_path / "labels.parquet"
    pd.DataFrame(
        {
            "rawbase": ["run"] * 8,
            "scan": [*scans, 101],
            "sample": ["sample"] * 8,
            # Ground truth deliberately uses the opposite I/L spelling.
            "peptide_unmod": ["ACMLIKST"] * 8,
        }
    ).to_parquet(labels_path)
    assert predictions["pep_pred"].tolist() == ["ACMLLKST", "ACMLLKST", "ACMLLKSA", "", "", "", ""]
    assert predictions["valid"].tolist() == [True, True, True, False, False, False, False]
    assert predictions["emitted"].tolist() == [True, True, True, True, True, False, True]
    novor_scored = (
        _score_hla_novor(
            tmp_path,
            monkeypatch,
            model,
            destination,
            contract,
            pd.read_parquet(labels_path),
            ["Carbamidomethyl@C;Oxidation@M"] * 2 + [""] * 6,
            ["2;3"] * 2 + [""] * 6,
        )
        .set_index("scan")
        .loc[[*scans, 101]]
    )
    # The bare sequence recovers the HLA backbone but misses the reference PTMs.
    assert novor_scored["novor_match"].tolist() == [True, False, False, False, False, False, False, False]
    assert novor_scored["emitted"].tolist() == [True, True, True, True, True, False, True, False]
    assert novor_scored["novor_match"].mean() == pytest.approx(1 / 8)
    assert novor_scored.loc[novor_scored["emitted"], "novor_match"].mean() == pytest.approx(1 / 6)
    metric = novor.per_length(novor_scored, [8]).iloc[0]
    assert metric["n_labeled"] == 8
    assert metric["n_predicted"] == 6
    assert metric["recall"] == pytest.approx(1 / 8)
    assert metric["precision"] == pytest.approx(1 / 6)


@pytest.mark.parametrize(
    ("model", "prediction", "modification", "site"),
    [
        ("alphanovo", None, "Acetyl@Any_N-term", "0"),
        ("alphanovo", None, "Amidated@Any_C-term", "-1"),
        ("casanovo", "+42.011ACMILKST", "Acetyl@Any_N-term", "0"),
        ("instanovoplus", "['[UNIMOD:1]', 'A', 'C', 'M', 'I', 'L', 'K', 'S', 'T']", "Acetyl@Any_N-term", "0"),
        ("modanovo", "[Acetyl]-ACMILKST", "Acetyl@Any_N-term", "0"),
        ("modanovo", "ACMILKST-[Amidated]", "Amidated@Any_C-term", "-1"),
    ],
)
def test_hla_terminal_chemistry_matches_authoritative_reference(
    tmp_path, monkeypatch, saved_alphabet, model, prediction, modification, site
):
    alphabet, contract = saved_alphabet
    native_ids = [alphabet.encode("ACMILKST", modification, site)]
    destination = _adapt_hla_model(tmp_path, monkeypatch, model, [prediction], [41], native_ids)
    labels = pd.DataFrame({"rawbase": ["run"], "scan": [41], "pep_gt": ["ACMLLKST"], "nAA": [8]})
    reference = labels.assign(peptide_unmod="ACMLIKST", sample="sample")
    novor_scored = _score_hla_novor(
        tmp_path, monkeypatch, model, destination, contract, reference, [modification], [site]
    )
    assert novor_scored["novor_match"].tolist() == [True]


@pytest.mark.parametrize("model", ["alphanovo", "modanovo"])
def test_hla_novor_agrees_when_native_smiles_equivalence_changes_backbone_spelling(
    tmp_path, monkeypatch, saved_alphabet, model
):
    alphabet, contract = saved_alphabet
    modifications, sites = "Deamidated@N;Deamidated@Q", "2;3"
    native_ids = [alphabet.encode("ANQILKST", modifications, sites)]
    destination = _adapt_hla_model(tmp_path, monkeypatch, model, ["AN[Deamidated]Q[Deamidated]ILKST"], [41], native_ids)
    monkeypatch.setattr(ds, "CACHE_ROOT", tmp_path / "cache")
    predictions = ds.load_top_beam(str(destination), alphabet_contract=contract if model == "alphanovo" else None)
    labels = pd.DataFrame(
        {"rawbase": ["run"], "scan": [41], "pep_gt": ["ANQLLKST"], "nAA": [8], "peptide_unmod": ["ANQILKST"]}
    )
    # The native vocabulary maps deamidated N/Q to D/E; mass matching must remain
    # equivalent to external annotations despite the different backbone spelling.
    expected_backbone = "ADELLKST" if model == "alphanovo" else "ANQLLKST"
    assert predictions["pep_pred"].tolist() == [expected_backbone]
    novor_scored = _score_hla_novor(
        tmp_path, monkeypatch, model, destination, contract, labels, [modifications], [sites]
    )
    assert novor_scored["novor_match"].tolist() == [True]
