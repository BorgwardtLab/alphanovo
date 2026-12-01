import csv
import json

import pytest

from alphanovo.constants import AMINO_ACIDS, MODIFICATIONS, SMILES_EQUIVALENCES
from experiments.benchmark import vocabulary_inventory as inventory


@pytest.fixture
def manifests(tmp_path):
    alphabet = tmp_path / "alphabet.json"
    alphabet.write_text(
        json.dumps(
            {
                "amino_acids": dict.fromkeys(AMINO_ACIDS, 1.0),
                "modifications": MODIFICATIONS,
                "smiles_equivalences": SMILES_EQUIVALENCES,
                "tokens": [
                    "<pad>",
                    "<cls>",
                    "<eos>",
                    "<mask>",
                    *AMINO_ACIDS,
                    *sorted(MODIFICATIONS.keys() - SMILES_EQUIVALENCES.keys()),
                ],
            }
        )
    )
    phospho = "C[UNIMOD:4] M[UNIMOD:35] N[UNIMOD:7] Q[UNIMOD:7] S[UNIMOD:21] T[UNIMOD:21] Y[UNIMOD:21]"
    free = "+42.011 +43.006 -17.027 +43.006-17.027"
    shifts = f"C+57.021 M+15.995 N+0.984 Q+0.984 {free}"
    native = {
        "PiPrimeNovo": shifts,
        "PiHelixNovo2": shifts,
        "RefineNovo": shifts,
        "ContraNovo": shifts,
        "XuanjiNovo": shifts,
        "Casanovo": "C[Carbamidomethyl] M[Oxidation] N[Deamidated] Q[Deamidated] [Acetyl]- [Carbamyl]- [Ammonia-loss]- [+25.980265]-",
        "InstaNovo+": f"{phospho} [UNIMOD:1] [UNIMOD:5] [UNIMOD:385]",
        "InstaNovo-P": phospho,
        "AdaNovo": f"C(+57.02) M(+15.99) N(+.98) Q(+.98) {free}",
        "ModaNovo": (
            "C[+57.021] M[+15.995] N[+0.984] Q[+0.984] [+42.011]- [+43.006]- [-17.027]- [+25.980]- "
            "E[-18.011] Q[-17.027] K[+114.043] K[+42.011] K[+14.016] R[+14.016] R[+0.984] S[+79.966] "
            "T[+79.966] Y[+79.966] S[+203.079] T[+203.079]"
        ),
        "PrimeNovo-PTM": f"{shifts} B",
        "RNoVA": "C[UniMod:4] S[UniMod:21] S[UniMod:21][UniMod:1] K[TestMod:1] C[CandidateMod:1]",
    }
    directory = tmp_path / "vocabularies"
    directory.mkdir()
    for model, modifications in native.items():
        omitted = {"I"} if model == "Casanovo" else set() if model in {"RNoVA", "InstaNovo+", "InstaNovo-P"} else {"C"}
        definitions = {}
        for token in [*sorted(set(AMINO_ACIDS) - omitted), *modifications.split()]:
            residue = token[0] if token[0] in AMINO_ACIDS else ""
            site = "residue" if residue else "n_term" if token.endswith("]-") else "free"
            definitions[token] = {"residue": residue, "mass_token": token, "site": site}
        masses = dict.fromkeys(definitions, "1.5")
        if "B" in definitions:
            masses["B"] = "79.966331"
        if model == "ModaNovo":
            masses["$"] = "0"
        if model == "XuanjiNovo":
            # Its vocabulary lists only the bracketed spellings the native writer emits.
            definitions = {
                token if token in AMINO_ACIDS else f"{entry['residue']}[{token.removeprefix(entry['residue'])}]": entry
                for token, entry in definitions.items()
            }
        elif "+42.011" in definitions:
            definitions["[+42.011]"] = definitions["+42.011"]
        source = {
            "checkpoint": f"weights/{model}.ckpt",
            "path": f"{model}/upstream/config.yaml",
            "author_module": "BasicClass.py",
            "catalog": "catalog.xml",
        }
        (directory / f"{model}.json").write_text(
            json.dumps(
                {
                    "name": model,
                    "source": source,
                    "tokens": definitions,
                    "token_masses": masses,
                }
            )
        )
    return alphabet, directory


def _read_tsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_checkpoint_1009357_inventory_outputs(manifests, tmp_path):
    alphabet, directory = manifests
    checkpoint = "1009357/model-epoch07-step115000-peprecall0.6207-shared-mass-basis.ckpt"
    output = tmp_path / "tables"
    inventory.main(alphabet, checkpoint, directory, output)
    first = {path.name: path.read_bytes() for path in output.iterdir()}
    for path in (alphabet, *directory.glob("*.json")):
        path.write_text(json.dumps(json.loads(path.read_text()), sort_keys=True))
    inventory.main(alphabet, checkpoint, directory, output)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == first

    summary = {record["model"]: record for record in _read_tsv(output / "model_vocabulary_summary.tsv")}
    assert len(summary) == 13
    alpha = summary["AlphaNovo"]
    assert (
        alpha["canonical_aa_count"],
        alpha["modification_token_count"],
        alpha["site_specific_modification_entry_count"],
        alpha["named_modification_count"],
    ) == ("20", "163", "165", "87")
    assert alpha["checkpoint_or_source"] == checkpoint
    assert alpha["modification_summary"] == (
        "187 tokens including 4 special symbols. Deamidated N and Q share tokens with D and E."
    )
    rnova = summary["RNoVA"]
    assert (rnova["mode"], rnova["canonical_aa_count"], rnova["named_modification_count"]) == (
        "Open discovery",
        "20",
        "",
    )
    modifications = _read_tsv(output / "alphanovo_modifications.tsv")
    order = [(entry["modification_name"], entry["target_site"]) for entry in modifications]
    assert len(order) == 165
    assert order == sorted(set(order))
    equivalents = {
        entry["token"]: entry["smiles_equivalence"]
        for entry in modifications
        if entry["emitted_as_distinct_token"] == str(False)
    }
    assert equivalents == {"[Deamidated@N]": "D", "[Deamidated@Q]": "E"}
    assert {entry["token"]: float(entry["mass_shift_da"]) for entry in modifications} == MODIFICATIONS

    tokens = {
        (entry["model"], entry["token"]): entry for entry in _read_tsv(output / "comparator_modification_tokens.tsv")
    }
    assert len(tokens) == 102
    assert tokens["XuanjiNovo", "C+57.021"]["canonical_modification_name"] == "Carbamidomethyl"
    assert ("ModaNovo", "$") not in tokens
    assert tokens["ModaNovo", "Q[-17.027]"]["canonical_modification_name"] == "Gln->pyro-Glu"
    assert tokens["ModaNovo", "[-17.027]-"]["canonical_modification_name"] == "Ammonia-loss"
    assert tokens["ModaNovo", "[+25.980]-"]["site_rule"] == "compound_n_term"
    assert ("PrimeNovo-PTM", "[+42.011]") not in tokens
    assert tokens["PrimeNovo-PTM", "+43.006-17.027"]["site_rule"] == "free"
    mass_only = tokens["PrimeNovo-PTM", "B"]
    assert (mass_only["site_rule"], mass_only["token_category"], mass_only["token_mass_da"]) == (
        "mass_only_free",
        "mass_only",
        "79.966331",
    )
    assert {entry["site_rule"] for (model, _), entry in tokens.items() if model == "InstaNovo-P"} == {"residue"}
    table = (output / "vocabulary_inventory_table.tex").read_text()
    assert "Two of AlphaNovo's entries, deamidated Asn and Gln, share tokens with Asp and Glu." in table
    assert r"\label{tab:supp-vocabulary-inventory}" in table
    assert r"ModaNovo & Fixed & 19 & 20 & 20 & 12\\" in table
    assert r"XuanjiNovo & Fixed & 19 & 8 & 4 & 6\\" in table
    assert r"$\pi$-PrimeNovo-PTM & Fixed + mass-only & 19 & 9 & 4 & 6\\" in table


def test_inventory_uses_supplied_alphabet(manifests, tmp_path):
    alphabet, directory = manifests
    alphabet.write_text(
        json.dumps(
            {
                "tokens": ["<pad>", "M", "N", "D", "[Oxidation@M]"],
                "amino_acids": {"M": 131, "N": 114, "D": 115},
                "modifications": {"[Oxidation@M]": 16, "[Deamidated@N]": 1},
                "smiles_equivalences": {"[Deamidated@N]": "D"},
            }
        )
    )
    inventory.main(alphabet, "other.ckpt", directory, tmp_path / "tables")
    alpha = _read_tsv(tmp_path / "tables/model_vocabulary_summary.tsv")[0]
    assert alpha["checkpoint_or_source"] == "other.ckpt"
    assert (
        alpha["modification_token_count"],
        alpha["site_specific_modification_entry_count"],
        alpha["named_modification_count"],
    ) == ("1", "2", "2")
    assert alpha["modification_summary"] == "5 tokens including 1 special symbol. Deamidated N shares a token with D."
    table = (tmp_path / "tables/vocabulary_inventory_table.tex").read_text()
    assert "One of AlphaNovo's entries, deamidated Asn, shares a token with Asp." in table


@pytest.mark.parametrize(
    ("model", "location", "message"),
    [
        ("ModaNovo", "native", "unexpected or missing"),
        ("ModaNovo", "alias", "unknown alias"),
        ("ModaNovo", "mass", "undeclared mass token"),
        ("RNoVA", "native", "unknown lookup token"),
    ],
)
def test_reject_unknown_token(manifests, model, location, message):
    _, directory = manifests
    path = directory / f"{model}.json"
    vocabulary = json.loads(path.read_text())
    key = "S[unknown]"
    if location in {"mass", "native"}:
        vocabulary["token_masses"][key] = "42"
    if location == "native":
        vocabulary["tokens"][key] = {"residue": "S", "mass_token": key, "site": "residue"}
    if location == "alias":
        vocabulary["tokens"][key] = vocabulary["tokens"]["S[+79.966]"]
    path.write_text(json.dumps(vocabulary))
    with pytest.raises(AssertionError, match=message):
        inventory._comparator_inventory(path)
