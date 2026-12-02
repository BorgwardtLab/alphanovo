"""Inventory the checkpoint and comparator vocabularies used in the sequencing benchmarks."""

import csv
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Annotated

import typer
from Bio.Data.IUPACData import protein_letters_1to3

from alphanovo.constants import AMINO_ACIDS

_CANONICAL = frozenset(AMINO_ACIDS)
_MASS_ONLY_PHOSPHO = "B"
_CATEGORY_NAMED = "named"
_CATEGORY_COMPOUND = "compound"
_CATEGORY_MASS_ONLY = "mass_only"
_COMPOUND = "Carbamyl+Ammonia-loss"
_CORE_NAMES = (
    "Carbamidomethyl",
    "Oxidation",
    "Deamidated",
    "Deamidated",
    "Acetyl",
    "Carbamyl",
    "Ammonia-loss",
    _COMPOUND,
)
_FREE_SHIFTS = ("+42.011", "+43.006", "-17.027", "+43.006-17.027")
_SHIFT_TOKENS = dict(zip(("C+57.021", "M+15.995", "N+0.984", "Q+0.984", *_FREE_SHIFTS), _CORE_NAMES, strict=True))
_UNIMOD_RESIDUES = {
    "C[UNIMOD:4]": "Carbamidomethyl",
    "M[UNIMOD:35]": "Oxidation",
    "N[UNIMOD:7]": "Deamidated",
    "Q[UNIMOD:7]": "Deamidated",
    "S[UNIMOD:21]": "Phospho",
    "T[UNIMOD:21]": "Phospho",
    "Y[UNIMOD:21]": "Phospho",
}
# Keys are producing tokens. Serialized aliases of a token share its mass and index.
_FIXED = {
    "Casanovo": dict(
        zip(
            (
                "C[Carbamidomethyl]",
                "M[Oxidation]",
                "N[Deamidated]",
                "Q[Deamidated]",
                "[Acetyl]-",
                "[Carbamyl]-",
                "[Ammonia-loss]-",
                "[+25.980265]-",
            ),
            _CORE_NAMES,
            strict=True,
        )
    ),
    "InstaNovo+": {
        **_UNIMOD_RESIDUES,
        "[UNIMOD:1]": "Acetyl",
        "[UNIMOD:5]": "Carbamyl",
        "[UNIMOD:385]": "Ammonia-loss",
    },
    "PiPrimeNovo": _SHIFT_TOKENS,
    "AdaNovo": dict(zip(("C(+57.02)", "M(+15.99)", "N(+.98)", "Q(+.98)", *_FREE_SHIFTS), _CORE_NAMES, strict=True)),
    "PiHelixNovo2": _SHIFT_TOKENS,
    "RefineNovo": _SHIFT_TOKENS,
    "ContraNovo": _SHIFT_TOKENS,
    "ModaNovo": {
        **dict(
            zip(
                (
                    "C[+57.021]",
                    "M[+15.995]",
                    "N[+0.984]",
                    "Q[+0.984]",
                    "[+42.011]-",
                    "[+43.006]-",
                    "[-17.027]-",
                    "[+25.980]-",
                ),
                _CORE_NAMES,
                strict=True,
            )
        ),
        "E[-18.011]": "Glu->pyro-Glu",
        "Q[-17.027]": "Gln->pyro-Glu",
        "K[+114.043]": "GG",
        "K[+42.011]": "Acetyl",
        "K[+14.016]": "Methyl",
        "R[+14.016]": "Methyl",
        "R[+0.984]": "Deamidated",
        "S[+79.966]": "Phospho",
        "T[+79.966]": "Phospho",
        "Y[+79.966]": "Phospho",
        "S[+203.079]": "HexNAc",
        "T[+203.079]": "HexNAc",
    },
    "XuanjiNovo": _SHIFT_TOKENS,
    "InstaNovo-P": _UNIMOD_RESIDUES,
    "PrimeNovo-PTM": {**_SHIFT_TOKENS, "B": "Phospho"},
}
_SPECIALISTS = ("InstaNovo-P", "PrimeNovo-PTM")
_MODELS = (*[model for model in _FIXED if model not in _SPECIALISTS], "RNoVA", *_SPECIALISTS)
_LATEX_NAMES = {
    "PiPrimeNovo": r"$\pi$-PrimeNovo",
    "PiHelixNovo2": r"$\pi$-HelixNovo 2",
    "PrimeNovo-PTM": r"$\pi$-PrimeNovo-PTM",
}


@dataclass(frozen=True)
class _Summary:
    model: str
    scope: str
    checkpoint_or_source: str
    mode: str
    canonical_aa_count: int
    omitted_canonical_aas: str
    modification_token_count: int | None
    site_specific_modification_entry_count: int | None
    named_modification_count: int | None
    compound_token_count: int | None
    mass_only_token_count: int | None
    modification_summary: str


@dataclass(frozen=True)
class _AlphaModification:
    token: str
    modification_name: str
    target_site: str
    mass_shift_da: float
    emitted_as_distinct_token: bool
    smiles_equivalence: str


@dataclass(frozen=True)
class _ComparatorModification:
    model: str
    token: str
    canonical_modification_name: str
    target_residue: str
    site_rule: str
    token_mass_da: str
    token_category: str


def _alpha_token_summary(token_count: int, special_count: int, shared_sites: dict[str, dict[str, str]]) -> str:
    symbols = "symbol" if special_count == 1 else "symbols"
    sentences = [f"{token_count} tokens including {special_count} special {symbols}."]
    for name, sites in shared_sites.items():
        subject = f"{name} " if name else ""
        subject += " and ".join(sites)
        verb = "shares a token" if len(sites) == 1 else "share tokens"
        targets = " and ".join(sites.values())
        sentences.append(f"{subject} {verb} with {targets}.")
    return " ".join(sentences)


def _alphanovo_inventory(
    path: Path, checkpoint: str
) -> tuple[_Summary, list[_AlphaModification], dict[str, dict[str, str]]]:
    alphabet = json.loads(path.read_text())
    masses = alphabet["modifications"]
    equivalents = alphabet["smiles_equivalences"]
    tokens = set(alphabet["tokens"])
    amino_acids = set(alphabet["amino_acids"])
    assert len(tokens) == len(alphabet["tokens"]), "checkpoint tokens must be distinct"
    declared = amino_acids | masses.keys()
    assert equivalents.keys() <= declared
    assert set(equivalents.values()) <= tokens
    special = {token for token in tokens if token.startswith("<") and token.endswith(">")}
    assert tokens == special | (declared - equivalents.keys())

    modifications = []
    for token, mass in masses.items():
        assert (token[0], token[-1]) == ("[", "]"), token
        assert token.count("@") == 1, token
        name, site = token[1:-1].split("@")
        assert all((name, site)), token
        modifications.append(_AlphaModification(token, name, site, mass, token in tokens, equivalents.get(token, "")))
    modifications.sort(key=lambda entry: (entry.modification_name, entry.target_site))
    annotations = {entry.token: (entry.modification_name, entry.target_site) for entry in modifications}
    shared_sites: dict[str, dict[str, str]] = {}
    for token, target in sorted(equivalents.items()):
        name, site = annotations.get(token, ("", token))
        shared_sites.setdefault(name, {})[site] = target
    names = {entry.modification_name for entry in modifications}
    canonical = tokens & _CANONICAL
    summary = _Summary(
        "AlphaNovo",
        "General + PTM",
        checkpoint,
        "Fixed",
        len(canonical),
        "".join(sorted(_CANONICAL - canonical)),
        len(masses.keys() & tokens),
        len(masses),
        len(names),
        0,
        0,
        _alpha_token_summary(len(tokens), len(special), shared_sites),
    )
    return summary, modifications, shared_sites


def _definitions_by_token(vocabulary: dict) -> dict[str, dict]:
    """Key token definitions by mass token; vocabularies may list only serialized spellings."""
    by_token: dict[str, dict] = {}
    for definition in vocabulary["tokens"].values():
        by_token.setdefault(definition["mass_token"], definition)
    return by_token


def _native_tokens(vocabulary: dict) -> set[str]:
    definitions = vocabulary["tokens"]
    masses = vocabulary["token_masses"]
    native = {definition["mass_token"] for definition in definitions.values()}
    model = vocabulary["name"]
    special = {"$"} if model == "ModaNovo" else set()
    assert set(masses) == native | special, f"{model}: undeclared mass token"
    assert special.isdisjoint(definitions), f"{model}: stop token declared as a modification"
    if special:
        assert float(masses["$"]) == 0, "ModaNovo stop token must have zero mass"
    by_token = _definitions_by_token(vocabulary)
    for spelling, definition in definitions.items():
        token = definition["mass_token"]
        assert definition == by_token[token], f"{model}: inconsistent alias {spelling} for {token}"
        if token in _CANONICAL:
            assert (definition["residue"], definition["site"]) == (token, "residue"), (
                f"{model}: invalid residue {token}"
            )
        if spelling != token:
            residue = definition["residue"]
            assert spelling == f"{residue}[{token.removeprefix(residue)}]", f"{model}: unknown alias {spelling}"
    return native


def _comparator_modifications(vocabulary: dict, native: set[str]) -> list[_ComparatorModification]:
    model = vocabulary["name"]
    names = _FIXED[model]
    keys = native - _CANONICAL
    assert keys == names.keys(), f"{model}: unexpected or missing modification tokens {sorted(keys ^ names.keys())}"
    modifications = []
    definitions = _definitions_by_token(vocabulary)
    for token in sorted(keys):
        name = names[token]
        definition = definitions[token]
        residue = token[0] if token[0] in _CANONICAL else ""
        site = "residue" if residue else "n_term" if token.endswith("]-") else "free"
        assert (definition["residue"], definition["site"]) == (residue, site), f"{model}: invalid site for {token}"
        category = _CATEGORY_NAMED
        if name == _COMPOUND:
            category = _CATEGORY_COMPOUND
            if site == "n_term":
                site = "compound_n_term"
        elif token == _MASS_ONLY_PHOSPHO:
            category, site = _CATEGORY_MASS_ONLY, "mass_only_free"
            assert float(vocabulary["token_masses"][token]) == 79.966331
        modifications.append(
            _ComparatorModification(model, token, name, residue, site, vocabulary["token_masses"][token], category)
        )
    return modifications


def _comparator_inventory(path: Path) -> tuple[_Summary, list[_ComparatorModification]]:
    vocabulary = json.loads(path.read_text())
    model = vocabulary["name"]
    assert model == path.stem
    source = vocabulary["source"]
    native = _native_tokens(vocabulary)
    omitted = _CANONICAL - native
    aa_count = len(_CANONICAL) - len(omitted)
    if model == "RNoVA":
        assert not omitted
        assert "C[UniMod:4]" in native
        # Native formula spellings coexist with the observed UniMod candidates in the aggregate lookup.
        native_formulas = {"K[TestMod:1]", "K[TestMod:2]", "S[TestMod:3]", "A[TestMod:4]", "C[CandidateMod:1]"}
        for token in native - _CANONICAL:
            assert token[0] in _CANONICAL, f"RNoVA: invalid residue in {token}"
            assert token in native_formulas or re.fullmatch(r"(?:\[UniMod:[1-9][0-9]*\])+", token[1:]), (
                f"RNoVA: unknown lookup token {token}"
            )
            definition = vocabulary["tokens"][token]
            assert (definition["residue"], definition["site"]) == (token[0], "residue"), (
                f"RNoVA: invalid site for {token}"
            )
        sources = f"PathSearcher + SeqFiller ({Path(source['author_module']).name}, {Path(source['catalog']).name})"
        summary = _Summary(
            model,
            "General + PTM",
            sources,
            "Open discovery",
            aa_count,
            "",
            None,
            None,
            None,
            None,
            None,
            "Base C[UniMod:4] and up to ten UniMod discoveries per dataset or pool.",
        )
        return summary, []

    missing = {"I"} if model == "Casanovo" else set() if model.startswith("InstaNovo") else {"C"}
    assert omitted == missing, f"{model}: omitted canonical amino acids {sorted(omitted)}"
    modifications = _comparator_modifications(vocabulary, native)
    names = {entry.canonical_modification_name for entry in modifications if entry.token_category == _CATEGORY_NAMED}
    compounds = sum(entry.token_category == _CATEGORY_COMPOUND for entry in modifications)
    mass_only = sum(entry.token_category == _CATEGORY_MASS_ONLY for entry in modifications)
    sites = sum(entry.site_rule in {"residue", "n_term", "compound_n_term"} for entry in modifications)
    if "path" in source:
        source_name = "/".join(Path(source["path"]).parts[-3:])
    else:
        source_name = Path(source["checkpoint"]).name
    summary = _Summary(
        model,
        "PTM specialist" if model in _SPECIALISTS else "General + PTM",
        source_name,
        "Fixed + mass-only" if mass_only else "Fixed",
        aa_count,
        "".join(sorted(omitted)),
        len(modifications),
        sites,
        len(names),
        compounds,
        mass_only,
        ", ".join(sorted(names)),
    )
    return summary, modifications


def _table(summaries: list[_Summary], shared_sites: dict[str, dict[str, str]]) -> str:
    site_note = "Site-specific entries specify a residue or terminus."
    for name, sites in shared_sites.items():
        if not name:  # Unmodified residues do not count as modification entries.
            continue
        count = {1: "One", 2: "Two"}.get(len(sites), str(len(sites)))
        residues = " and ".join(protein_letters_1to3.get(site, site) for site in sites)
        targets = " and ".join(protein_letters_1to3.get(target, target) for target in sites.values())
        verb = "shares a token" if len(sites) == 1 else "share tokens"
        site_note += f" {count} of AlphaNovo's entries, {name.lower()} {residues}, {verb} with {targets}."

    lines = [
        r"\begin{table}[htbp]",
        r"\caption{Modification vocabularies of the benchmarked sequencing models.}\label{tab:supp-vocabulary-inventory}",
        r"\centering\small",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Model & Vocabulary & Standard AAs & Mod. tokens & Site-specific entries & Named types\\",
        r"\midrule",
    ]
    for summary in summaries:
        if summary.model in {"AlphaNovo", _SPECIALISTS[0]}:
            if summary.model == _SPECIALISTS[0]:
                lines.append(r"\addlinespace")
            group = "PTM specialists" if summary.model in _SPECIALISTS else "General-purpose models"
            lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{group}}}}}\\")
        counts = (
            summary.canonical_aa_count,
            summary.modification_token_count,
            summary.site_specific_modification_entry_count,
            summary.named_modification_count,
        )
        fields = [
            _LATEX_NAMES.get(summary.model, summary.model),
            summary.mode,
            *["---" if count is None else str(count) for count in counts],
        ]
        lines.append(" & ".join(fields) + r"\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\smallskip\raggedright\footnotesize",
            "Standard AAs count distinct unmodified amino acid tokens. Each modification token counts once, including compound and mass-only tokens.",
            site_note,
            "Named types count single AlphaBase/UniMod modifications once across sites. Gln cyclization to pyroglutamate and ammonia loss count separately.",
            r"The compound N-terminal carbamylation plus ammonia loss ($+25.980$\,Da) and $\pi$-PrimeNovo-PTM's site-unrestricted phosphorylation mass token \texttt{B} ($+79.966331$\,Da) are excluded from named types.",
            r"ModaNovo's zero-mass stop token is excluded. Dashes indicate RNoVA's dataset-dependent vocabulary, with up to ten UniMod candidates selected per dataset or pool.",
            "Supplementary Data~4 lists checkpoints, site rules and individual tokens.",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _write_tsv[Record: (_Summary, _AlphaModification, _ComparatorModification)](
    path: Path, record_type: type[Record], records: list[Record]
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=[field.name for field in fields(record_type)], delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def main(
    alphanovo_alphabet: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    alphanovo_checkpoint: Annotated[str, typer.Option()],
    comparator_vocab_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output_dir: Annotated[Path, typer.Option(file_okay=False)],
) -> None:
    """Write benchmark vocabulary tables for the supplied AlphaNovo checkpoint and its comparators.

    Parameters
    ----------
    alphanovo_alphabet : pathlib.Path
        JSON alphabet saved from the evaluated checkpoint.
    alphanovo_checkpoint : str
        Checkpoint identifier to record in the summary inventory.
    comparator_vocab_dir : pathlib.Path
        Directory containing the comparator vocabulary JSON manifests.
    output_dir : pathlib.Path
        Destination for the three TSV inventories and LaTeX table.

    Examples
    --------
    From the repository root with the checkpoint campaign present::

        campaign=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite
        uv run python -m experiments.benchmark.vocabulary_inventory \\
          --alphanovo-alphabet "$campaign/config/alphabet.json" \\
          --alphanovo-checkpoint "1009357/model-epoch07-step115000-peprecall0.6207-shared-mass-basis.ckpt" \\
          --comparator-vocab-dir "$campaign/config/vocabularies" \\
          --output-dir "outputs/benchmark_report/vocabulary_inventory"
    """
    alpha, entries, shared_sites = _alphanovo_inventory(alphanovo_alphabet, alphanovo_checkpoint)
    summaries = [alpha]
    comparator_tokens = []
    for model in _MODELS:
        summary, tokens = _comparator_inventory(comparator_vocab_dir / f"{model}.json")
        summaries.append(summary)
        comparator_tokens.extend(tokens)
    assert len(summaries) == len({summary.model for summary in summaries}) == len(_MODELS) + 1
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_tsv(output_dir / "model_vocabulary_summary.tsv", _Summary, summaries)
    _write_tsv(output_dir / "alphanovo_modifications.tsv", _AlphaModification, entries)
    _write_tsv(output_dir / "comparator_modification_tokens.tsv", _ComparatorModification, comparator_tokens)
    (output_dir / "vocabulary_inventory_table.tex").write_text(_table(summaries, shared_sites))


if __name__ == "__main__":
    typer.run(main)
