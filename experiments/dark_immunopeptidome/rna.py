"""Compare supplied gene CPM with frozen peptide source assignments for Figure 6."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alphanovo.utils.fasta_mapping import read_fasta_records
from experiments.dark_immunopeptidome import mpnst_dia

GROUP_ORDER = ("All expressed", "Canonical", "Noncanonical")
_ENSEMBL_ID = re.compile(r"ENS[GTP]\d+(?:\.\d+)?(?:_PAR_Y)?")
_GENE_FIELD = re.compile(r"(?:^|[|\s])GN=([^|\s]+)")
_ATTRIBUTES = re.compile(r'(\w+) "([^"]*)"')
_CANONICAL_HEADER = re.compile(r"^(?:sp\||tr\||NP_|ENSP\d)")
_ALPHANOVO_ID = re.compile(r"alphanovo_\w+")
_CANDIDATE_COLUMNS = ("peptide", "population", "source", "accession", "source_accession", "gene_token", "source_cds")


def stable_identifier(identifier: str) -> str:
    """Remove an Ensembl version while retaining pseudoautosomal and gene-symbol suffixes."""
    if _ENSEMBL_ID.fullmatch(identifier):
        return re.sub(r"\.\d+", "", identifier)
    return identifier


@dataclass
class GeneReference:
    """GENCODE genes and all recorded identifier-to-gene associations."""

    genes: pd.DataFrame
    aliases: dict[str, frozenset[str]]

    def resolve(self, identifier: str) -> frozenset[str]:
        """Return every supported gene for an identifier; an absent relation stays absent."""
        return self.aliases.get(identifier, self.aliases.get(stable_identifier(identifier), frozenset()))


@dataclass
class RNAComparison:
    """Plot values, retained relations, exclusion audits and input provenance."""

    values: pd.DataFrame
    gene_means: pd.DataFrame
    associations: pd.DataFrame
    peptide_audit: pd.DataFrame
    group_audit: pd.DataFrame


@dataclass
class RNASources:
    """Search outputs and source-match tables that the RNA comparison reads."""

    report: Path
    reference_fasta: Path
    manifest: Path
    variant_matches: Path
    phase1_fasta: Path


def accepted_report(matrix: pd.DataFrame, report_path: Path, settings: dict) -> pd.DataFrame:
    """Read candidate protein IDs only from recorded accepted DIA rows in the frozen populations."""
    assert not matrix.peptide.duplicated().any()
    report = mpnst_dia.read_report(report_path, settings["max_pep"], settings["min_length"])
    report = report.merge(matrix, on="peptide", how="inner", validate="many_to_one")
    assert report.well.isin([well for pair in settings["cell_line_wells"].values() for well in pair]).all()
    accepted = np.array([bool(row[row["well"]]) for row in report.to_dict("records")])
    report = report.loc[accepted & report.population.isin(GROUP_ORDER[1:])]
    return report[["peptide", "population", "Protein.Ids"]].drop_duplicates(ignore_index=True)


def _header_tokens(header: str) -> tuple[str, ...]:
    identifiers = _ENSEMBL_ID.findall(header)
    symbols = _GENE_FIELD.findall(header)
    return tuple(dict.fromkeys([*identifiers, *symbols]))


def _manifest_accessions(report: pd.DataFrame, manifest: dict) -> dict[str, list[str]]:
    accessions = {}
    for identifier in report["Protein.Ids"].str.split(";").explode().unique():
        match = _ALPHANOVO_ID.search(identifier)
        if match is None:
            continue
        entry = manifest[match.group()]
        assert entry["class"] in {"noncanonical", "novel"}
        sources = set(entry["noncanonical_proteins"]) if entry["class"] == "noncanonical" else set()
        if entry["class"] == "noncanonical" and entry["matched_protein"] is not None:
            sources.add(entry["matched_protein"])
        accessions[identifier] = sorted(sources)
    return accessions


def _header_rows(path: Path, ids: set[str]) -> list[dict]:
    assert path.is_file()
    source_reference = str(path.resolve())
    rows = []
    for header, _ in read_fasta_records(path):
        token = header.split()[0]
        aliases = {token}
        if token.startswith(("sp|", "tr|")):
            aliases.add(token.split("|")[1])
        if "riboseqorf" in token or "norep" in token:
            aliases.add(token.split(":")[0])
            tokens = (token.split(":")[1],)
        else:
            tokens = _header_tokens(header)
        for accession in sorted(ids & aliases):
            rows.extend(
                {
                    "accession": accession,
                    "gene_token": gene_token,
                    "canonical_cds": bool(_CANONICAL_HEADER.match(header)),
                    "source_reference": source_reference,
                }
                for gene_token in (tokens or ("",))
            )
    return rows


def extract_orf_gene_map(
    output_path: Path,
    matrix: pd.DataFrame,
    ms_results: Path,
    sources: RNASources,
    settings: dict,
) -> pd.DataFrame:
    """Extract existing ORF/protein header gene assignments for supported accepted candidates."""
    report = accepted_report(matrix, sources.report, settings)
    manifest = json.loads(sources.manifest.read_text())
    hits = pd.read_csv(ms_results / "phase1_orf_hits.csv", keep_default_na=False)
    expanded = _manifest_accessions(report, manifest)
    ids = set(report["Protein.Ids"].str.split(";").explode()) | set(hits.orf)
    ids.update(accession for sources in expanded.values() for accession in sources)
    rows = _header_rows(sources.reference_fasta, ids) + _header_rows(sources.phase1_fasta, ids)
    columns = ["accession", "gene_token", "canonical_cds", "source_reference"]
    table = pd.DataFrame(rows, columns=columns).drop_duplicates(ignore_index=True)
    assert not table.empty
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, sep="\t", index=False)
    return table


def source_gene_candidates(report: pd.DataFrame, manifest: dict, records: pd.DataFrame) -> pd.DataFrame:
    """Join every accepted source accession to its recorded gene aliases, retaining unresolved relations."""
    expanded = _manifest_accessions(report, manifest)
    mapped = set(records.accession)
    cds = set(records.loc[records.canonical_cds, "accession"])
    rows = []
    for peptide, population, identifiers in report[["peptide", "population", "Protein.Ids"]].itertuples(
        index=False, name=None
    ):
        for identifier in identifiers.split(";"):
            canonical = population == mpnst_dia.CANONICAL
            if canonical:
                if identifier not in cds and mpnst_dia.identifier_kind(identifier, set()) != "canonical":
                    continue
                accessions = [identifier]
            elif identifier in expanded:
                accessions = expanded[identifier]
            elif identifier in mapped:
                accessions = [identifier]
            else:
                continue
            source = "extension manifest" if not canonical and identifier in expanded else "DIA reference"
            rows.extend((peptide, population, source, identifier, accession) for accession in accessions)
    sources = pd.DataFrame(rows, columns=_CANDIDATE_COLUMNS[:5])
    headers = records[["accession", "gene_token", "canonical_cds"]].rename(
        columns={"accession": "source_accession", "canonical_cds": "source_cds"}
    )
    eligible = pd.concat(
        [
            headers.assign(population=mpnst_dia.NONCANONICAL),
            headers.loc[headers.source_cds].assign(population=mpnst_dia.CANONICAL),
        ]
    )
    candidates = sources.merge(eligible, on=["source_accession", "population"], how="left", sort=False)
    candidates["gene_token"] = candidates.gene_token.fillna("")
    candidates["source_cds"] = candidates.source_cds.eq(other=True) | candidates.population.eq(mpnst_dia.CANONICAL)
    return candidates.loc[:, _CANDIDATE_COLUMNS]


def _recorded_hit_candidates(matrix: pd.DataFrame, hits: pd.DataFrame, variants: pd.DataFrame) -> pd.DataFrame:
    population = matrix.set_index("peptide").population
    rows = []
    for source, table, accession in (
        ("phase-1 ORF", hits, "orf"),
        ("recorded SNV", variants.loc[variants.detected_in_line], "model"),
    ):
        selected = table.loc[table.peptide.isin(set(population[population.eq("Noncanonical")].index))]
        rows.extend(
            {
                "peptide": row["peptide"],
                "population": "Noncanonical",
                "accession": row[accession],
                "source_accession": row[accession],
                "source": source,
                "gene_token": gene_token,
                "source_cds": source == "recorded SNV" and row["source"] == "gencode_canonical",
            }
            for row in selected.to_dict("records")
            for gene_token in tuple(dict.fromkeys([row["gene"], *_ENSEMBL_ID.findall(row[accession])]))
        )
    return pd.DataFrame(rows, columns=_CANDIDATE_COLUMNS)


def prepare_rna(  # noqa: PLR0913
    *,
    rna_dir: Path,
    gene_reference: Path,
    orf_gene_map: Path,
    matrix: pd.DataFrame,
    ms_results: Path,
    output_dir: Path,
    sources: RNASources,
    settings: dict,
) -> RNAComparison:
    """Export Figure 6 RNA values and coverage from explicit expression and recorded source inputs."""
    cpm, samples = read_cpm(rna_dir, settings["rna_sample_count"])
    reference = read_gene_reference(gene_reference)
    report = accepted_report(matrix, sources.report, settings)
    manifest = json.loads(sources.manifest.read_text())
    records = pd.read_csv(orf_gene_map, sep="\t", keep_default_na=False)
    phase1_path = ms_results / "phase1_orf_hits.csv"
    hits = pd.read_csv(phase1_path, keep_default_na=False)
    variants = pd.read_csv(sources.variant_matches, keep_default_na=False)
    candidates = pd.concat(
        [
            source_gene_candidates(report, manifest, records),
            _recorded_hit_candidates(matrix, hits, variants),
        ],
        ignore_index=True,
    ).drop_duplicates(ignore_index=True)
    comparison = compare_genes(cpm, samples, reference, matrix, candidates, settings["rna_sample_count"])
    _write_comparison(comparison, output_dir)
    return comparison


def _write_comparison(comparison: RNAComparison, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    exports = {
        "values": comparison.values,  # noqa: PD011
        "gene_means": comparison.gene_means,
        "associations": comparison.associations,
        "peptide_audit": comparison.peptide_audit,
        "group_audit": comparison.group_audit,
    }
    for name, table in exports.items():
        table.to_csv(output_dir / f"rna_{name}.csv", index=False)


def _gtf_reference(path: Path) -> tuple[list[dict], dict[str, set[str]]]:
    rows, aliases = [], defaultdict(set)
    records = pd.read_csv(
        path,
        sep="\t",
        comment="#",
        header=None,
        dtype=str,
        keep_default_na=False,
        usecols=[2, 8],
        names=["feature", "attributes"],
    )
    for feature, attributes in records.loc[records.feature.isin(["gene", "transcript", "CDS"])].itertuples(
        index=False, name=None
    ):
        attrs = dict(_ATTRIBUTES.findall(attributes))
        gene = stable_identifier(attrs["gene_id"])
        for key in ("gene_id", "gene_name", "transcript_id", "protein_id"):
            if key in attrs:
                aliases[attrs[key]].add(gene)
                aliases[stable_identifier(attrs[key])].add(gene)
        if feature == "gene":
            rows.append({"gene_id": gene, "gene_name": attrs["gene_name"], "gene_type": attrs["gene_type"]})
    assert rows, f"No gene records in {path}"
    return rows, aliases


def read_gene_reference(path: Path) -> GeneReference:
    """Read gene, transcript and protein aliases from the GENCODE GTF."""
    assert path.is_file()
    rows, aliases = _gtf_reference(path)
    genes = pd.DataFrame(rows).drop_duplicates()
    assert not genes.gene_id.duplicated().any(), "GENCODE gene IDs have conflicting reference annotations"
    assert set(genes.gene_id) == set().union(*aliases.values())
    return GeneReference(genes, {key: frozenset(value) for key, value in aliases.items()})


def gene_means(
    cpm: pd.DataFrame, samples: tuple[str, ...], reference: GeneReference, sample_count: int = 12
) -> pd.DataFrame:
    """Calculate one arithmetic gene mean from all supplied samples without renormalization."""
    assert len(samples) == sample_count, f"Expected {sample_count} samples, received {len(samples)}"
    assert len(set(samples)) == len(samples)
    table = cpm.copy().rename(columns={"gene_id": "input_gene_id"})
    table["gene_id"] = table.input_gene_id.astype(str).map(stable_identifier)
    if table.gene_id.duplicated().any():
        raise ValueError("CPM contains duplicate stable gene IDs; no additional gene aggregation is authorized")
    values = table.loc[:, samples].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all() or values.lt(0).any().any():
        raise ValueError("Supplied CPM must be nonnegative and finite in every sample")
    table["mean_cpm"] = values.mean(axis=1, skipna=False)
    table["sample_count"] = len(samples)
    table["expressed"] = table.mean_cpm.gt(0)
    names = reference.genes.set_index("gene_id").gene_name
    table["gene_name"] = table.gene_id.map(names).fillna("")
    table["in_gene_reference"] = table.gene_id.isin(set(names.index))
    return table


def read_cpm(rna_dir: Path, sample_count: int = 12) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Read the supplied per-sample gene CPM files without changing their values."""
    assert rna_dir.is_dir()
    paths = tuple(sorted(rna_dir.glob("*.genes.CPM.tsv")))
    assert len(paths) == sample_count, f"Expected {sample_count} supplied CPM files in {rna_dir}; found {len(paths)}"
    series = []
    for path in paths:
        table = pd.read_csv(path, sep="\t", keep_default_na=False)
        assert table.columns.tolist() == ["gene_id", "CPM"], f"Unexpected CPM columns in {path}"
        assert not table.gene_id.duplicated().any(), f"Duplicate gene IDs in {path}"
        values = table.set_index("gene_id").CPM.rename(path.name.removesuffix(".genes.CPM.tsv"))
        if series:
            assert set(values.index) == set(series[0].index), f"CPM gene population differs in {path}"
        series.append(values)
    combined = pd.concat(series, axis=1, join="outer", sort=False).reset_index()
    samples = tuple(values.name for values in series)
    return combined, samples


def _resolve_associations(candidates: pd.DataFrame, reference: GeneReference, means: pd.DataFrame) -> pd.DataFrame:
    rows = []
    names = reference.genes.set_index("gene_id").gene_name
    expression = means.set_index("gene_id").mean_cpm
    for candidate in candidates.to_dict("records"):
        genes = reference.resolve(str(candidate["gene_token"]))
        for gene in sorted(genes) if genes else [""]:
            mean = expression.get(gene, np.nan)
            rows.append(
                {
                    **candidate,
                    "gene_id": gene,
                    "gene_name": names.get(gene, ""),
                    "mean_cpm": mean,
                    "resolved": bool(gene),
                    "has_rna": bool(gene) and gene in expression,
                    "expressed": bool(gene) and pd.notna(mean) and mean > 0,
                }
            )
    columns = [*_CANDIDATE_COLUMNS, "gene_id", "gene_name", "mean_cpm", "resolved", "has_rna", "expressed"]
    return pd.DataFrame(rows, columns=columns).drop_duplicates(ignore_index=True)


def _peptide_audit(matrix: pd.DataFrame, associations: pd.DataFrame) -> pd.DataFrame:
    audit = matrix.loc[matrix.population.isin(GROUP_ORDER[1:]), ["peptide", "population"]].copy()
    counts = {}
    conditions = {
        "resolved_genes": associations.resolved,
        "rna_genes": associations.resolved & associations.has_rna,
        "expressed_genes": associations.expressed,
        "zero_expression_genes": associations.resolved & associations.has_rna & ~associations.expressed,
        "missing_rna_genes": associations.resolved & ~associations.has_rna,
    }
    for name, mask in conditions.items():
        counts[name] = associations.loc[mask].groupby("peptide", sort=False).gene_id.nunique()
    for name, count in counts.items():
        audit[name] = audit.peptide.map(count).fillna(0).astype(int)
    audit["unmapped"] = audit.resolved_genes.eq(0)
    audit["included"] = audit.expressed_genes.gt(0)
    audit["reason"] = np.select(
        [audit.included, ~audit.peptide.isin(associations.peptide), audit.unmapped, audit.rna_genes.eq(0)],
        ["included", "no_supported_assignment", "unresolved_gene", "missing_rna"],
        default="zero_expression",
    )
    return audit


def _group_values(means: pd.DataFrame, associations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    values, audit = [], []
    for group in GROUP_ORDER:
        genes = (
            set(means.gene_id)
            if group == GROUP_ORDER[0]
            else set(associations.loc[associations.population.eq(group) & associations.resolved, "gene_id"])
        )
        subset = means.loc[means.gene_id.isin(genes)]
        plotted = subset.loc[subset.expressed, ["gene_id", "gene_name", "mean_cpm", "sample_count"]]
        values.append(plotted.assign(group=group))
        audit.append(
            {
                "group": group,
                "candidate_genes": len(genes),
                "genes_with_rna": len(subset),
                "excluded_zero_genes": int((~subset.expressed).sum()),
                "missing_rna_genes": len(genes - set(subset.gene_id)),
                "plotted_genes": len(plotted),
                "median_cpm": plotted.mean_cpm.median(),
                "q1_cpm": plotted.mean_cpm.quantile(0.25),
                "q3_cpm": plotted.mean_cpm.quantile(0.75),
            }
        )
    return pd.concat(values, ignore_index=True), pd.DataFrame(audit)


def compare_genes(  # noqa: PLR0913
    cpm: pd.DataFrame,
    samples: tuple[str, ...],
    reference: GeneReference,
    matrix: pd.DataFrame,
    candidates: pd.DataFrame,
    sample_count: int = 12,
) -> RNAComparison:
    """Resolve frozen sources and compare distinct expressed genes, permitting group overlap."""
    assert not matrix.peptide.duplicated().any()
    means = gene_means(cpm, samples, reference, sample_count)
    associations = _resolve_associations(candidates, reference, means)
    values, group_audit = _group_values(means, associations)
    peptide_audit = _peptide_audit(matrix, associations)
    return RNAComparison(values, means, associations, peptide_audit, group_audit)
