"""Link UHGP100 proteins to their UHGP90 representatives through catalogue membership.

The UHGP membership TSVs list each original protein next to the representative
of its cluster. A UHGP100 protein carrying an eligible peptide is a
representative in the UHGP-100 table; each of its original members is looked up
in the UHGP-90 table. Protein identifiers are literal FASTA first tokens, and
sequence similarity never substitutes for membership.

Outputs are the queried proteins, their original members, the member to
representative links, per-protein coverage of those joins, original members
assigned to more than one representative, and the FASTA records of linked
members and representatives.
"""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

MEMBERSHIP_COLUMNS = ["representative_id", "original_member_id"]
LINK_SCHEMA = pa.schema([(name, pa.string()) for name in ("member_id", "representative_id", "original_member_id")])
COVERAGE_SCHEMA = pa.schema(
    [
        ("member_id", pa.string()),
        *[
            (name, pa.int64())
            for name in ("original_members", "self_rows", "linked_original_members", "representative_links")
        ],
        ("status", pa.string()),
    ]
)
CONFLICT_SCHEMA = pa.schema([("original_member_id", pa.string()), ("representative_count", pa.int64())])
TSV_BLOCK_BYTES = 256 * 1024**2


def _write(table: pd.DataFrame, path: Path, schema: pa.Schema) -> None:
    pq.write_table(pa.Table.from_pandas(table[schema.names], schema=schema, preserve_index=False), path)


def _membership(path: Path, column: str, values: pd.Series) -> pd.DataFrame:
    """Stream a headerless membership TSV and keep distinct rows whose ``column`` is in ``values``."""
    selected = pa.array(values.unique(), type=pa.string())
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(column_names=MEMBERSHIP_COLUMNS, block_size=TSV_BLOCK_BYTES),
        parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=pacsv.ConvertOptions(column_types=dict.fromkeys(MEMBERSHIP_COLUMNS, pa.string())),
    )
    batches = [batch.filter(pc.is_in(batch.column(column), value_set=selected)) for batch in reader]
    table = pa.Table.from_batches(batches, schema=reader.schema).to_pandas()
    return table.drop_duplicates().reset_index(drop=True)


def _extract_fasta(source: Path, wanted: set[str], destination: Path) -> None:
    found = set()
    selected = False
    with source.open() as handle, destination.open("w") as output:
        for line in handle:
            if line.startswith(">"):
                identifier = line[1:].split()[0]
                selected = identifier in wanted
                if selected:
                    if identifier in found:
                        raise ValueError(f"Multiple protein records for linked ID {identifier!r}: {source}")
                    found.add(identifier)
            if selected:
                output.write(line)
    if missing := wanted - found:
        raise ValueError(f"Missing linked protein IDs in {source}: {sorted(missing)[:5]}")


def _coverage(queries: pd.Series, originals: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    coverage = pd.DataFrame({"member_id": queries})
    counts = {
        "original_members": originals.groupby("member_id").size(),
        "self_rows": originals.loc[originals.member_id.eq(originals.original_member_id)].groupby("member_id").size(),
        "linked_original_members": links[["member_id", "original_member_id"]]
        .drop_duplicates()
        .groupby("member_id")
        .size(),
        "representative_links": links[["member_id", "representative_id"]].drop_duplicates().groupby("member_id").size(),
    }
    for name, values in counts.items():
        coverage[name] = coverage.member_id.map(values).fillna(0).astype("int64")
    coverage["status"] = "complete"
    coverage.loc[coverage.linked_original_members.ne(coverage.original_members), "status"] = (
        "incomplete_original_member_join"
    )
    coverage.loc[coverage.self_rows.ne(1), "status"] = "missing_uhgp100_self_membership"
    coverage.loc[coverage.original_members.eq(0), "status"] = "missing_uhgp100_membership"
    return coverage


def join_membership_tables(
    *, membership90: Path, membership100: Path, eligible: Path, hits: Path, output: Path
) -> None:
    """Join the UHGP100 proteins of eligible peptides to their UHGP90 representatives.

    Parameters
    ----------
    membership90, membership100 : Path
        Headerless TSVs with representative and original-member columns.
    eligible : Path
        Parquet table of peptides in UHGP100 but absent from the baseline (``norm``).
    hits : Path
        Parquet table of UHGP100 peptide matches (``norm``, ``protein_id``).
    output : Path
        Directory receiving ``queries``, ``originals``, ``links``, ``coverage`` and ``conflicts`` tables.
    """
    norms = pd.read_parquet(eligible, columns=["norm"])["norm"]
    hit_table = pd.read_parquet(hits, columns=["norm", "protein_id"])
    queries = pd.Series(sorted(hit_table.loc[hit_table.norm.isin(norms), "protein_id"].unique()), dtype=object)
    _write(pd.DataFrame({"member_id": queries}), output / "queries.parquet", pa.schema([("member_id", pa.string())]))
    originals = _membership(membership100, "representative_id", queries)
    originals = originals.rename(columns={"representative_id": "member_id"})
    originals = originals.sort_values(["member_id", "original_member_id"], ignore_index=True)
    membership90_rows = _membership(membership90, "original_member_id", originals.original_member_id)
    links = originals.merge(membership90_rows, on="original_member_id")
    links = links.drop_duplicates().sort_values(LINK_SCHEMA.names, ignore_index=True)
    _write(links, output / "links.parquet", LINK_SCHEMA)
    _write(_coverage(queries, originals, links), output / "coverage.parquet", COVERAGE_SCHEMA)
    representative_counts = (
        links[["original_member_id", "representative_id"]].drop_duplicates().groupby("original_member_id").size()
    )
    conflicts = representative_counts[representative_counts > 1].rename("representative_count").reset_index()
    _write(conflicts, output / "conflicts.parquet", CONFLICT_SCHEMA)


def extract_links(  # noqa: PLR0913 -- separate membership tables, FASTAs and peptide tables
    *,
    hits: Path,
    eligible: Path,
    membership90: Path,
    membership100: Path,
    fasta90: Path,
    output: Path,
) -> None:
    """Join every original member of each queried UHGP100 cluster to UHGP90 and extract both proteins.

    Parameters
    ----------
    hits, eligible : Path
        Parquet tables of UHGP100 peptide matches and peptides absent from the baseline.
    membership90, membership100 : Path
        Headerless TSVs with representative and original-member columns.
    fasta90 : Path
        Searched UHGP90 FASTA supplying linked representative sequences.
    output : Path
        New directory for membership links and linked protein sequences.
    """
    output.mkdir(parents=True)
    join_membership_tables(
        membership90=membership90, membership100=membership100, eligible=eligible, hits=hits, output=output
    )
    representatives = set(pd.read_parquet(output / "links.parquet", columns=["representative_id"]).representative_id)
    _extract_fasta(fasta90, representatives, output / "representatives.fasta")
