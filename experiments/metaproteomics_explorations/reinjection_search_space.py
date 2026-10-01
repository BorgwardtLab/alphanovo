"""Native reference digestion with intact, non-protein-terminal AlphaNovo inputs."""

import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from alphanovo.cli.extend_fasta import _append_to_fasta
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.pooled_comparison import _copy_verified
from experiments.metaproteomics_explorations.reinjection_runtime import validate_search_runtime
from experiments.metaproteomics_explorations.validation import require as _require
from scripts.dda_search import peptide_inputs

app = typer.Typer(add_completion=False)
BOUNDARY = peptide_inputs.BOUNDARY
NATIVE_ADAPTER = peptide_inputs.ADAPTER_SOURCE
NATIVE_DIGEST_EXPORTER = Path(__file__).with_name("NativeSearchSpace.java")
REFERENCE_COMPONENT = Path("provenance/intact_search/REFERENCE_COMPONENT.json")
POLICY = {
    "search_type": "DDA/FragPipe",
    "digestion": "native reference digestion unchanged; intact AlphaNovo targets and decoys ignore internal cleavage sites and missed-cleavage limits; both use native length and bare-residue mass bounds before water and modifications",
    "artificial_n_boundary": "XK: nonsearchable unknown residue followed by an enzymatic K boundary",
    "artificial_c_boundary": "AlphaNovo entry end bounds the intact peptide, not a biological protein terminus",
    "candidate_terminal_chemistry": "no protein-N-terminal acetylation or initiator-methionine clipping",
    "decoys": "Philosopher on unencoded additions, then identical XK encoding on targets and decoys",
    "reference": "reuse the existing common reference target and target-decoy components unchanged",
    "deduplication": "native engine peptide/form deduplication with exact intact parent occurrences retained",
    "counting": "accepted observations first; reference/shared precedence, AN-only, explicit unresolved; AlphaNovo support requires an offered intact form, never a substring accession",
}
PRODUCT_SCHEMA = pa.schema(
    [
        ("candidate_id", pa.string()),
        ("protein_id", pa.string()),
        ("parent_sequence", pa.string()),
        ("sequence", pa.string()),
        ("parent_start0", pa.int64()),
        ("parent_end0", pa.int64()),
        ("search_start0", pa.int64()),
        ("search_end0", pa.int64()),
        ("protein_nterm", pa.bool_()),
        ("full_length", pa.bool_()),
        ("searchable", pa.bool_()),
        ("native_oxidation_sites", pa.string()),
        ("native_form_masses", pa.string()),
    ]
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _record(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _state(path: Path) -> dict:
    stat = path.stat()
    return {"inode": stat.st_ino, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def _parameters(path: Path) -> dict[str, str]:
    return {
        key.strip(): value.split("#", 1)[0].strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "=" in line
        for key, value in [line.split("=", 1)]
    }


def _component(identity: dict) -> dict:
    path = Path(identity["path"])
    before = _state(path)
    digest = hashlib.sha256()
    records = decoys = 0
    carry = b""
    first = True
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
            if first:
                _require(bool(block.startswith(b">")), "Reference FASTA does not start with a record")
                records += 1
                decoys += int(block.startswith(b">" + dda.DECOY_PREFIX.encode()))
                first = False
            joined = carry + block
            records += joined.count(b"\n>") - carry.count(b"\n>")
            marker = b"\n>" + dda.DECOY_PREFIX.encode()
            decoys += joined.count(marker) - carry.count(marker)
            carry = joined[-len(marker) :]
    _require(
        records
        and digest.hexdigest() == identity["sha256"]
        and (before["size"] == identity["size"])
        and (_state(path) == before),
        "Common reference changed during construction audit",
    )
    return {
        "identity": identity,
        "physical_state": before,
        "records": records,
        "targets": records - decoys,
        "decoys": decoys,
    }


def _policy(root: Path) -> dict:
    path = root / REFERENCE_COMPONENT
    value = _load(path)
    _require(
        value["status"] == "complete" and value["policy"] == POLICY,
        "Matched search construction has not been frozen",
    )
    dda._validate_file_identity(value["preflight"], "matched construction preflight")
    dda._validate_file_identity(value["runtime"], "matched construction runtime")
    dda._validate_file_identity(value["boundary_proof"], "native terminal-boundary proof")
    for name in (
        "native_adapter",
        "native_digest_exporter",
        "native_exporter_proof",
        "native_digest",
        "native_digest_export",
    ):
        dda._validate_file_identity(value[name], f"matched construction {name}")
    for component in value["reference"].values():
        _require(
            _state(Path(component["identity"]["path"])) == component["physical_state"],
            "Common reference component changed",
        )
    return value


def _validate_native_construction(*, proof: dict, proof_path: dict, runtime: dict) -> tuple:
    adapter_path = proof_path.with_name("NATIVE_ADAPTER_SHARED_JAVA_22_PROOF.json")
    export_path = proof_path.with_name("NATIVE_DIGEST_22_EXPORT_PROOF.json")
    adapter, export = _load(adapter_path), _load(export_path)
    dda._validate_file_identity(adapter["actual_native_bare_mass_proof"], "native bare-mass boundary evidence")
    mass_proof = _load(Path(adapter["actual_native_bare_mass_proof"]["path"]))
    native_exporter = dda._file_identity(NATIVE_DIGEST_EXPORTER)
    peptide_inputs.validate_engine(Path(runtime["tools"]["msfragger"]["path"]))
    _require(
        adapter["inputs_before"]["java"] == runtime["tools"]["java"]
        and mass_proof["inputs_before"]["java"] == runtime["tools"]["java"]
        and (export["runtime_java"] == runtime["tools"]["java"]),
        "Native construction proof used another Java runtime",
    )
    for evidence in (adapter, export, mass_proof):
        _require(
            evidence["status"] == "complete"
            and evidence["inputs_before"] == evidence["inputs_after"]
            and (evidence["inputs_before"]["engine"] == runtime["tools"]["msfragger"])
            and (evidence["inputs_before"]["producer"] == native_exporter),
            "Native construction proof is incomplete or uses another producer",
        )
        for identity in [*evidence["inputs_before"].values(), evidence["output"], evidence["log"]]:
            dda._validate_file_identity(identity, "native construction evidence")
    _require(
        adapter["comparison"] == dda._file_identity(proof_path)
        and adapter["native_digest_export_proof"] == dda._file_identity(export_path)
        and (adapter["forms"] == proof["encoded_forms"])
        and all(
            adapter[field] is True
            for field in (
                "identical_native_sequence_and_oxidation_sites",
                "identical_native_neutral_masses",
                "all_parent_coordinates_exact",
                "all_artificial_acetyl_absent",
            )
        ),
        "Native adapter does not preserve the proved searchable parent products",
    )
    _require(
        bool(
            all(
                mass_proof[field] is True
                for field in (
                    "bare_below_fixed_above_lower_excluded",
                    "bare_inside_fixed_above_upper_included",
                    "native_U_and_O_searchable",
                )
            )
        ),
        "Native digestion mass and residue boundaries have not been proved",
    )
    dda._validate_file_identity(export["actual_search_parameters"], "executed baseline parameters")
    native_digest = _load(Path(export["output"]["path"]))
    screen.validate_native_digest(native_digest, screen.ScreenSettings())
    _require(
        native_digest["origin"] == export["inputs_before"],
        "Native digestion definition differs from its engine export",
    )
    return adapter_path, export_path, export, native_exporter


@app.command()
def audit_reference(root: Path) -> None:
    """Freeze compatibility of the completed baselines with matched additions.

    Parameters
    ----------
    root : Path
        Existing reinjection workspace; historical completion records are not edited.
    """
    preflight_path = root / "preflight/COMPLETE.json"
    preflight = _load(preflight_path)
    runtime_path = validate_search_runtime(root)
    runtime = _load(Path(runtime_path["path"]))
    proof_path = root / "provenance/search_handoff/native_boundary/REAL_SHARED_JAVA_22_COMPARISON.json"
    proof = _load(proof_path)
    _require(
        proof["same_exact_forms"] is True
        and (not proof["encoded_forms"] < 1)
        and (proof["encoded_forms"] == proof["control_forms"])
        and (not proof["extra_encoded"])
        and (not proof["missing_encoded"])
        and (proof["inputs_before"] == proof["inputs_after"]),
        "Native boundary equivalence is not established",
    )
    _require(
        proof["inputs_before"]["engine"] == runtime["tools"]["msfragger"]
        and proof["inputs_before"]["java"] == runtime["tools"]["java"],
        "Boundary proof used another search runtime",
    )
    for identity in [
        *proof["inputs_before"].values(),
        *proof["outputs"].values(),
        *proof["configuration_outputs"].values(),
    ]:
        dda._validate_file_identity(identity, "native boundary evidence")
    adapter_path, export_path, export, native_exporter = _validate_native_construction(
        proof=proof, proof_path=proof_path, runtime=runtime
    )
    baselines = {}
    common = None
    parameters = None
    for fold in ("A", "B", "C"):
        database_path = root / f"databases/{fold}/standard/COMPLETE.json"
        search_path = root / f"searches/{fold}/standard/COMPLETE.json"
        database, search = _load(database_path), _load(search_path)
        _require(
            search["settings"] == preflight["settings"]
            and search["database"] == dda._file_identity(database_path)
            and (database["binding"]["preflight"] == dda._file_identity(preflight_path))
            and (search["heldout_runs"] == preflight["folds"][fold]["heldout"]),
            "Existing baseline does not match the frozen comparison",
        )
        workflow = _parameters(Path(search["workflow"]["path"]))
        expected = dict(preflight["settings"]["workflow"])
        expected["database.db-path"] = database["outputs"]["decoys"]["path"]
        _require(workflow == expected, "Existing baseline workflow differs from frozen settings")
        actual_params = database_path.parents[3] / f"searches/{fold}/standard/fragger.params"
        actual = _parameters(actual_params)
        _require(
            actual.pop("database_name") == database["outputs"]["decoys"]["path"],
            "Executed engine used a different reference",
        )
        actual.pop("num_threads")
        if parameters is None:
            parameters = actual
            common = database["outputs"]
        _require(
            actual == parameters
            and (not any(database["outputs"][key]["sha256"] != common[key]["sha256"] for key in ("fasta", "decoys"))),
            "Baseline searches do not share one reference and chemistry",
        )
        baselines[fold] = {
            "database": dda._file_identity(database_path),
            "search": dda._file_identity(search_path),
            "parameters": dda._file_identity(actual_params),
            "compatible": True,
        }
    exported_parameters = _parameters(Path(export["inputs_before"]["parameters"]["path"]))
    for key in ("database_name", "num_threads"):
        exported_parameters.pop(key)
    _require(exported_parameters == parameters, "Native construction proof changed scientific search parameters")
    reference = {key: _component(common[key]) for key in ("fasta", "decoys")}
    _require(
        not reference["fasta"]["decoys"] and reference["fasta"]["targets"] == reference["decoys"]["targets"],
        "Reference target and search components disagree",
    )
    value = {
        "status": "complete",
        "policy": POLICY,
        "preflight": dda._file_identity(preflight_path),
        "settings": preflight["settings"],
        "runtime": runtime_path,
        "boundary_proof": dda._file_identity(proof_path),
        "reference": reference,
        "native_adapter": dda._file_identity(NATIVE_ADAPTER),
        "native_digest_exporter": native_exporter,
        "native_exporter_proof": dda._file_identity(adapter_path),
        "native_digest": export["output"],
        "native_digest_export": dda._file_identity(export_path),
        "baselines": baselines,
        "engine_parameters": parameters,
        "producer": dda._file_identity(Path(__file__)),
    }
    _record(root / REFERENCE_COMPONENT, value)
    for baseline in baselines.values():
        database = _load(Path(baseline["database"]["path"]))
        publish_construction(
            root,
            database,
            {
                "reference_component_unchanged": True,
                "additions": {"targets": 0, "decoys": 0},
                "search_reuse": baseline,
            },
        )


def publish_construction(root: Path, database: dict, construction: dict) -> None:
    """Bind a prospective compatibility audit without rewriting a completed search.

    Parameters
    ----------
    root : Path
        Experiment workspace.
    database : dict
        Actual immutable database completion record.
    construction : dict
        Measured construction evidence and generated search-space counts.
    """
    policy = _policy(root)
    _require(construction["reference_component_unchanged"] is True, "Augmented search changed the common reference")
    fold, arm = database["binding"]["fold"], database["binding"]["arm"]
    _record(
        root / f"provenance/intact_search/search_construction/{fold}/{arm}.json",
        {
            "status": "complete",
            "policy": POLICY,
            "settings": policy["settings"],
            "common_reference": dda._file_identity(root / REFERENCE_COMPONENT),
            "database_binding": database["binding"],
            "database_outputs": database["outputs"],
            "construction": construction,
            "producer": dda._file_identity(Path(__file__)),
        },
    )


def validate_search_construction(database: dict, settings: dict) -> dict:
    """Require a bound matched-construction audit before search reuse or attribution.

    Parameters
    ----------
    database : dict
        Existing database completion record, never rewritten for an audit.
    settings : dict
        Frozen selection, search and acceptance settings.

    Returns
    -------
    dict
        Validated construction audit.
    """
    binding = database["binding"]
    root = Path(binding["preflight"]["path"]).parent.parent
    path = root / f"provenance/intact_search/search_construction/{binding['fold']}/{binding['arm']}.json"
    audit = _load(path)
    _require(
        audit["status"] == "complete"
        and audit["policy"] == POLICY
        and (audit["settings"] == settings)
        and (audit["database_binding"] == binding)
        and (audit["database_outputs"] == database["outputs"])
        and (audit["construction"]["reference_component_unchanged"] is True),
        "Search construction audit is incomplete or belongs to another input",
    )
    dda._validate_file_identity(audit["common_reference"], "common reference construction")
    _policy(root)
    _require(
        binding["arm"] != "augmented" or not audit["construction"]["additions"]["targets"] < 1,
        "AN+ must add targets rather than reuse an identical full space",
    )
    return audit


def searchable_product_forms(product: dict, settings: screen.ScreenSettings) -> Iterator[screen.ReferenceForm]:
    """Yield native-engine-permitted forms without granting artificial terminal chemistry.

    Parameters
    ----------
    product : dict
        Bound native searchable-product row with one-based oxidation-site lists.
    settings : ScreenSettings
        Frozen package chemistry used for final spectrum verification.

    Yields
    ------
    ReferenceForm
        Parent-linked forms actually enumerated by the search engine.
    """
    if not product["searchable"]:
        return
    _require(not product["protein_nterm"], "Artificial AN entry cannot grant protein-terminal chemistry")
    _require(
        product["full_length"]
        and product["parent_start0"] == 0
        and (product["parent_end0"] == len(product["parent_sequence"]))
        and (product["sequence"] == product["parent_sequence"]),
        "AlphaNovo search products must retain the intact parent",
    )
    for sites in json.loads(product["native_oxidation_sites"]):
        _require(
            len(sites) == len(set(sites)) and (not len(sites) > settings.max_variable_mods),
            "Native candidate modification sites violate frozen chemistry",
        )
        form = screen.ReferenceForm(
            product["candidate_id"],
            product["sequence"],
            ";".join(screen.OXIDATION for _ in sites),
            ";".join(str(site) for site in sites),
            int(product["parent_start0"]),
            int(product["parent_end0"]),
            protein_nterm=False,
        )
        screen.form_neutral_mass(form, settings)
        yield form


def _append_file(destination: Path, addition: Path) -> None:
    with destination.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        newline = handle.read(1) == b"\n"
    with destination.open("ab") as target, addition.open("rb") as source:
        if not newline:
            target.write(b"\n")
        while block := source.read(8 * 1024 * 1024):
            target.write(block)


def _native_products(path: Path, candidates: pd.DataFrame) -> tuple[list[dict], dict]:
    parents = candidates.set_index("protein_id").to_dict("index")
    products = {}
    forms = targets = decoys = 0
    with path.open() as handle:
        for line in handle:
            native = json.loads(line)
            forms += 1
            _require(
                not native["acetyl"] and "X" not in native["sequence"],
                "Native engine admitted forbidden boundary chemistry",
            )
            sequence = normalize_peptide_sequence(native["sequence"])
            sites = tuple(native["oxidation_sites"])
            for occurrence in native["occurrences"]:
                protein = occurrence["protein_id"]
                start, end = int(occurrence["start0"]), int(occurrence["end0"])
                _require(
                    not start < len(BOUNDARY) and end - start == len(native["sequence"]),
                    "Native engine admitted a boundary-spanning product",
                )
                parent = parents[protein.removeprefix(dda.DECOY_PREFIX)]
                _require(
                    not occurrence["protein_nterm"]
                    and start == len(BOUNDARY)
                    and (end == len(BOUNDARY) + len(parent["sequence"])),
                    "Native targets and decoys must be intact, internal peptide entries",
                )
                if protein.startswith(dda.DECOY_PREFIX):
                    decoys += 1
                    continue
                targets += 1
                left, right = start - len(BOUNDARY), end - len(BOUNDARY)
                _require(
                    left == 0 and right == len(parent["sequence"]) and (parent["sequence"] == sequence),
                    "Native index must contain only intact AlphaNovo parents",
                )
                key = protein, left, right
                if key not in products:
                    products[key] = {
                        "candidate_id": parent["candidate_id"],
                        "protein_id": protein,
                        "parent_sequence": parent["sequence"],
                        "sequence": sequence,
                        "parent_start0": left,
                        "parent_end0": right,
                        "search_start0": start,
                        "search_end0": end,
                        "protein_nterm": False,
                        "full_length": True,
                        "searchable": True,
                        "forms": {},
                    }
                _require(
                    sites not in products[key]["forms"] or products[key]["forms"][sites] == native["neutral_mass"],
                    "Native duplicate form has inconsistent mass",
                )
                products[key]["forms"][sites] = native["neutral_mass"]
    rows = []
    for key in sorted(products):
        product = products[key]
        modifications = sorted(product.pop("forms").items())
        product["native_oxidation_sites"] = json.dumps([sites for sites, _ in modifications])
        product["native_form_masses"] = json.dumps([mass for _, mass in modifications], allow_nan=False)
        rows.append(product)
    return rows, {
        "addition_only_unique_native_forms": forms,
        "target_form_occurrences": targets,
        "decoy_form_occurrences": decoys,
        "target_parent_products": len(rows),
        "count_scope": "addition-only native index; not additive with reference unique peptide/form counts",
    }


def _encode_retained_additions(*, fold: str, selected: dict, stage: Path) -> tuple:
    addition_root = stage / "addition_decoys"
    bare = addition_root / "verification/fasta/uhgp90.faa"
    bare.parent.mkdir(parents=True)
    _append_to_fasta([], bare, selected.sequence.tolist(), prefix=f"alphanovo_{fold}")
    _require(
        {header.split()[0] for header, _ in dda._read_fasta_entries(bare)} == set(selected.protein_id),
        "Package FASTA identifiers differ from discovery parents",
    )
    dda.add_decoys(space="uhgp90", output_root=addition_root)
    unencoded = dda._decoy_for(addition_root, "uhgp90")
    encoded = stage / "encoded_additions.faa"
    encoded_targets = stage / "encoded_targets.faa"
    target_ids, decoy_ids = set(), set()
    parents = selected.set_index("protein_id").sequence.to_dict()
    with encoded.open("x") as output, encoded_targets.open("x") as target_output:
        for header, sequence in dda._read_fasta_entries(unencoded):
            protein = header.split()[0]
            decoy = protein.startswith(dda.DECOY_PREFIX)
            parent = protein.removeprefix(dda.DECOY_PREFIX)
            seen = decoy_ids if decoy else target_ids
            _require(
                parent in parents and parent not in seen and (decoy or sequence == parents[parent]),
                "Philosopher lost or changed candidate target/decoy ownership",
            )
            seen.add(parent)
            record = f">{header}\n{BOUNDARY}{sequence}\n"
            output.write(record)
            if not decoy:
                target_output.write(record)
    _require(
        target_ids == set(parents) and decoy_ids == set(parents),
        "Every retained candidate requires a target and corresponding decoy",
    )
    return encoded, encoded_targets, target_ids, decoy_ids, unencoded


def build_additions(root: Path, stage: Path, fold: str, retained: pd.DataFrame) -> tuple[dict, dict]:
    """Construct matched additions and their native searchable-parent manifest.

    Parameters
    ----------
    root : Path
        Existing experiment with audited common reference and frozen runtime.
    stage : Path
        New private augmented-database stage.
    fold : str
        Discovery-only candidate ownership.
    retained : pandas.DataFrame
        Full eligibility/retention table with assigned candidate/protein identities.

    Returns
    -------
    tuple of dict and dict
        Immutable output identities and measured construction audit.
    """
    policy = _policy(root)
    selected = retained.loc[retained.retained].copy()
    _require(not selected.empty, "No retained additions; do not launch identical AN− and AN+ spaces")  # noqa: RUF001 -- mathematical minus in the AN condition label
    runtime = _load(Path(policy["runtime"]["path"]))
    validate_search_runtime(root)
    encoded, encoded_targets, target_ids, decoy_ids, unencoded = _encode_retained_additions(
        fold=fold, selected=selected, stage=stage
    )
    fasta = stage / "verification/fasta/uhgp90.faa"
    fasta.parent.mkdir(parents=True)
    decoys = fasta.with_name("matched_target_decoy.faa")
    for key, destination, addition in (("fasta", fasta, encoded_targets), ("decoys", decoys, encoded)):
        component = policy["reference"][key]
        _require(
            _state(Path(component["identity"]["path"])) == component["physical_state"],
            "Common reference changed before augmented construction",
        )
        _copy_verified(component["identity"], destination)
        _append_file(destination, addition)
        _require(
            _state(Path(component["identity"]["path"])) == component["physical_state"],
            "Common reference changed during augmented construction",
        )
    params = dict(policy["engine_parameters"])
    params.update(database_name=str(encoded.resolve()), num_threads=str(len(os.sched_getaffinity(0))))
    params_path = stage / "addition_native.params"
    params_path.write_text("\n".join(f"{key} = {value}" for key, value in params.items()) + "\n")
    native = stage / "addition_native_forms.jsonl"
    engine = Path(runtime["tools"]["msfragger"]["path"])
    adapter = peptide_inputs.build_adapter(Path(runtime["java_home"]), engine, stage / "intact_adapter")
    command = [
        runtime["tools"]["java"]["path"],
        "-Xmx4G",
        "-jar",
        str(adapter),
        "--export-forms",
        str(params_path.resolve()),
        str(native.resolve()),
    ]
    adapter_identity = dda._file_identity(NATIVE_ADAPTER)
    with (stage / "addition_native.log").open("x") as log:
        subprocess.run(command, cwd=stage, stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603 -- fixed executable and explicit argv; shell is disabled
    dda._validate_file_identity(adapter_identity, "native construction adapter")
    validate_search_runtime(root)
    products, counts = _native_products(native, selected)
    product_path = stage / "searchable_products.parquet"
    pq.write_table(pa.Table.from_pylist(products, schema=PRODUCT_SCHEMA), product_path, compression="zstd")
    full_length = {row["candidate_id"] for row in products if row["full_length"]}
    searchable = {row["candidate_id"] for row in products}
    retained = retained.copy()
    retained["full_length_searchable"] = retained.candidate_id.isin(full_length)
    retained["has_searchable_product"] = retained.candidate_id.isin(searchable)
    _require(full_length == searchable, "Intact searchability and full-parent searchability must agree")
    retained.to_parquet(stage / "candidates.parquet", index=False)
    outputs = {
        "fasta": dda._file_identity(fasta),
        "decoys": dda._file_identity(decoys),
        "candidates": dda._file_identity(stage / "candidates.parquet"),
        "searchable_products": dda._file_identity(product_path),
    }
    construction = {
        "reference_component_unchanged": True,
        "additions": {"targets": len(target_ids), "decoys": len(decoy_ids), **counts},
        "eligible_candidates": len(retained),
        "retained_candidates": len(selected),
        "full_length_searchable_candidates": len(full_length),
        "candidates_with_searchable_products": len(searchable),
        "native_adapter": adapter_identity,
        "adapter_jar": dda._file_identity(adapter),
        "native_command": command,
        "native_forms": dda._file_identity(native),
        "native_parameters": dda._file_identity(params_path),
        "encoded_additions": dda._file_identity(encoded),
        "unencoded_decoys": dda._file_identity(unencoded),
        "boundary_offset": len(BOUNDARY),
        "search_reuse": False,
    }
    return outputs, construction


if __name__ == "__main__":
    app()
