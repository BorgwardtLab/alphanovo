"""Query OSV for a pinned pi-HelixNovo runtime inventory."""

from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Query OSV for a pinned pi-HelixNovo runtime inventory.",
)

OSV_BATCH_URL = "https://api.osv.dev/v1/querybatch"
MAX_OSV_RESPONSE_SIZE = 64 * 1024 * 1024

_PACKAGE_NAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_PINNED_VERSION = re.compile(
    r"(?ix)"
    r"^v?"
    r"(?:[0-9]+!)?"
    r"[0-9]+(?:\.[0-9]+)*"
    r"(?:(?:a|b|rc|alpha|beta|pre|preview)[._-]?[0-9]+)?"
    r"(?:(?:[._-]?post[._-]?[0-9]+)|(?:-[0-9]+))?"
    r"(?:[._-]?dev[._-]?[0-9]+)?"
    r"(?:\+[a-z0-9]+(?:[._-][a-z0-9]+)*)?"
    r"$"
)


def query_osv_inventory(
    inventory_path: Path,
    output_path: Path,
    *,
    opener: Callable[..., Any] | None = None,
) -> dict[str, object]:
    """Query OSV for an exact local Python package inventory.

    Parameters
    ----------
    inventory_path : pathlib.Path
        JSON list containing installed package ``name`` and ``version`` values.
        Additional local metadata is retained in the audit record but never
        transmitted.
    output_path : pathlib.Path
        Atomic JSON audit-record destination.
    opener : callable, optional
        URL opener compatible with :func:`urllib.request.urlopen`. This test
        seam allows a local fake response without a network request.

    Returns
    -------
    dict[str, object]
        Original inventory, normalized OSV query, and complete OSV response.

    Raises
    ------
    ValueError
        If the inventory is malformed or unpinned, or the response has an
        unexpected shape.
    """
    inventory = _load_inventory(inventory_path)
    queries = [_osv_query(package, index=index) for index, package in enumerate(inventory)]
    query = {"queries": queries}
    request = urllib.request.Request(  # noqa: S310 - fixed HTTPS OSV endpoint
        OSV_BATCH_URL,
        data=json.dumps(query, separators=(",", ":"), sort_keys=True).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )

    open_url = urllib.request.urlopen if opener is None else opener
    with open_url(request, timeout=30.0) as response:
        status = getattr(response, "status", 200)
        if status != 200:
            raise ValueError(f"OSV response returned HTTP status {status}")
        response_bytes = response.read(MAX_OSV_RESPONSE_SIZE + 1)
    if len(response_bytes) > MAX_OSV_RESPONSE_SIZE:
        raise ValueError("OSV response exceeds 64 MiB")
    try:
        response_payload = json.loads(response_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("OSV response is not valid UTF-8 JSON") from error
    _validate_osv_response(response_payload, expected_results=len(queries))

    record: dict[str, object] = {
        "inventory": inventory,
        "query": query,
        "response": response_payload,
    }
    _atomic_write_json(output_path, record)
    return record


def _load_inventory(inventory_path: Path) -> list[dict[str, object]]:
    _require_regular_file(inventory_path, "inventory")
    try:
        payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("inventory is not valid UTF-8 JSON") from error
    if not isinstance(payload, list) or not payload:
        raise ValueError("inventory must be a non-empty JSON list")
    if not all(isinstance(package, dict) for package in payload):
        raise ValueError("every inventory entry must be a JSON object")
    return payload


def _osv_query(package: dict[str, object], *, index: int) -> dict[str, object]:
    name = package.get("name")
    version = package.get("version")
    if not isinstance(name, str) or not _PACKAGE_NAME.fullmatch(name):
        raise ValueError(f"invalid package name at inventory index {index}: {name!r}")
    if not isinstance(version, str) or not _PINNED_VERSION.fullmatch(version):
        raise ValueError(f"unpinned or unparsable version at inventory index {index}: {version!r}")
    normalized_name = re.sub(r"[-_.]+", "-", name).lower()
    return {
        "package": {"ecosystem": "PyPI", "name": normalized_name},
        "version": version.lower(),
    }


def _validate_osv_response(payload: object, *, expected_results: int) -> None:
    if not isinstance(payload, dict):
        raise ValueError("OSV response must be a JSON object")  # noqa: TRY004
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != expected_results:
        raise ValueError(f"OSV response must contain exactly {expected_results} results")
    for result_index, result in enumerate(results):
        if not isinstance(result, dict):
            raise ValueError(f"OSV response result {result_index} must be an object")  # noqa: TRY004
        vulnerabilities = result.get("vulns", [])
        if not isinstance(vulnerabilities, list):
            raise ValueError(  # noqa: TRY004
                f"OSV response vulnerabilities at result {result_index} must be a list"
            )
        for vulnerability_index, vulnerability in enumerate(vulnerabilities):
            if not isinstance(vulnerability, dict) or not isinstance(vulnerability.get("id"), str):
                raise ValueError(  # noqa: TRY004
                    "OSV response vulnerability "
                    f"{result_index}:{vulnerability_index} must be an object with a string id"
                )


def _require_regular_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} is not a regular file: {path}")


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    except BaseException:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


# Keep group mode because callers invoke the explicit ``query-osv`` subcommand.
@app.callback()
def main() -> None:
    """Query vulnerability records for a pinned runtime inventory."""


@app.command("query-osv")
def query_osv(inventory_path: Path, output_path: Path) -> None:
    """Query OSV and atomically write the complete audit record.

    Parameters
    ----------
    inventory_path : pathlib.Path
        JSON package inventory containing pinned names and versions.
    output_path : pathlib.Path
        Destination for the complete OSV audit record.
    """
    record = query_osv_inventory(inventory_path, output_path)
    typer.echo(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    app()
