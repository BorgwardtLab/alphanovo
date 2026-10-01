"""Guard final outputs from the installed MSFragger peptide-index splitter."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.dda_search import peptide_inputs, protein_assignments


def run_splitter(configuration: Path) -> None:
    """Run the unchanged native splitter, then correct its complete merged outputs.

    Parameters
    ----------
    configuration : pathlib.Path
        Private bound splitter configuration written beside the trampoline.
        Command arguments use the installed splitter's original interface.
    """
    proof = json.loads(configuration.read_text())
    for name, identity in proof.items():
        peptide_inputs.validate_file_identity(identity, f"guarded native splitter {name}")
    if len(sys.argv) < 6:
        raise ValueError("Guarded splitter requires parts, JVM command, adapter, parameters and acquisitions")
    _, jvm, adapter, parameters, *raw_files = sys.argv[1:]
    environment = os.environ | {"ALPHANOVO_INTACT_MERGE_PENDING": "1"}
    subprocess.run([sys.executable, proof["installed_splitter"]["path"], *sys.argv[1:]], env=environment, check=True)  # noqa: S603
    if environment.get("ALPHANOVO_DDA_SEARCH_PHASE_ONLY") == "1":
        for name, identity in proof.items():
            peptide_inputs.validate_file_identity(identity, f"guarded native splitter {name}")
        return
    arguments = shlex.split(jvm)
    if not arguments:
        raise ValueError("Guarded splitter requires an explicit JVM command")
    executable = shutil.which(arguments[0], path=environment["PATH"])
    if executable is None:
        raise FileNotFoundError(f"Guarded splitter cannot find Java: {arguments[0]}")
    java = Path(executable).resolve(strict=True)
    workdir = Path(parameters).resolve().parent
    protein_assignments.normalize_native_outputs(
        Path(parameters),
        Path(adapter),
        java.parent.parent,
        workdir,
        raw_files=[Path(raw) for raw in raw_files],
    )
    for name, identity in proof.items():
        peptide_inputs.validate_file_identity(identity, f"guarded native splitter {name}")
