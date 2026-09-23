"""Licensed NetMHC installations used by the PXD006939 motif producers."""

import os
from pathlib import Path

IMMUNO = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics")
# Licensed binaries are installed separately, not redistributed with the benchmark.
NETMHCPAN = IMMUNO / "netmhcpan4.2" / "netMHCpan-4.2" / "netMHCpan"
NETMHCIIPAN = Path(os.environ.get("NETMHCIIPAN_HOME", str(IMMUNO / "netMHCIIpan-4.3"))) / "netMHCIIpan"


def require(*paths: Path) -> None:
    """Raise unless every licence-gated predictor path exists, naming the ones that do not."""
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"predictor install(s) missing: {', '.join(missing)}")
