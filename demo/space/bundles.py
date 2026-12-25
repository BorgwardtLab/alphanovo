"""Use the same version of the public study data in the guides and the notebook."""

from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

REVISION = "353da706abb2edd76095a28aa82329c7cb35e970"
SPACE_URL = f"https://huggingface.co/spaces/MannLabs/alphanovo/resolve/{REVISION}"
FILES = Path(__file__).resolve().parents[2] / "dist/inputs" / REVISION / "space"


def unpack(name: str) -> Path:
    """Fetch a pinned archive through the Hub cache and unpack it outside the source tree."""
    path = Path(
        hf_hub_download(
            "MannLabs/alphanovo", f"AlphaNovo-{name}.zip", repo_type="space", revision=REVISION, token=False
        )
    )
    with ZipFile(path) as bundle:
        bundle.extractall(FILES.parent)
    return path
