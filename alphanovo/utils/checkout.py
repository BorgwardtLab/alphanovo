"""Locate the AlphaNovo source checkout that the package is imported from."""

import tomllib
from pathlib import Path

from alphanovo import __project__


def checkout_root() -> Path | None:
    """Return the root of the AlphaNovo source checkout that this package is imported from.

    A checkout holds AlphaNovo's own ``pyproject.toml`` next to the package. An installed package has none, or,
    when installed into another project with ``pip install --target``, that project's, which names another project.

    Returns
    -------
    pathlib.Path or None
        The root of the checkout, or None for an installed package.

    Example
    -------
    >>> from alphanovo.utils.checkout import checkout_root
    >>> root = checkout_root()
    >>> root is None or (root / "alphanovo").is_dir()
    True
    """
    root = Path(__file__).resolve().parents[2]
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    # A foreign pyproject.toml need not have a [project] table.
    project = tomllib.loads(pyproject.read_text()).get("project", {})
    return root if project.get("name") == __project__ else None
