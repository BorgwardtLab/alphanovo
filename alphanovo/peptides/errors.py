"""Errors that distinguish unsupported model targets from invalid chemistry."""


class UnsupportedPeptideEncodingError(ValueError):
    """The fixed model vocabulary cannot faithfully represent a peptide."""
