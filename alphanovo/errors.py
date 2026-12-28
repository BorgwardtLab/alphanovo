"""AlphaNovo-specific exception types.

Centralizes the package's error hierarchy so callers can catch a single base
(``AlphaNovoError``) or a specific failure. Keep this module dependency-free so any
subpackage can import it without risking circular imports.
"""


class AlphaNovoError(Exception):
    """Base class for all AlphaNovo-specific errors."""


class IsolationWindowMissing(AlphaNovoError):  # noqa: N818
    """Raised when required isolation-window data is absent or incomplete."""


class IsolationWindowInvalid(AlphaNovoError):  # noqa: N818
    """Raised when isolation-window data is present but contains invalid values."""


class InputFileError(AlphaNovoError):
    """Raised when an input file is missing, unreadable or has invalid contents."""


class SpectraWithoutPeaks(InputFileError):  # noqa: N818
    """Raised when conversion skips every MS2 spectrum of a file because none has peaks."""


class AcquisitionNotDataDependent(AlphaNovoError):  # noqa: N818
    """Raised when an acquisition holds MS2 scans that were not triggered by a selected precursor."""
