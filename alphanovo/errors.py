"""AlphaNovo-specific exception types.

Centralizes the package's error hierarchy so callers can catch a single base
(``AlphaNovoError``) or a specific failure. Keep this module dependency-free so any
subpackage can import it without risking circular imports.
"""


class AlphaNovoError(Exception):
    """Base class for all AlphaNovo-specific errors."""


class IsolationWindowError(AlphaNovoError):
    """Base class for isolation-window problems."""


class NoIsolationWindowError(IsolationWindowError):
    """Raised when window-mode precursor scoring needs an isolation window that is absent.

    ``precursor_match_mode='window'`` requires a per-spectrum isolation window (or a
    configured ``isolation_window_width`` fallback) for every spectrum. This is raised
    instead of silently skipping the precursor constraint when a spectrum carries no
    window and no fallback is set. Resolve by providing isolation windows, setting
    ``inference.isolation_window_width``, or using ``precursor_match_mode='ppm'``.
    """


class IsolationWindowMetadataError(IsolationWindowError):
    """Raised when isolation-window metadata is incomplete or invalid (missing columns, non-finite, negative, ...)."""
