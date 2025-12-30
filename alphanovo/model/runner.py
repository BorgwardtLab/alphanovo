"""Backward-compatible re-export of ModelRunner.

This module maintains backward compatibility after the runner was moved
to alphanovo.runner. Import from alphanovo.runner instead.
"""

from alphanovo.runner import ModelRunner

__all__ = ["ModelRunner"]
