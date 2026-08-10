"""Runtime package for training and inference."""

from alphanovo.runtime.controller import ModelController
from alphanovo.runtime.mixins import resolve_inference_checkpoint_path

__all__ = ["ModelController", "resolve_inference_checkpoint_path"]
