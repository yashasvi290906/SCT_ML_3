"""Custom exceptions for the inference package.

Every failure mode of the inference stack maps to a specific exception with
an informative message, so callers (API, CLI, batch jobs) can handle each
case precisely.
"""

from __future__ import annotations


class InferenceError(Exception):
    """Base class for all inference package errors."""


class ModelNotLoaded(InferenceError):
    """Raised when a prediction is attempted before the model is available."""


class CheckpointError(InferenceError):
    """Raised when a checkpoint cannot be found, read or restored."""


class BackendNotAvailable(InferenceError):
    """Raised when the requested backend is not installed or unsupported."""


class InvalidImage(InferenceError):
    """Raised when image data is empty, corrupt, or violates size limits."""


class UnsupportedFormat(InferenceError):
    """Raised when image bytes are not a supported format."""


class PredictionError(InferenceError):
    """Raised when the model forward pass or postprocessing fails."""


class BatchPredictionError(InferenceError):
    """Raised when a batch job fails (details attached as ``errors``)."""


class CalibrationError(InferenceError):
    """Raised for invalid calibration configuration or fitting failures."""
