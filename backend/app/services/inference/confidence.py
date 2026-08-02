"""Confidence calibration.

Temperature scaling only rescales confidence — the argmax (and therefore
the class prediction) is provably unchanged for any positive temperature.
Thresholding additionally flags low-confidence predictions without altering
them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from app.services.inference.exceptions import CalibrationError

logger = logging.getLogger(__name__)


def _softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    scaled = logits / temperature
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=-1, keepdims=True)


class TemperatureScaler:
    """Fit and apply a single positive temperature to logits."""

    @staticmethod
    def fit_from_logits(
        logits: np.ndarray,
        labels: np.ndarray,
        init_temperature: float = 1.5,
    ) -> float:
        """Minimize negative log-likelihood over a calibration set (scipy).

        ``logits``: (N, C); ``labels``: (N,) class indices.
        """
        from scipy.optimize import minimize_scalar

        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        if logits.shape[0] != labels.shape[0] or logits.ndim != 2:
            raise CalibrationError("logits and labels must be (N, C) and (N,)")
        if len(np.unique(labels)) < 2:
            raise CalibrationError("Calibration set must contain at least two classes")

        def nll(temperature: float) -> float:
            if temperature <= 1e-6:
                return 1e12
            probs = _softmax_with_temperature(logits, temperature)
            return -float(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())

        result = minimize_scalar(nll, bounds=(1e-3, 10.0), method="bounded")
        if not result.success:
            raise CalibrationError(f"Temperature fitting failed: {result.message}")
        temperature = float(result.x)
        logger.info("Fitted temperature: %.4f (NLL %.6f)", temperature, result.fun)
        return temperature

    @staticmethod
    def apply(logits: np.ndarray, temperature: float) -> np.ndarray:
        if temperature <= 0:
            raise CalibrationError(f"Temperature must be positive, got {temperature}")
        if temperature == 1.0:
            return _softmax_with_temperature(logits, 1.0)
        return _softmax_with_temperature(logits, temperature)


@dataclass
class CalibratedOutput:
    probs: np.ndarray
    unknown: bool
    low_confidence: bool
    temperature: float


class ConfidenceCalibrator:
    """Applies temperature scaling plus threshold-based flags.

    ``temperature == 1.0`` disables scaling (identity softmax).
    Class predictions are never modified.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        unknown_threshold: float = 0.60,
        warn_threshold: float = 0.75,
    ) -> None:
        if temperature <= 0:
            raise CalibrationError(f"Temperature must be positive, got {temperature}")
        if not 0.0 < unknown_threshold <= 1.0 or not 0.0 < warn_threshold <= 1.0:
            raise CalibrationError("Thresholds must be in (0, 1]")
        self.temperature = float(temperature)
        self.unknown_threshold = float(unknown_threshold)
        self.warn_threshold = float(warn_threshold)

    def calibrate(self, logits: np.ndarray) -> CalibratedOutput:
        probs = TemperatureScaler.apply(logits, self.temperature)
        top = float(probs.max(axis=-1))
        return CalibratedOutput(
            probs=probs,
            unknown=top < self.unknown_threshold,
            low_confidence=top < self.warn_threshold,
            temperature=self.temperature,
        )

    def calibrate_probs(self, probs: np.ndarray) -> CalibratedOutput:
        """Calibrate when only probabilities are available (logits unknown).

        Uses ``log(probs)`` as a logit approximation; prefer
        :meth:`calibrate` whenever logits are available.
        """
        logits = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0))
        return self.calibrate(logits)
