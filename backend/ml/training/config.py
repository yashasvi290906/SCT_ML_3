from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

KernelType = Literal["linear", "rbf", "poly"]


@dataclass(frozen=False)
class TrainingConfig:
    """Configuration for SVM training.

    Attributes
    ----------
    kernel : str
        SVM kernel type: ``"linear"``, ``"rbf"`` (default), or ``"poly"``.
    C : float
        Regularisation parameter.  Lower = stronger regularisation (default 1.0).
    gamma : str | float
        Kernel coefficient (default ``"scale"`` = 1 / (n_features * X.var())).
        Used by ``rbf`` and ``poly`` kernels.
    degree : int
        Degree of the polynomial kernel (default 3).  Used only by ``poly``.
    coef0 : float
        Independent term in poly kernel (default 0.0).
    class_weight : str | None
        ``"balanced"`` to auto-adjust for class imbalance, ``None`` otherwise.
    cv_folds : int
        Number of folds for cross-validation (default 5).  Set to 1 to skip CV.
    test_size : float
        Fraction of data held out for final testing (default 0.15).
    val_size : float
        Fraction of data held out for validation (default 0.15).
    random_state : int
        Seed for reproducible splits (default 42).
    model_dir : str
        Directory for saved artifacts (default ``"models"``).
    """

    kernel: KernelType = "rbf"
    C: float = 1.0
    gamma: str | float = "scale"
    degree: int = 3
    coef0: float = 0.0
    class_weight: str | None = None
    cv_folds: int = 5
    test_size: float = 0.15
    val_size: float = 0.15
    random_state: int = 42
    model_dir: str = "models"
    version: str = "1.0.0"


training_config = TrainingConfig()
