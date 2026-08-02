"""SVM training pipeline for PetInsight AI.

Usage:
    from ml.training import train_model

    result = train_model()
    print(result.metrics)
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from app.features.pipeline import load_features
from ml.training.config import TrainingConfig, training_config as default_config

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """All artifacts and metrics from a training run."""

    model: SVC | None = None
    scaler: StandardScaler | None = None
    label_encoder: LabelEncoder | None = None
    metrics: dict = field(default_factory=dict)
    cv_scores: list[float] = field(default_factory=list)
    class_report: str = ""
    confusion: np.ndarray | None = None
    training_time: float = 0.0
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0
    n_features: int = 0
    n_classes: int = 0
    model_path: str = ""
    scaler_path: str = ""
    encoder_path: str = ""
    metadata_path: str = ""


def _split_data(
    X: np.ndarray,
    y: np.ndarray,
    cfg: TrainingConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified split preserving class proportions."""
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y,
    )
    val_frac = cfg.val_size / (1 - cfg.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_frac,
        random_state=cfg.random_state,
        stratify=y_temp,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_model(
    config: TrainingConfig | None = None,
    feature_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> TrainingResult:
    """Run the full training pipeline.

    Parameters
    ----------
    config : TrainingConfig, optional
        SVM hyper-parameters.  Defaults to ``TrainingConfig()``.
    feature_dir : str | Path, optional
        Directory containing ``features.npy`` / ``labels.npy``.  Defaults to
        ``datasets/processed/`` from ``dataset_config``.
    output_dir : str | Path, optional
        Where to save trained artifacts.  Defaults to ``models/``.

    Returns
    -------
    TrainingResult
        Trained model, scaler, label encoder, and all evaluation metrics.
    """
    cfg = config or default_config
    start = time.perf_counter()

    if output_dir is None:
        output_dir = Path(cfg.model_dir)
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load features ──────────────────────────────────────────────
    logger.info("Loading feature dataset")
    X, y, feat_meta = load_features(feature_dir)
    n_features = X.shape[1]
    n_total = X.shape[0]
    logger.info("Loaded %d samples x %d features", n_total, n_features)

    # ── 2. Encode labels ──────────────────────────────────────────────
    idx_to_breed = feat_meta.get("idx_to_breed", {})
    if idx_to_breed:
        y_names = np.array([idx_to_breed[str(int(v))] for v in y])
    else:
        y_names = y.astype(str)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_names)

    # ── 3. Clean rows with NaN / Inf ──────────────────────────────────
    mask = np.isfinite(X).all(axis=1)
    if not mask.all():
        dropped = (~mask).sum()
        logger.warning("Dropping %d rows with NaN / Inf values", dropped)
        X = X[mask]
        y_encoded = y_encoded[mask]

    # ── 4. Train / val / test split ───────────────────────────────────
    X_train, X_val, X_test, y_train, y_val, y_test = _split_data(X, y_encoded, cfg)
    n_train, n_val, n_test = X_train.shape[0], X_val.shape[0], X_test.shape[0]

    logger.info(
        "Split: train=%d  val=%d  test=%d  classes=%d",
        n_train, n_val, n_test, len(le.classes_),
    )

    # ── 5. Feature scaling ────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # ── 6. Train SVM ──────────────────────────────────────────────────
    logger.info(
        "Training SVM (kernel=%s, C=%s, gamma=%s)",
        cfg.kernel, cfg.C, cfg.gamma,
    )
    model = SVC(
        kernel=cfg.kernel,
        C=cfg.C,
        gamma=cfg.gamma,
        degree=cfg.degree,
        coef0=cfg.coef0,
        class_weight=cfg.class_weight,
        random_state=cfg.random_state,
    )
    model.fit(X_train_s, y_train)

    # ── 7. Cross-validation ───────────────────────────────────────────
    cv_scores: list[float] = []
    if cfg.cv_folds > 1:
        cv = StratifiedKFold(
            n_splits=cfg.cv_folds,
            shuffle=True,
            random_state=cfg.random_state,
        )
        fold_scores: list[float] = []
        for fold_idx, (train_idx, val_idx) in enumerate(
            cv.split(X_train_s, y_train), start=1
        ):
            X_fold_train = X_train_s[train_idx]
            y_fold_train = y_train[train_idx]
            X_fold_val = X_train_s[val_idx]
            y_fold_val = y_train[val_idx]

            fold_model = SVC(
                kernel=cfg.kernel,
                C=cfg.C,
                gamma=cfg.gamma,
                degree=cfg.degree,
                coef0=cfg.coef0,
                class_weight=cfg.class_weight,
                random_state=cfg.random_state,
            )
            fold_model.fit(X_fold_train, y_fold_train)
            score = fold_model.score(X_fold_val, y_fold_val)
            fold_scores.append(score)
            logger.debug("  Fold %d accuracy: %.4f", fold_idx, score)

        cv_scores = fold_scores
        logger.info(
            "CV accuracy: %.4f (±%.4f)",
            np.mean(cv_scores), np.std(cv_scores),
        )

    # ── 8. Evaluate ───────────────────────────────────────────────────
    y_val_pred = model.predict(X_val_s)
    y_test_pred = model.predict(X_test_s)

    val_acc = accuracy_score(y_val, y_val_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    metrics = {
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "val_precision": round(
            precision_score(y_val, y_val_pred, average="weighted", zero_division=0), 4,
        ),
        "val_recall": round(
            recall_score(y_val, y_val_pred, average="weighted", zero_division=0), 4,
        ),
        "val_f1": round(
            f1_score(y_val, y_val_pred, average="weighted", zero_division=0), 4,
        ),
        "test_precision": round(
            precision_score(y_test, y_test_pred, average="weighted", zero_division=0), 4,
        ),
        "test_recall": round(
            recall_score(y_test, y_test_pred, average="weighted", zero_division=0), 4,
        ),
        "test_f1": round(
            f1_score(y_test, y_test_pred, average="weighted", zero_division=0), 4,
        ),
    }

    class_report_str = classification_report(
        y_test, y_test_pred,
        target_names=le.classes_,
        zero_division=0,
    )
    conf = confusion_matrix(y_test, y_test_pred)
    n_classes = len(le.classes_)
    elapsed = time.perf_counter() - start

    logger.info(
        "Val accuracy: %.4f | Test accuracy: %.4f (%.1fs)",
        val_acc, test_acc, elapsed,
    )

    # ── 9. Save artifacts ─────────────────────────────────────────────
    model_path = output_dir / "model.pkl"
    scaler_path = output_dir / "scaler.pkl"
    encoder_path = output_dir / "label_encoder.pkl"
    metadata_path = output_dir / "training_metadata.json"

    joblib.dump(model, str(model_path))
    joblib.dump(scaler, str(scaler_path))
    joblib.dump(le, str(encoder_path))

    import datetime
    metadata = {
        "version": cfg.version,
        "training_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "training_time_seconds": round(elapsed, 2),
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "n_features": n_features,
        "n_classes": n_classes,
        "classes": le.classes_.tolist(),
        "config": {
            "kernel": cfg.kernel,
            "C": cfg.C,
            "gamma": cfg.gamma,
            "degree": cfg.degree,
            "coef0": cfg.coef0,
            "class_weight": cfg.class_weight,
            "cv_folds": cfg.cv_folds,
            "test_size": cfg.test_size,
            "val_size": cfg.val_size,
            "random_state": cfg.random_state,
            "version": cfg.version,
        },
        "metrics": metrics,
        "cv_scores": [round(s, 4) for s in cv_scores],
        "cv_mean": round(float(np.mean(cv_scores)), 4) if cv_scores else None,
        "cv_std": round(float(np.std(cv_scores)), 4) if cv_scores else None,
        "confusion_matrix": conf.tolist(),
        "feature_metadata": {
            "source": feat_meta.get("dataset", {}).get("source"),
            "preprocessing": feat_meta.get("preprocessing"),
            "hog_config": feat_meta.get("hog_config"),
        },
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Artifacts saved to %s", output_dir.resolve())

    return TrainingResult(
        model=model,
        scaler=scaler,
        label_encoder=le,
        metrics=metrics,
        cv_scores=cv_scores,
        class_report=class_report_str,
        confusion=conf,
        training_time=elapsed,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        n_features=n_features,
        n_classes=n_classes,
        model_path=str(model_path),
        scaler_path=str(scaler_path),
        encoder_path=str(encoder_path),
        metadata_path=str(metadata_path),
    )


def load_model(
    model_dir: str | Path = "models",
) -> tuple[SVC, StandardScaler, LabelEncoder, dict]:
    """Load trained model, scaler, label encoder, and metadata.

    Returns
    -------
    (model, scaler, label_encoder, metadata_dict)
    """
    d = Path(model_dir)
    model = joblib.load(str(d / "model.pkl"))
    scaler = joblib.load(str(d / "scaler.pkl"))
    le = joblib.load(str(d / "label_encoder.pkl"))
    with open(d / "training_metadata.json") as f:
        meta = json.load(f)
    return model, scaler, le, meta
