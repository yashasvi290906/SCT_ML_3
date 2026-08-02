# Preprocessing Consistency Report

## Verification: Training vs Inference

Traced every parameter through both code paths and confirmed they are identical.

## Pipeline Steps

Both training (`feature_generator.py`) and inference (`prediction.py`) apply exactly **one** preprocessing step:

| Step | Setting |
|------|---------|
| resize_with_pad | 128 × 128, black borders, preserve aspect ratio |
| grayscale | **Not applied** (`use_grayscale=False`) |
| CLAHE | **Not applied** (`use_hist_equal=False`) |
| denoising | **Not applied** (`denoise_strength=None`) |
| normalization | **Not applied** (`normalize_mean=None`) |

## HOG Parameters

Both paths use `HogConfig()` defaults:

| Parameter | Value |
|-----------|-------|
| orientations | 9 |
| pixels_per_cell | (8, 8) |
| cells_per_block | (2, 2) |
| block_norm | L2-Hys |
| transform_sqrt | False |
| backend | skimage |

## Source Code Verification

| Parameter | Training Path | Inference Path | Match |
|-----------|--------------|----------------|-------|
| target_size | `cfg.IMAGE_SIZE` (128, 128) at `feature_generator.py:116` | `dataset_config.IMAGE_SIZE` at `prediction.py:71` | ✅ |
| use_grayscale | `False` at `feature_generator.py:117` | `False` at `prediction.py:72` | ✅ |
| use_hist_equal | `False` at `feature_generator.py:118` | `False` at `prediction.py:73` | ✅ |
| denoise_strength | `None` at `feature_generator.py:119` | `None` at `prediction.py:74` | ✅ |
| normalize_mean | `None` at `feature_generator.py:120` | `None` at `prediction.py:75` | ✅ |
| normalize_std | `None` at `feature_generator.py:121` | `None` at `prediction.py:76` | ✅ |
| orientations | `HogConfig()` default 9 | `HogConfig()` default 9 | ✅ |
| pixels_per_cell | `HogConfig()` default (8, 8) | `HogConfig()` default (8, 8) | ✅ |
| cells_per_block | `HogConfig()` default (2, 2) | `HogConfig()` default (2, 2) | ✅ |
| block_norm | `HogConfig()` default L2-Hys | `HogConfig()` default L2-Hys | ✅ |
| transform_sqrt | `HogConfig()` default False | `HogConfig()` default False | ✅ |
| backend | `HogConfig()` default skimage | `HogConfig()` default skimage | ✅ |

## Alternative Code Paths

Two other feature extraction code paths exist — both use identical configs:

| Path | File | Config Source | Match |
|------|------|---------------|-------|
| Retraining service | `app/services/retraining.py:15` → `app/features/pipeline.py:110` | Same defaults | ✅ |
| Legacy training pipeline | `ml/training/pipeline.py:32` → `app/features/pipeline.py:110` | Same defaults | ✅ |

## Sync Mechanism

`PredictionService._sync_config_from_metadata()` at `prediction.py:113` reads `feature_metadata` from `training_metadata.json` and overrides defaults to match training. This ensures consistency even if config defaults change.

**Fixes applied:**

| Issue | File | Fix |
|-------|------|-----|
| Model filename mismatch | `app/services/prediction.py:86` | `model.pkl` → `svm_model.pkl` |
| Missing `feature_metadata` in training output | `scripts/train_svm.py` | Now reads and embeds `feature_metadata.json` into `training_metadata.json` |

## Conclusion

**All preprocessing and HOG parameters are consistent between training and inference.** No prediction quality degradation from configuration drift.
