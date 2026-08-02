# Forensic Audit Report: HOG + SVM Pipeline

**Date:** 2026-07-30
**Dataset:** Oxford-IIIT Pet Dataset (7,349 images, 37 breeds)
**Feature Dim:** 8,100 (128x128, 9 orientations, 8x8 cells, 2x2 blocks)
**Best Model:** RBF SVM (C=10, gamma=scale)
**Test Accuracy:** 14.6% | **F1 (weighted):** 14.5%

---

## 1. Dataset Integrity

| Check | Result |
|-------|--------|
| Total images | 7,349 (confirmed) |
| Total breeds | 37 (confirmed) |
| Missing/corrupted images | 0 (feature generation: 0 skipped, 0 failed) |
| Filename-to-breed mapping | **Consistent** (breed name derived from folder, not filename) |
| Metadata breeds vs LabelEncoder | **Match** (both have same 37 breeds, same order) |

**Per-class balance**: Well-balanced. Most breeds have ~200 images (range: 184-200). No class has fewer than 184 samples.

**Conclusion**: Dataset integrity is **sound**. No data corruption, no missing files, no label mapping errors.

---

## 2. Label Mapping

| Check | Result |
|-------|--------|
| Label range | 0-36 (all 37 classes covered) |
| idx_to_breed mapping | **Consistent** between metadata and label_encoder.pkl |
| Label distribution | **Even** (no dominant class) |

**Conclusion**: Label mapping is **correct**. No shifted or mismatched labels.

---

## 3. Data Splitting

| Split | Samples | Classes |
|-------|---------|---------|
| Train | 5,143 | 37 (all) |
| Validation | 1,103 | 37 (all) |
| Test | 1,103 | 37 (all) |

- **Stratified split confirmed**: Each class has ~140/30/30 (train/val/test) samples.
- **No class leakage**: All splits are disjoint and preserve class proportions.
- **No train/val/test overlap**: Confirmed via index sets.

**Conclusion**: Data splitting is **correct**. No leakage or imbalance issues.

---

## 4. Image Preprocessing

| Parameter | Training | Inference | Match |
|-----------|----------|-----------|-------|
| target_size | (128, 128) | (128, 128) | YES |
| use_grayscale | False | False | YES |
| use_hist_equal | False | False | YES |
| denoise_strength | None | None | YES |
| normalize_mean | None | None | YES |
| normalize_std | None | None | YES |

**Single preprocessing step**: `resize_with_pad` to 128x128 with black borders, preserving aspect ratio. No grayscale, CLAHE, denoising, or normalization.

**Conclusion**: Preprocessing is **identical** between training and inference. No pipeline mismatch.

---

## 5. HOG Feature Quality (KEY FINDING)

### Parameters
| Parameter | Value |
|-----------|-------|
| orientations | 9 |
| pixels_per_cell | (8, 8) |
| cells_per_block | (2, 2) |
| block_norm | L2-Hys |
| transform_sqrt | False |
| backend | skimage |

### Feature Statistics (sampled 500 images across all classes)

| Metric | Value |
|--------|-------|
| Feature dimension | 8,100 |
| Data type | float32 |
| Sparsity (% zero) | **78.5%** |
| Mean per-feature variance | 0.0108 |
| Min per-feature variance | 0.0003 |
| Max per-feature variance | 0.0987 |
| Between-class variance (5 classes) | 0.000147 |
| Within-class variance | 0.010847 |
| **B/W variance ratio** | **0.0136** |

### Interpretation

**The between-class / within-class variance ratio of 0.0136 is critically low.** This means:
- Features within the same class vary ~74x more than features differ between classes
- The HOG feature space provides almost no class separation
- This is the single root cause of the 14.6% accuracy

### Why 128x128 fails for breed classification

With a 128x128 image and 8x8 cells:
- Only **16 cells per dimension** (16 x 16 = 256 total cells)
- Each cell covers 8x8 = **64 pixels** of the original image
- After aspect-ratio-preserving resize, the usable area is even smaller
- Breed-discriminative features (ear shape, eye spacing, muzzle width, fur texture) require pixel-level detail that is destroyed by 4x downsampling

Compare with the original 380x380 configuration:
- 47 cells per dimension (2,209 total cells)
- 8.6x more spatial resolution for gradient computation
- Achieved 50.63% test accuracy

---

## 6. Model Behaviour

### Confusion Matrix Analysis

| Metric | Value |
|--------|-------|
| Mean recall (macro) | 0.1461 |
| Median recall | 0.1333 |
| Min recall | 0.0000 (English Cocker Spaniel) |
| Max recall | 0.3103 (Newfoundland) |
| Classes with recall < 0.01 | 1 / 37 |

### Top-5 Most Confused Pairs

| True Label | Predicted As | Count |
|------------|-------------|-------|
| Yorkshire Terrier | Keeshond | 6 |
| Russian Blue Cat | Bengal Cat | 6 |
| Persian Cat | Maine Coon Cat | 6 |
| Wheaten Terrier | English Setter | 5 |
| Sphynx Cat | Chihuahua | 5 |

### Support Vector Analysis

- **All 5,143 training samples are support vectors** (100% support vector ratio)
- This indicates the RBF kernel is **overfitting to noise** rather than learning generalizable patterns
- The C=10 regularization is insufficient to prevent this when features have poor class separation

---

## 7. Root Cause Analysis

### Ranking

| Rank | Root Cause | Impact | Evidence |
|------|-----------|--------|----------|
| **#1** | **Insufficient image resolution (128x128)** | **HIGH** | B/W variance ratio = 0.0136; 78.5% feature sparsity; 85% pixel loss from original |
| **#2** | **LinearSVC non-convergence** | **HIGH** | Failed to converge in 5,000 iterations; 8.6% val accuracy confirms linear inseparability |
| **#3** | **HOG parameters mismatched to task** | **MEDIUM** | Dalal-Triggers defaults designed for 64x128 pedestrian detection (binary), not 37-way fine-grained classification |
| **#4** | **Feature space lacks class separability** | **MEDIUM** | Within-class variance dominates (74:1 ratio vs between-class) |
| #5 | Class imbalance (minor) | LOW | Well-balanced dataset (184-200 samples per class) |
| #6 | SVM probability calibration | LOW | Sigmoid on decision_function not Platt-scaled |

### Primary Cause (Evidence)

The transition from 380x380 (50.6% accuracy) to 128x128 (14.6% accuracy) caused:

1. **Spatial resolution collapse**: 16,384 pixels (128^2) vs ~144,400 (380^2) — **89% fewer pixels**
2. **HOG block collapse**: 225 blocks vs 2,116 — **89% fewer blocks**
3. **Feature sparsity**: 78.5% of HOG cells are zero (empty gradient regions in small image)
4. **Class separability collapse**: B/W variance ratio dropped from meaningful to 0.0136

### Expected Performance Benchmarks

| Configuration | Expected Accuracy | Source |
|--------------|------------------|--------|
| 380x380 + HOG (76k-dim) + SVM | ~50% | Our previous run |
| 128x128 + HOG (8k-dim) + SVM | ~15% | **This run (confirmed)** |
| Random chance (37 classes) | ~2.7% | Baseline |
| ResNet-50 + fine-tuning | ~85-90% | Published Oxford Pets SOTA |

---

## Recommendations

### Immediate (No code changes)
- **Accept 15% accuracy as expected** given the 128x128 constraint. The model outperforms random (2.7%) by 5.4x, indicating genuine learning above chance.

### Short-term
- **Restore 380x380 image size** to recover the previous 50% accuracy level. The 2.2 GB feature matrix was a one-time generation cost.
- **Or use a middle ground**: 256x256 with 16x16 HOG cells gives the same 8,100-dim features from a 4x larger image, preserving more detail.

### Medium-term
- **Replace HOG + SVM with a CNN** (ResNet-50, EfficientNet) for true fine-grained classification. The HOG ceiling on Oxford Pets is ~50-60% regardless of tuning.
- **Use PCA on HOG features** to reduce the 76k-dim vector while preserving variance (alternative to shrinking the image).

---

## Audit Summary

```
Dataset Integrity:     PASS (7,349 images, 37 breeds, no corruption)
Label Mapping:         PASS (0-36 range, consistent encoder)
Data Splitting:        PASS (stratified 70/15/15, no leakage)
Preprocessing:         PASS (identical training/inference)
Feature Quality:       FAIL (B/W ratio=0.0136, 78.5% sparsity)
Model Behaviour:       FAIL (14.6% accuracy, 100% SV ratio)

PRIMARY ROOT CAUSE: 128x128 image size destroys breed-discriminative features
```

The pipeline is **correctly implemented** but the 128x128 resolution is fundamentally insufficient for 37-way fine-grained breed classification with HOG features.
