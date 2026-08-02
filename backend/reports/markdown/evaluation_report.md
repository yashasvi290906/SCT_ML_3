# Model Evaluation Report

- Generated: `2026-08-01T02:00:24.993040+00:00`
- Checkpoint: `ml\pytorch\checkpoints\best_model.pth`
- Model: `efficientnet_b0`

## 1. Test Metrics

| Metric | Value |
|---|---|
| Top-1 Accuracy | 0.9338 |
| Top-3 Accuracy | 0.9891 |
| Balanced Accuracy | 0.9337 |
| Cohen Kappa | 0.9320 |
| MCC | 0.9321 |
| Precision (macro) | 0.9354 |
| Recall (macro) | 0.9337 |
| F1 (macro) | 0.9333 |
| Precision (weighted) | 0.9359 |
| Recall (weighted) | 0.9338 |
| F1 (weighted) | 0.9336 |
| ECE | 0.1195 |
| NLL | 0.3249 |
| Samples | 1103 |

## 2. Dataset Statistics

| Statistic | Value |
|---|---|
| Classes | 37 |
| Test samples | 1103 |

### Class Distribution (full dataset)

| Class | Samples |
|---|---|
| Abyssinian Cat | 198 |
| American Bulldog | 200 |
| American Pit Bull Terrier | 200 |
| Basset Hound | 200 |
| Beagle | 200 |
| Bengal Cat | 200 |
| Birman Cat | 200 |
| Bombay Cat | 184 |
| Boxer | 199 |
| British Shorthair Cat | 200 |
| Chihuahua | 200 |
| Egyptian Mau Cat | 190 |
| English Cocker Spaniel | 196 |
| English Setter | 200 |
| German Shorthaired | 200 |
| Great Pyrenees | 200 |
| Havanese | 200 |
| Japanese Chin | 200 |
| Keeshond | 199 |
| Leonberger | 200 |
| Maine Coon Cat | 200 |
| Miniature Pinscher | 200 |
| Newfoundland | 196 |
| Persian Cat | 200 |
| Pomeranian | 200 |
| Pug | 200 |
| Ragdoll Cat | 200 |
| Russian Blue Cat | 200 |
| Saint Bernard | 200 |
| Samoyed | 200 |
| Scottish Terrier | 199 |
| Shiba Inu | 200 |
| Siamese Cat | 199 |
| Sphynx Cat | 200 |
| Staffordshire Bull Terrier | 189 |
| Wheaten Terrier | 200 |
| Yorkshire Terrier | 200 |

## 3. Validation Metrics (from training)

| Metric | Value |
|---|---|
| best_val_acc | 0.9519 |
| final_train_acc | 0.8583 |
| final_val_acc | 0.9501 |
| generalization_gap | -0.0918 |

## 4. Calibration Metrics

| Metric | Value |
|---|---|
| ECE | 0.1195 |
| NLL | 0.3249 |
| Bins | 15 |

## 5. Per-Class Metrics

| Class | Accuracy | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Abyssinian Cat | 1.0 | 0.9091 | 1.0 | 0.9524 | 30 |
| American Bulldog | 0.9 | 0.8182 | 0.9 | 0.8571 | 30 |
| American Pit Bull Terrier | 0.5667 | 0.7083 | 0.5667 | 0.6296 | 30 |
| Basset Hound | 1.0 | 1.0 | 1.0 | 1.0 | 30 |
| Beagle | 0.9667 | 0.9667 | 0.9667 | 0.9667 | 30 |
| Bengal Cat | 0.9333 | 0.875 | 0.9333 | 0.9032 | 30 |
| Birman Cat | 0.9 | 0.871 | 0.9 | 0.8852 | 30 |
| Bombay Cat | 1.0 | 0.875 | 1.0 | 0.9333 | 28 |
| Boxer | 0.9 | 0.931 | 0.9 | 0.9153 | 30 |
| British Shorthair Cat | 0.7667 | 0.9583 | 0.7667 | 0.8519 | 30 |
| Chihuahua | 0.8667 | 0.963 | 0.8667 | 0.9123 | 30 |
| Egyptian Mau Cat | 0.8966 | 0.963 | 0.8966 | 0.9286 | 29 |
| English Cocker Spaniel | 0.931 | 1.0 | 0.931 | 0.9643 | 29 |
| English Setter | 0.8667 | 0.8966 | 0.8667 | 0.8814 | 30 |
| German Shorthaired | 0.9667 | 0.9355 | 0.9667 | 0.9508 | 30 |
| Great Pyrenees | 1.0 | 0.9375 | 1.0 | 0.9677 | 30 |
| Havanese | 1.0 | 1.0 | 1.0 | 1.0 | 30 |
| Japanese Chin | 1.0 | 1.0 | 1.0 | 1.0 | 30 |
| Keeshond | 0.9667 | 1.0 | 0.9667 | 0.9831 | 30 |
| Leonberger | 1.0 | 0.9677 | 1.0 | 0.9836 | 30 |
| Maine Coon Cat | 0.9333 | 1.0 | 0.9333 | 0.9655 | 30 |
| Miniature Pinscher | 0.9 | 0.931 | 0.9 | 0.9153 | 30 |
| Newfoundland | 0.9655 | 1.0 | 0.9655 | 0.9825 | 29 |
| Persian Cat | 0.9667 | 0.9667 | 0.9667 | 0.9667 | 30 |
| Pomeranian | 0.9667 | 0.9062 | 0.9667 | 0.9355 | 30 |
| Pug | 1.0 | 0.9677 | 1.0 | 0.9836 | 30 |
| Ragdoll Cat | 0.8667 | 0.8387 | 0.8667 | 0.8525 | 30 |
| Russian Blue Cat | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 30 |
| Saint Bernard | 0.9333 | 0.9655 | 0.9333 | 0.9492 | 30 |
| Samoyed | 0.9333 | 0.9655 | 0.9333 | 0.9492 | 30 |
| Scottish Terrier | 1.0 | 1.0 | 1.0 | 1.0 | 30 |
| Shiba Inu | 1.0 | 1.0 | 1.0 | 1.0 | 30 |
| Siamese Cat | 0.9333 | 0.9032 | 0.9333 | 0.918 | 30 |
| Sphynx Cat | 0.9667 | 1.0 | 0.9667 | 0.9831 | 30 |
| Staffordshire Bull Terrier | 0.8214 | 0.6571 | 0.8214 | 0.7302 | 28 |
| Wheaten Terrier | 1.0 | 1.0 | 1.0 | 1.0 | 30 |
| Yorkshire Terrier | 1.0 | 1.0 | 1.0 | 1.0 | 30 |

## 6. Confusion Matrix Summary

| Statistic | Value |
|---|---|
| Correct predictions | 1030 |
| Wrong predictions | 73 |

### Most Confused Pairs

| True class | Predicted class | Count |
|---|---|---|
| American Pit Bull Terrier | Staffordshire Bull Terrier | 9 |
| Egyptian Mau Cat | Bengal Cat | 3 |
| Staffordshire Bull Terrier | American Bulldog | 3 |
| American Pit Bull Terrier | American Bulldog | 2 |
| Birman Cat | Siamese Cat | 2 |
| British Shorthair Cat | Bombay Cat | 2 |
| British Shorthair Cat | Ragdoll Cat | 2 |
| British Shorthair Cat | Russian Blue Cat | 2 |
| Chihuahua | American Pit Bull Terrier | 2 |
| Chihuahua | Miniature Pinscher | 2 |

## 7. Worst Classes

| Class | Accuracy | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| American Pit Bull Terrier | 0.5667 | 0.7083 | 0.5667 | 0.6296 | 30 |
| British Shorthair Cat | 0.7667 | 0.9583 | 0.7667 | 0.8519 | 30 |
| Staffordshire Bull Terrier | 0.8214 | 0.6571 | 0.8214 | 0.7302 | 28 |
| Chihuahua | 0.8667 | 0.963 | 0.8667 | 0.9123 | 30 |
| English Setter | 0.8667 | 0.8966 | 0.8667 | 0.8814 | 30 |

## 8. Best Classes

| Class | Accuracy | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Abyssinian Cat | 1.0 | 0.9091 | 1.0 | 0.9524 | 30 |
| Basset Hound | 1.0 | 1.0 | 1.0 | 1.0 | 30 |
| Bombay Cat | 1.0 | 0.875 | 1.0 | 0.9333 | 28 |
| Great Pyrenees | 1.0 | 0.9375 | 1.0 | 0.9677 | 30 |
| Havanese | 1.0 | 1.0 | 1.0 | 1.0 | 30 |

## 9. Misclassified Examples

| Image | Ground truth | Predicted | Confidence |
|---|---|---|---|
| datasets\raw\dogs\Boxer\boxer_59.jpg | Boxer | American Bulldog | 0.9432 |
| datasets\raw\cats\Egyptian Mau Cat\Egyptian_Mau_165.jpg | Egyptian Mau Cat | Bengal Cat | 0.9140 |
| datasets\raw\dogs\American Pit Bull Terrier\american_pit_bull_terrier_40.jpg | American Pit Bull Terrier | American Bulldog | 0.8847 |
| datasets\raw\dogs\Staffordshire Bull Terrier\staffordshire_bull_terrier_33.jpg | Staffordshire Bull Terrier | American Bulldog | 0.8764 |
| datasets\raw\dogs\American Pit Bull Terrier\american_pit_bull_terrier_46.jpg | American Pit Bull Terrier | Staffordshire Bull Terrier | 0.8482 |
| datasets\raw\dogs\Staffordshire Bull Terrier\staffordshire_bull_terrier_179.jpg | Staffordshire Bull Terrier | American Bulldog | 0.8474 |
| datasets\raw\dogs\Miniature Pinscher\miniature_pinscher_140.jpg | Miniature Pinscher | American Pit Bull Terrier | 0.8450 |
| datasets\raw\dogs\Staffordshire Bull Terrier\staffordshire_bull_terrier_27.jpg | Staffordshire Bull Terrier | American Pit Bull Terrier | 0.7360 |
| datasets\raw\cats\British Shorthair Cat\British_Shorthair_47.jpg | British Shorthair Cat | Ragdoll Cat | 0.7342 |
| datasets\raw\cats\Birman Cat\Birman_50.jpg | Birman Cat | Siamese Cat | 0.7082 |

## 10. Figures

- `accuracy_curve.png`
- `calibration_curve.png`
- `confidence_distribution.png`
- `confusion_matrix.png`
- `correct_confidence_histogram.png`
- `generalization_gap.png`
- `incorrect_confidence_histogram.png`
- `loss_curve.png`
- `lr_schedule.png`
- `misclassified_examples.png`
- `misclassified_grid.png`
- `normalized_confusion_matrix.png`
- `precision_recall_per_class.png`
- `prediction_confidence_histogram.png`
- `top3_accuracy_distribution.png`
