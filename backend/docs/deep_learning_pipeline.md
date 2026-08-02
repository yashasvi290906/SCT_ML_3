# Deep Learning Pipeline

Architecture decision record for replacing the HOG + SVM classifier with a
PyTorch EfficientNet-based deep learning pipeline.

## Motivation

| Pipeline   | Resolution | Test Accuracy |
|------------|-----------|---------------|
| HOG + SVM  | 380×380   | 50.6%         |
| HOG + SVM  | 128×128   | 14.6%         |
| EfficientNet-B0 | 380×380 | ~85–90% (target) |

The HOG descriptor achieved only ~50% accuracy even at 380×380 because hand-
crafted features struggle with fine-grained pet breed classification (37 breeds,
many visually similar). A CNN with transfer learning captures discriminative
texture, shape, and facial features much more effectively.

## Architecture

```
Image (BGR, HWC) ──► BGR→RGB ──► Resize(412, BICUBIC) ──► CenterCrop(380) ──►
ToTensor ──► Normalize(Imagenet) ──► EfficientNet ──► Classifier ──► 37-class softmax
```

- **Backbone:** EfficientNet-B0 (ImageNet pretrained via torchvision)
- **Classifier:** `Linear(1280→512) → ReLU → BatchNorm1d(512) → Dropout(0.3) → Linear(512→37)`
- **Device:** CPU (auto-detected; B3 would be used if CUDA available)
- **Image size:** 380×380 (BICUBIC)
- **Input:** BGR numpy array (standard OpenCV format)

## Training Procedure

### Two-Stage Transfer Learning

**Stage 1 — Frozen Backbone (10 epochs max)**

| Component       | Value |
|----------------|-------|
| Optimizer      | AdamW |
| Learning Rate  | 1×10⁻³ |
| Weight Decay   | 1×10⁻² |
| Criterion      | CrossEntropyLoss |
| Early Stopping | Patience 8, min delta 1×10⁻⁴ |
| Metric         | Best val loss (classifier learns to map features) |
| Checkpoint     | `best_stage1_model.pth` |

**Stage 2 — Fine-tune Top 25% Layers (15 epochs max)**

| Component       | Value |
|----------------|-------|
| Optimizer      | AdamW |
| Learning Rate  | 1×10⁻⁵ |
| Weight Decay   | 1×10⁻² |
| Criterion      | CrossEntropyLoss |
| Early Stopping | Patience 10, min delta 1×10⁻⁴ |
| Metric         | Best val accuracy (fine-tune for discrimination) |
| Checkpoint     | `best_model.pth` |

### Training Augmentations

- `RandomResizedCrop(380, scale=(0.8, 1.0), BICUBIC)`
- `RandomHorizontalFlip(p=0.5)`
- `RandomRotation(15)`
- `ColorJitter(0.2, 0.2, 0.2, 0.05)`
- `ToTensor()`
- `Normalize(imagenet_mean, imagenet_std)`
- `RandomErasing(p=0.25)`

### Validation / Test Transforms

- `Resize(412, BICUBIC)` — standard `size + 32` to avoid edge clipping
- `CenterCrop(380)`
- `ToTensor()`
- `Normalize(imagenet_mean, imagenet_std)`

## Dataset

Oxford-IIIT Pet Dataset (37 breeds: 12 cat + 25 dog).

| Split     | Proportion | Method |
|-----------|-----------|--------|
| Training  | 70%       | Stratified (by class) |
| Validation| 15%       | Stratified |
| Test      | 15%       | Stratified |

- **Total images:** 7,349
- **Label source:** `datasets/processed/feature_metadata.json` (shared with SVM)

## Outputs

All artifacts saved to `ml/pytorch/checkpoints/`:

```
checkpoints/
  best_model.pth              # Stage 2 best (val accuracy)
  best_stage1_model.pth       # Stage 1 best (val loss)
  last_model.pth              # Last epoch from Stage 2
  optimizer_state.pt          # Optimizer checkpoint for resume
  scheduler_state.pt          # Scheduler checkpoint for resume
  training_history.json       # Per-epoch loss/accuracy
  training_metadata.json      # Config, splits, duration
  test_metrics.json           # Accuracy, precision, recall, F1
  classification_report.txt   # Per-class precision/recall/F1
  confusion_matrix.png        # Seaborn heatmap
  per_class_accuracy.png      # Horizontal bar chart
  roc_curves.png              # One-vs-rest ROC (first 20 classes)
```

## Key Design Decisions

1. **Batch size auto-selection:** Tries 64→32→16→8, picks the largest fitting in GPU memory. Defaults to 32 on CPU.
2. **Two-stage training:** Frozen backbone first prevents catastrophic forgetting; fine-tuning then adapts pretrained features to pet breeds.
3. **Classifier head:** 2 hidden layers with BatchNorm for stability during frozen-backbone training.
4. **`persistent_workers=True`:** Keeps dataloader workers alive across epochs (CPU training).
5. **AMP:** Automatic mixed precision via `torch.cuda.amp` when CUDA available, full precision on CPU.
6. **Seeds:** Python, NumPy, PyTorch all seeded at 42 for reproducibility.

## Running

```bash
# Train from scratch
python scripts/train_pytorch.py

# Resume from checkpoint
python scripts/train_pytorch.py --resume ml/pytorch/checkpoints/last_model.pth

# Evaluate only
python scripts/train_pytorch.py --evaluate-only ml/pytorch/checkpoints/best_model.pth

# Override batch size
python scripts/train_pytorch.py --batch-size 16

# Debug logging
python scripts/train_pytorch.py --verbose
```

## Inference

The `PyTorchInference` class loads a checkpoint and provides:

```python
from ml.pytorch.inference import PyTorchInference
inf = PyTorchInference("ml/pytorch/checkpoints/best_model.pth")
breed, confidence, top_k = inf.predict(image_bgr_array)
```

The `PredictionService` wraps this for the FastAPI frontend:

```python
from app.services.prediction import PredictionService
svc = PredictionService("ml/pytorch/checkpoints/best_model.pth")
result = svc.predict(image_array)      # PredictionResult
result = svc.predict_top3(image_array)  # top-3
```

## Comparison with HOG + SVM

The old SVM pipeline (`ml/training/`) is preserved and can still be used by
instantiating `PredictionService` with the old model directory path. The new
PyTorch pipeline lives in `ml/pytorch/` and `app/services/prediction.py`
chooses the backend based on which checkpoint path is provided.

- HOG+SVM: 50.6% test accuracy, 76k-dim feature vector
- EfficientNet-B0: ~85-90% expected, no feature engineering
