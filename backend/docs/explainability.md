# Explainability (XAI) Module

Human-understandable explanations for every prediction of the PyTorch
pet-breed classifier (EfficientNet-B0, Oxford-IIIT Pet, 37 breeds), built
around the Grad-CAM family of attribution methods.

## Architecture

```
app/services/explainability/
├── base.py              CAMStrategy ABC — hook lifecycle, single-forward
│                        batch orchestration, gradient capture (retain_grad)
├── gradcam.py           Grad-CAM (Selvaraju et al., 2017)
├── gradcamplusplus.py   Grad-CAM++ (Chattopadhay et al., 2018)
├── hirescam.py          HiResCAM (Draelos & Carin, 2021)
├── factory.py           CAMFactory — registry; new methods plug in via
│                        @CAMFactory.register("name")
├── explanation.py       ActivationStats, region grid, structured explanation
├── visualization.py     colorization, overlays, region drawing, prediction card
├── engine.py            ExplainabilityEngine — orchestration, batching,
│                        artifact saving, dataset/folder modes, cleanup
└── utils.py             loading/validation, transform, normalization,
                         connected components, base64, memory reporting

API:   app/api/explainability.py  → POST /predict/explain
CLI:   scripts/explain.py
Tests: tests/test_explainability.py
```

### Design decisions

| Decision | Rationale |
|---|---|
| CAM implemented from scratch (no XAI library) | Zero extra dependencies; full control of hook lifecycle and batch semantics |
| **Strategy pattern** via `CAMStrategy` ABC + `CAMFactory` registry | New methods are one class + one decorator; engine/API/CLI unchanged |
| **Gradients via `retain_grad()` + forward hook only** | Avoids the `BackwardHookFunction` wrapper of `register_full_backward_hook`, which crashes with inplace layers (ReLU) used by EfficientNet |
| Engine owns an **independent model instance** | Explainability can never interfere with `PredictionService`; shared checkpoint, identical weights |
| **One forward pass per batch**, one backward per target class | No duplicate forwards; minimal latency |
| Hooks registered **inside `explain()` and removed in `finally`** | Guaranteed cleanup even on error; zero residual hooks after inference |
| Heatmaps/overlays resized to the **original image** with OpenCV | Matches requirement; documented approximation (see Limitations) |
| Preprocessing transform shared from one helper (`utils.build_transform`) | Prediction output is bit-identical to the inference pipeline |
| Overlay/bbox math in image space; explanation strictly **spatial + hedged** | No hallucinated anatomy outside the activated region |

## Pipeline

```
image ─→ validate ─→ preprocess (Resize+32, CenterCrop 380, Normalize)
      ─→ forward (grad enabled, one pass) ─→ softmax ─→ top-3 prediction
      ─→ per target class: backward ─→ CAM (weights × activations, ReLU)
      ─→ cv2 resize to original ─→ safe max-normalize (no NaN)
      ─→ heatmap (jet/inferno/viridis/magma)
      ─→ overlay (opacity 0.2–1.0) ─→ activation region (bbox, center, %)
      ─→ structured explanation ─→ prediction card ─→ save / base64
```

## Supported algorithms

| Method | Key (`--method`) | Formula |
|---|---|---|
| Grad-CAM | `gradcam` | `Σ_c w_c · A_c`, `w_c = GAP(∂y/∂A_c)` |
| Grad-CAM++ | `gradcam++` (alias `gradcampp`) | pixel-wise second-order weights, then spatial sum |
| HiResCAM | `hirescam` | `Σ_c A_c ⊙ ∂y/∂A_c` (element-wise, full resolution) |

Default target layer for EfficientNet-B0: **`features.8`** (last MBConv
block, 10×10 spatial). Override with `--target-layer` or
`target_layer=...`; auto-selection falls back to the last `Conv2d`.

## Usage

### CLI

```bash
# single image
python scripts/explain.py --input path/to/pet.jpg

# folder (all jpg/png)
python scripts/explain.py --input path/to/folder --limit 50

# validation dataset (same split as training, seed 42)
python scripts/explain.py --dataset --limit 100

# method / style / multiple classes
python scripts/explain.py --input pet.jpg --method gradcam++ \
    --colormap inferno --opacity 0.8 --target-class 5 --target-class 9

# custom checkpoint / device
python scripts/explain.py --input pet.jpg --checkpoint ml/pytorch/checkpoints/best_model.pth --device cpu
```

Outputs (per image, into `reports/explainability/`):

```
pet_original.png      original image
pet_heatmap.png       colored heatmap (primary class)
pet_raw_cam.png       raw activation map (grayscale)
pet_overlay.png       heatmap overlay + activated-region box
pet_card.png          prediction card (image + heatmap + overlay + top-3 + stats)
pet_heatmap_classN.png  additional target classes
```

### Python API

```python
from app.services.explainability import ExplainabilityEngine
from app.services.explainability.utils import load_image

with ExplainabilityEngine(method="hirescam", colormap="viridis") as engine:
    result = engine.explain_image(load_image("pet.jpg"))
    print(result.prediction, result.confidence)
    print(result.activation_stats[result.primary_class()])
    print(result.explanations[result.primary_class()]["summary"])
```

### HTTP API

* `POST /predict` — existing endpoint (unchanged): prediction, confidence, top-3.
* `POST /predict/explain` — multipart `file` upload with optional query
  params `method`, `opacity`, `colormap`, `target_class`; returns JSON with
  base64 PNG fields `original`, `heatmap`, `overlay`, `card`, plus
  `activation_stats`, `explanation`, `timings`, `peak_memory_mb`,
  `breed_information`.

## Activation region & explanation

Automatically derived from the heatmap (threshold 0.6):

* **Activation coverage** — fraction of pixels above threshold.
* **Bounding rectangle + center point** — largest connected component
  (`cv2.connectedComponentsWithStats`).
* **Most influential region** — argmax cell of a 3×3 image grid
  (`top-center`, `middle-left`, …).
* **Structured explanation** — summary sentence, focus regions, coverage,
  bounding box, center, and hedged spatial hints. Anatomical wording
  ("likely the head area") is emitted only when the region satisfies a
  strict position heuristic (upper third of image, plausible size) and is
  always phrased as an inference — nothing outside the activated region is
  ever asserted.

## Performance

* **Inference unchanged** — normal `/predict` never touches the XAI path.
* Explainability cost = one forward + one backward per explained class.
* Hooks exist only inside `explain()`; all handles removed in `finally`
  (verified by tests); tensors released, `torch.cuda.empty_cache()` on
  `close()`.
* Logged per image (JSON-able `extra` fields):
  target layer, inference/heatmap/overlay/total ms, peak memory
  (CUDA `max_memory_allocated`; CPU via `tracemalloc`), prediction,
  confidence.
* Example (CPU, 333×500 JPEG): inference ≈ 600–900 ms, heatmap ≈ 10 ms,
  overlay ≈ 7 ms, peak ≈ 20 MB.

## Testing

`pytest tests/test_explainability.py` — 29 tests (1 CUDA test skipped when
GPU absent), no checkpoint or network required (tiny deterministic CNN with
the same `features`/`classifier` shape). Coverage: heatmap generation and
resolution, overlay dimensions/dtype, all colormaps, opacity clamping, hook
cleanup (success + failure paths), batch vs single consistency, multi-class
targets, CPU/GPU, invalid/corrupt/missing images, all three algorithms,
factory validation, JSON-serializable summaries.

## Limitations

* Heatmaps are computed in model input space (380×380 after
  Resize+CenterCrop) and upscaled to the original canvas; pixel-perfect
  alignment holds for the model's view, not for out-of-crop content.
* The 3×3 region grid is heuristic; anatomical hints are deliberately
  hedged and never claim specific features (eyes, snout, …).
* `target_class` API bound is 0–36 (37 classes).
* Multi-class explanations cost one backward per class; keep the list small
  in the API.

## Future extensions

* Shapley-value methods (GradientShap / Integrated Gradients) as new
  strategies via `CAMFactory.register`.
* Masking-based ablation ("Remove and Retrain" / occlusions) for
  attribution sanity checks.
* Attention rollout for ConvNeXt heads.
* Batch endpoint (`/predict/explain/batch`) reusing the same engine.
