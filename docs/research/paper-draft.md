# Research Paper Draft

**Working title:** *Explaining Fine-Grained Pet Breed Classification on a
Budget: Transfer Learning, Regularization, and Grad-CAM for CPU-Only
Deployment*

> **Status: DRAFT STRUCTURE — no experimental results are fabricated.**
> Every number below is either real (measured in this repo, cited to its
> artifact) or explicitly marked `[PLACEHOLDER]`. Do not submit a paper with
> placeholders. The structure is complete and ready to fill in as
> experiments are run.

---

## Abstract

[PLACEHOLDER — 150–200 words. Template:
We study fine-grained dog and cat breed identification under tight compute
constraints (CPU-only inference, small data). We compare a classical HOG+SVM
baseline with a transfer-learned EfficientNet-B0 trained in two stages with
label smoothing, MixUp, CutMix, and EMA. We report validation accuracy of
**0.9519** ([real] training_metadata.json) and show that Grad-CAM explanations
provide interpretable localization. We also describe a community data
flywheel with versioned datasets and retraining, and measure end-to-end
inference latency at concurrency levels from 1 to 50.]

## 1. Introduction

1.1 Motivation — pet breed identification as a representative fine-grained
classification problem ([PLACEHOLDER] context citations)

1.2 Why it matters: explainability in consumer-facing ML; trust requires
"show me why"

1.3 Contribution summary:
- A CPU-only, two-stage fine-tuned EfficientNet-B0 reaching **0.9519** val
  accuracy on 37 classes ([real])
- A systematic comparison with HOG+SVM and calibration behavior
  ([PLACEHOLDER] experiments to quantify)
- Grad-CAM / Grad-CAM++ / HiResCAM integration with structured explanations
  ([PLACEHOLDER] qualitative + human-eval results)
- A community-driven data pipeline (contribution → moderation → versioned
  retraining) ([real] system description; [PLACEHOLDER] data-growth study)

## 2. Related Work

2.1 Fine-grained visual categorization (FGVC) — [PLACEHOLDER] cites
2.2 Transfer learning for small datasets — [PLACEHOLDER] cites
2.3 Explainability: CAM, Grad-CAM, Grad-CAM++, HiResCAM, attention-based —
[PLACEHOLDER] cites
2.4 Pet/bird classification benchmarks (Stanford Dogs, Oxford-IIIT Pets,
CUB-200) — [PLACEHOLDER] cites; note licensing/terms of use of any dataset used

## 3. Dataset

3.1 Sources: publicly available pet image datasets (Stanford Dogs and
equivalent cat sets) — **state exact sources, sizes, and licenses** in the
final draft; keep provenance records in `backend/datasets/` ([REAL] for what is
shipped, [PLACEHOLDER] for any external re-hosting)

3.2 Composition: 37 classes, 5,143 train / 1,103 val / 1,103 test, seed 42
([real] training_metadata.json)

3.3 Class distribution and known imbalance ([PLACEHOLDER] — compute per-class
counts and report)

3.4 Preprocessing: square pad-resize, histogram equalization, denoise,
ImageNet normalization ([real] app/preprocessing.py)

## 4. Methodology

4.1 Task definition: 37-way classification with a calibrated "recognized"
gate (confidence threshold) ([real] — threshold default in settings)

4.2 Classical baseline: HOG (9 orientations, 8×8 cells, 2×2 blocks, L2-Hys)
→ standardized vector → RBF SVM with Platt calibration ([real] ml/svm + feature
pipeline)

4.3 Deep baseline: EfficientNet-B0, ImageNet init ([real] ml/pytorch/model.py)

4.4 Two-stage fine-tuning: (1) frozen backbone, head at lr 1e-3;
(2) unfreeze 35%, classifier 1e-4 / backbone 1e-5 ([real])

4.5 Regularization suite: label smoothing 0.1, MixUp α=0.2, CutMix α=1.0,
EMA 0.999, grad-clip 1.0, batch 32, 380×380 input ([real])

4.6 Calibration: softmax + temperature/Platt; evaluation of Brier score and
ECE ([PLACEHOLDER] experiments)

4.7 Explainability: Grad-CAM family on last conv block; heatmap→overlay
pipeline ([real] ml/pytorch/gradcam.py)

## 5. Model Architecture

5.1 EfficientNet-B0: MBConv + SE blocks, compound scaling, parameter count
5.3M ([real]); classification head (pool → dropout → linear → 37 logits)

5.2 Design rationale vs B3/ResNet50/ConvNeXt-Tiny ([real] — all are
implemented in model.py; report a comparison table in results)

## 6. Training

6.1 Hardware: CPU-only, 8 workers, seed 42 ([real])

6.2 Schedules, optimizers (AdamW, betas), warmup, LR schedule
([PLACEHOLDER] exact config if not in metadata)

6.3 Early stopping/overfitting guard (`overfitting_aborted` flag in metadata
— [real] field exists; report its value)

6.4 Reproducibility: pinned versions in requirements.txt, seed, metadata
JSON saved per run ([real])

## 7. Evaluation

7.1 Metrics: accuracy, per-class F1, macro/micro averages, confusion matrix,
ECE, latency p50/p95, throughput ([PLACEHOLDER] to be computed from
`ml/pytorch/evaluate.py` + stress report)

7.2 Existing measurements to reuse:
- Best val accuracy 0.9519; final val 0.9501 ([real])
- CPU inference avg 553 ms, p95 674 ms at concurrency 10 ([real] reports/stress_report.json)
- SVM baseline metrics ([PLACEHOLDER] — run evaluate script)

## 8. Results

8.1 Accuracy table: HOG+SVM vs EfficientNet-B0 vs [ONNX] ([PLACEHOLDER] numbers)

8.2 Latency/throughput table ([real] stress report; add ONNX row)

8.3 Calibration: reliability diagrams ([PLACEHOLDER])

8.4 Qualitative explainability: sample figure with heatmaps per class family
([REAL] generation tooling in features/visualization.py; [PLACEHOLDER] figure
selection)

## 9. Discussion

9.1 Why regularization mattered more than architecture at 5k images
(discussion supported by training history JSON — [real] artifact)

9.2 Confusion patterns between visually similar breeds ([PLACEHOLDER]
confusion matrix analysis)

9.3 Grad-CAM reliability on fine-grained cues (small region localization
limits) ([PLACEHOLDER] human evaluation)

9.4 CPU-only constraints: throughput ceiling, memory trade-offs ([real]
measurements)

## 10. Limitations

- 37 classes; long-tail and out-of-distribution behavior untested
  ([real] limitation)
- No object detection — multi-pet images confuse the classifier ([real])
- Single-seed results ([PLACEHOLDER] — run 3–5 seeds for variance)
- No human evaluation of explanations yet ([real] — not implemented)
- Dataset provenance/legal re-distribution constraints ([PLACEHOLDER] —
  document before release)

## 11. Future Work

- ONNX export speedup evaluation ([real] pipeline registered)
- Active learning / uncertain-sample mining from the contribution queue
- Automated model cards per release; ECE monitoring in production
- Human-in-the-loop explanation evaluation

## 12. References (placeholders)

- He, K. et al., *Deep Residual Learning* — as needed
- Selvaraju, R. et al., *Grad-CAM: Visual Explanations from Deep Networks* — 2017
- Chattopadhay, A. et al., *Grad-CAM++* — 2018
- Jiang, P.-T. et al., *HiResCAM* — 2021
- Tan, M. & Le, Q., *EfficientNet* — 2019
- Dalal, N. & Triggs, B., *HOG for Human Detection* — 2005
- Khosla, A. et al., *Stanford Dogs* — 2011
- Parkhi, O. et al., *Oxford-IIIT Pets* — 2012
- Szegedy, C. et al., *Rethinking the Inception Architecture* (label smoothing) — 2016
- Zhang, H. et al., *mixup* — 2018
- Yun, S. et al., *CutMix* — 2019

> Fill remaining citations during writing; every borrowed figure needs its
> citation, and every claimed experiment needs a committed script + output
> artifact in this repo.

---

## Submission checklist

- [ ] Every `[PLACEHOLDER]` resolved or removed
- [ ] Every number traceable to `backend/reports/` or `training_metadata.json`
- [ ] Dataset licenses quoted; no unlicensed redistribution
- [ ] Reproducibility: pinned env, seed, scripts committed
- [ ] Figure sources (Grad-CAM samples) included with permissions
- [ ] Author contributions + acknowledgements section added
