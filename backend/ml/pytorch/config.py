from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=False)
class TrainingConfig:
    # -- Device --------------------------------------------------------------
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = torch.cuda.is_available()

    # -- Model ---------------------------------------------------------------
    model_name: str = "efficientnet_b0"
    pretrained: bool = True
    num_classes: int = 37
    image_size: tuple[int, int] = (380, 380)

    # -- Paths ---------------------------------------------------------------
    data_dir: Path = Path("datasets/raw")
    output_dir: Path = Path("ml/pytorch/checkpoints")
    processed_dir: Path = Path("datasets/processed")

    # -- Split ---------------------------------------------------------------
    train_split: float = 0.70
    val_split: float = 0.15
    test_split: float = 0.15
    random_seed: int = 42

    # -- DataLoader ----------------------------------------------------------
    num_workers: int = os.cpu_count() or 4
    pin_memory: bool = True
    persistent_workers: bool = True
    batch_size: int = 32

    # -- Stage 1 (frozen backbone) ------------------------------------------
    stage1_lr: float = 1e-3
    stage1_weight_decay: float = 1e-4
    stage1_patience: int = 10

    # -- Stage 2 (discriminative fine-tune) ----------------------------------
    stage2_cls_lr: float = 1e-4
    stage2_backbone_lr: float = 1e-5
    stage2_weight_decay: float = 1e-4
    stage2_patience: int = 10
    unfreeze_ratio: float = 0.35

    # -- Regularisation ------------------------------------------------------
    label_smoothing: float = 0.1
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    cutmix_prob: float = 0.5
    erase_prob: float = 0.25
    dropout1: float = 0.5
    dropout2: float = 0.5
    hidden_dim: int = 512
    grad_clip_max_norm: float = 1.0
    ema_decay: float = 0.999
    early_stop_min_delta: float = 0.001

    # -- Augmentation --------------------------------------------------------
    crop_scale: tuple[float, float] = (0.8, 1.0)
    hflip_prob: float = 0.5
    rotation_degrees: float = 15.0
    color_jitter: tuple[float, float, float, float] = (0.2, 0.2, 0.2, 0.05)
    perspective_distortion: float = 0.2
    affine_degrees: float = 15.0
    affine_translate: tuple[float, float] = (0.1, 0.1)
    affine_scale: tuple[float, float] = (0.9, 1.1)

    # -- Normalization (ImageNet) -------------------------------------------
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    # -- Determinism ---------------------------------------------------------
    deterministic: bool = True


config = TrainingConfig()
