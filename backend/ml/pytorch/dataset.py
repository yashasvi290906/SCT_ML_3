from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.pytorch.config import config

logger = logging.getLogger("ml.pytorch.dataset")


class OxfordPetsDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        indices: list[int] | None = None,
        transform: transforms.Compose | None = None,
        is_train: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.is_train = is_train
        self.samples: list[tuple[Path, int]] = []

        metadata_path = config.processed_dir / "feature_metadata.json"
        with open(metadata_path) as f:
            meta = json.load(f)
        all_breeds = meta["breeds"]
        breed_to_idx = {b: i for i, b in enumerate(all_breeds)}

        for species_dir in ["cats", "dogs"]:
            spath = self.data_dir / species_dir
            if not spath.is_dir():
                continue
            for breed_dir in sorted(spath.iterdir()):
                if not breed_dir.is_dir():
                    continue
                breed_name = breed_dir.name
                label = breed_to_idx.get(breed_name)
                if label is None:
                    continue
                for img_path in sorted(breed_dir.iterdir()):
                    if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                        continue
                    self.samples.append((img_path, label))

        if indices is not None:
            self.samples = [self.samples[i] for i in indices]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                raise ValueError("cv2.imread returned None")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = self.transform(image)
        except Exception:
            logger.warning("Corrupt image, using blank fallback: %s", img_path)
            dummy = np.zeros((config.image_size[0], config.image_size[1], 3), dtype=np.uint8)
            image = torch.from_numpy(dummy).permute(2, 0, 1).float().div(255.0)
            image = transforms.Normalize(mean=config.mean, std=config.std)(image)
        return image, label


# ---------------------------------------------------------------------------
# MixUp / CutMix utilities
# ---------------------------------------------------------------------------

def _rand_bbox(size: tuple[int, ...], lam: float) -> tuple[int, int, int, int]:
    """Generate a random bounding box for CutMix given lambda."""
    _, _, H, W = size
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = max(0, cx - cut_w // 2)
    bby1 = max(0, cy - cut_h // 2)
    bbx2 = min(W, cx + cut_w // 2)
    bby2 = min(H, cy + cut_h // 2)
    return bbx1, bby1, bbx2, bby2


# ---------------------------------------------------------------------------
# Batch unpacking helper
# ---------------------------------------------------------------------------

def unpack_batch(batch):
    """Safely unpack a batch into (images, labels, metadata).

    Supports three source formats:
      2-tuple/list   — (images, labels)              standard DataLoader
      4-tuple/list   — (images, labels_a, labels_b, lam)  MixUpCutMixCollator
      dict           — {'image': ..., 'label': ...}   dict-style loader

    Returns:
        images   (Tensor)
        labels   (Tensor) — primary labels (labels_a when MixUp/CutMix is active)
        metadata (dict)   — contains ``labels_b`` and ``lam`` for MixUp/CutMix
                            batches; empty dict for standard batches
    """
    if isinstance(batch, dict):
        images = batch["image"]
        labels = batch.get("label", batch.get("labels"))
        return images, labels, {}

    if isinstance(batch, (list, tuple)):
        n = len(batch)
        if n == 2:
            images, labels = batch
            return images, labels, {}
        if n == 4:
            images, labels_a, labels_b, lam = batch
            return images, labels_a, {"labels_b": labels_b, "lam": lam}

    raise ValueError(
        f"Cannot unpack batch: type={type(batch).__name__}, "
        f"len={len(batch) if hasattr(batch, '__len__') else '?'}"
    )


class MixUpCutMixCollator:
    """Batch collator that applies MixUp or CutMix with probability p."""

    def __init__(self, mixup_alpha: float = 0.2, cutmix_alpha: float = 1.0,
                 cutmix_prob: float = 0.5):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.cutmix_prob = cutmix_prob

    def __call__(self, batch: list[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        images = torch.stack([b[0] for b in batch], dim=0)
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)

        if np.random.random() < 0.5:
            use_cutmix = np.random.random() < self.cutmix_prob
            if use_cutmix:
                lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
                index = torch.randperm(images.size(0))
                bbx1, bby1, bbx2, bby2 = _rand_bbox(images.shape, lam)
                images[:, :, bbx1:bbx2, bby1:bby2] = images[index, :, bbx1:bbx2, bby1:bby2]
                lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(-1) * images.size(-2)))
            else:
                lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
                index = torch.randperm(images.size(0))
                images = lam * images + (1.0 - lam) * images[index]
            labels_a, labels_b = labels, labels[index]
        else:
            lam = 1.0
            labels_a, labels_b = labels, labels

        return images, labels_a, labels_b, torch.tensor(lam)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def _build_train_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(
            config.image_size[0],
            scale=config.crop_scale,
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=config.hflip_prob),
        transforms.RandomRotation(degrees=config.rotation_degrees),
        transforms.ColorJitter(*config.color_jitter),
        transforms.RandomPerspective(distortion_scale=config.perspective_distortion, p=0.5),
        transforms.RandomAffine(
            degrees=config.affine_degrees,
            translate=config.affine_translate,
            scale=config.affine_scale,
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.mean, std=config.std),
        transforms.RandomErasing(p=config.erase_prob),
    ])


def _build_val_test_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(
            config.image_size[0] + 32,
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.CenterCrop(config.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.mean, std=config.std),
    ])


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def _auto_batch_size() -> int:
    import torch.cuda as cuda
    if cuda.is_available():
        mem = cuda.get_device_properties(0).total_mem / (1024**3)
        if mem > 12:
            return 64
        elif mem > 6:
            return 32
        return 16
    return 32


def create_dataloaders(
    data_dir: str | Path,
    batch_size: int | None = None,
    num_workers: int | None = None,
    random_seed: int = 42,
    use_mixup_cutmix: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader, int]:
    from sklearn.model_selection import train_test_split

    if batch_size is None:
        batch_size = _auto_batch_size()
    config.batch_size = batch_size
    if num_workers is None:
        num_workers = config.num_workers
    import torch.cuda as cuda
    if not cuda.is_available() and num_workers > 2:
        num_workers = 2
        logger.info("CPU mode: capped num_workers to 2 to avoid OOM")
    pin = config.pin_memory and cuda.is_available()

    labels = np.load(str(config.processed_dir / "labels.npy"))
    n = len(labels)
    indices = np.arange(n)

    idx_temp, idx_test, _, _ = train_test_split(
        indices, labels, test_size=config.test_split,
        random_state=random_seed, stratify=labels,
    )
    val_frac = config.val_split / (1 - config.test_split)
    idx_train, idx_val, _, _ = train_test_split(
        idx_temp, labels[idx_temp], test_size=val_frac,
        random_state=random_seed, stratify=labels[idx_temp],
    )

    train_transform = _build_train_transform()
    val_test_transform = _build_val_test_transform()

    train_ds = OxfordPetsDataset(data_dir, indices=idx_train.tolist(),
                                  transform=train_transform, is_train=True)
    val_ds = OxfordPetsDataset(data_dir, indices=idx_val.tolist(),
                                transform=val_test_transform)
    test_ds = OxfordPetsDataset(data_dir, indices=idx_test.tolist(),
                                 transform=val_test_transform)

    collator = MixUpCutMixCollator(
        mixup_alpha=config.mixup_alpha,
        cutmix_alpha=config.cutmix_alpha,
        cutmix_prob=config.cutmix_prob,
    ) if use_mixup_cutmix else None

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin,
        persistent_workers=num_workers > 0,
        collate_fn=collator if use_mixup_cutmix else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
        persistent_workers=num_workers > 0,
    )

    return train_loader, val_loader, test_loader, len(labels)
