from __future__ import annotations

import json
import logging
import random
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.pytorch.config import config
from ml.pytorch.dataset import create_dataloaders, unpack_batch
from ml.pytorch.model import build_model, freeze_backbone, unfreeze_top_layers

logger = logging.getLogger("ml.pytorch.train")


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def set_determinism(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

class EMA:
    """Exponential Moving Average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().cpu()

    def update(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad:
                new = self.decay * self.shadow[name].to(param.device) + (1.0 - self.decay) * param.data
                self.shadow[name] = new.cpu()

    def apply(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone().cpu()
                param.data = self.shadow[name].to(param.device)

    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name].to(param.device)
        self.backup.clear()

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd: dict) -> None:
        if "decay" in sd:
            self.decay = sd["decay"]
        if "shadow" in sd:
            self.shadow = sd["shadow"]


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
            return True
        return False


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------

def _mixup_criterion(
    criterion: nn.Module, pred: torch.Tensor,
    y_a: torch.Tensor, y_b: torch.Tensor, lam: float,
) -> torch.Tensor:
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str | Path,
    epoch: int,
    stage: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: object | None,
    ema: EMA | None,
    history: dict,
    best_val_acc: float,
    val_acc: float,
    val_loss: float,
) -> None:
    """Persist a full training state to ``path`` (atomic write)."""
    payload = {
        "epoch": epoch,
        "stage": stage,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "ema": ema.state_dict() if ema is not None else None,
        "history": history,
        "best_val_acc": best_val_acc,
        "val_acc": val_acc,
        "val_loss": val_loss,
        "config": {k: str(v) if isinstance(v, Path) else v
                   for k, v in vars(config).items() if not k.startswith("_")},
        "random_seed": config.random_seed,
    }
    tmp_path = Path(str(path) + ".tmp")
    torch.save(payload, str(tmp_path))
    tmp_path.replace(Path(path))


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: object | None = None,
    ema: EMA | None = None,
    device: torch.device | None = None,
) -> dict:
    """Load a checkpoint.

    Restores the model state whenever ``model`` is supplied, and restores
    optimizer / scheduler / EMA whenever the corresponding object is supplied
    AND the checkpoint contains its state. Missing or incompatible state is
    skipped with a warning (backward compatibility) instead of crashing.
    """
    if device is None:
        device = torch.device(config.device)
    ckpt = torch.load(str(path), map_location=device, weights_only=False)

    restored = {"optimizer": False, "scheduler": False, "ema": False}

    if model is not None and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            restored["optimizer"] = True
        except Exception as e:
            logger.warning("Could not restore optimizer state: %s", e)

    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        try:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            restored["scheduler"] = True
        except Exception as e:
            logger.warning("Could not restore scheduler state: %s", e)

    if ema is not None and ckpt.get("ema") is not None:
        try:
            ema.load_state_dict(ckpt["ema"])
            restored["ema"] = True
        except Exception as e:
            logger.warning("Could not restore EMA state: %s", e)

    return {
        "epoch": ckpt.get("epoch", 0),
        "stage": ckpt.get("stage", 1),
        "history": ckpt.get("history", {}),
        "best_val_acc": ckpt.get("best_val_acc", 0.0),
        "val_acc": ckpt.get("val_acc", 0.0),
        "val_loss": ckpt.get("val_loss", float("inf")),
        "random_seed": ckpt.get("random_seed", config.random_seed),
        "restored": restored,
    }


def _log_resume_banner(resume_info: dict, stage: int, history_entries: int) -> None:
    entries = history_entries if history_entries > 0 else resume_info["epoch"] + 1
    restored = resume_info["restored"]
    logger.info("=" * 37)
    logger.info("RESUMING TRAINING")
    logger.info("Stage : %d", stage)
    logger.info("Epoch : %d", resume_info["epoch"] + 1)
    logger.info("Best Val Acc : %.4f", resume_info["best_val_acc"])
    logger.info("History Entries : %d", entries)
    logger.info("Optimizer Restored : %s", "YES" if restored["optimizer"] else "NO")
    logger.info("Scheduler Restored : %s", "YES" if restored["scheduler"] else "NO")
    logger.info("EMA Restored : %s", "YES" if restored["ema"] else "NO")
    logger.info("=" * 37)


# ---------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: GradScaler | None,
    use_amp: bool,
    ema: EMA | None = None,
    desc: str = "Train",
    epoch_lr: float = 0.0,
) -> dict:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(loader, desc=desc, leave=False)
    for batch in loop:
        images, labels, meta = unpack_batch(batch)
        images = images.to(device)
        labels = labels.to(device)
        labels_b = meta.get("labels_b")
        lam = meta.get("lam")
        use_mix = labels_b is not None and lam is not None
        if use_mix:
            labels_b = labels_b.to(device)
            lam = lam.to(device)

        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with autocast(device_type=device.type):
                outputs = model(images)
                if use_mix:
                    loss = _mixup_criterion(criterion, outputs, labels, labels_b, lam)
                else:
                    loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            if use_mix:
                loss = _mixup_criterion(criterion, outputs, labels, labels_b, lam)
            else:
                loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_max_norm)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        total += images.size(0)
        if use_mix:
            correct += (lam * (preds == labels).float() + (1.0 - lam) * (preds == labels_b).float()).sum().item()
        else:
            correct += (preds == labels).sum().item()
        loop.set_postfix(loss=loss.item(), acc=correct / max(total, 1))

    return {
        "loss": running_loss / max(total, 1),
        "acc": correct / max(total, 1),
        "lr": optimizer.param_groups[0]["lr"] if not isinstance(epoch_lr, float) else epoch_lr,
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    desc: str = "Val",
    use_amp: bool = False,
) -> dict:
    model.eval()
    running_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for batch in tqdm(loader, desc=desc, leave=False):
        images, labels, _ = unpack_batch(batch)
        images, labels = images.to(device), labels.to(device)
        if use_amp:
            with autocast(device_type=device.type):
                outputs = model(images)
        else:
            outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
    rec = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    avg_loss = running_loss / max(len(loader.dataset), 1)

    return {"loss": avg_loss, "acc": acc, "precision": prec, "recall": rec, "f1": f1}


# ---------------------------------------------------------------------------
# Overfitting guard
# ---------------------------------------------------------------------------

class OverfittingGuard:
    """Abort if train_acc > 98% while val_acc stagnates for N epochs."""

    def __init__(self, patience: int = 10):
        self.patience = patience
        self.counter = 0
        self.triggered = False

    def check(self, train_acc: float, val_acc: float, val_loss: float) -> bool:
        if train_acc > 0.98 and (val_acc < train_acc - 0.10 or val_loss > 0.5):
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
                return True
        else:
            self.counter = 0
        return False


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------

def _new_history() -> dict:
    return {
        "stage1_train_loss": [], "stage1_val_loss": [],
        "stage1_train_acc": [], "stage1_val_acc": [],
        "stage2_train_loss": [], "stage2_val_loss": [],
        "stage2_train_acc": [], "stage2_val_acc": [],
        "lr": [], "gen_gap": [],
    }


def _merge_history(saved_history, default: dict) -> dict:
    """Merge saved history into the default structure, preserving all entries."""
    merged = dict(default)
    if isinstance(saved_history, dict):
        for k, v in saved_history.items():
            if isinstance(v, list):
                merged.setdefault(k, []).extend(v)
            elif v is not None:
                merged.setdefault(k, []).append(v)
    return merged


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------

def train_pipeline(resume_from: str | Path | None = None) -> dict:
    set_determinism(config.random_seed)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(config.device)
    use_amp = config.use_amp and device.type == "cuda"
    scaler = GradScaler("cuda") if use_amp else None

    logger.info("Device: %s | AMP: %s | Batch: %d | Workers: %d",
                device, use_amp, config.batch_size, config.num_workers)

    train_loader, val_loader, test_loader, n_total = create_dataloaders(
        config.data_dir, use_mixup_cutmix=True,
    )
    logger.info("Data: %d train / %d val / %d test (of %d)",
                len(train_loader.dataset), len(val_loader.dataset),
                len(test_loader.dataset), n_total)

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    history = _new_history()
    current_stage = 1
    best_val_acc = 0.0
    resume_info: dict | None = None

    if resume_from:
        resume_info = load_checkpoint(resume_from, model=model, device=device)
        current_stage = resume_info["stage"]
        best_val_acc = resume_info["best_val_acc"]
        history = _merge_history(resume_info["history"], history)
        logger.info("Loaded resume checkpoint: %s (stage=%d, epoch=%d)",
                    resume_from, current_stage, resume_info["epoch"])

    latest_path = output_dir / "latest_checkpoint.pth"

    optimizer: torch.optim.Optimizer | None = None
    scheduler: object | None = None
    ema: EMA | None = None
    overfit_guard: OverfittingGuard | None = None
    cur_epoch = 0
    train_acc = 0.0
    val_acc = 0.0
    val_loss = float("inf")

    try:
        # ── Stage 1: Frozen backbone ────────────────────────────────────
        if current_stage == 1:
            logger.info("=" * 60)
            logger.info("STAGE 1 — Frozen backbone")
            logger.info("=" * 60)

            freeze_backbone(model)
            optimizer = torch.optim.AdamW(
                model.classifier.parameters(),
                lr=config.stage1_lr,
                weight_decay=config.stage1_weight_decay,
            )
            scheduler = CosineAnnealingLR(optimizer, T_max=50)
            ema = EMA(model, decay=config.ema_decay)
            stopper = EarlyStopping(patience=config.stage1_patience,
                                     min_delta=config.early_stop_min_delta)
            overfit_guard = OverfittingGuard(patience=10)
            best_loss = float("inf")

            if resume_info is not None:
                restored = load_checkpoint(resume_from, optimizer=optimizer,
                                           scheduler=scheduler, ema=ema, device=device)
                resume_info["restored"] = restored["restored"]
                _log_resume_banner(resume_info, 1, len(history.get("stage1_val_acc", [])))

            epoch_start = resume_info["epoch"] + 1 if resume_info is not None else 0

            for epoch in range(epoch_start, 200):
                cur_epoch = epoch
                result = train_one_epoch(
                    model, train_loader, criterion, optimizer, device, scaler, use_amp,
                    ema=ema, desc=f"S1 E{epoch}",
                )
                train_acc, train_loss = result["acc"], result["loss"]

                ema.apply(model)
                val_result = validate(model, val_loader, criterion, device, use_amp=use_amp)
                ema.restore(model)

                val_loss, val_acc = val_result["loss"], val_result["acc"]
                scheduler.step()

                history["stage1_train_loss"].append(round(train_loss, 4))
                history["stage1_val_loss"].append(round(val_loss, 4))
                history["stage1_train_acc"].append(round(train_acc, 4))
                history["stage1_val_acc"].append(round(val_acc, 4))
                history["lr"].append(optimizer.param_groups[0]["lr"])
                history["gen_gap"].append(round(train_acc - val_acc, 4))

                logger.info(
                    "S1 E%d — train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f | gap=%.4f | lr=%.6f",
                    epoch, train_loss, train_acc, val_loss, val_acc, train_acc - val_acc,
                    optimizer.param_groups[0]["lr"],
                )

                if val_loss < best_loss:
                    best_loss = val_loss
                    save_checkpoint(output_dir / "best_stage1_model.pth", epoch, 1,
                                    model, optimizer, scheduler, ema, history,
                                    best_val_acc, val_acc, val_loss)
                    logger.info("  -> Saved best_stage1_model.pth (val_loss=%.4f)", val_loss)

                save_checkpoint(latest_path, epoch, 1, model, optimizer, scheduler,
                                ema, history, best_val_acc, val_acc, val_loss)

                if stopper(val_loss):
                    logger.info("Stage 1 early stopping (patience=%d)", config.stage1_patience)
                    break

        # ── Stage 2: Discriminative fine-tune ───────────────────────────
        if current_stage <= 2:
            if current_stage == 1:
                stage1_ckpt = output_dir / "best_stage1_model.pth"
                if stage1_ckpt.exists():
                    load_checkpoint(stage1_ckpt, model=model, device=device)
                    logger.info("Loaded best Stage 1 weights for Stage 2")

            logger.info("=" * 60)
            logger.info("STAGE 2 — Discriminative fine-tune (last %.0f%% of backbone)",
                        config.unfreeze_ratio * 100)
            logger.info("=" * 60)

            # Freeze first so requires_grad flags match the original Stage 2
            # setup regardless of whether we come from Stage 1 or a checkpoint.
            freeze_backbone(model)
            unfreeze_top_layers(model, config.unfreeze_ratio)

            param_groups = [
                {"params": model.classifier.parameters(),
                 "lr": config.stage2_cls_lr,
                 "weight_decay": config.stage2_weight_decay},
            ]
            backbone_params = [
                p for name, p in model.named_parameters()
                if "classifier" not in name and p.requires_grad
            ]
            param_groups.append({
                "params": backbone_params,
                "lr": config.stage2_backbone_lr,
                "weight_decay": config.stage2_weight_decay,
            })

            optimizer = torch.optim.AdamW(param_groups)
            scheduler = CosineAnnealingLR(optimizer, T_max=100)
            ema = EMA(model, decay=config.ema_decay)
            stopper = EarlyStopping(patience=config.stage2_patience,
                                     min_delta=config.early_stop_min_delta)
            overfit_guard = OverfittingGuard(patience=10)

            epoch_start = 0
            if resume_info is not None and current_stage == 2:
                restored = load_checkpoint(resume_from, optimizer=optimizer,
                                           scheduler=scheduler, ema=ema, device=device)
                resume_info["restored"] = restored["restored"]
                _log_resume_banner(resume_info, 2, len(history.get("stage2_val_acc", [])))
                epoch_start = resume_info["epoch"] + 1

            for epoch in range(epoch_start, 300):
                cur_epoch = epoch
                result = train_one_epoch(
                    model, train_loader, criterion, optimizer, device, scaler, use_amp,
                    ema=ema, desc=f"S2 E{epoch}",
                )
                train_acc, train_loss = result["acc"], result["loss"]

                ema.apply(model)
                val_result = validate(model, val_loader, criterion, device, use_amp=use_amp)
                ema.restore(model)

                val_loss, val_acc = val_result["loss"], val_result["acc"]
                scheduler.step()

                history["stage2_train_loss"].append(round(train_loss, 4))
                history["stage2_val_loss"].append(round(val_loss, 4))
                history["stage2_train_acc"].append(round(train_acc, 4))
                history["stage2_val_acc"].append(round(val_acc, 4))
                history["lr"].append(optimizer.param_groups[0]["lr"])
                history["gen_gap"].append(round(train_acc - val_acc, 4))

                logger.info(
                    "S2 E%d — train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f | gap=%.4f | lr_cls=%.6f lr_bn=%.6f",
                    epoch, train_loss, train_acc, val_loss, val_acc, train_acc - val_acc,
                    optimizer.param_groups[0]["lr"],
                    optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else 0,
                )

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    save_checkpoint(output_dir / "best_model.pth", epoch, 2,
                                    model, optimizer, scheduler, ema, history,
                                    best_val_acc, val_acc, val_loss)
                    logger.info("  -> Saved best_model.pth (val_acc=%.4f)", val_acc)

                save_checkpoint(latest_path, epoch, 2, model, optimizer, scheduler,
                                ema, history, best_val_acc, val_acc, val_loss)

                if stopper(val_loss):
                    logger.info("Stage 2 early stopping (patience=%d)", config.stage2_patience)
                    break

                if overfit_guard.check(train_acc, val_acc, val_loss):
                    logger.warning(
                        "OVERFITTING DETECTED: train=%.4f val=%.4f — aborting",
                        train_acc, val_acc,
                    )
                    break

    except KeyboardInterrupt:
        print("\nTraining interrupted.")
        if optimizer is not None and ema is not None:
            save_checkpoint(latest_path, cur_epoch, current_stage, model, optimizer,
                            scheduler, ema, history, best_val_acc, val_acc, val_loss)
            print("Checkpoint saved.")
            logger.info("Interrupted by user — checkpoint saved to %s", latest_path)
        else:
            print("No checkpoint saved (training had not started).")
        return history

    except Exception:
        logger.error("Training crashed: %s", traceback.format_exc())
        if optimizer is not None and ema is not None:
            save_checkpoint(latest_path, cur_epoch, current_stage, model, optimizer,
                            scheduler, ema, history, best_val_acc, val_acc, val_loss)
            logger.info("Crash checkpoint saved to %s", latest_path)
        raise

    # ── Save final artefacts ────────────────────────────────────────────
    save_checkpoint(latest_path, cur_epoch, current_stage, model, optimizer,
                    scheduler, ema, history, best_val_acc, val_acc, val_loss)

    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    metadata = {
        "training_completed": datetime.now(timezone.utc).isoformat(),
        "model_name": config.model_name,
        "num_classes": config.num_classes,
        "image_size": list(config.image_size),
        "device": config.device,
        "use_amp": use_amp,
        "batch_size": config.batch_size,
        "stage1_lr": config.stage1_lr,
        "stage2_cls_lr": config.stage2_cls_lr,
        "stage2_backbone_lr": config.stage2_backbone_lr,
        "label_smoothing": config.label_smoothing,
        "mixup_alpha": config.mixup_alpha,
        "cutmix_alpha": config.cutmix_alpha,
        "ema_decay": config.ema_decay,
        "grad_clip_max_norm": config.grad_clip_max_norm,
        "unfreeze_ratio": config.unfreeze_ratio,
        "best_val_acc": round(best_val_acc, 4),
        "final_train_acc": round(train_acc, 4),
        "final_val_acc": round(val_acc, 4),
        "generalization_gap": round(train_acc - val_acc, 4),
        "n_train": len(train_loader.dataset),
        "n_val": len(val_loader.dataset),
        "n_test": len(test_loader.dataset),
        "num_workers": config.num_workers,
        "random_seed": config.random_seed,
        "overfitting_aborted": overfit_guard.triggered if overfit_guard is not None else False,
    }
    with open(output_dir / "training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE — Best val acc: %.4f | Gap: %.4f",
                best_val_acc, train_acc - val_acc)
    logger.info("=" * 60)

    return history
