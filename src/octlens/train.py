"""Training entry point: python -m octlens.train --config configs/classification.yaml"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from octlens.data.datasets import OCT2017Dataset
from octlens.data.transforms import build_transforms
from octlens.models.factory import build_model
from octlens.utils.config import load_config, set_seed
from octlens.utils.metrics import classification_metrics


def build_dataset(cfg: dict, split: str, train: bool) -> OCT2017Dataset:
    d = cfg["data"]
    return OCT2017Dataset(
        root=d["root"],
        split=split,
        classes=d["classes"],
        transform=build_transforms(d["image_size"], train=train),
        val_fraction=d.get("val_fraction", 0.1),
        seed=cfg.get("seed", 42),
        exclude_test_patients=d.get("exclude_test_patients", True),
    )


def build_loader(cfg: dict, dataset, shuffle: bool, device: torch.device) -> DataLoader:
    workers = cfg["data"].get("num_workers", 4)
    return DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


def class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights so every class contributes equally to the loss."""
    counts = Counter(labels)
    total = len(labels)
    return torch.tensor(
        [total / (num_classes * max(counts[c], 1)) for c in range(num_classes)],
        dtype=torch.float32,
    )


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over ``loader``. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, y_true, y_pred = 0.0, [], []

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc="train" if training else "eval", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=1).tolist())

    return total_loss / len(y_true), y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an OCT-Lens model")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg["task"] != "classification":
        raise ValueError(f"Unsupported task: {cfg['task']}")
    t = cfg["train"]
    if t.get("optimizer", "adamw") != "adamw" or t.get("scheduler", "cosine") != "cosine":
        raise ValueError("Only optimizer=adamw and scheduler=cosine are supported.")

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = cfg["data"]["classes"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out_dir / "config.yaml")

    train_ds = build_dataset(cfg, "train", train=True)
    val_ds = build_dataset(cfg, "val", train=False)
    train_loader = build_loader(cfg, train_ds, shuffle=True, device=device)
    val_loader = build_loader(cfg, val_ds, shuffle=False, device=device)
    print(f"Experiment: {cfg['experiment_name']} on {device}")
    print(f"Train: {len(train_ds)} images | Val: {len(val_ds)} images")

    model = build_model(cfg).to(device)
    weights = class_weights([label for _, label in train_ds.samples], len(classes))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["epochs"])

    best_f1, history = -1.0, []
    for epoch in range(1, t["epochs"] + 1):
        start = time.time()
        train_loss, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, y_true, y_pred = run_epoch(model, val_loader, criterion, device)
        lr = scheduler.get_last_lr()[0]
        scheduler.step()

        metrics = classification_metrics(y_true, y_pred, classes)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "lr": lr,
            "seconds": round(time.time() - start),
        }
        history.append(row)
        print(
            f"epoch {epoch:3d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
            f"val acc {metrics['accuracy']:.4f} | val macro-F1 {metrics['macro_f1']:.4f} | "
            f"{row['seconds']}s"
        )

        checkpoint = {
            "model": model.state_dict(),
            "config": cfg,
            "classes": classes,
            "epoch": epoch,
            "val_metrics": metrics,
        }
        torch.save(checkpoint, out_dir / "last.pt")
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save(checkpoint, out_dir / "best.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"Best val macro-F1: {best_f1:.4f} (saved to {out_dir / 'best.pt'})")


if __name__ == "__main__":
    main()
