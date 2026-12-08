"""Evaluate a trained classifier: python -m octlens.evaluate --checkpoint outputs/.../best.pt

Use ``--dataset octdl`` to test on OCTDL (Optovue), a different OCT device.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn

from octlens.data.datasets import OCTDLDataset
from octlens.data.transforms import build_transforms
from octlens.models.factory import build_model
from octlens.train import build_dataset, build_loader, run_epoch
from octlens.utils.metrics import classification_metrics, merge_classes

AMD_GROUPS = {"CNV": "AMD", "DRUSEN": "AMD"}


def print_metrics(title: str, metrics: dict) -> None:
    print(f"{title}: accuracy {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f}")
    print(f"{'class':<8} {'precision':>9} {'recall':>7} {'f1':>7} {'n':>6}")
    for name, m in metrics["per_class"].items():
        p, r, f1, n = m["precision"], m["recall"], m["f1"], m["support"]
        print(f"{name:<8} {p:>9.4f} {r:>7.4f} {f1:>7.4f} {n:>6}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an OCT-Lens classifier")
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt file from training")
    parser.add_argument("--dataset", default="oct2017", choices=["oct2017", "octdl"])
    parser.add_argument("--split", default="test", choices=["val", "test"], help="OCT2017 only")
    parser.add_argument("--root", default="data/raw/OCTDL", help="OCTDL folder with the labels CSV")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = copy.deepcopy(checkpoint["config"])
    cfg["model"]["pretrained"] = False
    classes = checkpoint["classes"]

    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    if args.dataset == "octdl":
        transform = build_transforms(cfg["data"]["image_size"], train=False)
        dataset = OCTDLDataset(args.root, classes, transform=transform)
        tag = "octdl"
    else:
        dataset = build_dataset(cfg, args.split, train=False)
        tag = args.split

    loader = build_loader(cfg, dataset, shuffle=False, device=device)
    _, y_true, y_pred = run_epoch(model, loader, nn.CrossEntropyLoss(), device)
    metrics = classification_metrics(y_true, y_pred, classes)

    true_amd, amd_classes = merge_classes(y_true, classes, AMD_GROUPS)
    pred_amd, _ = merge_classes(y_pred, classes, AMD_GROUPS)
    metrics["amd_merged"] = classification_metrics(true_amd, pred_amd, amd_classes)

    print(f"{tag}: {len(dataset)} images (checkpoint epoch {checkpoint['epoch']})")
    print_metrics("4 classes", metrics)
    print_metrics("CNV + DRUSEN merged as AMD", metrics["amd_merged"])

    out_path = Path(args.checkpoint).with_name(f"metrics_{tag}.json")
    out_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
