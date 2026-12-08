"""Grad-CAM figures: python scripts/make_gradcam.py --octdl-root path/to/OCTDL

Writes to docs/figures/:
- gradcam_oct2017.png: one correctly classified OCT2017 test scan per class.
- gradcam_octdl_drusen.png: OCTDL drusen scans, two recognized and two called CNV.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from octlens.data.datasets import OCTDLDataset  # noqa: E402
from octlens.data.transforms import build_transforms  # noqa: E402
from octlens.explain import GradCAM, last_conv_stage  # noqa: E402
from octlens.models.factory import build_model  # noqa: E402
from octlens.train import build_dataset  # noqa: E402

TEXT, MUTED = "#1f2933", "#6b7785"


def load_model(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = copy.deepcopy(checkpoint["config"])
    cfg["model"]["pretrained"] = False
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), cfg, checkpoint["classes"]


def explain(cam: GradCAM, dataset, idx: int, device: torch.device) -> dict:
    image, label = dataset[idx]
    heatmap, pred, probs = cam(image.to(device))
    return {
        "path": dataset.samples[idx][0],
        "label": label,
        "pred": pred,
        "prob": float(probs[pred]),
        "heatmap": heatmap,
    }


def overlay_figure(examples: list[dict], classes: list[str], credit: str, out: Path) -> None:
    """Top row: the scan. Bottom row: the scan with its Grad-CAM heatmap."""
    n = len(examples)
    aspect = float(
        np.mean([Image.open(ex["path"]).height / Image.open(ex["path"]).width for ex in examples])
    )
    panel = 3.2
    fig, axes = plt.subplots(2, n, figsize=(panel * n, 2 * panel * aspect + 1.0), squeeze=False)
    for col, ex in enumerate(examples):
        scan = Image.open(ex["path"]).convert("L")
        heat = Image.fromarray(np.uint8(ex["heatmap"] * 255)).resize(
            scan.size, Image.Resampling.BILINEAR
        )
        heat = np.asarray(heat) / 255.0

        top, bottom = axes[0, col], axes[1, col]
        top.imshow(scan, cmap="gray")
        bottom.imshow(scan, cmap="gray")
        bottom.imshow(heat, cmap="viridis", alpha=0.45, vmin=0, vmax=1)

        true, pred = classes[ex["label"]], classes[ex["pred"]]
        color = TEXT if true == pred else "#9b1c1c"
        top.set_title(
            f"True: {true}\nPredicted: {pred} ({ex['prob']:.2f})",
            fontsize=10,
            color=color,
            loc="left",
        )
        for ax in (top, bottom):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("Scan", color=MUTED)
    axes[1, 0].set_ylabel("Grad-CAM", color=MUTED)
    fig.text(0.01, -0.01, credit, fontsize=8, color=MUTED, ha="left", va="top")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make Grad-CAM figures")
    parser.add_argument("--checkpoint", default="outputs/cls_resnet18_oct2017/best.pt")
    parser.add_argument("--octdl-root", default="data/raw/OCTDL")
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, classes = load_model(args.checkpoint, device)
    cam = GradCAM(model, last_conv_stage(model))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    test = build_dataset(cfg, "test", train=False)
    picked = []
    for c in range(len(classes)):
        for idx, (_, label) in enumerate(test.samples):
            if label != c:
                continue
            ex = explain(cam, test, idx, device)
            if ex["pred"] == c:
                picked.append(ex)
                break
    overlay_figure(
        picked,
        classes,
        "Images: OCT2017, Kermany et al., Cell 2018 (CC BY 4.0). Brighter = more influence on the "
        "predicted class.",
        out / "gradcam_oct2017.png",
    )
    print(f"Wrote {out / 'gradcam_oct2017.png'}")

    octdl_root = Path(args.octdl_root)
    if not (octdl_root / "OCTDL_labels.csv").is_file():
        print(f"Skipping OCTDL figure: no labels file in {octdl_root}")
        return
    octdl = OCTDLDataset(
        octdl_root, classes, transform=build_transforms(cfg["data"]["image_size"], train=False)
    )
    drusen, cnv = classes.index("DRUSEN"), classes.index("CNV")
    results = [
        explain(cam, octdl, i, device) for i, (_, y) in enumerate(octdl.samples) if y == drusen
    ]
    right = sorted((r for r in results if r["pred"] == drusen), key=lambda r: -r["prob"])[:2]
    wrong = sorted((r for r in results if r["pred"] == cnv), key=lambda r: -r["prob"])[:2]
    overlay_figure(
        right + wrong,
        classes,
        "Images: OCTDL, Kulyabin et al., Scientific Data 2024 (CC BY 4.0). Red titles mark errors.",
        out / "gradcam_octdl_drusen.png",
    )
    print(f"Wrote {out / 'gradcam_octdl_drusen.png'}")


if __name__ == "__main__":
    main()
