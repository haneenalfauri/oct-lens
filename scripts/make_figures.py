"""Make README figures from saved results: python scripts/make_figures.py

Reads history.json and metrics_*.json under outputs/ and writes PNGs to docs/figures/.
Figures whose inputs do not exist yet are skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAVY, SLATE = "#1f3a5f", "#9fb3c8"
TEXT, MUTED, GRID = "#1f2933", "#6b7785", "#e9edf1"

from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CMAP = LinearSegmentedColormap.from_list("navy", ["#ffffff", "#c9d6e3", NAVY])

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)


def load(path: Path) -> dict | list | None:
    return json.loads(path.read_text()) if path.is_file() else None


def training_curves(history: list[dict], out: Path) -> None:
    epochs = [h["epoch"] for h in history]
    best = max(history, key=lambda h: h["val_macro_f1"])

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(epochs, [h["train_loss"] for h in history], color=NAVY, lw=2)
    ax.plot(epochs, [h["val_loss"] for h in history], color=SLATE, lw=2)
    ax.axvline(best["epoch"], color=MUTED, lw=1, ls="--")
    ax.text(
        best["epoch"] + 0.3,
        ax.get_ylim()[1] * 0.95,
        f"best epoch ({best['epoch']})",
        color=MUTED,
        fontsize=9,
        va="top",
    )
    ax.annotate(
        "train",
        (epochs[-1], history[-1]["train_loss"]),
        xytext=(6, 0),
        textcoords="offset points",
        color=TEXT,
        va="center",
    )
    ax.annotate(
        "validation",
        (epochs[-1], history[-1]["val_loss"]),
        xytext=(6, 0),
        textcoords="offset points",
        color=TEXT,
        va="center",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Training vs validation loss (ResNet-18, OCT2017)", loc="left")
    ax.set_xticks(range(0, epochs[-1] + 1, 5))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID)
    fig.savefig(out)
    plt.close(fig)


def confusion_matrices(panels: list[tuple[str, dict]], classes: list[str], out: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.9))
    axes = [axes] if len(panels) == 1 else axes
    for ax, (title, metrics) in zip(axes, panels, strict=True):
        cm = metrics["confusion_matrix"]
        rates = [[v / max(sum(row), 1) for v in row] for row in cm]
        ax.imshow(rates, cmap=CMAP, vmin=0, vmax=1)
        for i, row in enumerate(cm):
            for j, v in enumerate(row):
                color = "white" if rates[i][j] > 0.6 else TEXT
                ax.text(
                    j,
                    i,
                    f"{v}\n{rates[i][j]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=color,
                )
        ax.set_xticks(range(len(classes)), classes, fontsize=9)
        ax.set_yticks(range(len(classes)), classes, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{title}\nmacro-F1 {metrics['macro_f1']:.3f}", loc="left")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def bar_chart(labels, values, colors, title, ylabel, fmt, out: Path, ymax=None) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    bars = ax.bar(labels, values, color=colors, width=0.55)
    for bar, v in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            fmt(v),
            ha="center",
            va="bottom",
            fontsize=10,
            color=TEXT,
        )
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.set_ylim(0, ymax or max(values) * 1.2)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    fig.savefig(out)
    plt.close(fig)


def merge_cm(cm: list[list[int]], classes: list[str], groups: dict[str, str]) -> list[list[int]]:
    """Merge rows and columns of a confusion matrix, e.g. CNV + DRUSEN -> AMD."""
    names = [groups.get(c, c) for c in classes]
    merged = list(dict.fromkeys(names))
    idx = [merged.index(n) for n in names]
    out = [[0] * len(merged) for _ in merged]
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            out[idx[i]][idx[j]] += v
    return out


def macro_f1(cm: list[list[int]]) -> float:
    k = len(cm)
    f1s = []
    for i in range(k):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(k)) - tp
        fn = sum(cm[i]) - tp
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / k


def domain_shift(test: dict, octdl: dict, classes: list[str], out: Path) -> None:
    """Macro-F1 on the training device vs a new device, with and without AMD merged."""
    amd = {"CNV": "AMD", "DRUSEN": "AMD"}
    scores = [m["macro_f1"] for m in (test, octdl)]
    merged = [macro_f1(merge_cm(m["confusion_matrix"], classes, amd)) for m in (test, octdl)]

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    x, w = [0, 1], 0.36
    series = [(-w / 2, scores, NAVY, "4 classes"), (w / 2, merged, SLATE, "CNV + drusen as AMD")]
    for offset, vals, color, name in series:
        bars = ax.bar([i + offset for i in x], vals, w * 0.94, color=color, label=name)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.01,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=TEXT,
            )
    ticks = ["OCT2017 test\n(Spectralis, same device)", "OCTDL\n(Optovue, new device)"]
    ax.set_xticks(x, ticks)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.1)
    ax.set_title("Performance on a new OCT device", loc="left", pad=28)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make README figures")
    parser.add_argument("--run", default="outputs/cls_resnet18_oct2017")
    parser.add_argument("--leaky-run", default="outputs/cls_resnet18_oct2017_leaky")
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()

    run, leaky = Path(args.run), Path(args.leaky_run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = ["CNV", "DME", "DRUSEN", "NORMAL"]

    history = load(run / "history.json")
    test = load(run / "metrics_test.json")
    octdl = load(run / "metrics_octdl.json")
    leaky_test = load(leaky / "metrics_test.json")
    made = []

    if history:
        training_curves(history, out / "training_curves.png")
        made.append("training_curves.png")

    panels = [
        (n, m) for n, m in [("OCT2017 test (Spectralis)", test), ("OCTDL (Optovue)", octdl)] if m
    ]
    if panels:
        confusion_matrices(panels, classes, out / "confusion_matrices.png")
        made.append("confusion_matrices.png")

    if test and leaky_test:
        errors = [
            sum(m["confusion_matrix"][i][j] for i in range(4) for j in range(4) if i != j)
            for m in (test, leaky_test)
        ]
        bar_chart(
            ["Test patients removed\n(OCT-Lens)", "Test patients kept\n(official split)"],
            errors,
            [NAVY, SLATE],
            "Keeping test patients in training hides errors\n(968-scan OCT2017 test set)",
            "Misclassified scans",
            str,
            out / "leakage.png",
        )
        made.append("leakage.png")

    if test and octdl:
        domain_shift(test, octdl, classes, out / "domain_shift.png")
        made.append("domain_shift.png")

    print("Wrote: " + (", ".join(made) if made else "nothing (no results found)") + f" -> {out}")


if __name__ == "__main__":
    main()
