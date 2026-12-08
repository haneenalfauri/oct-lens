"""Dataset classes for OCT-Lens."""

from __future__ import annotations

import csv
import random
from pathlib import Path

SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


def parse_patient_id(path: str | Path) -> str:
    """Return the patient ID from an OCT2017 file name (``<CLASS>-<patient>-<n>.jpeg``)."""
    parts = Path(path).stem.split("-")
    if len(parts) < 3:
        raise ValueError(f"Unexpected OCT2017 file name: {Path(path).name}")
    return parts[1]


def split_by_patient(
    paths: list[Path], val_fraction: float, seed: int
) -> tuple[list[Path], list[Path]]:
    """Split image paths into train/val so that no patient appears in both."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    patients = sorted({parse_patient_id(p) for p in paths})
    random.Random(seed).shuffle(patients)
    n_val = max(1, round(len(patients) * val_fraction))
    val_patients = set(patients[:n_val])

    train, val = [], []
    for p in paths:
        (val if parse_patient_id(p) in val_patients else train).append(p)
    return train, val


class _ImageListDataset:
    """Holds ``(path, label)`` pairs and loads each image as grayscale on access."""

    samples: list[tuple[Path, int]]
    transform = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from PIL import Image

        path, label = self.samples[idx]
        with Image.open(path) as img:
            image = img.convert("L")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class OCT2017Dataset(_ImageListDataset):
    """Kermany OCT2017 B-scans with CNV / DME / DRUSEN / NORMAL labels.

    Validation is carved out of the official training set by patient. The 32-image
    ``val/`` folder shipped with some copies is ignored: it is too small to tune on.

    Most patients in the official test set also appear in ``train/``. With
    ``exclude_test_patients=True`` their training images are dropped, so test results
    measure generalization to unseen patients.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        classes: list[str],
        transform=None,
        val_fraction: float = 0.1,
        seed: int = 42,
        exclude_test_patients: bool = True,
    ):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

        self.root = Path(root)
        self.split = split
        self.classes = list(classes)
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.transform = transform

        source = self.root / ("test" if split == "test" else "train")
        paths = self._list_images(source)

        if split != "test":
            if exclude_test_patients:
                test_patients = {parse_patient_id(p) for p in self._list_images(self.root / "test")}
                paths = [p for p in paths if parse_patient_id(p) not in test_patients]
            train, val = split_by_patient(paths, val_fraction, seed)
            paths = train if split == "train" else val

        self.samples = [(p, self.class_to_idx[p.parent.name]) for p in paths]

    def _list_images(self, split_dir: Path) -> list[Path]:
        paths = []
        for name in self.classes:
            class_dir = split_dir / name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing class folder: {class_dir}")
            paths.extend(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        return sorted(paths)


def octdl_to_oct2017(disease: str, condition: str) -> str | None:
    """Map an OCTDL label to its OCT2017 class, or None if there is no counterpart.

    Late AMD with MNV corresponds to CNV, and early AMD with drusen to DRUSEN. Suspected
    MNV is ambiguous, and ERM, RAO, RVO and VID have no OCT2017 class, so they are left out.
    """
    if disease == "AMD":
        return {"MNV": "CNV", "drusen": "DRUSEN"}.get(condition)
    return {"DME": "DME", "NO": "NORMAL"}.get(disease)


class OCTDLDataset(_ImageListDataset):
    """OCTDL B-scans (Optovue) relabeled to OCT2017 classes, used only as an external test."""

    def __init__(self, root: str | Path, classes: list[str], transform=None):
        self.root = Path(root)
        labels_csv = self.root / "OCTDL_labels.csv"
        if not labels_csv.is_file():
            raise FileNotFoundError(f"Missing OCTDL labels file: {labels_csv}")

        self.classes = list(classes)
        class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.transform = transform

        samples = []
        with labels_csv.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                name = octdl_to_oct2017(row["disease"], row["condition"])
                if name not in class_to_idx:
                    continue
                path = self.root / "OCTDL" / row["disease"] / f"{row['file_name']}.jpg"
                samples.append((path, class_to_idx[name]))
        self.samples = sorted(samples)
