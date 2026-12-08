from pathlib import Path

import pytest

from octlens.data.datasets import (
    OCT2017Dataset,
    OCTDLDataset,
    octdl_to_oct2017,
    parse_patient_id,
    split_by_patient,
)

CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]


def make_fake_oct2017(root: Path, patients_per_class: int = 10, images_per_patient: int = 3):
    """Create an empty-file OCT2017 layout; images are only opened in __getitem__."""
    for split in ("train", "test"):
        for cls in CLASSES:
            d = root / split / cls
            d.mkdir(parents=True)
            for pid in range(patients_per_class):
                patient = f"{split}{cls}{pid}"
                for n in range(images_per_patient):
                    (d / f"{cls}-{patient}-{n}.jpeg").touch()


def test_parse_patient_id():
    assert parse_patient_id("data/CNV-1016042-1.jpeg") == "1016042"


def test_parse_patient_id_rejects_bad_name():
    with pytest.raises(ValueError):
        parse_patient_id("scan.jpeg")


def test_split_by_patient_has_no_overlap():
    paths = [Path(f"CNV-{pid}-{n}.jpeg") for pid in range(50) for n in range(4)]
    train, val = split_by_patient(paths, val_fraction=0.2, seed=0)

    train_ids = {parse_patient_id(p) for p in train}
    val_ids = {parse_patient_id(p) for p in val}
    assert train_ids.isdisjoint(val_ids)
    assert len(train) + len(val) == len(paths)
    assert len(val_ids) == 10


def test_split_by_patient_is_deterministic():
    paths = [Path(f"DME-{pid}-0.jpeg") for pid in range(30)]
    assert split_by_patient(paths, 0.1, seed=7) == split_by_patient(paths, 0.1, seed=7)


def test_dataset_splits_are_disjoint(tmp_path):
    make_fake_oct2017(tmp_path)
    train = OCT2017Dataset(tmp_path, "train", CLASSES)
    val = OCT2017Dataset(tmp_path, "val", CLASSES)
    test = OCT2017Dataset(tmp_path, "test", CLASSES)

    assert len(train) + len(val) == 4 * 10 * 3
    assert len(test) == 4 * 10 * 3
    train_ids = {parse_patient_id(p) for p, _ in train.samples}
    val_ids = {parse_patient_id(p) for p, _ in val.samples}
    assert train_ids.isdisjoint(val_ids)


def test_labels_follow_class_order(tmp_path):
    make_fake_oct2017(tmp_path, patients_per_class=1, images_per_patient=1)
    ds = OCT2017Dataset(tmp_path, "test", CLASSES)
    for path, label in ds.samples:
        assert CLASSES[label] == path.parent.name


def test_invalid_split_raises(tmp_path):
    with pytest.raises(ValueError):
        OCT2017Dataset(tmp_path, "validation", CLASSES)


def test_missing_class_folder_raises(tmp_path):
    (tmp_path / "test").mkdir()
    with pytest.raises(FileNotFoundError):
        OCT2017Dataset(tmp_path, "test", CLASSES)


def test_getitem_returns_grayscale_image(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    d = tmp_path / "test" / "NORMAL"
    d.mkdir(parents=True)
    for cls in CLASSES[:3]:
        (tmp_path / "test" / cls).mkdir()
    Image.new("RGB", (8, 6)).save(d / "NORMAL-1-1.jpeg")

    image, label = OCT2017Dataset(tmp_path, "test", CLASSES)[0]
    assert image.mode == "L"
    assert label == CLASSES.index("NORMAL")


def test_test_patients_are_excluded_from_train_and_val(tmp_path):
    make_fake_oct2017(tmp_path)
    shared = tmp_path / "test" / "CNV" / "CNV-trainCNV0-9.jpeg"
    shared.touch()

    train = OCT2017Dataset(tmp_path, "train", CLASSES)
    val = OCT2017Dataset(tmp_path, "val", CLASSES)
    test_ids = {parse_patient_id(p) for p, _ in OCT2017Dataset(tmp_path, "test", CLASSES).samples}
    seen = {parse_patient_id(p) for p, _ in train.samples + val.samples}
    assert "trainCNV0" not in seen
    assert seen.isdisjoint(test_ids)


def test_test_patients_kept_when_not_excluded(tmp_path):
    make_fake_oct2017(tmp_path)
    (tmp_path / "test" / "CNV" / "CNV-trainCNV0-9.jpeg").touch()

    kwargs = {"exclude_test_patients": False}
    train = OCT2017Dataset(tmp_path, "train", CLASSES, **kwargs)
    val = OCT2017Dataset(tmp_path, "val", CLASSES, **kwargs)
    assert len(train) + len(val) == 4 * 10 * 3


def test_octdl_label_mapping():
    assert octdl_to_oct2017("AMD", "MNV") == "CNV"
    assert octdl_to_oct2017("AMD", "drusen") == "DRUSEN"
    assert octdl_to_oct2017("AMD", "MNV_suspected") is None
    assert octdl_to_oct2017("DME", "ME") == "DME"
    assert octdl_to_oct2017("NO", "NO") == "NORMAL"
    assert octdl_to_oct2017("ERM", "ERM") is None


def test_octdl_dataset_keeps_mapped_rows(tmp_path):
    rows = [
        ("amd_1_1", "AMD", "MNV"),
        ("amd_2_1", "AMD", "MNV_suspected"),
        ("amd_3_1", "AMD", "drusen"),
        ("no_4_1", "NO", "NO"),
        ("erm_5_1", "ERM", "ERM"),
    ]
    lines = ["file_name,disease,subcategory,condition,patient_id"]
    lines += [f"{name},{disease},x,{condition},1" for name, disease, condition in rows]
    (tmp_path / "OCTDL_labels.csv").write_text("\n".join(lines) + "\n")

    ds = OCTDLDataset(tmp_path, CLASSES)
    labels = sorted(CLASSES[label] for _, label in ds.samples)
    assert labels == ["CNV", "DRUSEN", "NORMAL"]
    assert all(p.parent.parent.name == "OCTDL" for p, _ in ds.samples)
