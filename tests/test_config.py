from pathlib import Path

import pytest

from octlens.utils.config import load_config, set_seed

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name", ["classification.yaml", "classification_leaky.yaml"])
def test_shipped_configs_load(name):
    cfg = load_config(CONFIG_DIR / name)
    assert cfg["task"] == "classification"
    assert cfg["model"]["num_classes"] == len(cfg["data"]["classes"])


def test_missing_config_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_missing_key_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("experiment_name: x\n")
    with pytest.raises(KeyError):
        load_config(p)


def test_set_seed_is_reproducible():
    import random

    set_seed(123)
    a = random.random()
    set_seed(123)
    assert random.random() == a
