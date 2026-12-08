"""Model builder."""

from __future__ import annotations


def build_model(cfg: dict):
    """Build the network described by ``cfg["model"]`` for ``cfg["task"]``."""
    task = cfg["task"]
    m = cfg["model"]
    pretrained = m.get("pretrained", True)

    if task == "classification":
        import timm

        return timm.create_model(m["name"], pretrained=pretrained, num_classes=m["num_classes"])

    raise ValueError(f"Unknown task: {task}")
