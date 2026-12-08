"""OCT-Lens demo app: streamlit run app/app.py"""

from __future__ import annotations

import copy
import os
import threading
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import torch
from PIL import Image

from octlens.data.transforms import build_transforms
from octlens.explain import GradCAM, last_conv_stage
from octlens.models.factory import build_model

CHECKPOINT = Path(os.environ.get("OCTLENS_CHECKPOINT", "outputs/cls_resnet18_oct2017/best.pt"))
# Trained weights published with the v1.0 GitHub release; downloaded on first run.
CHECKPOINT_URL = os.environ.get(
    "OCTLENS_CHECKPOINT_URL",
    "https://github.com/haneenalfauri/oct-lens/releases/download/v1.0/best.pt",
)


@st.cache_resource
def load_model():
    """Load the classifier once per server; download it first if a URL is configured."""
    if not CHECKPOINT.is_file() and CHECKPOINT_URL:
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(CHECKPOINT))
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(checkpoint["config"])
    cfg["model"]["pretrained"] = False
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return {
        "cam": GradCAM(model, last_conv_stage(model)),
        "transform": build_transforms(cfg["data"]["image_size"], train=False),
        "classes": checkpoint["classes"],
        "lock": threading.Lock(),
    }


def overlay(scan: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0, 1] heatmap, resized to the scan, over the grayscale scan."""
    heat = Image.fromarray(np.uint8(heatmap * 255)).resize(scan.size, Image.Resampling.BILINEAR)
    colored = matplotlib.colormaps["viridis"](np.asarray(heat) / 255.0)[..., :3]
    base = np.asarray(scan.convert("RGB"), dtype=np.float32) / 255.0
    return Image.fromarray(np.uint8(255 * ((1 - alpha) * base + alpha * colored)))


st.set_page_config(page_title="OCT-Lens", layout="wide")
st.title("OCT-Lens")
st.markdown("By **Haneen Alfauri** · [Code on GitHub](https://github.com/haneenalfauri/oct-lens)")
st.caption(
    "Classifies a retinal OCT B-scan as CNV, DME, drusen or normal, and shows where the model "
    "looked. Research demo, not for clinical use."
)

if not CHECKPOINT.is_file() and not CHECKPOINT_URL:
    st.error(f"No model found at {CHECKPOINT}. Train one first or set OCTLENS_CHECKPOINT.")
    st.stop()

model = load_model()
classes = model["classes"]

uploaded = st.file_uploader("Upload an OCT B-scan", type=["png", "jpg", "jpeg"])
if uploaded is None:
    st.info("Upload a single foveal B-scan (PNG or JPEG) to see a prediction.")
    st.stop()

scan = Image.open(uploaded).convert("L")
with model["lock"]:
    heatmap, pred, probs = model["cam"](model["transform"](scan))

left, right = st.columns(2)
left.image(scan, caption="Input scan")
right.image(overlay(scan, heatmap), caption=f"Grad-CAM for {classes[pred]}")

st.subheader(f"Prediction: {classes[pred]} ({float(probs[pred]):.0%})")
for i in sorted(range(len(classes)), key=lambda i: -float(probs[i])):
    st.progress(float(probs[i]), text=f"{classes[i]}: {float(probs[i]):.1%}")

st.caption(
    "ResNet-18 trained on OCT2017 (Spectralis). Performance drops on other devices: macro-F1 0.988 "
    "on the OCT2017 test set vs 0.806 on OCTDL (Optovue). Grad-CAM is coarse and shows where the "
    "model looked, not why it decided."
)
