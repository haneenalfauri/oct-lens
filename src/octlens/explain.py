"""Grad-CAM saliency maps (Selvaraju et al., 2017)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    """Highlight the image regions that drive a class score.

    The gradients of the class score with respect to a convolutional layer's feature
    maps are averaged into one weight per channel. The weighted sum of the feature maps,
    passed through ReLU, is the heatmap: high where features push the score up.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model.eval()
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        target_layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.activations = output.detach()
        output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach()

    def __call__(self, image: torch.Tensor, class_idx: int | None = None):
        """Return ``(heatmap in [0, 1] at input resolution, class index, probabilities)``.

        ``image`` is one normalized tensor of shape (C, H, W). Without ``class_idx`` the
        map explains the predicted class.
        """
        x = image.unsqueeze(0)
        logits = self.model(x)
        probs = logits.softmax(dim=1)[0].detach().cpu()
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1))

        self.model.zero_grad(set_to_none=True)
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), class_idx, probs


def last_conv_stage(model: nn.Module) -> nn.Module:
    """The final convolutional stage of common timm backbones (ResNet, ConvNeXt, EfficientNet)."""
    for name in ("layer4", "stages", "conv_head"):
        module = getattr(model, name, None)
        if module is not None:
            return module[-1] if isinstance(module, nn.Sequential) and name == "stages" else module
    raise ValueError(f"Pick a target layer manually for {type(model).__name__}")
