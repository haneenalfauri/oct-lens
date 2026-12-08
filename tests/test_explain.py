import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from octlens.explain import GradCAM  # noqa: E402


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU())
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))

    def forward(self, x):
        return self.head(self.features(x))


def test_gradcam_heatmap_shape_and_range():
    torch.manual_seed(0)
    model = TinyNet()
    cam = GradCAM(model, model.features)
    heatmap, class_idx, probs = cam(torch.randn(3, 16, 20))

    assert heatmap.shape == (16, 20)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert class_idx in (0, 1)
    assert abs(float(probs.sum()) - 1.0) < 1e-5


def test_gradcam_explains_requested_class():
    model = TinyNet()
    cam = GradCAM(model, model.features)
    _, class_idx, _ = cam(torch.randn(3, 8, 8), class_idx=1)
    assert class_idx == 1
