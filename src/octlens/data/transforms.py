"""Image transforms for OCT B-scans."""

from __future__ import annotations

from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, train: bool) -> T.Compose:
    """Turn a grayscale B-scan into a normalized 3-channel tensor for ImageNet backbones.

    Training augmentation is deliberately mild. Horizontal flips are safe because left
    and right eyes are mirror images; vertical flips are not, since retinal layers have
    a fixed top-to-bottom order. Brightness and contrast jitter mimic exposure and
    device differences.
    """
    steps = [T.Grayscale(num_output_channels=3), T.Resize((image_size, image_size))]
    if train:
        steps += [
            T.RandomHorizontalFlip(),
            T.RandomAffine(degrees=5, translate=(0.05, 0.05)),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    steps += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(steps)
