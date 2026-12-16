"""PneumoniaMNIST loading and image preprocessing."""

from __future__ import annotations

from pathlib import Path

from medmnist import PneumoniaMNIST
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_MEAN = 0.449
IMAGE_STD = 0.226


def image_transform(size: int) -> transforms.Compose:
    """Resize grayscale images and apply grayscale ImageNet normalization."""
    if size not in {64, 128}:
        raise ValueError("Image size must be 64 or 128.")

    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(IMAGE_MEAN,), std=(IMAGE_STD,)),
        ]
    )


def load_splits(
    root: str | Path = "data",
    size: int = 128,
) -> tuple[Dataset, Dataset, Dataset]:
    """Download, when needed, and return the official train/val/test splits."""
    Path(root).mkdir(parents=True, exist_ok=True)
    transform = image_transform(size)
    datasets = tuple(
        PneumoniaMNIST(
            split=split,
            root=str(root),
            download=True,
            size=size,
            transform=transform,
        )
        for split in ("train", "val", "test")
    )
    return datasets  # type: ignore[return-value]
