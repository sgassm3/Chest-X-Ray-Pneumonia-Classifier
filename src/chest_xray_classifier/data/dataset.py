"""PneumoniaMNIST loading and image preprocessing."""

from __future__ import annotations

from pathlib import Path

from medmnist import PneumoniaMNIST
from torch.utils.data import Dataset

from chest_xray_classifier.data.preprocessing import image_transform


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
