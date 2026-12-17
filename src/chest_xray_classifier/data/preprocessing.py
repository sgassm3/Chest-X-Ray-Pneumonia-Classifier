"""Preprocessing shared by training and inference."""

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
