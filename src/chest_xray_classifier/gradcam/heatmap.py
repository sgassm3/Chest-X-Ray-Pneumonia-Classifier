"""Grad-CAM heatmaps for the model's pneumonia logit."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn


def create_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    original_image: Image.Image,
    alpha: float = 0.4,
) -> tuple[Image.Image, Image.Image]:
    """Return a heatmap and overlay showing regions supporting pneumonia score."""
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
        raise ValueError("Grad-CAM expects one image with shape [1, H, W] or [1, 1, H, W].")

    target_layer = model.layer4[-1]
    captured: dict[str, torch.Tensor] = {}

    def capture_activation(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured["activations"] = output
        output.register_hook(lambda gradient: captured.__setitem__("gradients", gradient))

    handle = target_layer.register_forward_hook(capture_activation)
    device = next(model.parameters()).device
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        logit = model(image_tensor.to(device))[0, 0]
        logit.backward()
    finally:
        handle.remove()

    activations = captured["activations"]
    gradients = captured["gradients"]
    channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (channel_weights * activations).sum(dim=1, keepdim=True).relu()
    cam = F.interpolate(cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu()
    cam = (cam - cam.min()) / (cam.max() - cam.min()).clamp_min(1e-8)
    heat = (cam.numpy() * 255).round().astype(np.uint8)

    # A compact blue-to-red palette keeps high activation regions easy to see.
    intensity = heat.astype(np.float32) / 255
    color = np.stack(
        [
            np.clip(2 * intensity, 0, 1),
            np.clip(1 - np.abs(2 * intensity - 1), 0, 1),
            np.clip(1 - 2 * intensity, 0, 1),
        ],
        axis=-1,
    )
    heatmap = Image.fromarray((color * 255).astype(np.uint8), mode="RGB")
    base = original_image.convert("RGB").resize(heatmap.size)
    overlay = Image.blend(base, heatmap, alpha=alpha)
    return heatmap, overlay
