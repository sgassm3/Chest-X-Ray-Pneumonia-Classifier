"""Fast CPU tests for the API using synthetic images and a tiny model."""

from __future__ import annotations

import io

import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch import nn

from api.main import create_app
from chest_xray_classifier.model.resnet import build_model


class SyntheticModel(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)


def make_png(color: int = 220) -> bytes:
    image = Image.new("L", (16, 16), color=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def make_client(max_upload_bytes: int = 1024 * 1024) -> TestClient:
    app = create_app(
        model=SyntheticModel(),
        image_size=64,
        threshold=0.5,
        max_upload_bytes=max_upload_bytes,
    )
    return TestClient(app)


def test_health_reports_ready_model() -> None:
    response = make_client().get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_predict_accepts_png_and_returns_fields() -> None:
    response = make_client().post(
        "/predict",
        files={"file": ("sample.png", make_png(), "image/png")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["predicted_class"] in {"normal", "pneumonia"}
    assert 0.0 <= result["probability"] <= 1.0
    assert result["threshold"] == 0.5
    assert result["gradcam_overlay"] is None


def test_predict_rejects_unsupported_file_type() -> None:
    response = make_client().post(
        "/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 415
    assert "PNG or JPEG" in response.json()["detail"]


def test_predict_rejects_invalid_image_content() -> None:
    response = make_client().post(
        "/predict",
        files={"file": ("broken.png", b"not really a png", "image/png")},
    )

    assert response.status_code == 400


def test_predict_rejects_oversized_upload() -> None:
    response = make_client(max_upload_bytes=8).post(
        "/predict",
        files={"file": ("sample.png", make_png(), "image/png")},
    )

    assert response.status_code == 413


def test_predict_can_return_gradcam_overlay() -> None:
    app = create_app(
        model=build_model(pretrained=False),
        image_size=64,
        threshold=0.5,
    )
    response = TestClient(app).post(
        "/predict?include_gradcam=true",
        files={"file": ("sample.png", make_png(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["gradcam_overlay"].startswith("data:image/png;base64,")
