"""FastAPI endpoints for chest X-ray pneumonia classification."""

from __future__ import annotations

import base64
import io
import json
import os
import warnings
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from chest_xray_classifier.data.preprocessing import image_transform
from chest_xray_classifier.gradcam.heatmap import create_gradcam
from chest_xray_classifier.model.resnet import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
DEFAULT_SIZE = int(os.getenv("IMAGE_SIZE", "64"))
DEFAULT_MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(PROJECT_ROOT / "models" / f"resnet18_pneumoniamnist_{DEFAULT_SIZE}.pt"))
)
DEFAULT_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}
PIL_FORMAT_TO_MIME = {"JPEG": "image/jpeg", "PNG": "image/png"}


class PredictionResponse(BaseModel):
    probability: float
    predicted_class: Literal["normal", "pneumonia"]
    threshold: float
    gradcam_overlay: str | None = None


def _threshold_for_model(model_path: Path, configured: float) -> float:
    """Use the validation-selected threshold stored beside the checkpoint."""
    if os.getenv("DECISION_THRESHOLD") is not None:
        return configured
    metadata_path = model_path.with_suffix(".json")
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            return float(metadata.get("decision_threshold", configured))
        except (OSError, ValueError, TypeError):
            return configured
    return configured


def load_model(model_path: Path, device: torch.device) -> torch.nn.Module:
    model = build_model(pretrained=False).to(device)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model weights were not found at {model_path}.")
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def create_app(
    model: torch.nn.Module | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    image_size: int = DEFAULT_SIZE,
    threshold: float | None = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> FastAPI:
    if image_size not in {64, 128}:
        raise ValueError("Image size must be 64 or 128.")
    model_path = Path(model_path)
    active_threshold = (
        threshold
        if threshold is not None
        else _threshold_for_model(model_path, DEFAULT_THRESHOLD)
    )
    if not 0.0 <= active_threshold <= 1.0:
        raise ValueError("Decision threshold must be between 0 and 1.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    app = FastAPI(title="Chest X-Ray Pneumonia Classifier", version="0.1.0")
    app.state.model = model.to(device).eval() if model is not None else None
    app.state.model_path = model_path
    app.state.device = device
    app.state.image_size = image_size
    app.state.threshold = active_threshold
    app.state.max_upload_bytes = max_upload_bytes
    app.state.preprocess = image_transform(image_size)

    def get_model() -> torch.nn.Module:
        if app.state.model is None:
            try:
                app.state.model = load_model(app.state.model_path, app.state.device)
            except (FileNotFoundError, OSError, RuntimeError) as error:
                raise HTTPException(status_code=503, detail=f"Classifier model is unavailable: {error}") from error
        return app.state.model

    @app.get("/health")
    def health() -> dict[str, str | bool | int | float]:
        model_available = app.state.model is not None or app.state.model_path.is_file()
        return {
            "status": "ok" if model_available else "model_unavailable",
            "model_available": model_available,
            "model_loaded": app.state.model is not None,
            "image_size": app.state.image_size,
            "threshold": app.state.threshold,
        }

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(
        file: UploadFile = File(...),
        include_gradcam: bool = False,
    ) -> PredictionResponse:
        mime_type = (file.content_type or "").lower().split(";")[0].strip()
        if mime_type not in ALLOWED_MIME_TYPES:
            raise HTTPException(status_code=415, detail="Upload a PNG or JPEG image.")

        contents = await file.read(app.state.max_upload_bytes + 1)
        await file.close()
        if len(contents) > app.state.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds the {app.state.max_upload_bytes // (1024 * 1024)} MB upload limit.",
            )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(contents)) as decoded:
                    actual_mime = PIL_FORMAT_TO_MIME.get(decoded.format or "")
                    if actual_mime != mime_type:
                        raise HTTPException(status_code=415, detail="File content does not match its PNG or JPEG type.")
                    if decoded.width * decoded.height > MAX_IMAGE_PIXELS:
                        raise HTTPException(status_code=413, detail="Image dimensions are too large to process.")
                    decoded.verify()
                with Image.open(io.BytesIO(contents)) as decoded:
                    image = decoded.convert("L").resize((app.state.image_size, app.state.image_size))
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid PNG or JPEG image.") from error

        model = get_model()
        tensor = app.state.preprocess(image)
        with torch.inference_mode():
            logit = model(tensor.unsqueeze(0).to(app.state.device))
            probability = float(torch.sigmoid(logit.reshape(-1)[0]).item())
        predicted_class = "pneumonia" if probability >= app.state.threshold else "normal"

        overlay_data = None
        if include_gradcam:
            _heatmap, overlay = create_gradcam(model, tensor, image)
            buffer = io.BytesIO()
            overlay.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            overlay_data = f"data:image/png;base64,{encoded}"

        return PredictionResponse(
            probability=probability,
            predicted_class=predicted_class,
            threshold=app.state.threshold,
            gradcam_overlay=overlay_data,
        )

    return app


app = create_app()
