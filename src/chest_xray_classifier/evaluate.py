"""Evaluate a saved model on the official held-out test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from chest_xray_classifier.data.dataset import load_splits
from chest_xray_classifier.gradcam.heatmap import create_gradcam
from chest_xray_classifier.model.resnet import build_model


THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.to(device))
            probabilities.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
            labels.append(targets.numpy().reshape(-1).astype(int))
    return np.concatenate(labels), np.concatenate(probabilities)


def classification_metrics(targets: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float | int]:
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def write_threshold_table(targets: np.ndarray, probabilities: np.ndarray, path: Path) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for threshold in THRESHOLDS:
        values = classification_metrics(targets, probabilities, threshold)
        rows.append({key: values[key] for key in ("threshold", "precision", "recall", "f1", "tn", "fp", "fn", "tp")})
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def make_explanation(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    targets: np.ndarray,
    probabilities: np.ndarray,
    size: int,
    output_dir: Path,
) -> int:
    true_positives = np.flatnonzero((targets == 1) & (probabilities >= 0.5))
    candidates = np.flatnonzero(targets == 1)
    index = int(true_positives[0] if len(true_positives) else candidates[np.argmax(probabilities[candidates])])
    tensor, _ = dataset[index]
    raw_image = np.asarray(dataset.imgs[index]).squeeze()
    original = Image.fromarray(raw_image).convert("L").resize((size, size))
    heatmap, overlay = create_gradcam(model, tensor, original)
    heatmap.save(output_dir / f"gradcam_heatmap_{size}.png")
    overlay.save(output_dir / f"gradcam_overlay_{size}.png")
    return index


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_dataset = load_splits(root=args.data_dir, size=args.size)
    loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(pretrained=False).to(device)
    state = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(state)

    targets, probabilities = predict(model, loader, device)
    metrics = classification_metrics(targets, probabilities, args.threshold)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / f"test_metrics_{args.size}.json"
    metrics_path.write_text(
        json.dumps(
            {
                "dataset": "PneumoniaMNIST",
                "split": "test",
                "image_size": args.size,
                "sample_count": int(len(targets)),
                "class_counts": {
                    "normal": int(np.count_nonzero(targets == 0)),
                    "pneumonia": int(np.count_nonzero(targets == 1)),
                },
                "metrics": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    confusion_path = output_dir / f"confusion_matrix_{args.size}.csv"
    with confusion_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["actual\\predicted", "normal", "pneumonia"])
        writer.writerow(["normal", metrics["tn"], metrics["fp"]])
        writer.writerow(["pneumonia", metrics["fn"], metrics["tp"]])

    threshold_rows = write_threshold_table(targets, probabilities, output_dir / f"threshold_analysis_{args.size}.csv")
    explanation_index = make_explanation(model, test_dataset, targets, probabilities, args.size, output_dir)

    print(f"Device: {device}; held-out test samples: {len(targets)}")
    print("Test metrics at threshold {:.2f}:".format(args.threshold))
    for key in ("roc_auc", "accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp"):
        print(f"  {key}: {metrics[key]}")
    print("Threshold  Precision  Recall  F1")
    for row in threshold_rows:
        print(f"{row['threshold']:.1f}        {row['precision']:.4f}     {row['recall']:.4f}  {row['f1']:.4f}")
    print(f"Grad-CAM example index: {explanation_index}")
    print(f"Saved metrics, confusion matrix, threshold table, and Grad-CAM images to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="models/resnet18_pneumoniamnist_64.pt")
    parser.add_argument("--size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
