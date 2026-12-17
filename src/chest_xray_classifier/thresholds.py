"""Choose a validation operating threshold without using the test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from chest_xray_classifier.data.dataset import load_splits
from chest_xray_classifier.model.resnet import build_model
from chest_xray_classifier.evaluate import predict


def analyze(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, validation_data, _ = load_splits(root=args.data_dir, size=args.size)
    loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    targets, probabilities = predict(model, loader, device)

    rows: list[dict[str, float]] = []
    for threshold in np.unique(np.concatenate(([0.0], probabilities, [1.0]))):
        predictions = probabilities >= threshold
        tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
        precision = precision_score(targets, predictions, zero_division=0)
        recall = recall_score(targets, predictions, zero_division=0)
        specificity = tn / (tn + fp) if tn + fp else 0.0
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall),
                "specificity": float(specificity),
                "f1": float(f1_score(targets, predictions, zero_division=0)),
                "youden_j": float(recall + specificity - 1.0),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    # Prefer the higher threshold if tied, which avoids extra positive calls.
    selected = max(rows, key=lambda row: (row["youden_j"], row["threshold"]))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / f"validation_thresholds_{args.size}.csv"
    with table_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result = {
        "selection_method": "maximum Youden J (sensitivity + specificity - 1)",
        "split": "validation",
        "sample_count": len(targets),
        "threshold": selected["threshold"],
        "metrics_at_threshold": selected,
    }
    result_path = out_dir / f"decision_threshold_{args.size}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    metadata_path = Path(args.weights).with_suffix(".json")
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["decision_threshold"] = selected["threshold"]
        metadata["threshold_selection_method"] = result["selection_method"]
        metadata["validation_threshold_metrics"] = selected
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Validation operating threshold: {selected['threshold']:.6f}")
    print(json.dumps(selected, indent=2))
    print(f"Saved validation analysis to {table_path} and {result_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="models/resnet18_pneumoniamnist_64.pt")
    parser.add_argument("--size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
