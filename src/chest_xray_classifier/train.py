"""Train and validate the PneumoniaMNIST ResNet18 model."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import medmnist
import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from chest_xray_classifier.data.dataset import load_splits
from chest_xray_classifier.model.resnet import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    targets_all: list[np.ndarray] = []
    probabilities_all: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().view(-1, 1).to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        probabilities = torch.sigmoid(logits.detach()).cpu().numpy().ravel()
        targets_all.append(labels.detach().cpu().numpy().ravel())
        probabilities_all.append(probabilities)
        total_loss += loss.item() * images.size(0)

    targets = np.concatenate(targets_all).astype(int)
    probabilities = np.concatenate(probabilities_all)
    predictions = probabilities >= 0.5
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": float(accuracy_score(targets, predictions)),
        "roc_auc": float(roc_auc_score(targets, probabilities)),
    }


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset, val_dataset, _ = load_splits(root=args.data_dir, size=args.size)
    loader_options = {"batch_size": args.batch_size, "num_workers": 0}
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    labels = np.asarray(train_dataset.labels).reshape(-1).astype(int)
    negatives = int(np.count_nonzero(labels == 0))
    positives = int(np.count_nonzero(labels == 1))
    if not negatives or not positives:
        raise ValueError("Training data must contain both classes.")

    model = build_model(pretrained=not args.no_pretrained).to(device)
    positive_weight = torch.tensor([negatives / positives], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    output_path = Path(
        args.output or f"models/resnet18_pneumoniamnist_{args.size}.pt"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_auc = -1.0
    best_val: dict[str, float] = {}

    print(f"Device: {device}; image size: {args.size}; train samples: {len(train_dataset)}")
    print(f"Class counts: normal={negatives}, pneumonia={positives}; positive weight={negatives / positives:.3f}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.4f} "
            f"val loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.4f} "
            f"val auc={val_metrics['roc_auc']:.4f}"
        )

        if val_metrics["roc_auc"] > best_auc:
            best_auc = val_metrics["roc_auc"]
            best_val = val_metrics
            torch.save(model.state_dict(), output_path)

    metadata = {
        "dataset": "PneumoniaMNIST",
        "dataset_version": getattr(medmnist, "__version__", "unknown"),
        "image_size": args.size,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "positive_class_weight": negatives / positives,
        "best_validation_metrics": best_val,
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "weights_file": output_path.name,
    }
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Best validation ROC-AUC: {best_auc:.4f}")
    print(f"Weights: {output_path}; metadata: {metadata_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(64, 128), default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
