# Chest X-Ray Pneumonia Classifier

An educational computer vision project that fine-tunes a pretrained PyTorch ResNet18 to classify small grayscale chest X-rays as **normal** or **pneumonia**. The model is served with FastAPI, includes an optional Grad-CAM overlay, runs in a CPU Docker image, and is tested with pytest in GitHub Actions.

> **Educational prototype only. This software is not clinically validated and must not be used to diagnose, screen, triage, or guide treatment.**

## Architecture

```mermaid
flowchart LR
    A[PNG or JPEG upload] --> B[FastAPI validation]
    B --> C[Grayscale resize and normalization]
    C --> D[Pretrained ResNet18]
    D --> E[Sigmoid score]
    E --> F[Validation-selected threshold]
    D --> G[Optional Grad-CAM overlay]
    F --> H[Prediction response]
    G --> H
```

The training and evaluation code lives in `src/chest_xray_classifier/`. The API is in `api/`, tests are in `tests/`, and the CPU container is defined by `Dockerfile`.

## Dataset and model

The project uses [PneumoniaMNIST](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py), a grayscale binary classification dataset based on 5,856 pediatric chest X-rays. Its provided splits contain 4,708 training, 524 validation, and 624 test images. Dataset files download at runtime into the ignored `data/` directory and are not committed.

The current saved checkpoint uses the **64×64** version. The training script defaults to 128×128, but that run was too slow to complete on this CPU-only machine, so the actual reported results use a two-epoch 64×64 model. The 64×64 download was 20.6 MB; the 128×128 download was 75.5 MB.

ResNet18 provides a practical transfer-learning baseline for this small dataset. Its first convolution is adapted to one input channel by averaging the pretrained RGB filters, and its final layer produces one pneumonia logit. Training uses `BCEWithLogitsLoss` with a positive-class weight of `normal_count / pneumonia_count` from the training split. For this run, that weight was 0.347 (1,214 normal and 3,494 pneumonia images).

## Results

The saved run used MedMNIST 3.0.2, seed 42, batch size 32, learning rate 0.0001, and two CPU epochs. Best validation results were ROC-AUC 0.9975 and accuracy 0.9771.

The active API threshold, **0.607626**, was selected on the validation split by maximizing Youden's J (sensitivity + specificity − 1). At this threshold, validation precision was 0.9948, recall 0.9769, and specificity 0.9852. This is a reproducible benchmark operating point, not a clinically recommended threshold.

| Held-out test metric | Threshold 0.50 | Validation-selected threshold 0.607626 |
|---|---:|---:|
| ROC-AUC | 0.9826 | 0.9826 |
| Accuracy | 0.8798 | 0.8926 |
| Precision | 0.8402 | 0.8565 |
| Recall | 0.9974 | 0.9949 |
| F1 | 0.9121 | 0.9205 |
| Confusion matrix (TN, FP, FN, TP) | (160, 74, 1, 389) | (169, 65, 2, 388) |

The test split has 234 normal and 390 pneumonia images. The 0.50 result is the baseline; results at the validation-selected threshold were computed separately. Running the evaluator regenerates the metrics and threshold analysis under `outputs/`. The threshold trade-off table below is descriptive test-set analysis; it was **not** used to choose the operating threshold.

| Test threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.1 | 0.7708 | 1.0000 | 0.8705 |
| 0.2 | 0.7895 | 1.0000 | 0.8824 |
| 0.3 | 0.8041 | 1.0000 | 0.8914 |
| 0.4 | 0.8211 | 1.0000 | 0.9017 |
| 0.5 | 0.8402 | 0.9974 | 0.9121 |
| 0.6 | 0.8546 | 0.9949 | 0.9194 |
| 0.7 | 0.8739 | 0.9949 | 0.9305 |
| 0.8 | 0.8917 | 0.9923 | 0.9393 |
| 0.9 | 0.9161 | 0.9795 | 0.9467 |

These results come from one small benchmark dataset and a short run. They do not establish performance on other hospitals, age groups, devices, or patient populations. More detail is in the [model card](docs/MODEL_CARD.md).

## Quickstart (Windows PowerShell)

Use Python 3.12. Create and activate a project environment, install the CPU PyTorch build, then install the project and development tools:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

The RX Vega in the development machine is not supported by the current project setup, so these commands use CPU PyTorch.

### Train

Training downloads the official splits automatically and saves the best validation checkpoint and metadata under `models/`:

```powershell
# 64x64 CPU run, matching the checkpoint and metrics in this repository
python -m chest_xray_classifier.train --size 64 --epochs 2

# Default training configuration: 128x128 and 10 epochs
python -m chest_xray_classifier.train --size 128 --epochs 10
```

The 128×128 setting is the default for a machine with adequate compute. On a CPU-only machine, 64×64 is a more practical starting point. Runtime and results depend on hardware and the training settings.

### Evaluate and analyze thresholds

```powershell
python -m chest_xray_classifier.evaluate --size 64 --weights models/resnet18_pneumoniamnist_64.pt
python -m chest_xray_classifier.thresholds --size 64 --weights models/resnet18_pneumoniamnist_64.pt
```

Evaluation writes test metrics, a confusion matrix, a threshold analysis CSV, and Grad-CAM heatmap/overlay images to `outputs/`. Threshold selection uses the validation split; the test set is for final reporting.

### Run tests

```powershell
python -m pytest -q
```

The tests use generated images and a small synthetic model. They do not download MedMNIST.

### Run the API

```powershell
python -m uvicorn api.main:app --reload
```

Open <http://127.0.0.1:8000/docs> to try the endpoints. `/health` reports service/model availability. `/predict` accepts a PNG or JPEG up to 10 MB and returns a pneumonia score, class, and active threshold. Set `include_gradcam=true` to include a base64 PNG overlay.

PowerShell example (replace the path with an image you may use for this educational demo):

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict?include_gradcam=true" `
  -H "accept: application/json" `
  -F "file=@C:\path\to\example_Xray.jpg;type=image/jpeg"
```

### Build and run Docker

Docker Desktop must be running. The image uses CPU-only PyTorch and includes the current 64×64 checkpoint.

```powershell
docker build -t chest-xray-pneumonia-classifier:local .
docker run --rm -p 8080:8080 --name chest-xray-api chest-xray-pneumonia-classifier:local
```

Then open <http://127.0.0.1:8080/docs>. Stop the foreground container with `Ctrl+C`.

## Screenshots
![Screenshot 2026-12-17 at 11-01-46 Chest X-Ray Pneumonia Classifier - Swagger UI.png](../../Downloads/Screenshot%202026-12-17%20at%2011-01-46%20Chest%20X-Ray%20Pneumonia%20Classifier%20-%20Swagger%20UI.png)
## Continuous integration

GitHub Actions runs pytest and builds the Docker image on pushes and pull requests. The checkpoint `models/resnet18_pneumoniamnist_64.pt` is included in the image and must be committed for CI and deployment builds to contain a working model. Dataset downloads and generated outputs remain ignored.


