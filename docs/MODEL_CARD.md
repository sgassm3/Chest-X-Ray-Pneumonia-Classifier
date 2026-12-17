# Model Card: Chest X-Ray Pneumonia Classifier

## Summary

This project is an educational image-classification prototype. It fine-tunes a pretrained torchvision ResNet18 to classify 64×64 grayscale chest X-rays as **normal** or **pneumonia** and serves predictions through FastAPI. The API can return a Grad-CAM overlay as a visual aid.

> **This is an educational prototype, not a medical device. It is not clinically validated and must not be used for diagnosis, screening, triage, treatment decisions, or patient care.**

## Model details

- **Framework:** PyTorch and torchvision
- **Architecture:** ResNet18 initialized with ImageNet pretrained weights
- **Input:** one grayscale channel, resized to 64×64 and normalized
- **Output:** one pneumonia logit, passed through sigmoid for a score in [0, 1]
- **Training loss:** `BCEWithLogitsLoss` with positive-class weight `negatives / positives` (0.347 for this run)
- **Optimizer:** AdamW, learning rate 0.0001
- **Training:** 2 epochs, batch size 32, seed 42, CPU
- **Training artifact:** `models/resnet18_pneumoniamnist_64.pt`
- **Model metadata:** `models/resnet18_pneumoniamnist_64.json`
- **Decision threshold:** 0.607626, selected on validation data by maximum Youden's J

ResNet18 is a moderate-sized transfer-learning baseline. Its first convolution was adapted from three channels to one by averaging the pretrained RGB filters; the final classification layer outputs one logit. `BCEWithLogitsLoss` combines sigmoid and binary cross entropy in a numerically stable loss. Its positive weight counterbalances the larger pneumonia class in the training split.

## Data

The project uses [PneumoniaMNIST](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py), distributed by the MedMNIST package. It is a single-channel binary dataset based on 5,856 pediatric chest X-ray images: 4,708 train, 524 validation, and 624 test. Labels are normal (0) and pneumonia (1). The project uses the official splits, downloads them at runtime, and does not commit data files. MedMNIST metadata lists the dataset under CC BY 4.0; users should consult the dataset's official page and source paper for attribution and terms.

The training split contained 1,214 normal and 3,494 pneumonia images. The validation split contained 135 normal and 389 pneumonia images. The test split contained 234 normal and 390 pneumonia images. The model reported here uses MedMNIST 3.0.2 and the 64×64 variant. Although the training code supports 128×128, a full run at that resolution was stopped because CPU training was too slow on the available machine.

## Intended use

This model is intended for:

- Demonstrating a PyTorch computer-vision training workflow.
- Demonstrating preprocessing, class-imbalance handling, held-out evaluation, and threshold trade-offs.
- Demonstrating a FastAPI image-upload service, Docker packaging, CI, and a qualitative Grad-CAM visualization.

It is intended for educational and software-engineering demonstrations using data the user is permitted to process.

## Out-of-scope use

This model is not intended to diagnose pneumonia, screen patients, determine urgency, rule disease in or out, recommend treatment, or replace professional interpretation. It has not been evaluated as a clinical decision-support tool. Do not use its outputs to make decisions about real patients.

## Evaluation

The checkpoint was selected using validation ROC-AUC. Threshold selection was then performed on the validation split by maximizing Youden's J (sensitivity + specificity − 1), resulting in a threshold of 0.607626. Test-set threshold analysis below is descriptive only and did not inform the selected threshold.

| Split / operating point | ROC-AUC | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation, threshold 0.607626 | — | — | 0.9948 | 0.9769 | 0.9857 | 133 | 2 | 9 | 380 |
| Test, threshold 0.50 | 0.9826 | 0.8798 | 0.8402 | 0.9974 | 0.9121 | 160 | 74 | 1 | 389 |
| Test, validation-selected threshold 0.607626 | 0.9826 | 0.8926 | 0.8565 | 0.9949 | 0.9205 | 169 | 65 | 2 | 388 |

Test-set trade-offs at several thresholds:

| Threshold | Precision | Recall | F1 | False positives | False negatives |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.7708 | 1.0000 | 0.8705 | 116 | 0 |
| 0.3 | 0.8041 | 1.0000 | 0.8914 | 95 | 0 |
| 0.5 | 0.8402 | 0.9974 | 0.9121 | 74 | 1 |
| 0.607626 (selected on validation) | 0.8565 | 0.9949 | 0.9205 | 65 | 2 |
| 0.7 | 0.8739 | 0.9949 | 0.9305 | 56 | 2 |
| 0.9 | 0.9161 | 0.9795 | 0.9467 | 35 | 8 |

At higher thresholds, this model made fewer false-positive predictions on this test set, while missing more pneumonia examples. The threshold has not been selected for a clinical use case, and a score from sigmoid has not been calibration-tested. These small-split measurements are not estimates of performance in a clinical population.

## Explainability

Grad-CAM uses gradients at the final ResNet block to produce a coarse heatmap of regions that influenced the pneumonia logit. It is an approximate visualization of model behavior. It does not identify or segment disease, prove causal reasoning, or validate a prediction. Heatmaps can be misleading and should not be interpreted as radiologist annotations.

## Limitations and risks

- **Low resolution:** the reported model uses 64×64 inputs, which discard substantial radiographic detail.
- **Limited source data:** it uses one small benchmark derived from pediatric chest X-rays. Performance on adults, other age groups, institutions, scanners, acquisition protocols, or populations is unknown.
- **Potential dataset bias and shortcuts:** the model may rely on acquisition, source, or processing patterns correlated with labels rather than pathology. No subgroup or external-site evaluation was performed.
- **Short training run:** metrics come from two epochs. They may change with longer training, different seeds, or hyperparameters.
- **No clinical validation:** there was no prospective study, external validation, clinical workflow assessment, or comparison to qualified readers.
- **Threshold choice:** maximum Youden's J weights sensitivity and specificity symmetrically. Real-world error costs vary by setting and require clinical input; this project's threshold must not be transferred to care.
- **Probability calibration:** sigmoid outputs are scores; calibration was not measured.
- **Grad-CAM limits:** a heatmap is not a reliable explanation or lesion localization.
- **Input variation:** online images may be compressed, cropped, colorized, or otherwise unlike the source images.

## Ethical and safety statement

**This project is an educational prototype and is not for diagnosis.** It must not be used to make or support clinical decisions. Any future clinical use would require appropriate governance, representative data, independent validation, bias assessment, calibration, regulatory review, and oversight by qualified medical professionals.
