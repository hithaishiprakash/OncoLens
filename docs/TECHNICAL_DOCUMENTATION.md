```md
# OncoLens Technical Documentation

## 1. Project Overview

OncoLens is an academic research prototype for classifying oral-lesion images into cancer and non-cancer categories. The project uses ResNet50 transfer learning, adaptive image preprocessing, Grad-CAM explainability, Monte Carlo Dropout uncertainty estimation, and TensorFlow Lite model conversion.

## 2. Dataset

The dataset contains 1,072 oral-lesion images:

| Class | Images |
|---|---:|
| Cancer | 536 |
| Non-cancer | 536 |
| Total | 1,072 |

The images are stored locally in:

```text
data/raw/
├── cancer/
└── non_cancer/
```

The dataset is excluded from GitHub because medical-image datasets may be large, restricted, or sensitive.

## 3. Dataset Splitting

The dataset is divided using a stratified 70% / 15% / 15% split:

| Dataset Split | Percentage | Number of Images |
|---|---:|---:|
| Training Set | 70% | 750 |
| Validation Set | 15% | 161 |
| Test Set | 15% | 161 |
| Total | 100% | 1,072 |

Stratification maintains a balanced distribution of cancer and non-cancer images across all dataset partitions.

The training set is used to train the ResNet50 model. The validation set is used to monitor learning and tune model settings. The unseen test set is used for final performance evaluation.

## 4. Image Preprocessing

The preprocessing module evaluates each image using brightness, contrast, sharpness, and noise level.

Based on these properties, a suitable method is selected:

| Method | Purpose |
|---|---|
| CLAHE | Improves local contrast and illumination |
| Histogram Equalization | Improves global contrast |
| Gaussian Blur / Denoising | Reduces image noise |
| Sharpening | Enhances blurred image details |
| Resizing | Converts each image to 224 × 224 × 3 |

## 5. Deep Learning Model

The classifier uses ResNet50 pretrained on ImageNet.

### Transfer-Learning Stage

- ResNet50 feature-extraction layers are initially frozen.
- A new classification head is trained for cancer/non-cancer prediction.
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Binary Cross-Entropy
- Batch size: 16

### Fine-Tuning Stage

- The final ResNet50 layers are unfrozen.
- Learning rate is reduced to 0.00001.
- Fine-tuning improves model adaptation to oral-lesion images.

## 6. Training and Evaluation

The ResNet50 model is trained on the 70% training set.

The validation set is used to monitor validation loss and validation accuracy during training. Early stopping is used to reduce overfitting.

The unseen 15% test set is used for final model evaluation.

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- Weighted F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve

## 7. Experimental Results

The ResNet50 model achieved strong classification performance during experiments.

| Metric | Result |
|---|---:|
| Average Accuracy | 90.23% |
| Average Weighted F1-score | 90.22% |
| ROC-AUC | 96.86% |

The results indicate that the trained ResNet50 model can distinguish between cancer and non-cancer oral-lesion images effectively within the available dataset.

## 8. Explainability

Grad-CAM generates a heatmap that highlights image regions which most influenced the ResNet50 prediction.

This visual explanation helps users inspect the areas of the oral-lesion image that contributed to the cancer or non-cancer classification.

## 9. Uncertainty Estimation

Monte Carlo Dropout performs repeated predictions while Dropout remains active.

- Low uncertainty means predictions are relatively stable.
- High uncertainty means predictions vary across repeated runs.
- High-uncertainty predictions should be flagged for specialist review.

The dashboard uses prediction standard deviation as the uncertainty measure.

## 10. TensorFlow Lite Export

The trained Keras model can be converted to TensorFlow Lite format:

```powershell
python -m src.export_tflite --model artifacts_evaluation/best_model.keras --output artifacts_evaluation/oncolens_resnet50.tflite
```

This creates a smaller model format and benchmarks inference latency.

## 11. Dashboard

The Streamlit dashboard allows users to:

1. Upload an oral-lesion image.
2. Obtain a cancer/non-cancer prediction.
3. View a Grad-CAM heatmap.
4. Review adaptive preprocessing details.
5. View prediction uncertainty.

Start the dashboard:

```powershell
python -m streamlit run app.py
```

## 12. Limitations

- The dataset is relatively small.
- Results may change for images from different hospitals, devices, or populations.
- The model has not been externally or clinically validated.
- Predictions must not be used as medical diagnoses.

## 13. Disclaimer

OncoLens is an academic research prototype and cannot replace examination or diagnosis by qualified medical professionals.
```