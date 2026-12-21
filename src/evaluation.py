"""Evaluation plots for OncoLens."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def save_confusion_matrix(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    class_names: list[str],
    output_dir: Path,
) -> None:
    """Save the confusion matrix image."""
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )

    figure, axis = plt.subplots(figsize=(6, 5))

    display.plot(
        ax=axis,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    axis.set_title("OncoLens Confusion Matrix")

    figure.tight_layout()

    figure.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_roc_curve(
    true_labels: np.ndarray,
    cancer_probabilities: np.ndarray,
    output_dir: Path,
) -> float:
    """
    Save binary ROC curve.

    Class index 0 is cancer.
    Therefore, this function treats cancer as the positive class.
    """
    cancer_true_labels = (true_labels == 0).astype(int)

    fpr, tpr, _ = roc_curve(
        cancer_true_labels,
        cancer_probabilities,
    )

    auc_score = roc_auc_score(
        cancer_true_labels,
        cancer_probabilities,
    )

    figure, axis = plt.subplots(figsize=(6, 5))

    RocCurveDisplay(
        fpr=fpr,
        tpr=tpr,
        roc_auc=auc_score,
        estimator_name="ResNet50",
    ).plot(ax=axis)

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
    )

    axis.set_title("ROC Curve — Cancer Detection")

    figure.tight_layout()

    figure.savefig(
        output_dir / "roc_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    return auc_score
