"""Five-fold training and evaluation script for OncoLens."""
from pathlib import Path
import argparse
import shutil

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.evaluation import save_confusion_matrix, save_roc_curve
from src.model import build_model, fine_tune
from src.preprocessing import load_image


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def index_dataset(data_dir: Path):
    """
    Find valid images inside class folders.

    Expected:
        data/raw/cancer/
        data/raw/non_cancer/
    """
    class_names = sorted(
        folder.name
        for folder in data_dir.iterdir()
        if folder.is_dir()
    )

    if len(class_names) < 2:
        raise ValueError(
            "data/raw must contain cancer and non_cancer folders."
        )

    image_paths = []
    labels = []

    for label, class_name in enumerate(class_names):
        class_folder = data_dir / class_name

        for image_path in class_folder.rglob("*"):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            # Ignore unreadable or corrupted images.
            if cv2.imread(str(image_path)) is None:
                print(f"Skipping unreadable image: {image_path}")
                continue

            image_paths.append(image_path)
            labels.append(label)

    if len(image_paths) < 10:
        raise ValueError("Dataset is too small.")

    return image_paths, np.asarray(labels), class_names


def create_dataset(
    image_paths,
    labels,
    image_size: int = 224,
    training: bool = False,
):
    """Create a TensorFlow dataset from image paths and labels."""
    images = np.stack([
        load_image(str(path), image_size)
        for path in image_paths
    ]).astype("float32")

    dataset = tf.data.Dataset.from_tensor_slices(
        (images, labels)
    )

    if training:
        augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomContrast(0.08),
        ])

        dataset = dataset.shuffle(
            buffer_size=len(image_paths),
            seed=42,
        )

        dataset = dataset.map(
            lambda image, label: (
                augmentation(image, training=True),
                label,
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return dataset.batch(16).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        default=Path("artifacts"),
        type=Path,
    )

    parser.add_argument(
        "--epochs",
        default=15,
        type=int,
    )

    parser.add_argument(
        "--fine-tune-epochs",
        default=5,
        type=int,
    )

    parser.add_argument(
        "--folds",
        default=5,
        type=int,
    )

    parser.add_argument(
        "--image-size",
        default=224,
        type=int,
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_paths, labels, class_names = index_dataset(
        args.data_dir
    )

    # Saves class order used by the model.
    (args.output_dir / "classes.txt").write_text(
        "\n".join(class_names),
        encoding="utf-8",
    )

    print(f"Classes: {class_names}")
    print(f"Total valid images: {len(image_paths)}")

    splitter = StratifiedKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=42,
    )

    fold_results = []

    # Stores all out-of-fold predictions for final plots.
    all_true_labels = []
    all_predicted_labels = []
    all_cancer_probabilities = []

    for fold, (
        train_indices,
        validation_indices,
    ) in enumerate(
        splitter.split(image_paths, labels),
        start=1,
    ):
        print(f"\nStarting Fold {fold}/{args.folds}")

        train_paths = [
            image_paths[index]
            for index in train_indices
        ]

        validation_paths = [
            image_paths[index]
            for index in validation_indices
        ]

        train_labels = labels[train_indices]
        validation_labels = labels[validation_indices]

        train_data = create_dataset(
            train_paths,
            train_labels,
            args.image_size,
            training=True,
        )

        validation_data = create_dataset(
            validation_paths,
            validation_labels,
            args.image_size,
            training=False,
        )

        model = build_model(
            num_classes=len(class_names),
            image_size=args.image_size,
        )

        fold_model_path = (
            args.output_dir / f"fold_{fold}.keras"
        )

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=4,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=fold_model_path,
                monitor="val_loss",
                save_best_only=True,
            ),
        ]

        # Stage 1: train classification head.
        model.fit(
            train_data,
            validation_data=validation_data,
            epochs=args.epochs,
            callbacks=callbacks,
            verbose=2,
        )

        # Stage 2: fine-tune final ResNet50 layers.
        fine_tune(model)

        model.fit(
            train_data,
            validation_data=validation_data,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
            verbose=2,
        )

        predictions = model.predict(
            validation_data,
            verbose=0,
        )

        if len(class_names) == 2:
            # Sigmoid output is probability of class index 1.
            class_one_probabilities = predictions.ravel()

            predicted_labels = (
                class_one_probabilities >= 0.5
            ).astype(int)

            fold_auc = roc_auc_score(
                validation_labels,
                class_one_probabilities,
            )

            # Folder names sort as:
            # cancer = index 0
            # non_cancer = index 1
            cancer_probabilities = (
                1 - class_one_probabilities
            )

        else:
            predicted_labels = predictions.argmax(axis=1)

            fold_auc = roc_auc_score(
                validation_labels,
                predictions,
                multi_class="ovr",
            )

            cancer_probabilities = np.zeros(
                len(validation_labels)
            )

        accuracy = accuracy_score(
            validation_labels,
            predicted_labels,
        )

        f1 = f1_score(
            validation_labels,
            predicted_labels,
            average="weighted",
        )

        fold_results.append({
            "fold": fold,
            "accuracy": accuracy,
            "f1_weighted": f1,
            "auc": fold_auc,
        })

        all_true_labels.extend(validation_labels)
        all_predicted_labels.extend(predicted_labels)
        all_cancer_probabilities.extend(
            cancer_probabilities
        )

        print(
            f"Fold {fold}: "
            f"Accuracy={accuracy:.4f}, "
            f"F1={f1:.4f}, "
            f"AUC={fold_auc:.4f}"
        )

    # Save numerical results.
    results_table = pd.DataFrame(fold_results)

    results_table.to_csv(
        args.output_dir / "cross_validation_metrics.csv",
        index=False,
    )

    # Find and copy the fold model with the best AUC.
    best_fold = int(
        results_table.loc[
            results_table["auc"].idxmax(),
            "fold",
        ]
    )

    shutil.copy2(
        args.output_dir / f"fold_{best_fold}.keras",
        args.output_dir / "best_model.keras",
    )

    # Create confusion matrix and ROC curve.
    if len(class_names) == 2:
        save_confusion_matrix(
            np.asarray(all_true_labels),
            np.asarray(all_predicted_labels),
            class_names,
            args.output_dir,
        )

        final_auc = save_roc_curve(
            np.asarray(all_true_labels),
            np.asarray(all_cancer_probabilities),
            args.output_dir,
        )

        print(
            f"\nOverall out-of-fold ROC-AUC: "
            f"{final_auc:.4f}"
        )

    print("\nCross-validation results:")
    print(results_table.to_string(index=False))

    print(
        f"\nBest model: Fold {best_fold}"
    )

    print(
        f"Saved model: "
        f"{args.output_dir / 'best_model.keras'}"
    )

    print(
        f"Saved confusion matrix: "
        f"{args.output_dir / 'confusion_matrix.png'}"
    )

    print(
        f"Saved ROC curve: "
        f"{args.output_dir / 'roc_curve.png'}"
    )


if __name__ == "__main__":
    main()
