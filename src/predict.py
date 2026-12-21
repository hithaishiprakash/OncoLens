"""Predict one image, estimate uncertainty, and save a Grad-CAM image."""
from pathlib import Path
import argparse
import json

import cv2
import tensorflow as tf

from src.explainability import (
    gradcam,
    mc_dropout_predict,
    overlay_heatmap,
)
from src.preprocessing import assess_quality, load_image


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Path to best_model.keras",
    )

    parser.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Path to an image to predict.",
    )

    parser.add_argument(
        "--class-names",
        nargs="+",
        required=True,
        help="Class names in model order: cancer non_cancer",
    )

    parser.add_argument(
        "--output-dir",
        default=Path("artifacts/predictions"),
        type=Path,
    )

    parser.add_argument(
        "--mc-samples",
        default=30,
        type=int,
        help="Number of uncertainty predictions.",
    )

    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)

    # Load and adaptively preprocess image.
    image = load_image(str(args.image))

    # Repeated predictions with Dropout active.
    mean_probabilities, uncertainty_std = mc_dropout_predict(
        model,
        image,
        samples=args.mc_samples,
    )

    predicted_index = int(mean_probabilities.argmax())
    predicted_class = args.class_names[predicted_index]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Create and save Grad-CAM explanation.
    heatmap = gradcam(
        model,
        image,
        class_index=predicted_index,
    )

    gradcam_image = overlay_heatmap(image, heatmap)

    gradcam_path = (
        args.output_dir / f"{args.image.stem}_gradcam.png"
    )

    cv2.imwrite(
        str(gradcam_path),
        cv2.cvtColor(gradcam_image, cv2.COLOR_RGB2BGR),
    )

    # Get preprocessing decision for the report.
    original_image = cv2.imread(str(args.image))

    if original_image is None:
        raise ValueError(f"Could not read image: {args.image}")

    quality = assess_quality(original_image)

    uncertainty = float(uncertainty_std[predicted_index])

    report = {
        "research_only": True,
        "predicted_class": predicted_class,
        "probabilities": dict(
            zip(args.class_names, map(float, mean_probabilities))
        ),
        "uncertainty_std": dict(
            zip(args.class_names, map(float, uncertainty_std))
        ),
        "flag_for_specialist_review": uncertainty > 0.10,
        "preprocessing": {
            "brightness": quality.brightness,
            "contrast": quality.contrast,
            "sharpness": quality.sharpness,
            "noise": quality.noise,
            "technique": quality.technique,
        },
        "gradcam_output": str(gradcam_path),
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
