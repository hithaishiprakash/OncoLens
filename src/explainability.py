"""Grad-CAM and Monte Carlo Dropout helpers."""
import cv2
import numpy as np
import tensorflow as tf


def mc_dropout_predict(
    model: tf.keras.Model,
    image: np.ndarray,
    samples: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Make repeated predictions with Dropout enabled.

    Returns:
        mean_probabilities: Average class probabilities.
        uncertainty_std: Standard deviation for each probability.
    """
    batch = np.expand_dims(image, axis=0).astype(np.float32)
    predictions = []

    for _ in range(samples):
        prediction = model(batch, training=True).numpy()[0]

        # For binary sigmoid output:
        # Index 0 = cancer, Index 1 = non_cancer.
        if prediction.size == 1:
            prediction = np.array([
                1 - prediction[0],
                prediction[0],
            ])

        predictions.append(prediction)

    predictions = np.asarray(predictions)

    return predictions.mean(axis=0), predictions.std(axis=0)


def gradcam(
    model: tf.keras.Model,
    image: np.ndarray,
    class_index: int | None = None,
) -> np.ndarray:
    """Generate a normalized Grad-CAM heatmap."""

    base_model = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
    )

    last_conv_layer = next(
        layer for layer in reversed(base_model.layers)
        if isinstance(layer, tf.keras.layers.Conv2D)
    )

    batch = np.expand_dims(image, axis=0).astype(np.float32)

    # Use the ResNet50 internal graph for Grad-CAM.
    feature_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[
            last_conv_layer.output,
            base_model.output,
        ],
    )

    features_layer = model.get_layer("features")
    dropout_layer = model.get_layer("mc_dropout")
    prediction_layer = model.get_layer("prediction")

    with tf.GradientTape() as tape:
        prepared_image = tf.keras.applications.resnet.preprocess_input(
            batch
        )

        conv_output, base_output = feature_model(
            prepared_image,
            training=False,
        )

        x = features_layer(base_output)
        x = dropout_layer(x, training=False)
        predictions = prediction_layer(x)

        if predictions.shape[-1] == 1:
            predicted_class = (
                1 if float(predictions[0, 0]) >= 0.5 else 0
            )

            index = (
                predicted_class
                if class_index is None
                else class_index
            )

            # Index 0 = cancer, Index 1 = non_cancer.
            if index == 1:
                class_score = predictions[:, 0]
            else:
                class_score = 1 - predictions[:, 0]

        else:
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]))

            class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_output)

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2),
    )

    heatmap = tf.reduce_sum(
        conv_output[0] * weights,
        axis=-1,
    ).numpy()

    heatmap = np.maximum(heatmap, 0)

    return heatmap / (heatmap.max() + 1e-8)


def overlay_heatmap(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    """Overlay the Grad-CAM heatmap on the original RGB image."""

    heatmap = cv2.resize(
        heatmap,
        (image_rgb.shape[1], image_rgb.shape[0]),
    )

    colored_heatmap = cv2.applyColorMap(
        np.uint8(255 * heatmap),
        cv2.COLORMAP_JET,
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB,
    )

    return cv2.addWeighted(
        image_rgb,
        1 - alpha,
        colored_heatmap,
        alpha,
        0,
    )
