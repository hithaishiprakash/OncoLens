"""ResNet50 classifier with Monte Carlo Dropout support."""
import tensorflow as tf


def build_model(
    num_classes: int,
    image_size: int = 224,
    dropout_rate: float = 0.30,
) -> tf.keras.Model:
    """Create the ResNet50 transfer-learning model."""

    if num_classes < 2:
        raise ValueError("At least two classes are required.")

    base_model = tf.keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=(image_size, image_size, 3),
    )

    # Freeze pretrained ResNet50 layers during initial training.
    base_model.trainable = False

    inputs = tf.keras.Input(
        shape=(image_size, image_size, 3),
        name="image",
    )

    x = tf.keras.applications.resnet.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="features")(x)

    # Dropout stays active during uncertainty prediction.
    x = tf.keras.layers.Dropout(
        dropout_rate,
        name="mc_dropout",
    )(x)

    if num_classes == 2:
        outputs = tf.keras.layers.Dense(
            1,
            activation="sigmoid",
            name="prediction",
        )(x)

        loss = "binary_crossentropy"
        metrics = [
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
        ]

    else:
        outputs = tf.keras.layers.Dense(
            num_classes,
            activation="softmax",
            name="prediction",
        )(x)

        loss = "sparse_categorical_crossentropy"
        metrics = ["accuracy"]

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="oncolens_resnet50",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=loss,
        metrics=metrics,
    )

    return model


def fine_tune(
    model: tf.keras.Model,
    learning_rate: float = 0.00001,
    trainable_layers: int = 30,
) -> None:
    """Unfreeze the final ResNet50 layers for fine-tuning."""

    base_model = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
    )

    base_model.trainable = True

    for layer in base_model.layers[:-trainable_layers]:
        layer.trainable = False

    if model.output_shape[-1] == 1:
        metrics = [
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
        ]
    else:
        metrics = ["accuracy"]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=model.loss,
        metrics=metrics,
    )
