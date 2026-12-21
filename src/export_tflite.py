"""Convert the trained Keras model into TensorFlow Lite format."""
from pathlib import Path
import argparse
import time

import numpy as np
import tensorflow as tf


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Path to trained best_model.keras file.",
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output TFLite file path.",
    )

    parser.add_argument(
        "--runs",
        default=50,
        type=int,
        help="Number of benchmark inference runs.",
    )

    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)

    # Convert Keras model to optimized TensorFlow Lite model.
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(tflite_model)

    # Load TensorFlow Lite model for inference-speed benchmarking.
    interpreter = tf.lite.Interpreter(
        model_path=str(args.output)
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]

    # Create an empty image with the same expected input shape.
    sample_input = np.zeros(
        input_details["shape"],
        dtype=input_details["dtype"],
    )

    # Warm-up runs.
    for _ in range(5):
        interpreter.set_tensor(
            input_details["index"],
            sample_input,
        )
        interpreter.invoke()

    # Benchmark inference speed.
    start_time = time.perf_counter()

    for _ in range(args.runs):
        interpreter.set_tensor(
            input_details["index"],
            sample_input,
        )
        interpreter.invoke()

    total_time = time.perf_counter() - start_time
    average_latency_ms = (total_time * 1000) / args.runs

    model_size_mb = args.output.stat().st_size / (1024 * 1024)

    print(f"Saved TensorFlow Lite model: {args.output}")
    print(f"Model size: {model_size_mb:.2f} MB")
    print(f"Average inference time: {average_latency_ms:.2f} ms")


if __name__ == "__main__":
    main()
