"""OncoLens research dashboard. Run with: streamlit run app.py"""
from pathlib import Path
import tempfile

import cv2
import streamlit as st
import tensorflow as tf

from src.explainability import gradcam, mc_dropout_predict, overlay_heatmap
from src.preprocessing import assess_quality, load_image


st.set_page_config(page_title="OncoLens", page_icon="🔬", layout="wide")

st.title("OncoLens")
st.caption("Research prototype — not a clinical diagnostic tool.")


@st.cache_resource
def load_trained_model(model_path: str):
    return tf.keras.models.load_model(model_path)


def get_classes(model_path: Path):
    class_file = model_path.parent / "classes.txt"

    if class_file.exists():
        return [
            line.strip()
            for line in class_file.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

    return ["cancer", "non_cancer"]


model_path = Path("artifacts/best_model.keras")

if not model_path.exists():
    st.warning(
        "Train the model first. "
        "Expected: artifacts/best_model.keras"
    )
    st.stop()


uploaded = st.file_uploader(
    "Upload an oral-lesion image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
)

if uploaded is not None:
    suffix = Path(uploaded.name).suffix or ".jpg"

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False,
    ) as file:
        file.write(uploaded.getvalue())
        image_path = Path(file.name)

    try:
        original_bgr = cv2.imread(str(image_path))

        if original_bgr is None:
            st.error("This image could not be read.")
            st.stop()

        model = load_trained_model(str(model_path))
        class_names = get_classes(model_path)

        image = load_image(str(image_path))

        mean_probabilities, uncertainty_std = mc_dropout_predict(
            model,
            image,
            samples=30,
        )

        predicted_index = int(mean_probabilities.argmax())
        quality = assess_quality(original_bgr)

        heatmap = gradcam(
            model,
            image,
            predicted_index,
        )

        explanation = overlay_heatmap(image, heatmap)

        left, right = st.columns(2)

        with left:
            st.subheader("Uploaded Image")
            st.image(
                cv2.cvtColor(
                    original_bgr,
                    cv2.COLOR_BGR2RGB,
                ),
                use_container_width=True,
            )

        with right:
            st.subheader("Grad-CAM Explanation")
            st.image(
                explanation,
                use_container_width=True,
            )

        st.subheader("Research Prediction")

        probability = float(mean_probabilities[predicted_index])
        uncertainty = float(uncertainty_std[predicted_index])

        st.metric(
            "Predicted Class",
            class_names[predicted_index],
        )

        st.metric(
            "Prediction Uncertainty",
            f"{uncertainty:.3f}",
        )

        if uncertainty > 0.10:
            st.warning(
                "High uncertainty: flag this result "
                "for specialist review."
            )
        else:
            st.info(
                "Lower uncertainty does not establish "
                "clinical reliability."
            )

        st.subheader("Class Probabilities")

        st.bar_chart({
            class_name: [float(value)]
            for class_name, value in zip(
                class_names,
                mean_probabilities,
            )
        })

        with st.expander("Adaptive Preprocessing Details"):
            st.json({
                "selected_technique": quality.technique,
                "brightness": round(quality.brightness, 2),
                "contrast": round(quality.contrast, 2),
                "sharpness": round(quality.sharpness, 2),
                "noise": round(quality.noise, 2),
            })

    finally:
        image_path.unlink(missing_ok=True)

else:
    st.info("Upload an image after model training is complete.")
