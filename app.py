# -*- coding: utf-8 -*-
"""
🌸 Flowers CNN — Streamlit demo app
Deep Learning course project: CNN from scratch vs fine-tuned MobileNetV2
(Lecture 8 — "Creating CNN Deep Learning Models with Python")

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
    → opens http://localhost:8501

Model files (saved by notebook §6 — keep them NEXT TO app.py, or in ./models/):
    flowers_mobilenetv2_finetuned.keras   → Model 2  (best, ~91.8% test accuracy)
    flowers_cnn_from_scratch.keras        → Model 1b (scratch + regularization)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras

st.set_page_config(page_title="Flowers CNN", page_icon="🌸", layout="wide")

IMG_SIZE = (160, 160)
# class order = alphabetical folder names of the flower_photos dataset
# (same as train_ds.class_names in the notebook)
CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

MODEL_FILES = {
    "Model 2 — MobileNetV2 (fine-tuned)": "flowers_mobilenetv2_finetuned.keras",
    "Model 1b — CNN from scratch (+ reg.)": "flowers_cnn_from_scratch.keras",
}

st.title("🌸 Flower Photos Classifier")
st.caption(
    "Deep Learning course project — a CNN trained from scratch vs a fine-tuned "
    "MobileNetV2 (Lecture 8). Upload a photo or use the camera: the model "
    "predicts one of 5 flower classes with softmax probabilities."
)

# ------------------------------------------------------------- sidebar
st.sidebar.header("⚙️ Settings")
model_name = st.sidebar.radio("Model", list(MODEL_FILES.keys()))
top_k = st.sidebar.slider("Show top-k probabilities", 1, 5, 3)
st.sidebar.markdown(
    "---\n**Classes**  \n" + "  \n".join(f"🌺 {c}" for c in CLASS_NAMES)
)


@st.cache_resource(show_spinner="Loading the model…")
def load_model(path):
    return keras.models.load_model(path)


def resolve_model_file(fname):
    """Look for the .keras file next to app.py or inside ./models/."""
    here = Path(__file__).parent
    for base in (here, here / "models"):
        p = base / fname
        if p.exists():
            return p
    return None


model_path = resolve_model_file(MODEL_FILES[model_name])
if model_path is None:
    st.warning(
        f"**Model file not found:** `{MODEL_FILES[model_name]}`\n\n"
        "Run the notebook **§6** in Colab (it saves both models), then keep the "
        "`.keras` files next to `app.py` (or in `./models/`) and restart this app."
    )
    st.stop()

model = load_model(str(model_path))


def predict(pil_img):
    """Same pipeline as notebook §6 predict_image: raw 0–255 array + batch dim.
    Preprocessing (Rescaling / mobilenet preprocess_input) lives INSIDE both
    models, exactly like training."""
    arr = keras.utils.img_to_array(pil_img.resize(IMG_SIZE))  # (160,160,3)
    arr = np.expand_dims(arr, 0)                              # (1,160,160,3)
    probs = model.predict(arr, verbose=0)[0]                  # softmax → sums to 1
    return probs


# ------------------------------------------------------------ main layout
left, right = st.columns(2, gap="large")

with left:
    st.subheader("1) Input image")
    upload = st.file_uploader("Upload a flower photo", type=["jpg", "jpeg", "png"])
    photo = st.camera_input("…or take a picture with the camera")
    source = upload or photo
    if source is not None:
        pil_img = Image.open(source).convert("RGB")
        st.image(pil_img, use_container_width=True)
    else:
        st.info("Waiting for an image… 📷")

with right:
    st.subheader("2) Prediction")
    if source is None:
        st.info("Upload or capture an image to see the prediction.")
    else:
        probs = predict(pil_img)
        order = np.argsort(probs)[::-1]
        best = int(order[0])
        pred, conf = CLASS_NAMES[best], float(probs[best])

        st.markdown(f"### 🏷️ **{pred}** — confidence {conf:.1%}")
        if conf < 0.6:
            st.caption("⚠️ Low confidence — this image may be hard for the model "
                       "(e.g. off-dataset or an unusual angle).")

        chart_df = pd.DataFrame(
            {"probability": probs[order[:top_k]]},
            index=[CLASS_NAMES[i] for i in order[:top_k]],
        )
        st.bar_chart(chart_df)

        with st.expander("All 5 class probabilities"):
            all_df = pd.DataFrame({"probability": probs}, index=CLASS_NAMES)
            st.dataframe(all_df.style.format({"probability": "{:.3f}"}))

st.markdown("---")
st.caption(
    "Built with TensorFlow/Keras — see `CNN_Project_Flowers_v2.ipynb` for the "
    "full training pipeline (overfitting diagnosis → regularization → "
    "fine-tuning → confusion matrices)."
)
