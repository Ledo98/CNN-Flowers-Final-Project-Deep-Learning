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
import tempfile
import urllib.request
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

# Models bigger than GitHub's 25 MB web-upload limit can live in a GitHub
# Release instead. Paste the release-asset URL below and the app downloads
# the file on first run (README §2 → "If GitHub refuses a file over 25 MB").
RELEASE_URLS = {
    # "flowers_cnn_from_scratch.keras":
    #     "https://github.com/Ledo98/CNN-Flowers-Final-Project-Deep-Learning/releases/download/v1/flowers_cnn_from_scratch.keras",
}

st.title("🌸 Flower Photos Classifier")
st.caption(
    "Deep Learning course project — a CNN trained from scratch vs a fine-tuned "
    "MobileNetV2 (Lecture 8). Upload a photo or use the camera: the model "
    "predicts one of 5 flower classes with softmax probabilities."
)

# ------------------------------------------------- find / fetch the models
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


def _download_dir():
    """A writable folder for downloaded release files (repo dir or /tmp)."""
    models_dir = Path(__file__).parent / "models"
    try:
        models_dir.mkdir(exist_ok=True)
        probe = models_dir / ".write_test"
        probe.touch()
        probe.unlink()
        return models_dir
    except (PermissionError, OSError):
        fallback = Path(tempfile.gettempdir()) / "flowers_models"
        fallback.mkdir(exist_ok=True)
        return fallback


def ensure_model_file(fname):
    """Return a local path for the model file — download it from the GitHub
    Release listed in RELEASE_URLS when it is not inside the repo."""
    local = resolve_model_file(fname)
    if local is not None:
        return local
    url = RELEASE_URLS.get(fname)
    if url is None:
        return None
    target = _download_dir() / fname
    if not target.exists():
        try:
            with st.spinner(f"Downloading `{fname}` from the GitHub Release "
                            "(first run only)…"):
                urllib.request.urlretrieve(url, target)
        except Exception as e:  # noqa: BLE001
            st.error(
                f"Could not download `{fname}` from:\n{url}\n\n({e})\n\n"
                "Create the Release (README §2) or remove this entry from "
                "RELEASE_URLS in app.py, then restart the app."
            )
            return None
    return target


# Only models that actually exist (in the repo or in a Release) appear in the
# sidebar — so the app deploys cleanly even with just Model 2.
available = {name: ensure_model_file(fname)
             for name, fname in MODEL_FILES.items()}
available = {name: p for name, p in available.items() if p is not None}

if not available:
    st.warning(
        "**No `.keras` model files found.**\n\n"
        "1. Upload `flowers_mobilenetv2_finetuned.keras` to the GitHub repo "
        "(it is < 25 MB), **or**\n"
        "2. attach the big scratch model to a GitHub Release and paste its "
        "URL into `RELEASE_URLS` in `app.py` (README §2).\n\n"
        "Then restart this app."
    )
    st.stop()

# ------------------------------------------------------------- sidebar
st.sidebar.header("⚙️ Settings")
model_name = st.sidebar.radio("Model", list(available.keys()))
top_k = st.sidebar.slider("Show top-k probabilities", 1, 5, 3)
st.sidebar.markdown(
    "---\n**Classes**  \n" + "  \n".join(f"🌺 {c}" for c in CLASS_NAMES)
)

model = load_model(str(available[model_name]))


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
