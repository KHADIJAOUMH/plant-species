import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image, ImageOps, UnidentifiedImageError


# Configuration

IMG_SIZE = 160
BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="Plant Species Classifier",
    page_icon="🌻",
    layout="wide"
)


# Load model and labels

@st.cache_resource
def load_assets():

    model = tf.keras.models.load_model(
        BASE_DIR / "best_plant_species_model.keras",
        compile=False
    )

    with open(
        BASE_DIR / "species_labels.json",
        "r",
        encoding="utf-8"
    ) as f:

        labels = json.load(f)

    return model, labels


# Application header

st.title("🌻 Plant Species Classifier")

st.write(
    "Upload a flower image to identify its species "
    "using a trained Deep Learning model."
)

st.caption(
    "Supported species: Daisy, Dandelion, "
    "Roses, Sunflowers and Tulips."
)


# Load saved assets

try:
    model, labels = load_assets()

except (FileNotFoundError, OSError, ValueError):
    st.error("Unable to load the trained model or labels.")
    st.stop()


# Sidebar

with st.sidebar:

    st.header("About the model")

    st.write(f"Model: **{model.name}**")

    st.write("Dataset: tf_flowers")

    st.write("Number of classes: 5")

    st.write("Input size: 160 × 160")

    st.subheader("Supported species")

    for label in labels:
        st.write(f"• {label.title()}")


# Image upload

uploaded = st.file_uploader(
    "Upload a flower image",
    type=["jpg", "jpeg", "png"]
)


if uploaded is not None:

    try:
        image = ImageOps.exif_transpose(
            Image.open(uploaded)
        ).convert("RGB")

    except (UnidentifiedImageError, OSError):
        st.error("Invalid image. Please upload a valid image.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Uploaded Image")

        st.image(
            image,
            width="stretch"
        )

    # Preprocessing

    resized = tf.image.resize(
        np.array(image),
        (IMG_SIZE, IMG_SIZE)
    )

    arr = np.expand_dims(
        resized.numpy(),
        axis=0
    ).astype(np.float32)

    # Prediction

    with st.spinner("Analyzing the image..."):

        probs = model.predict(
            arr,
            verbose=0
        )[0]

    # TODO 7: Top-3 predictions

    top3_idx = np.argsort(probs)[::-1][:3]

    best_idx = int(top3_idx[0])
    best_conf = float(probs[best_idx])

    with col2:

        st.subheader("Prediction Result")

        st.metric(
            label="Predicted Species",
            value=labels[best_idx].title()
        )

        st.metric(
            label="Confidence",
            value=f"{best_conf:.2%}"
        )

        if best_conf < 0.60:

            st.warning(
                "Low confidence. The image may be "
                "blurry or outside the five trained species."
            )

        else:

            st.success("Prediction completed.")

        st.subheader("Top-3 Species Probabilities")

        for idx in top3_idx:

            name = labels[int(idx)].title()
            probability = float(probs[int(idx)])

            st.progress(
                probability,
                text=f"{name}: {probability:.2%}"
            )

        chart_data = {
            labels[int(i)].title(): float(probs[int(i)])
            for i in top3_idx
        }

        st.bar_chart(chart_data)

else:

    st.info("Please upload a flower image to start.")


st.divider()

st.caption(
    "Plant Species Detection | CNN & Transfer Learning"
)