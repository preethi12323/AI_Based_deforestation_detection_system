import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Fire Detection", layout="centered")

st.title("deforestation detection system ")
st.write("Upload an image to check for fire.")

# -----------------------------
# Load model (cached)
# -----------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("forest_model.keras")
    return model

model = load_model()

IMG_SIZE = 128  # ⚠️ must match training size

# -----------------------------
# File uploader
# -----------------------------
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Show image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict button
    if st.button("Predict"):
        with st.spinner("Analyzing image..."):
            pred = model.predict(img_array)[0][0]

            # Binary classification
            if pred > 0.5:
                st.error("forest detected")
                st.write(f"Confidence: {pred:.2f}")
            else:
                st.success("deforestation detected")
                st.write(f"Confidence: {1-pred:.2f}")