import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="OMR Scanning System",
    layout="centered"
)

st.title("📝 OMR Sheet Scanning & Prediction")
st.write("Upload an OMR image to detect the bubbled option using CNN")

# ---------------------------
# LOAD MODEL
# ---------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model/omr_model.h5")
    return model

model = load_model()

# ---------------------------
# CLASS LABELS
# ---------------------------
CLASS_NAMES = ['A', 'B', 'C', 'D']

# ---------------------------
# IMAGE PREPROCESSING
# ---------------------------
def preprocess_image(image):
    image = np.array(image)

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Resize (change if your model uses different size)
    resized = cv2.resize(gray, (224, 224))

    # Normalize
    normalized = resized / 255.0

    # Reshape for CNN
    reshaped = normalized.reshape(1, 224, 224, 1)

    return reshaped

# ---------------------------
# FILE UPLOAD
# ---------------------------
uploaded_file = st.file_uploader(
    "📤 Upload OMR Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded OMR Image", use_column_width=True)

    if st.button("🔍 Predict Answer"):
        processed_image = preprocess_image(image)

        prediction = model.predict(processed_image)
        predicted_class = CLASS_NAMES[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        st.success(f"✅ Predicted Answer: **{predicted_class}**")
        st.info(f"📊 Confidence: **{confidence:.2f}%**")
