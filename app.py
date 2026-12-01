import os
import pickle
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.models import Model, load_model

st.set_page_config(page_title="Image Caption Generator", page_icon="🖼️")

# ---------- Load models and data once ----------
@st.cache_resource
def load_everything():
    base = InceptionV3(weights="imagenet")
    cnn = Model(inputs=base.input, outputs=base.layers[-2].output)

    caption_model = load_model(os.path.join("models", "caption_model.keras"))

    with open(os.path.join("data", "captions_data.pkl"), "rb") as f:
        data = pickle.load(f)

    return cnn, caption_model, data

cnn, caption_model, data = load_everything()
word_to_idx = data["word_to_idx"]
idx_to_word = data["idx_to_word"]
max_length = data["max_length"]
unk = word_to_idx["unk"]

# ---------- Feature extraction for a new image ----------
def extract_features(img):
    img = img.convert("RGB").resize((299, 299))
    arr = np.array(img, dtype="float32")
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return cnn.predict(arr, verbose=0)

# ---------- Caption generation (greedy search) ----------
def generate_caption(feat):
    text = "startseq"
    for _ in range(max_length):
        seq = [word_to_idx.get(w, unk) for w in text.split()]
        in_seq = np.zeros((1, max_length), dtype="int32")
        in_seq[0, :len(seq)] = seq

        pred = caption_model(
            {"image": feat.astype("float32"), "seq": in_seq},
            training=False,
        ).numpy()

        word = idx_to_word.get(int(np.argmax(pred)))
        if word is None or word in ("endseq", "<pad>"):
            break
        text += " " + word
    return text.replace("startseq", "").strip()

# ---------- UI ----------
st.title("🖼️ Image Caption Generator")
st.write("Upload an image and the CNN + LSTM model will describe it.")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, use_container_width=True)

    if st.button("Generate Caption"):
        with st.spinner("Generating caption..."):
            feat = extract_features(image)
            caption = generate_caption(feat)
        st.success(caption.capitalize() + ".")