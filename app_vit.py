import os
import pickle
import torch
import streamlit as st
from PIL import Image
from transformers import ViTImageProcessor, ViTModel
from vit_model import CaptionModel, pool_vit_output, greedy_decode

st.set_page_config(page_title="Image Caption Generator (ViT + Transformer)", page_icon="🖼️")

device = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "google/vit-base-patch16-224-in21k"

@st.cache_resource
def load_everything():
    with open(os.path.join("data", "captions_data.pkl"), "rb") as f:
        data = pickle.load(f)
    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    vit = ViTModel.from_pretrained(MODEL_NAME).to(device).eval()
    model = CaptionModel(data["vocab_size"], data["max_length"]).to(device)
    model.load_state_dict(torch.load(os.path.join("models", "vit_transformer.pt"), map_location=device))
    model.eval()
    return data, processor, vit, model

data, processor, vit, model = load_everything()
idx_to_word, word_to_idx = data["idx_to_word"], data["word_to_idx"]
max_length = data["max_length"]
start_idx, end_idx = word_to_idx["startseq"], word_to_idx["endseq"]

def caption_image(img):
    with torch.no_grad():
        inputs = processor(images=img.convert("RGB"), return_tensors="pt").to(device)
        feats = pool_vit_output(vit(**inputs).last_hidden_state)
        ids = greedy_decode(model, feats, start_idx, end_idx, max_length)[0]
    words = []
    for i in ids:
        if i in (end_idx, 0):
            break
        words.append(idx_to_word[i])
    return " ".join(words)

st.title("🖼️ Image Caption Generator")
st.write("Phase 2: Vision Transformer (encoder) + Transformer decoder")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, width="stretch")
    if st.button("Generate Caption"):
        with st.spinner("Generating caption..."):
            caption = caption_image(image)
        st.success(caption.capitalize() + ".")