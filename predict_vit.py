import os
import sys
import pickle
import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTModel
from vit_model import CaptionModel, pool_vit_output, greedy_decode

def choose_image():
    # Use the path if it is valid, otherwise open a file picker window
    if len(sys.argv) > 1:
        if os.path.isfile(sys.argv[1]):
            return sys.argv[1]
        print("File not found:", sys.argv[1], "- please choose the image in the window.")
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp")],
    )
    root.destroy()
    return path

image_path = choose_image()
if not image_path:
    print("No image selected.")
    sys.exit()

device = "cuda" if torch.cuda.is_available() else "cpu"

with open(os.path.join("data", "captions_data.pkl"), "rb") as f:
    data = pickle.load(f)
idx_to_word, word_to_idx = data["idx_to_word"], data["word_to_idx"]
max_length, vocab_size = data["max_length"], data["vocab_size"]
start_idx, end_idx = word_to_idx["startseq"], word_to_idx["endseq"]

MODEL_NAME = "google/vit-base-patch16-224-in21k"
processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
vit = ViTModel.from_pretrained(MODEL_NAME).to(device).eval()

model = CaptionModel(vocab_size, max_length).to(device)
model.load_state_dict(torch.load(os.path.join("models", "vit_transformer.pt"), map_location=device))
model.eval()

img = Image.open(image_path).convert("RGB")
with torch.no_grad():
    inputs = processor(images=img, return_tensors="pt").to(device)
    feats = pool_vit_output(vit(**inputs).last_hidden_state)
    ids = greedy_decode(model, feats, start_idx, end_idx, max_length)[0]

words = []
for i in ids:
    if i in (end_idx, 0):
        break
    words.append(idx_to_word[i])

print("Image  :", image_path)
print("Caption:", " ".join(words))