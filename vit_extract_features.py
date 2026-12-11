import os
import pickle
import numpy as np
import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTModel
from vit_model import pool_vit_output

device = "cuda" if torch.cuda.is_available() else "cpu"
img_dir = os.path.join("data", "flickr8k", "Images")
names = sorted(os.listdir(img_dir))

MODEL_NAME = "google/vit-base-patch16-224-in21k"
processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
vit = ViTModel.from_pretrained(MODEL_NAME).to(device).eval()

feats = np.zeros((len(names), 50, 768), dtype="float16")
bs = 32

with torch.no_grad():
    for s in range(0, len(names), bs):
        batch = [Image.open(os.path.join(img_dir, n)).convert("RGB")
                 for n in names[s:s + bs]]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        h = vit(**inputs).last_hidden_state              # (B, 197, 768)
        feats[s:s + len(batch)] = pool_vit_output(h).cpu().numpy().astype("float16")
        if (s // bs) % 20 == 0:
            print("Processed", s + len(batch), "of", len(names), flush=True)

np.save(os.path.join("data", "vit_features.npy"), feats)
with open(os.path.join("data", "vit_names.pkl"), "wb") as f:
    pickle.dump(names, f)
print("Saved features:", feats.shape)