import os
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from nltk.translate.bleu_score import corpus_bleu

# ---------- Load everything ----------
with open(os.path.join("data", "features.pkl"), "rb") as f:
    features = pickle.load(f)

with open(os.path.join("data", "captions_data.pkl"), "rb") as f:
    data = pickle.load(f)

with open(os.path.join("data", "split.pkl"), "rb") as f:
    split = pickle.load(f)

captions = data["captions"]
word_to_idx = data["word_to_idx"]
idx_to_word = data["idx_to_word"]
max_length = data["max_length"]
unk = word_to_idx["unk"]
test_imgs = split["test"]

model = load_model(os.path.join("models", "caption_model.keras"))

# ---------- Caption generation (greedy search) ----------
def generate_caption(feat):
    text = "startseq"
    for _ in range(max_length):
        seq = [word_to_idx.get(w, unk) for w in text.split()]
        in_seq = np.zeros((1, max_length), dtype="int32")
        in_seq[0, :len(seq)] = seq

        pred = model(
            {"image": feat.reshape(1, -1).astype("float32"), "seq": in_seq},
            training=False,
        ).numpy()

        word = idx_to_word.get(int(np.argmax(pred)))
        if word is None or word in ("endseq", "<pad>"):
            break
        text += " " + word
    return text.replace("startseq", "").strip()

# ---------- STEP 4: Evaluate with BLEU ----------
actual, predicted = [], []

for i, name in enumerate(test_imgs):
    refs = [c.split()[1:-1] for c in captions[name]]   # remove startseq/endseq
    pred = generate_caption(features[name]).split()
    actual.append(refs)
    predicted.append(pred)
    if (i + 1) % 100 == 0:
        print("Processed", i + 1, "of", len(test_imgs))

print("\nBLEU-1:", round(corpus_bleu(actual, predicted, weights=(1, 0, 0, 0)), 4))
print("BLEU-2:", round(corpus_bleu(actual, predicted, weights=(0.5, 0.5, 0, 0)), 4))
print("BLEU-3:", round(corpus_bleu(actual, predicted, weights=(0.33, 0.33, 0.33, 0)), 4))
print("BLEU-4:", round(corpus_bleu(actual, predicted, weights=(0.25, 0.25, 0.25, 0.25)), 4))

# Show a few examples
print("\n--- Sample results ---")
for name, ref, pred in list(zip(test_imgs, actual, predicted))[:5]:
    print("Image    :", name)
    print("Actual   :", " ".join(ref[0]))
    print("Predicted:", " ".join(pred))
    print()