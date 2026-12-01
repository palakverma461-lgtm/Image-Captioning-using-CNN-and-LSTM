import os
import re
import pickle
import pandas as pd
from collections import Counter

# Paths
cap_file = os.path.join("data", "flickr8k", "captions.txt")
out_file = os.path.join("data", "captions_data.pkl")

# 1. Load captions
df = pd.read_csv(cap_file)
print("Total captions:", len(df))

# 2. Cleaning function
def clean_caption(text):
    text = text.lower()                        # lowercase
    text = re.sub(r"[^a-z\s]", " ", text)      # remove punctuation and numbers
    words = [w for w in text.split() if len(w) > 1 or w == "a"]  # drop stray single letters
    return " ".join(words)

# 3. Clean and group captions by image
captions = {}
for img, cap in zip(df["image"], df["caption"]):
    cleaned = "startseq " + clean_caption(cap) + " endseq"
    captions.setdefault(img, []).append(cleaned)

print("Images with captions:", len(captions))

# 4. Build vocabulary (ignore rare words)
MIN_COUNT = 5
counter = Counter()
for caps in captions.values():
    for c in caps:
        counter.update(c.split())

vocab = ["<pad>", "unk"] + sorted(w for w, n in counter.items() if n >= MIN_COUNT)
word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for w, i in word_to_idx.items()}
vocab_size = len(vocab)

# 5. Maximum caption length
max_length = max(len(c.split()) for caps in captions.values() for c in caps)

print("Vocabulary size:", vocab_size)
print("Max caption length:", max_length)

# 6. Tokenize one example to check
sample_img = next(iter(captions))
sample_cap = captions[sample_img][0]
sample_tokens = [word_to_idx.get(w, word_to_idx["unk"]) for w in sample_cap.split()]
print("\nImage:", sample_img)
print("Caption:", sample_cap)
print("Tokens :", sample_tokens)

# 7. Save everything
data = {
    "captions": captions,
    "word_to_idx": word_to_idx,
    "idx_to_word": idx_to_word,
    "vocab_size": vocab_size,
    "max_length": max_length,
}
with open(out_file, "wb") as f:
    pickle.dump(data, f)
print("\nSaved to:", out_file)