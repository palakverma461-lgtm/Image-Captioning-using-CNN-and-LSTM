import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from nltk.translate.bleu_score import corpus_bleu
from vit_model import CaptionModel, greedy_decode

device = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BS, LR, PATIENCE = 30, 64, 3e-4, 4

# ---------- Load data ----------
feats_t = torch.from_numpy(np.load(os.path.join("data", "vit_features.npy")))
with open(os.path.join("data", "vit_names.pkl"), "rb") as f:
    names = pickle.load(f)
with open(os.path.join("data", "captions_data.pkl"), "rb") as f:
    data = pickle.load(f)
with open(os.path.join("data", "split.pkl"), "rb") as f:
    split = pickle.load(f)

captions = data["captions"]
word_to_idx, idx_to_word = data["word_to_idx"], data["idx_to_word"]
vocab_size, max_length = data["vocab_size"], data["max_length"]
unk, start_idx, end_idx = word_to_idx["unk"], word_to_idx["startseq"], word_to_idx["endseq"]
name_to_row = {n: i for i, n in enumerate(names)}

def build(img_list):
    rows, seqs = [], []
    for n in img_list:
        for cap in captions[n]:
            ids = [word_to_idx.get(w, unk) for w in cap.split()]
            ids = ids + [0] * (max_length - len(ids))
            rows.append(name_to_row[n])
            seqs.append(ids)
    return torch.tensor(rows), torch.tensor(seqs)

train_rows, train_seq = build(split["train"])
val_rows, val_seq = build(split["val"])
print("Train pairs:", len(train_rows), "| Val pairs:", len(val_rows))

# ---------- Model ----------
model = CaptionModel(vocab_size, max_length).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
print("Parameters:", sum(p.numel() for p in model.parameters()))

def run_batch(rows, seq):
    f = feats_t[rows].to(device).float()
    seq = seq.to(device)
    logits = model.decode(model.encode(f), seq[:, :-1])
    return criterion(logits.reshape(-1, vocab_size), seq[:, 1:].reshape(-1))

# ---------- Train ----------
os.makedirs("models", exist_ok=True)
best, wait = float("inf"), 0
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(train_rows))
    total = 0.0
    for s in range(0, len(perm), BS):
        b = perm[s:s + BS]
        loss = run_batch(train_rows[b], train_seq[b])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(b)

    model.eval()
    with torch.no_grad():
        val = sum(run_batch(val_rows[s:s + 256], val_seq[s:s + 256]).item() * len(val_rows[s:s + 256])
                  for s in range(0, len(val_rows), 256)) / len(val_rows)
    print(f"Epoch {epoch}: train loss {total / len(perm):.4f} | val loss {val:.4f}", flush=True)

    if val < best:
        best, wait = val, 0
        torch.save(model.state_dict(), os.path.join("models", "vit_transformer.pt"))
        print("  saved best model")
    else:
        wait += 1
        if wait >= PATIENCE:
            print("Early stopping")
            break

# ---------- BLEU on all test images ----------
model.load_state_dict(torch.load(os.path.join("models", "vit_transformer.pt"), map_location=device))
test_imgs = split["test"]
predicted = []
for s in range(0, len(test_imgs), 128):
    chunk = test_imgs[s:s + 128]
    f = feats_t[[name_to_row[n] for n in chunk]].to(device).float()
    for ids in greedy_decode(model, f, start_idx, end_idx, max_length):
        words = []
        for i in ids:
            if i in (end_idx, 0):
                break
            words.append(idx_to_word[i])
        predicted.append(words)

actual = [[c.split()[1:-1] for c in captions[n]] for n in test_imgs]
print("\nBLEU-1:", round(corpus_bleu(actual, predicted, weights=(1, 0, 0, 0)), 4))
print("BLEU-2:", round(corpus_bleu(actual, predicted, weights=(0.5, 0.5, 0, 0)), 4))
print("BLEU-3:", round(corpus_bleu(actual, predicted, weights=(0.33, 0.33, 0.33, 0)), 4))
print("BLEU-4:", round(corpus_bleu(actual, predicted, weights=(0.25, 0.25, 0.25, 0.25)), 4))

for k in range(5):
    print("\nImage    :", test_imgs[k])
    print("Actual   :", " ".join(actual[k][0]))
    print("Predicted:", " ".join(predicted[k]))