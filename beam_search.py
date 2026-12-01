import os
import time
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from nltk.translate.bleu_score import corpus_bleu

# ---------- Settings ----------
NUM_TEST = 100        # number of test images
BEAM_WIDTH = 3
MAX_WORDS = 20        # maximum words in a caption
RUN_BEAM = True       # set to False to skip beam search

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
end_idx = word_to_idx["endseq"]
start_idx = word_to_idx["startseq"]

model = load_model(os.path.join("models", "caption_model.keras"))
test_imgs = split["test"][:NUM_TEST]

# ---------- Compiled model call (traced once, then fast) ----------
@tf.function(input_signature=[
    tf.TensorSpec([None, 2048], tf.float32),
    tf.TensorSpec([None, max_length], tf.int32),
])
def predict_fn(feats, seqs):
    return model({"image": feats, "seq": seqs}, training=False)

# ---------- Greedy search for ALL images at once ----------
def greedy_batch(names):
    feats = np.stack([features[n] for n in names]).astype("float32")
    n_imgs = len(names)
    seqs = np.zeros((n_imgs, max_length), dtype="int32")
    seqs[:, 0] = start_idx
    lengths = np.ones(n_imgs, dtype=int)
    finished = np.zeros(n_imgs, dtype=bool)
    out = [[] for _ in range(n_imgs)]

    for _ in range(MAX_WORDS):
        preds = predict_fn(tf.constant(feats), tf.constant(seqs)).numpy()
        nxt = preds.argmax(axis=1)
        for i in range(n_imgs):
            if finished[i]:
                continue
            if nxt[i] == end_idx or nxt[i] == 0:
                finished[i] = True
            else:
                out[i].append(idx_to_word[int(nxt[i])])
                seqs[i, lengths[i]] = nxt[i]
                lengths[i] += 1
        if finished.all():
            break
    return out

# ---------- Beam search (one image at a time, beams batched) ----------
def beam_caption(feat, beam_width=BEAM_WIDTH):
    feat = feat.reshape(1, -1).astype("float32")
    beams = [(["startseq"], 0.0)]            # (words, log probability)

    for _ in range(MAX_WORDS):
        live = [b for b in beams if b[0][-1] != "endseq"]
        done = [b for b in beams if b[0][-1] == "endseq"]
        if not live:
            break

        seqs = np.zeros((len(live), max_length), dtype="int32")
        for i, (words, _) in enumerate(live):
            ids = [word_to_idx.get(w, unk) for w in words]
            seqs[i, :len(ids)] = ids
        feats = np.repeat(feat, len(live), axis=0)
        preds = predict_fn(tf.constant(feats), tf.constant(seqs)).numpy()

        candidates = list(done)
        for (words, score), pred in zip(live, preds):
            for idx in np.argsort(pred)[-beam_width:]:
                w = idx_to_word.get(int(idx))
                if w is None or w == "<pad>":
                    continue
                candidates.append((words + [w], score + np.log(pred[idx] + 1e-10)))

        beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_width]

    best = max(beams, key=lambda x: x[1] / len(x[0]))[0]
    return [w for w in best if w not in ("startseq", "endseq")]

# ---------- Run ----------
actual = [[c.split()[1:-1] for c in captions[n]] for n in test_imgs]

t0 = time.time()
greedy_pred = greedy_batch(test_imgs)
print(f"Greedy search done for {len(test_imgs)} images in {time.time() - t0:.1f} seconds", flush=True)

beam_pred = None
if RUN_BEAM:
    t0 = time.time()
    beam_pred = []
    for i, name in enumerate(test_imgs):
        beam_pred.append(beam_caption(features[name]))
        if (i + 1) % 10 == 0:
            print("Beam:", i + 1, "of", len(test_imgs),
                  f"({time.time() - t0:.0f} s)", flush=True)
    print(f"Beam search done in {time.time() - t0:.1f} seconds")

def show_bleu(title, preds):
    print("\n" + title)
    print("BLEU-1:", round(corpus_bleu(actual, preds, weights=(1, 0, 0, 0)), 4))
    print("BLEU-2:", round(corpus_bleu(actual, preds, weights=(0.5, 0.5, 0, 0)), 4))
    print("BLEU-3:", round(corpus_bleu(actual, preds, weights=(0.33, 0.33, 0.33, 0)), 4))
    print("BLEU-4:", round(corpus_bleu(actual, preds, weights=(0.25, 0.25, 0.25, 0.25)), 4))

show_bleu("GREEDY SEARCH", greedy_pred)
if beam_pred is not None:
    show_bleu(f"BEAM SEARCH (width={BEAM_WIDTH})", beam_pred)

print("\n--- Sample results ---")
for k in range(5):
    print("Image :", test_imgs[k])
    print("Actual:", " ".join(actual[k][0]))
    print("Greedy:", " ".join(greedy_pred[k]))
    if beam_pred is not None:
        print("Beam  :", " ".join(beam_pred[k]))
    print()