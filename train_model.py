import os
import pickle
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Dropout, Embedding, LSTM, add
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# ---------- Load saved data ----------
with open(os.path.join("data", "features.pkl"), "rb") as f:
    features = pickle.load(f)

with open(os.path.join("data", "captions_data.pkl"), "rb") as f:
    data = pickle.load(f)

captions = data["captions"]
word_to_idx = data["word_to_idx"]
vocab_size = data["vocab_size"]
max_length = data["max_length"]
unk = word_to_idx["unk"]

# ---------- STEP 1: Split data (train / validation / test) ----------
image_names = sorted(captions.keys())
random.seed(42)
random.shuffle(image_names)

train_imgs = image_names[:6000]
val_imgs = image_names[6000:7000]
test_imgs = image_names[7000:]

print("Train:", len(train_imgs), "Val:", len(val_imgs), "Test:", len(test_imgs))

with open(os.path.join("data", "split.pkl"), "wb") as f:
    pickle.dump({"train": train_imgs, "val": val_imgs, "test": test_imgs}, f)

# Data generator: creates (image features + words so far) -> next word
def data_generator(img_list, shuffle):
    def gen():
        names = list(img_list)
        if shuffle:
            random.shuffle(names)
        for name in names:
            feat = features[name].astype("float32")
            for cap in captions[name]:
                seq = [word_to_idx.get(w, unk) for w in cap.split()]
                for i in range(1, len(seq)):
                    in_seq = np.zeros(max_length, dtype="int32")
                    in_seq[:i] = seq[:i]
                    yield {"image": feat, "seq": in_seq}, seq[i]
    return gen

def make_dataset(img_list, shuffle):
    signature = (
        {
            "image": tf.TensorSpec(shape=(2048,), dtype=tf.float32),
            "seq": tf.TensorSpec(shape=(max_length,), dtype=tf.int32),
        },
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )
    ds = tf.data.Dataset.from_generator(
        data_generator(img_list, shuffle), output_signature=signature
    )
    return ds.batch(256).prefetch(tf.data.AUTOTUNE)

train_ds = make_dataset(train_imgs, shuffle=True)
val_ds = make_dataset(val_imgs, shuffle=False)

# ---------- STEP 2: Build the LSTM decoder model ----------
img_in = Input(shape=(2048,), name="image")
x1 = Dropout(0.4)(img_in)
x1 = Dense(256, activation="relu")(x1)

seq_in = Input(shape=(max_length,), name="seq")
x2 = Embedding(vocab_size, 256, mask_zero=True)(seq_in)
x2 = Dropout(0.4)(x2)
x2 = LSTM(256)(x2)

merged = add([x1, x2])
merged = Dense(256, activation="relu")(merged)
output = Dense(vocab_size, activation="softmax")(merged)

model = Model(inputs={"image": img_in, "seq": seq_in}, outputs=output)
model.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
model.summary()

# ---------- STEP 3: Train the model ----------
os.makedirs("models", exist_ok=True)

callbacks = [
    ModelCheckpoint(
        os.path.join("models", "caption_model.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
]

model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=callbacks)
print("Training finished. Best model saved in the models folder.")