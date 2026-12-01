import os
import pickle
import numpy as np
from tqdm import tqdm
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.utils import load_img, img_to_array

# Paths
img_dir = os.path.join("data", "flickr8k", "Images")
out_file = os.path.join("data", "features.pkl")

# Load InceptionV3 and remove the last classification layer
base_model = InceptionV3(weights="imagenet")
model = Model(inputs=base_model.input, outputs=base_model.layers[-2].output)
print("Feature output shape:", model.output_shape)  # (None, 2048)

# Extract features for every image
features = {}
image_names = sorted(os.listdir(img_dir))
batch_size = 32

for i in tqdm(range(0, len(image_names), batch_size)):
    batch_names = image_names[i:i + batch_size]
    batch_imgs = []

    for name in batch_names:
        img = load_img(os.path.join(img_dir, name), target_size=(299, 299))
        img = img_to_array(img)
        img = preprocess_input(img)
        batch_imgs.append(img)

    batch_imgs = np.array(batch_imgs)
    batch_features = model.predict(batch_imgs, verbose=0)

    for name, feat in zip(batch_names, batch_features):
        features[name] = feat

print("Total images processed:", len(features))

# Save features
with open(out_file, "wb") as f:
    pickle.dump(features, f)
print("Saved to:", out_file)