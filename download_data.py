import os
import shutil
import kagglehub
import pandas as pd

# Download dataset (cached by kagglehub)
cache_path = kagglehub.dataset_download("adityajn105/flickr8k")
print("Downloaded to:", cache_path)

# Copy into the project folder
target = os.path.join(os.getcwd(), "data", "flickr8k")
if not os.path.exists(target):
    shutil.copytree(cache_path, target)
    print("Copied to:", target)
else:
    print("Already exists:", target)

# Verify
img_dir = os.path.join(target, "Images")
cap_file = os.path.join(target, "captions.txt")

print("Total images:", len(os.listdir(img_dir)))

df = pd.read_csv(cap_file)
print("Total captions:", len(df))
print(df.head())