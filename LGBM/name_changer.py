import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# CSV file jisme image paths stored hain
csv_path = "images_with_paths.csv"

# Image folder ka path
image_folder = Path("images")

# CSV load
df = pd.read_csv(csv_path)

# Make sure image folder exists
if not image_folder.exists():
    raise FileNotFoundError(f" Folder not found: {image_folder}")

new_paths = []

# Rename each image file one by one
for idx, row in tqdm(df.iterrows(), total=len(df), desc="Renaming images"):
    old_path = Path(row["image_path"])
    if old_path.exists():
        # Create new name (5 digits padded, like 00001.jpg)
        new_name = f"{idx+1:05d}{old_path.suffix}"
        new_path = image_folder / new_name

        try:
            os.rename(old_path, new_path)
            new_paths.append(str(new_path))
        except Exception as e:
            print(f" Error renaming {old_path}: {e}")
            new_paths.append(str(old_path))
    else:
        print(f" Missing file: {old_path}")
        new_paths.append(None)

# Update DataFrame with new paths
df["image_path"] = new_paths

# Save to new CSV
output_csv = "images_with_renamed_paths.csv"
df.to_csv(output_csv, index=False)

print(f"\n All images renamed successfully and saved to {output_csv}")
