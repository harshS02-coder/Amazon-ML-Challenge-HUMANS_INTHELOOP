import pandas as pd
from pathlib import Path
import math

# -----------------------------
# 1) Load your full CSV
# -----------------------------
csv_path = r"C:\Users\ASUS\Desktop\himansh\images_with_renamed_paths.csv"
df = pd.read_csv(csv_path)

# -----------------------------
# 2) Split configuration
# -----------------------------
num_splits = 20
chunk_size = math.ceil(len(df) / num_splits)
output_folder = Path("csv_chunks")
output_folder.mkdir(exist_ok=True)

# -----------------------------
# 3) Split and save CSVs
# -----------------------------
for i in range(num_splits):
    start = i * chunk_size
    end = min((i+1)*chunk_size, len(df))
    df_chunk = df.iloc[start:end]
    chunk_file = output_folder / f"images_chunk_{i+1}.csv"
    df_chunk.to_csv(chunk_file, index=False)
    print(f" Saved {chunk_file} ({len(df_chunk)} rows)")
