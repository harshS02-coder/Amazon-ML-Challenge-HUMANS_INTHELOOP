import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os, urllib
from pathlib import Path
from functools import partial
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

df = pd.read_csv(r'C:\Users\Harsh Kumar\Desktop\hUMANS_INTHELOOP\codes\test.csv')

def download_image(image_link, savefolder):
    if isinstance(image_link, str):
        filename = Path(image_link).name
        save_path = Path(savefolder) / filename
        if not save_path.exists():
            try:
                urllib.request.urlretrieve(image_link, save_path)
            except Exception as ex:
                print('Warning: Not able to download - {}\n{}'.format(image_link, ex))
        return str(save_path)
    return None

def download_images(image_links, download_folder):
    download_folder = Path(download_folder)
    download_folder.mkdir(exist_ok=True)
    download_image_partial = partial(download_image, savefolder=download_folder)

    with ThreadPoolExecutor(max_workers=20) as executor:
        paths = list(tqdm(executor.map(download_image_partial, image_links), total=len(image_links)))
    return paths

IMG_DIR = Path("images")
local_paths = download_images(df["image_link"].tolist(), str(IMG_DIR))

df["image_path"] = local_paths
print("✅ Download complete – sample paths:")
print(df[["sample_id", "image_path"]].head())


df.to_csv("images_with_paths.csv", index=False)
print("✅ Saved dataframe to images_with_paths.csv")
