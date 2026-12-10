"""Pad and resize each split once and save uint8 arrays under MUSHROOM_DATA_DIR/cache.

For each of train, val, test: <split>_224.npy, <split>_64.npy (N, H, W, 3) and
<split>_labels.npy, in the row order of Dataset/splits/<split>.csv. val_monitor is
not duplicated: val_monitor_idx.npy holds its row numbers within val.

    python Code/build_cache.py              # train, val, test
    python Code/build_cache.py train_full   # only the named split(s)
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, ImageOps
from tqdm import tqdm

from config import CLASSES_DIR, REPO

SIZES = (224, 64)
SPLITS = REPO / "Dataset" / "splits"
CACHE = CLASSES_DIR.parents[1] / "cache"

# A few files are cut off by some bytes (Image.verify() does not catch this).
# Decode what is there instead of failing; the missing part stays blank.
ImageFile.LOAD_TRUNCATED_IMAGES = True


def is_truncated(path):
    data = path.read_bytes()
    if data.startswith(bytes.fromhex("89504e47")):  # PNG: must end with IEND
        return b"IEND" not in data[-16:]
    if data.startswith(bytes.fromhex("ffd8")):  # JPEG: must end with FFD9
        return bytes.fromhex("ffd9") not in data[-64:]
    return False


def load(relative_path):
    with Image.open(CLASSES_DIR / relative_path) as img:
        img = img.convert("RGB")
        # Keep the aspect ratio and pad with black borders
        return [np.asarray(ImageOps.pad(img, (s, s), method=Image.Resampling.LANCZOS,
                                        color=(0, 0, 0))) for s in SIZES]


CACHE.mkdir(exist_ok=True)
for split in sys.argv[1:] or ("train", "val", "test"):
    df = pd.read_csv(SPLITS / f"{split}.csv")
    arrays = [np.lib.format.open_memmap(CACHE / f"{split}_{s}.npy", mode="w+",
                                        dtype=np.uint8, shape=(len(df), s, s, 3))
              for s in SIZES]
    with ThreadPoolExecutor(8) as pool:
        for i, images in enumerate(tqdm(pool.map(load, df["filepath"]), total=len(df),
                                        desc=split, mininterval=10)):
            for array, image in zip(arrays, images):
                array[i] = image
    for array in arrays:
        array.flush()
    cut = [p for p in df["filepath"] if is_truncated(CLASSES_DIR / p)]
    print(f"{split}: {len(cut)} files look truncated", cut[:10])
    np.save(CACHE / f"{split}_labels.npy", df["label"].to_numpy(np.int64))

if "val" in (sys.argv[1:] or ("val",)):
    val = pd.read_csv(SPLITS / "val.csv")
    monitor = pd.read_csv(SPLITS / "val_monitor.csv")
    row = pd.Series(val.index, index=val["filepath"])
    np.save(CACHE / "val_monitor_idx.npy", row[monitor["filepath"]].to_numpy())
print("Cache written to", CACHE)
