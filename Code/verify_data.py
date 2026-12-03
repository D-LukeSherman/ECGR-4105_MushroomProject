"""Check that the local dataset matches the one the file list was built from."""
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from PIL import Image
from tqdm import tqdm

from config import CLASSES_DIR, load_file_list

# Counts printed in MushroomProject_CreateCSV.ipynb
EXPECTED_FILES = {"conditionally_edible": 61968, "poisonous": 21138, "edible": 18417, "deadly": 1190}
EXPECTED_SIZES = {(375, 500): 25469, (500, 375): 17444, (500, 333): 8099, (281, 500): 3245,
              (512, 512): 3122, (100, 100): 2975, (800, 600): 2900, (500, 500): 2207,
              (500, 281): 1860, (333, 500): 1641}
EXPECTED_DISTINCT_SIZES = 2379

df = load_file_list()
local = {c: sum(len(f) for _, _, f in os.walk(CLASSES_DIR / c)) for c in EXPECTED_FILES}
missing = [p for p in df["filepath"] if not os.path.isfile(p)]
print("files per class:", local, flush=True)
print("CSV paths missing locally:", len(missing), "of", len(df), flush=True)
assert local == EXPECTED_FILES, "per-class counts differ from the expected ones"
assert not missing, missing[:5]


def size_of(path):
    with Image.open(path) as img:  # reads the header only
        return img.size


with ThreadPoolExecutor(16) as pool:
    sizes = Counter(tqdm(pool.map(size_of, df["filepath"]), total=len(df),
                         desc="image sizes", mininterval=5))
assert len(sizes) == EXPECTED_DISTINCT_SIZES, len(sizes)
assert all(sizes[s] == n for s, n in EXPECTED_SIZES.items()), sizes.most_common(10)
print("OK: counts, paths and image dimensions match the file list's dataset")
