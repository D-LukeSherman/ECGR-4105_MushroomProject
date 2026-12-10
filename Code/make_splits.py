"""Write the train / validation / test file lists to Dataset/splits/.

Byte-identical duplicates are removed first: a photo filed as both edible and not
edible is dropped entirely (true label unknown); otherwise one copy is kept, under
its most dangerous category.

70/15/15 split of the remaining files, stratified by category. Only training is
then balanced: 5,000 edible + 5,000 not edible (every training-split Deadly image,
the rest 50/50 Poisonous and Conditionally Edible). Validation and test keep the
real proportions. train_full is the whole 70% training pool at real proportions
(train is a subset of it), for full-data runs with a class-weighted loss. val_monitor is a fixed ~3,000-image stratified subsample of
validation for per-epoch checks. Paths are stored relative to Classes/.
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sklearn.model_selection import train_test_split

from config import CLASSES_DIR, FILE_LIST, REPO

SEED = 42
PER_LABEL = 5000
MONITOR_SIZE = 3000

df = pd.read_csv(FILE_LIST)
df["filepath"] = df["filepath"].str.split("/Classes/", n=1).str[1]
df = df.sort_values("filepath", ignore_index=True)  # independent of CSV row order


def md5(relative_path):
    return hashlib.md5((CLASSES_DIR / relative_path).read_bytes()).hexdigest()


with ThreadPoolExecutor(16) as executor:
    df["md5"] = list(executor.map(md5, df["filepath"]))
listed = len(df)
conflicting = df.groupby("md5")["label"].transform("nunique") > 1
df = df[~conflicting]
danger = df["category"].map({"deadly": 0, "poisonous": 1, "conditionally_edible": 2, "edible": 3})
kept = df.assign(danger=danger).sort_values(["danger", "filepath"]).drop_duplicates("md5")
print(f"{listed} listed, {conflicting.sum()} dropped for conflicting labels, "
      f"{len(df) - len(kept)} extra copies dropped, {len(kept)} kept")
df = kept.drop(columns=["danger", "md5"]).sort_values("filepath", ignore_index=True)
print(df["category"].value_counts())

pool, rest = train_test_split(df, train_size=0.70, stratify=df["category"], random_state=SEED)
val, test = train_test_split(rest, test_size=0.50, stratify=rest["category"], random_state=SEED)


def sample(category, n):
    return pool[pool["category"] == category].sample(n, random_state=SEED)


deadly = pool[pool["category"] == "deadly"]
remaining = PER_LABEL - len(deadly)
train = pd.concat([
    sample("edible", PER_LABEL),
    deadly,
    sample("poisonous", remaining - remaining // 2),
    sample("conditionally_edible", remaining // 2),
]).sample(frac=1, random_state=SEED)

train_full = pool.sample(frac=1, random_state=SEED)
val_monitor, _ = train_test_split(val, train_size=MONITOR_SIZE, stratify=val["category"],
                                  random_state=SEED)

assert set(train.filepath) <= set(train_full.filepath)
assert not (set(train_full.filepath) & set(val.filepath)
            | set(train_full.filepath) & set(test.filepath)
            | set(train.filepath) & set(val.filepath) | set(train.filepath) & set(test.filepath)
            | set(val.filepath) & set(test.filepath))

out = REPO / "Dataset" / "splits"
out.mkdir(exist_ok=True)
splits = {"train": train, "train_full": train_full, "val": val, "val_monitor": val_monitor, "test": test}
for name, part in splits.items():
    part.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")  # same bytes on every OS
print(pd.DataFrame({n: p["category"].value_counts() for n, p in splits.items()}))
print({n: len(p) for n, p in splits.items()})
