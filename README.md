# Mushroom Toxicity Classifier (ECGR 4105)

Binary image classification: **edible (1)** vs **not edible (0)**. Conditionally edible, poisonous and deadly mushrooms all count as not edible.
Dataset found here: https://www.kaggle.com/datasets/zedsden/mushroom-classification-dataset

## Local setup

Python 3.14 with an NVIDIA GPU:

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Extract the dataset, copy `.env.example` to `.env`, and set `MUSHROOM_DATA_DIR` to the folder that contains `mushroom_dataset/Classes`.

## Data pipeline

The split lists are committed in `Dataset/splits/`, so only the cache has to be built:

```
python Code/verify_data.py   # check the local images match the file list
python Code/build_cache.py   # write 224x224 and 64x64 arrays to MUSHROOM_DATA_DIR/cache (about 6 GB)
```

`python Code/make_splits.py` regenerates the split lists: it removes byte-identical duplicates, splits 70/15/15 and balances the training set only.

## Google Colab

Do not install `requirements.txt` on Colab; it targets the local GPU setup. After extracting the dataset zip to `/content/mushroom_dataset`, clone the repo, `cd` into it and run:

```
!pip install -q python-dotenv
%env MUSHROOM_DATA_DIR=/content/mushroom_dataset
!python Code/verify_data.py
!python Code/build_cache.py
```

To check that Colab reproduces the splits, run `!python Code/make_splits.py` and then `!git status`. No files under `Dataset/splits/` should show as changed.
