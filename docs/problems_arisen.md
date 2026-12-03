1. Using binary (edible vs. not edible) split leans heavily toward not edible (~82%)

The file list has 18,417 edible and 84,289 not edible images. Always guessing "not edible" would score about 82% accuracy without learning anything.

**Mitigation: splits** (`Code/make_splits.py`, seed 42)
- Split 70/15/15 into train, validation and test, stratified by category.
- Balance the training set only: 5,000 edible and 5,000 not edible. Not edible is all 778 training-split Deadly images, 2,111 Poisonous and 2,111 Conditionally Edible.
- Keep validation and test at real-world proportions (about 17.4% edible, so the "always not edible" baseline is about 82.6%).

| Split | Edible | Not edible | Total |
|---|---|---|---|
| Train | 5,000 | 5,000 | 10,000 |
| Validation | 2,418 | 11,496 | 13,914 |
| Test | 2,418 | 11,497 | 13,915 |

- Planned for evaluation: judge models by edible precision, F1, balanced accuracy and the confusion matrix rather than plain accuracy, and tune the "edible" threshold on validation only.

2. Duplicate images and conflicting labels

Duplicate images (byte-identical files), found before the fix:

| Finding | Count |
|---|---|
| Sets of identical files in the dataset | 7,433 (15,113 files) |
| Sets labelled both edible and not edible | 2,264 |
| Test images also in training | 266 of 15,406 (1.7%) |
| Test images with a conflicting label elsewhere in the dataset | 705 (4.6%) |
| Validation / training images with a conflicting label | 665 / 730 |

**Solution: remove duplicates before splitting** (`Code/make_splits.py`)
- Dropped every copy of a photo labelled both edible and not edible, since its true label is unknown (4,550 files).
- Kept one copy of each remaining duplicate, under its most dangerous category: Deadly, then Poisonous, then Conditionally Edible (5,394 extra copies dropped).
- Re-split and rebuilt the image cache.

| Category | Before | After |
|---|---|---|
| Edible | 18,417 | 16,119 |
| Conditionally edible | 61,962 | 55,058 |
| Poisonous | 21,137 | 20,474 |
| Deadly | 1,190 | 1,111 |
| **Total** | **102,706** | **92,762** |

Result: all 37,829 images across train, validation and test are unique files.

**Remaining limitation:** only exact copies are detected. Resized or re-saved copies, and different photos of the same species or specimen, can still land in both training and test, which may inflate scores.
