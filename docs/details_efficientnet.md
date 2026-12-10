# EfficientNet-B0: how it is trained and tuned

Script: `Code/train_efficientnet.py`. Task: edible (1) vs. not edible (0).

```
python Code/train_efficientnet.py --smoke          # quick check of every output
python Code/train_efficientnet.py --name baseline  # full run
```

## Data

Splits come from `Code/make_splits.py` (seed 42), images from `Code/build_cache.py`.

| Split | Images | Mix |
|---|---|---|
| Train | 10,000 | 5,000 edible, 5,000 not edible (778 deadly, 2,111 poisonous, 2,111 conditionally edible) |
| Validation monitor | 3,000 | fixed stratified part of validation, scored every epoch |
| Validation | 13,914 | real proportions, ~17% edible |
| Test | 13,915 | real proportions, ~17% edible |

Cache format: uint8, values 0-255, 224x224x3, aspect ratio kept and padded with black
(the median image is about 75% photo, 25% padding).

## Preprocessing

- **Training:** `RandomResizedCrop(224, scale=(0.6, 1.0))`, horizontal flip, `ColorJitter`
  (brightness, contrast, saturation 0.2; hue 0.02), scale to [0, 1], ImageNet normalization.
- **Evaluation:** scale to [0, 1] and ImageNet normalization only. No Resize or CenterCrop,
  because the cache is already 224x224.
- Normalization uses mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225], applied once.

## Model

`efficientnet_b0` with `IMAGENET1K_V1` weights. The final layer is replaced by a 2-output
linear layer behind dropout 0.2 (`--dropout`).

| | Total parameters | Trainable |
|---|---|---|
| Phase 1 | 4,010,110 | 2,562 |
| Phase 2 | 4,010,110 | 4,010,110 |

## Training

| Setting | Phase 1 (head only) | Phase 2 (all layers) |
|---|---|---|
| Epochs | 2 | up to 8 |
| Optimizer | AdamW | AdamW |
| Learning rate | head 1e-3 | backbone 1e-4, head 1e-3 |
| Schedule | constant | cosine decay, stepped every batch |
| Weight decay | 1e-4 | 1e-4 |
| Early stopping | none | 3 epochs without a better validation balanced accuracy |

- Cross-entropy loss, batch size 64 (halved and restarted on CUDA out-of-memory), 4 data
  loader workers, fp16 mixed precision with `GradScaler`, seed 42.
- In phase 1 the whole frozen backbone is in eval mode, so BatchNorm running statistics do
  not move (the script checks this) and stochastic depth is off in the backbone.
- `best.pt` is the epoch with the highest balanced accuracy on the validation monitor, at
  threshold 0.5. `phase1.pt` keeps the model as it was after phase 1.
- Runs are seeded but not bit-for-bit repeatable (`cudnn.benchmark` is on).

## Threshold and test

1. Load `best.pt` and score the full validation set.
2. Choose the edible threshold, counting only thresholds that call at least 50 validation
   images edible: highest recall with precision >= 0.95; if none, highest recall with
   precision >= 0.90; if neither, highest precision. The rule used is recorded in
   `metrics.json`, `train.log` and `results/runs.csv`.
3. Score the test set once and report it at the chosen threshold and at 0.5.

The test set is never used for tuning.

## Reading the curves

Training data is 50/50 and augmented, with dropout on. Validation is about 17% edible. The
plain train and validation loss or accuracy therefore differ even without overfitting. The
dashed "class-balanced" validation lines give both classes equal weight and are the better
comparison.

## Outputs

Each run writes to `results/efficientnet_finetuned/<YYYYMMDD-HHMM>_<name>/`:
`metrics.json`, `train.log`, `training_curves.png`, `pr_curve.png`, `confusion_chosen.png`,
`confusion_default.png`, `per_category.csv`, `val_predictions.npz`, `test_predictions.npz`,
`best.pt`, `phase1.pt`. One summary row per run is appended to `results/runs.csv` (the
`smoke` column marks smoke tests).

## Results: `20261203-1533_baseline`

10 epochs, best epoch 10, 4.5 minutes of training. Chosen threshold 0.9999
(rule: max recall with precision >= 0.95).

| Set | Threshold | Precision | Recall | F1 | Balanced acc. | Deadly called edible | Poisonous called edible |
|---|---|---|---|---|---|---|---|
| Validation | 0.5 | 0.461 | 0.847 | 0.597 | 0.819 | 27 / 166 | 367 / 3,071 |
| Validation | 0.9999 | 0.952 | 0.073 | 0.136 | 0.536 | 0 / 166 | 1 / 3,071 |
| Test | 0.5 | 0.465 | 0.846 | 0.600 | 0.820 | 21 / 167 | 349 / 3,071 |
| Test | 0.9999 | 0.944 | 0.069 | 0.129 | 0.534 | 0 / 167 | 0 / 3,071 |

Overfitting: class-balanced validation loss is lowest at epoch 6 (0.416) and rises to 0.446
by epoch 10, while train loss falls from 0.236 to 0.150. Validation balanced accuracy stays
about flat (0.824 to 0.828), so early stopping, which watches it, did not trigger.

## 4-class variant: `Code/train_4class.py`

```
python Code/train_4class.py --smoke
python Code/train_4class.py
```

Same splits, cache, validation monitor, transforms, phases, learning rates, schedule, batch
size, fp16 and seed as the baseline. Differences:

- Classes: edible, conditionally edible, poisonous, deadly (4-output head, dropout 0.2).
- Class-weighted cross-entropy, weights 1 / train count normalized to mean 1: 0.329, 0.779,
  0.779, 2.113.
- Edible score is the softmax probability of edible. Binary metrics are edible vs. the rest.
- Early stopping and `best.pt` use edible-vs-rest balanced accuracy with argmax predictions on
  the validation monitor.
- Thresholds for precision 0.95 (main), 0.90, 0.85, 0.80, chosen on validation. No fallback:
  an unreached target is reported as "not reached". Argmax replaces the 0.5 reference row.

Run `20261203-1659_4class` (best epoch 9, 4.7 minutes): test recall 0.071 at precision 0.925
(0.95 target), against 0.069 at 0.944 for the baseline. Validation average precision 0.699
vs. 0.703. No clear gain. Class-balanced validation loss is lowest at epoch 6 (0.548), then
rises while train loss keeps falling. Full table: `results/comparison_2class_vs_4class.md`.

## Full-data run: `20261210-1526_fulldata`

Baseline settings, `--train-split train_full --class-weights`. Early-stopped, best epoch 7.

| Test set (13,915) | CNN, 10k | CNN, full | EfficientNet, 10k | EfficientNet, full |
|---|---|---|---|---|
| Average precision (edible) | 0.350 | 0.519 | 0.707 | **0.876** |
| Threshold 0.5: precision / recall | 0.261 / 0.724 | 0.396 / 0.712 | 0.465 / 0.846 | 0.692 / 0.860 |
| Threshold 0.5: F1 / balanced accuracy | 0.383 / 0.646 | 0.509 / 0.742 | 0.600 / 0.820 | 0.767 / 0.890 |
| Chosen threshold: rule | no target | no target | precision >= 0.95 | precision >= 0.95 |
| Chosen threshold: precision / recall | 0.652 / 0.018 | 0.855 / 0.019 | 0.944 / 0.069 | 0.948 / 0.481 |
| Training time | 7.1 min | 49.1 min | 4.5 min | 19.1 min |

"10k" = balanced 10k subset, unweighted loss. "full" = all 64,933 training images with the
class-weighted loss. Both things changed at once, so the gain is from more data plus weighting
together, not from data size alone. Validation and test sets are identical across all four runs.

At the 0.95 precision target, recall went from 6.9% to 48.1%: 1,226 test images called edible
instead of 177. Of the wrong edible calls, 55 are conditionally edible, 9 poisonous, 0 deadly
(baseline: 10, 0, 0). Chosen after seeing the 10k results; it was already planned in CLAUDE.md.

## Change log

- **2026-12-10:** added a full-data option. `make_splits.py` also writes `train_full.csv`, the
  whole 70% training pool at real proportions (64,933: 11,283 edible, 53,650 not edible; the 10k
  `train` is a subset). The other split files are unchanged byte for byte.
  `build_cache.py train_full` caches it (9.8 GB at 224x224). New flags: `--train-split train_full`
  and `--class-weights` (loss weights N / (2 n_c): 0.605 not edible, 2.877 edible). Defaults
  (`train`, no weights) reproduce the earlier runs. Results in the full-data section above. Full-data run `fulldata` uses the baseline settings otherwise.
- **2026-12-03:** added the 4-class variant and its first run (above). It was designed after
  the baseline's test results had been seen. The baseline script and its run are unchanged.

- **2026-12-03:** added `Code/operating_points.py`, which reports precision targets 0.95, 0.90,
  0.85 and 0.80 plus threshold 0.5 from the saved baseline predictions (`operating_points.md`
  in the run folder). Thresholds come from validation only. These extra points were added after
  the test result at 0.95 had been seen. No retraining; the main run's rule is unchanged.
- **2026-12-03:** first full run (results above). Plot labels now show thresholds to 4
  decimals. No training setting changed.
- **2026-12-03 (before the full run):** threshold rule now needs at least 50 images predicted
  edible and falls back to a 0.90 precision target. Set before any full-data score was seen.
- **2026-12-03:** first version of the script. Smoke test passed (1 epoch per phase, 500
  training images). Its metrics are not results. No full run yet.
