# Custom CNN from scratch: how it is trained and tuned

Script: `Code/train_CNN.py` . Task: edible (1) vs. not edible (0).
This is the from-scratch CNN comparison the professor asked for, set against the pretrained
EfficientNet-B0 in `docs/details_efficientnet.md`.

```
python Code/train_CNN.py --smoke          # quick check of every output
python Code/train_CNN.py --name baseline  # full run
```

## What is shared with the EfficientNet run

Data, splits, cache, augmentation, normalization, the validation monitor, the threshold rule
(highest recall with edible precision >= 0.95, else >= 0.90, at least 50 images called edible),
the metrics and the output files are all the same as in `details_efficientnet.md`.
Only the model and the training schedule differ.

## Model

`CustomCNN`: 5 conv blocks (3x3 conv, BatchNorm, ReLU; 2x2 max pool after the first 4),
global average pooling, dropout, then a linear layer to 2 outputs.
224x224x3 -> 14x14x512 -> 512 -> 2. **1,571,586 parameters, all trainable, random init.**
(EfficientNet-B0 has about 4.0M.)

This comparison changes both the architecture and the starting weights, so it shows
"simple CNN from scratch vs. pretrained EfficientNet", not the effect of pretraining alone.

## Training

| Setting | Value |
|---|---|
| Phases | one; every layer trains from epoch 1, BatchNorm statistics included |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| Schedule | cosine, stepped per batch, spanning `--epochs` (30) |
| Epochs | up to 30; early stop after 8 epochs without a better validation-monitor balanced accuracy |
| Batch size | 64, mixed precision (fp16 autocast + GradScaler) |
| Dropout | 0.2 before the head |
| Checkpoint | `best.pt` at the best validation-monitor balanced accuracy (threshold 0.5) |

## Outputs

`results/cnn_scratch/<YYYYMMDD-HHMM>_<name>/`, with the same files as the EfficientNet runs.
Each run appends a row to `results/runs.csv` with `model = cnn_scratch`.

## Results: `20261210-1434_baseline`

Early-stopped after epoch 16; best checkpoint epoch 8 (validation-monitor balanced accuracy 0.658).
4.5 minutes of training, about 13-17 s per epoch on the RTX 4060.

| Test set (13,915 images, ~17% edible) | CNN from scratch | EfficientNet-B0 pretrained |
|---|---|---|
| Average precision (edible) | 0.286 | 0.707 |
| Threshold 0.5: precision / recall | 0.260 / 0.682 | 0.465 / 0.846 |
| Threshold 0.5: F1 / balanced accuracy | 0.376 / 0.636 | 0.600 / 0.820 |
| Chosen threshold (from validation) | 0.796, no precision target reached | 0.9999, precision >= 0.95 |
| Chosen threshold: precision / recall | 0.351 / 0.008 (57 called edible) | 0.944 / 0.069 (177 called edible) |

The CNN never reached 0.90 edible precision on validation, so the rule fell back to the
highest precision with at least 50 images called edible. Validation scores swung widely from
epoch to epoch (balanced accuracy 0.52-0.66), and training accuracy reached only about 0.67,
so the model is underfitting rather than overfitting.

## Second run: `20261210-1444_full30` (all 30 epochs, `--patience 30`)

Same settings except no early stop, so the cosine schedule decays to zero. Best checkpoint
epoch 29 (validation-monitor balanced accuracy 0.675). 7.1 minutes of training.
Chosen after seeing the first run's test results, so it is a follow-up, not a tuned result.

| Test set | CNN, early stop (16 ep.) | CNN, 30 epochs | EfficientNet-B0 pretrained |
|---|---|---|---|
| Average precision (edible) | 0.286 | 0.350 | 0.707 |
| Threshold 0.5: precision / recall | 0.260 / 0.682 | 0.261 / 0.724 | 0.465 / 0.846 |
| Threshold 0.5: F1 / balanced accuracy | 0.376 / 0.636 | 0.383 / 0.646 | 0.600 / 0.820 |
| Chosen threshold (from validation) | 0.796, no target | 0.940, no target | 0.9999, >= 0.95 |
| Chosen threshold: precision / recall | 0.351 / 0.008 (57 called) | 0.652 / 0.018 (66 called) | 0.944 / 0.069 (177 called) |

The full schedule helped: AP rose from 0.29 to 0.35, and the validation scores settled once
the learning rate dropped below about 3e-4 (epochs 20-30, balanced accuracy 0.64-0.67).
Training accuracy rose only to about 0.71, so it is still underfitting. At the strictest
threshold the CNN is right on 65% of its "edible" calls; it still never reaches 0.90.

## Full-data run: `20261210-1546_fulldata`

30-epoch settings (`--patience 30`), `--train-split train_full --class-weights`. Best epoch 27,
about 100 s per epoch. Training accuracy (on the real mix) reached 0.755 and validation balanced
accuracy rose steadily to 0.74: more data helped, and the model is still capacity-limited.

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

## Change log

- **2026-12-10:** added a full-data option. `make_splits.py` also writes `train_full.csv`, the
  whole 70% training pool at real proportions (64,933: 11,283 edible, 53,650 not edible; the 10k
  `train` is a subset). The other split files are unchanged byte for byte.
  `build_cache.py train_full` caches it (9.8 GB at 224x224). New flags: `--train-split train_full`
  and `--class-weights` (loss weights N / (2 n_c): 0.605 not edible, 2.877 edible). Defaults
  (`train`, no weights) reproduce the earlier runs. Results in the full-data section above. Full-data run `fulldata` uses the 30-epoch run's settings (`--patience 30`) otherwise.
- **2026-12-10:** second full run with `--patience 30` (all 30 epochs), after seeing the
  first run's results. Defaults in the script unchanged.
- **2026-12-10:** first full run (results above). No setting changed after seeing it.

- **2026-12-10:** fixed first version before any full run:
  - BatchNorm layers were stuck in eval mode during training (left over from the frozen
    EfficientNet phase 1), so they never updated. Now `model.train()` covers every layer.
  - The head had 4 outputs for a 2-class task; now 2.
  - `append_run_row` read the removed `phase1_epochs`/`head_lr` and crashed at the end.
  - `--smoke` didn't shorten training; now it runs 1 epoch.
  - Runs went to `results/efficientnet_finetuned/` and `metrics.json` named EfficientNet;
    now `results/cnn_scratch/`, with a correct model description. Removed the phase-boundary
    line from the training-curve plot. Rewrote the docstring.
  - Defaults: lr 1e-4 -> 1e-3 (`--backbone-lr` renamed `--lr`), max epochs 50 -> 30,
    patience 3 -> 8, so the cosine schedule can decay before early stopping.
  - Smoke test passed (1 epoch, 500 images). Its metrics are not results.
