# 2-class vs. 4-class EfficientNet-B0

2-class: `results/efficientnet_finetuned/20261203-1533_baseline`. 4-class: `results/efficientnet_4class/20261203-1657_smoke_4class`. Same images and training settings. Each model's thresholds were chosen on its own validation scores. These are single runs: a few points of recall is not a real difference.

| Precision target | Test recall, 2-class | Test recall, 4-class | Test precision, 2-class | Test precision, 4-class | Deadly called edible, 2-class | Deadly called edible, 4-class | Poisonous called edible, 2-class | Poisonous called edible, 4-class | Cond. edible called edible, 2-class | Cond. edible called edible, 4-class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.95 | 0.069 | not reached | 0.944 | not reached | 0 / 167 | not reached | 0 / 3,071 | not reached | 10 / 8,259 | not reached |
| 0.90 | 0.148 | not reached | 0.904 | not reached | 0 / 167 | not reached | 3 / 3,071 | not reached | 35 / 8,259 | not reached |
| 0.85 | 0.299 | not reached | 0.860 | not reached | 0 / 167 | not reached | 12 / 3,071 | not reached | 106 / 8,259 | not reached |
| 0.80 | 0.419 | not reached | 0.796 | not reached | 1 / 167 | not reached | 24 / 3,071 | not reached | 235 / 8,259 | not reached |
| 0.5 (2-class) / argmax (4-class) | 0.846 | 0.529 | 0.465 | 0.333 | 21 / 167 | 0 / 6 | 349 / 3,071 | 13 / 110 | 1986 / 8,259 | 79 / 297 |

| Average precision (edible vs. rest) | 2-class | 4-class |
| --- | --- | --- |
| Validation | 0.703 | 0.293 |
| Test | 0.707 | 0.324 |
