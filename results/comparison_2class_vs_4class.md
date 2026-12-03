# 2-class vs. 4-class EfficientNet-B0

2-class: `results/efficientnet_finetuned/20261203-1533_baseline`. 4-class: `results/efficientnet_4class/20261203-1659_4class`. Same images and training settings. Each model's thresholds were chosen on its own validation scores. These are single runs: a few points of recall is not a real difference.

| Precision target | Test recall, 2-class | Test recall, 4-class | Test precision, 2-class | Test precision, 4-class | Deadly called edible, 2-class | Deadly called edible, 4-class | Poisonous called edible, 2-class | Poisonous called edible, 4-class | Cond. edible called edible, 2-class | Cond. edible called edible, 4-class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.95 | 0.069 | 0.071 | 0.944 | 0.925 | 0 / 167 | 0 / 167 | 0 / 3,071 | 0 / 3,071 | 10 / 8,259 | 14 / 8,259 |
| 0.90 | 0.148 | 0.168 | 0.904 | 0.908 | 0 / 167 | 0 / 167 | 3 / 3,071 | 3 / 3,071 | 35 / 8,259 | 38 / 8,259 |
| 0.85 | 0.299 | 0.321 | 0.860 | 0.827 | 0 / 167 | 0 / 167 | 12 / 3,071 | 15 / 3,071 | 106 / 8,259 | 147 / 8,259 |
| 0.80 | 0.419 | 0.426 | 0.796 | 0.771 | 1 / 167 | 0 / 167 | 24 / 3,071 | 25 / 3,071 | 235 / 8,259 | 281 / 8,259 |
| 0.5 (2-class) / argmax (4-class) | 0.846 | 0.791 | 0.465 | 0.500 | 21 / 167 | 12 / 167 | 349 / 3,071 | 281 / 3,071 | 1986 / 8,259 | 1621 / 8,259 |

| Average precision (edible vs. rest) | 2-class | 4-class |
| --- | --- | --- |
| Validation | 0.703 | 0.699 |
| Test | 0.707 | 0.694 |
