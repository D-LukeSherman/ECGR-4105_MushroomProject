## Operating points, 4-class model

Thresholds on P(edible), chosen on validation only: highest recall with precision at or above the target and at least 50 photos predicted edible. The 0.95 row is the main result. "argmax" calls a photo edible when edible is the most probable of the 4 classes. Full-precision thresholds are in operating_points.csv.

### Validation

| Precision target | Threshold | Precision | Recall | F1 | Balanced acc. | Accuracy | Predicted edible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.95 | not reached | - | - | - | - | - | - |
| 0.90 | not reached | - | - | - | - | - | - |
| 0.85 | not reached | - | - | - | - | - | - |
| 0.80 | not reached | - | - | - | - | - | - |
| argmax | argmax | 0.306 | 0.506 | 0.381 | 0.632 | 0.714 | 144 |

### Test

| Precision target | Threshold | Precision | Recall | F1 | Balanced acc. | Accuracy | Predicted edible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.95 | not reached | - | - | - | - | - | - |
| 0.90 | not reached | - | - | - | - | - | - |
| 0.85 | not reached | - | - | - | - | - | - |
| 0.80 | not reached | - | - | - | - | - | - |
| argmax | argmax | 0.333 | 0.529 | 0.409 | 0.653 | 0.734 | 138 |

### Test: inedible photos called edible

| Precision target | Threshold | Deadly | Poisonous | Conditionally edible |
| --- | --- | --- | --- | --- |
| 0.95 | not reached | - | - | - |
| 0.90 | not reached | - | - | - |
| 0.85 | not reached | - | - | - |
| 0.80 | not reached | - | - | - |
| argmax | argmax | 0 / 6 | 13 / 110 | 79 / 297 |
