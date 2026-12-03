## Operating points, 4-class model

Thresholds on P(edible), chosen on validation only: highest recall with precision at or above the target and at least 50 photos predicted edible. The 0.95 row is the main result. "argmax" calls a photo edible when edible is the most probable of the 4 classes. Full-precision thresholds are in operating_points.csv.

### Validation

| Precision target | Threshold | Precision | Recall | F1 | Balanced acc. | Accuracy | Predicted edible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.95 | 0.9991 | 0.952 | 0.074 | 0.138 | 0.537 | 0.839 | 189 |
| 0.90 | 0.9963 | 0.902 | 0.170 | 0.287 | 0.583 | 0.853 | 457 |
| 0.85 | 0.9825 | 0.850 | 0.324 | 0.469 | 0.656 | 0.873 | 921 |
| 0.80 | 0.9563 | 0.800 | 0.439 | 0.567 | 0.708 | 0.883 | 1,326 |
| argmax | argmax | 0.500 | 0.790 | 0.613 | 0.812 | 0.826 | 3,821 |

### Test

| Precision target | Threshold | Precision | Recall | F1 | Balanced acc. | Accuracy | Predicted edible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.95 | 0.9991 | 0.925 | 0.071 | 0.132 | 0.535 | 0.838 | 186 |
| 0.90 | 0.9963 | 0.908 | 0.168 | 0.284 | 0.582 | 0.853 | 448 |
| 0.85 | 0.9825 | 0.827 | 0.321 | 0.462 | 0.653 | 0.870 | 938 |
| 0.80 | 0.9563 | 0.771 | 0.426 | 0.548 | 0.699 | 0.878 | 1,335 |
| argmax | argmax | 0.500 | 0.791 | 0.613 | 0.812 | 0.826 | 3,827 |

### Test: inedible photos called edible

| Precision target | Threshold | Deadly | Poisonous | Conditionally edible |
| --- | --- | --- | --- | --- |
| 0.95 | 0.9991 | 0 / 167 | 0 / 3,071 | 14 / 8,259 |
| 0.90 | 0.9963 | 0 / 167 | 3 / 3,071 | 38 / 8,259 |
| 0.85 | 0.9825 | 0 / 167 | 15 / 3,071 | 147 / 8,259 |
| 0.80 | 0.9563 | 0 / 167 | 25 / 3,071 | 281 / 8,259 |
| argmax | argmax | 12 / 167 | 281 / 3,071 | 1,621 / 8,259 |
