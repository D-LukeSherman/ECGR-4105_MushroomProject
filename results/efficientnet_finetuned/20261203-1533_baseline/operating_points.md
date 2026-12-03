## Operating points

Thresholds chosen on validation only: highest recall with precision at or above the target and at least 50 photos predicted edible. Full-precision thresholds are in operating_points.csv.

### Validation

| Precision target | Threshold | Precision | Recall | F1 | Balanced acc. | Accuracy | Predicted edible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.95 | 0.9999 | 0.952 | 0.073 | 0.136 | 0.536 | 0.838 | 186 |
| 0.90 | 0.9996 | 0.902 | 0.160 | 0.271 | 0.578 | 0.851 | 428 |
| 0.85 | 0.9973 | 0.851 | 0.309 | 0.453 | 0.649 | 0.870 | 877 |
| 0.80 | 0.9901 | 0.800 | 0.425 | 0.555 | 0.701 | 0.882 | 1,285 |
| none (0.5) | 0.5000 | 0.461 | 0.847 | 0.597 | 0.819 | 0.801 | 4,441 |

### Test

| Precision target | Threshold | Precision | Recall | F1 | Balanced acc. | Accuracy | Predicted edible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.95 | 0.9999 | 0.944 | 0.069 | 0.129 | 0.534 | 0.838 | 177 |
| 0.90 | 0.9996 | 0.904 | 0.148 | 0.254 | 0.572 | 0.849 | 396 |
| 0.85 | 0.9973 | 0.860 | 0.299 | 0.444 | 0.645 | 0.870 | 842 |
| 0.80 | 0.9901 | 0.796 | 0.419 | 0.549 | 0.698 | 0.880 | 1,272 |
| none (0.5) | 0.5000 | 0.465 | 0.846 | 0.600 | 0.820 | 0.804 | 4,401 |

### Test: inedible photos called edible

| Precision target | Threshold | Deadly | Poisonous | Conditionally edible |
| --- | --- | --- | --- | --- |
| 0.95 | 0.9999 | 0 / 167 | 0 / 3,071 | 10 / 8,259 |
| 0.90 | 0.9996 | 0 / 167 | 3 / 3,071 | 35 / 8,259 |
| 0.85 | 0.9973 | 0 / 167 | 12 / 3,071 | 106 / 8,259 |
| 0.80 | 0.9901 | 1 / 167 | 24 / 3,071 | 235 / 8,259 |
| none (0.5) | 0.5000 | 21 / 167 | 349 / 3,071 | 1,986 / 8,259 |
