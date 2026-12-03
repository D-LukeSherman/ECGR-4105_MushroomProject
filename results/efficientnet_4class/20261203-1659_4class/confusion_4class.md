## 4-class confusion matrices (argmax), counts and row percentages

### Validation

| Actual \ Predicted | edible | conditionally_edible | poisonous | deadly |
| --- | --- | --- | --- | --- |
| edible | 1,911 (79.0%) | 253 (10.5%) | 119 (4.9%) | 135 (5.6%) |
| conditionally_edible | 1,611 (19.5%) | 6,186 (74.9%) | 433 (5.2%) | 29 (0.4%) |
| poisonous | 292 (9.5%) | 257 (8.4%) | 2,194 (71.4%) | 328 (10.7%) |
| deadly | 7 (4.2%) | 0 (0.0%) | 12 (7.2%) | 147 (88.6%) |

### Test

| Actual \ Predicted | edible | conditionally_edible | poisonous | deadly |
| --- | --- | --- | --- | --- |
| edible | 1,913 (79.1%) | 255 (10.5%) | 118 (4.9%) | 132 (5.5%) |
| conditionally_edible | 1,621 (19.6%) | 6,147 (74.4%) | 475 (5.8%) | 16 (0.2%) |
| poisonous | 281 (9.2%) | 232 (7.6%) | 2,241 (73.0%) | 317 (10.3%) |
| deadly | 12 (7.2%) | 1 (0.6%) | 16 (9.6%) | 138 (82.6%) |
