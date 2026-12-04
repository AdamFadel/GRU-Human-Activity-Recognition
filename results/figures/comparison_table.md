| Model | Dataset | Runs | Accuracy (mean ± std) | Balanced acc. | Macro F1 | Weighted F1 | Cohen kappa | MCC |
|---|---|---|---|---|---|---|---|---|
| GRU (paper) | WISDM | - | 0.9708 | not reported | not reported | not reported | not reported | not reported |
| MLP baseline (mean of seeds) | MotionSense | 3 | 0.9443 ± 0.0087 | 0.9167 | 0.9150 | 0.9444 | 0.9272 | 0.9273 |
| Original GRU (mean of seeds) | MotionSense | 3 | 0.9716 ± 0.0084 | 0.9499 | 0.9463 | 0.9719 | 0.9630 | 0.9631 |
| Improved GRU (mean of seeds) | MotionSense | 3 | 0.9760 ± 0.0042 | 0.9544 | 0.9538 | 0.9761 | 0.9687 | 0.9688 |

Differences (mean over seeds, positive = first model is better):

| Comparison | Accuracy diff | Macro F1 diff |
|---|---|---|
| Original GRU - MLP baseline | +0.0274 | +0.0312 |
| Improved GRU - MLP baseline | +0.0318 | +0.0387 |
| Improved GRU - Original GRU | +0.0044 | +0.0075 |
