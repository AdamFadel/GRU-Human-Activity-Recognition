| Model | Dataset | Runs | Test loss | Accuracy | Balanced accuracy | Macro precision | Macro sensitivity | Macro F1 | Weighted precision | Weighted sensitivity | Weighted F1 | Macro specificity | Macro ROC-AUC | Micro ROC-AUC | Weighted ROC-AUC | Macro AP | Micro AP | Weighted AP | Cohen kappa | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRU (Published Paper) | WISDM | - | Not reported | 0.9708 | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported |
| MLP baseline | MotionSense | 3 | 0.2225 ± 0.0177 | 0.9443 ± 0.0087 | 0.9167 ± 0.0066 | 0.9145 ± 0.0138 | 0.9167 ± 0.0066 | 0.9150 ± 0.0097 | 0.9448 ± 0.0079 | 0.9443 ± 0.0087 | 0.9444 ± 0.0083 | 0.9883 ± 0.0018 | 0.9943 ± 0.0015 | 0.9961 ± 0.0009 | 0.9945 ± 0.0019 | 0.9526 ± 0.0095 | 0.9835 ± 0.0045 | 0.9767 ± 0.0062 | 0.9272 ± 0.0114 | 0.9273 ± 0.0114 |
| Original GRU | MotionSense | 3 | 0.1335 ± 0.0210 | 0.9716 ± 0.0084 | 0.9499 ± 0.0099 | 0.9454 ± 0.0181 | 0.9499 ± 0.0099 | 0.9463 ± 0.0138 | 0.9733 ± 0.0078 | 0.9716 ± 0.0084 | 0.9719 ± 0.0082 | 0.9944 ± 0.0017 | 0.9972 ± 0.0013 | 0.9987 ± 0.0005 | 0.9988 ± 0.0005 | 0.9809 ± 0.0066 | 0.9952 ± 0.0017 | 0.9934 ± 0.0022 | 0.9630 ± 0.0109 | 0.9631 ± 0.0109 |
| Improved GRU | MotionSense | 3 | 0.1269 ± 0.0218 | 0.9760 ± 0.0042 | 0.9544 ± 0.0080 | 0.9549 ± 0.0025 | 0.9544 ± 0.0080 | 0.9538 ± 0.0050 | 0.9766 ± 0.0038 | 0.9760 ± 0.0042 | 0.9761 ± 0.0043 | 0.9952 ± 0.0009 | 0.9982 ± 0.0001 | 0.9991 ± 0.0002 | 0.9991 ± 0.0000 | 0.9833 ± 0.0002 | 0.9962 ± 0.0007 | 0.9940 ± 0.0001 | 0.9687 ± 0.0055 | 0.9688 ± 0.0055 |

## Differences (mean over seeds)

| Comparison | Accuracy diff | Macro F1 diff | Macro ROC-AUC diff | Macro AP diff |
|---|---:|---:|---:|---:|
| Original GRU - MLP baseline | +0.0274 | +0.0312 | +0.0028 | +0.0283 |
| Improved GRU - MLP baseline | +0.0318 | +0.0387 | +0.0039 | +0.0306 |
| Improved GRU - Original GRU | +0.0044 | +0.0075 | +0.0010 | +0.0024 |
