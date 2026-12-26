# Multi-sign results

| Test set | Detector | Photos | Signs | AP@0.5 | Precision | Recall | False boxes / photo | Per-sign acc. | Whole photo correct |
|---|---|---|---|---|---|---|---|---|---|
| real | yolo | 78 | 98 | 0.607 | 0.917 | 0.561 | 0.06 | 0.564 | 0.558 |

## real · yolo: by sign size and crowd size

| Group | Detection recall | Per-sign accuracy |
|---|---|---|
| 1 sign | 0.635 | 0.645 |
| 2 signs | 0.400 | 0.316 |
| 3 signs | 0.467 | 0.538 |
| all | 0.561 | 0.564 |
| large(>=96px) | 1.000 | 1.000 |
| medium | 0.917 | 0.917 |
| small(<32px) | 0.298 | 0.283 |
