# Multi-sign results

| Test set | Detector | Photos | Signs | AP@0.5 | Precision | Recall | False boxes / photo | Per-sign acc. | Whole photo correct |
|---|---|---|---|---|---|---|---|---|---|
| synthetic | yolo | 300 | 785 | 0.992 | 0.990 | 0.992 | 0.03 | 0.761 | 0.530 |
| real | yolo | 78 | 98 | 0.614 | 0.649 | 0.643 | 0.44 | 0.606 | 0.597 |

## synthetic · yolo: by sign size and crowd size

| Group | Detection recall | Per-sign accuracy |
|---|---|---|
| 1 sign | 1.000 | 0.794 |
| 2 signs | 1.000 | 0.832 |
| 3 signs | 0.989 | 0.689 |
| 4-5 signs | 0.988 | 0.752 |
| all | 0.992 | 0.761 |
| large(>=96px) | 1.000 | 0.816 |
| medium | 0.991 | 0.797 |
| small(<32px) | 0.989 | 0.623 |

## real · yolo: by sign size and crowd size

| Group | Detection recall | Per-sign accuracy |
|---|---|---|
| 1 sign | 0.714 | 0.694 |
| 2 signs | 0.450 | 0.368 |
| 3 signs | 0.600 | 0.538 |
| all | 0.643 | 0.606 |
| large(>=96px) | 1.000 | 1.000 |
| medium | 0.944 | 0.944 |
| small(<32px) | 0.421 | 0.340 |
