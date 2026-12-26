# Multi-sign results

| Test set | Detector | Photos | Signs | AP@0.5 | Precision | Recall | False boxes / photo | Per-sign acc. | Whole photo correct |
|---|---|---|---|---|---|---|---|---|---|
| synthetic | yolo | 300 | 785 | 0.992 | 0.992 | 0.992 | 0.02 | 0.761 | 0.530 |
| real | yolo | 78 | 98 | 0.614 | 0.800 | 0.571 | 0.18 | 0.574 | 0.558 |
| synthetic | owlv2 | 300 | 785 | 0.837 | 0.970 | 0.652 | 0.05 | 0.527 | 0.283 |
| real | owlv2 | 78 | 98 | 0.553 | 0.279 | 0.765 | 2.49 | 0.713 | 0.701 |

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
| 1 sign | 0.651 | 0.645 |
| 2 signs | 0.400 | 0.368 |
| 3 signs | 0.467 | 0.538 |
| all | 0.571 | 0.574 |
| large(>=96px) | 1.000 | 1.000 |
| medium | 0.917 | 0.917 |
| small(<32px) | 0.316 | 0.302 |

## synthetic · owlv2: by sign size and crowd size

| Group | Detection recall | Per-sign accuracy |
|---|---|---|
| 1 sign | 0.444 | 0.381 |
| 2 signs | 0.612 | 0.541 |
| 3 signs | 0.617 | 0.486 |
| 4-5 signs | 0.732 | 0.569 |
| all | 0.652 | 0.527 |
| large(>=96px) | 0.902 | 0.718 |
| medium | 0.727 | 0.597 |
| small(<32px) | 0.251 | 0.191 |

## real · owlv2: by sign size and crowd size

| Group | Detection recall | Per-sign accuracy |
|---|---|---|
| 1 sign | 0.857 | 0.790 |
| 2 signs | 0.550 | 0.474 |
| 3 signs | 0.667 | 0.692 |
| all | 0.765 | 0.713 |
| large(>=96px) | 1.000 | 1.000 |
| medium | 0.944 | 0.944 |
| small(<32px) | 0.632 | 0.528 |
