# Results on split `test_mly`

| Method | N | Top-1 | Top-5 | Macro-F1 | Wrong answers caught by 0.5 threshold |
|---|---|---|---|---|---|
| zeroshot | 49 | 0.449 | 0.714 | 0.121 | 0.78 |
| probe | 49 | 0.837 | 0.980 | 0.212 | 0.50 |
| finetune | 49 | 0.980 | 1.000 | 0.252 | 1.00 |

## Robustness (Top-1 by condition)

| Condition | zeroshot | probe | finetune |
|---|---|---|---|
| clean (n=49) | 0.449 | 0.837 | 0.980 |

## Most confused pairs - zeroshot

| True sign | Predicted as | Count |
|---|---|---|
| keep_right | keep_left | 8 |
| side_road_right | t_junction | 4 |
| side_road_right | crossroad | 4 |
| keep_right | turn_left | 2 |
| traffic_lights_ahead | no_overtaking | 1 |
| no_parking | no_stopping | 1 |
| no_parking | no_overtaking | 1 |
| no_parking | no_entry | 1 |
| no_entry | no_stopping | 1 |
| keep_right | no_trucks | 1 |

## Most confused pairs - probe

| True sign | Predicted as | Count |
|---|---|---|
| side_road_right | crossroad | 6 |
| t_junction | crossroad | 1 |
| keep_right | turn_right | 1 |

## Most confused pairs - finetune

| True sign | Predicted as | Count |
|---|---|---|
| side_road_right | crossroad | 1 |
