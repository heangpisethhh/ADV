# Results on split `test_mly`

| Method | N | Top-1 | Top-5 | Macro-F1 | Wrong answers caught by 0.5 threshold |
|---|---|---|---|---|---|
| zeroshot | 107 | 0.327 | 0.523 | 0.106 | 0.81 |
| probe | 107 | 0.748 | 0.991 | 0.158 | 0.19 |
| finetune | 107 | 0.963 | 1.000 | 0.260 | 0.00 |

## Robustness (Top-1 by condition)

| Condition | zeroshot | probe | finetune |
|---|---|---|---|
| clean (n=107) | 0.327 | 0.748 | 0.963 |

## Most confused pairs - zeroshot

| True sign | Predicted as | Count |
|---|---|---|
| keep_right | keep_left | 8 |
| not_a_sign | no_overtaking | 6 |
| side_road_right | t_junction | 4 |
| side_road_right | crossroad | 4 |
| not_a_sign | no_honking | 4 |
| not_a_sign | traffic_lights_ahead | 3 |
| not_a_sign | parking_lot | 3 |
| not_a_sign | other_danger | 3 |
| not_a_sign | keep_left | 3 |
| not_a_sign | stop | 2 |

## Most confused pairs - probe

| True sign | Predicted as | Count |
|---|---|---|
| keep_right | not_a_sign | 7 |
| side_road_right | not_a_sign | 6 |
| stop | not_a_sign | 2 |
| not_a_sign | keep_right | 2 |
| traffic_lights_ahead | not_a_sign | 1 |
| t_junction | not_a_sign | 1 |
| pedestrian_crossing_warning | not_a_sign | 1 |
| not_a_sign | stop | 1 |
| not_a_sign | no_u_turn | 1 |
| no_parking | not_a_sign | 1 |

## Most confused pairs - finetune

| True sign | Predicted as | Count |
|---|---|---|
| not_a_sign | stop | 1 |
| not_a_sign | pedestrian_crossing_warning | 1 |
| not_a_sign | no_u_turn | 1 |
| not_a_sign | no_honking | 1 |
