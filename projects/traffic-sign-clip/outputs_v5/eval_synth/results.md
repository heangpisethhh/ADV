# Results on split `test_synth`

| Method | N | Top-1 | Top-5 | Macro-F1 | Wrong answers caught by 0.5 threshold |
|---|---|---|---|---|---|
| zeroshot | 1440 | 0.414 | 0.749 | 0.382 | 0.86 |
| probe | 1440 | 0.708 | 0.933 | 0.670 | 0.80 |
| finetune | 1440 | 0.838 | 0.981 | 0.800 | 0.56 |

## Robustness (Top-1 by condition)

| Condition | zeroshot | probe | finetune |
|---|---|---|---|
| clean (n=1440) | 0.414 | 0.708 | 0.838 |

## Most confused pairs - zeroshot

| True sign | Predicted as | Count |
|---|---|---|
| two_way_traffic | divided_road | 27 |
| no_right_turn | no_left_turn | 25 |
| workers_ahead | pedestrian_crossing_warning | 24 |
| road_narrows | divided_road | 24 |
| no_parking_odd_days | no_stopping | 21 |
| curve_left | divided_road | 21 |
| side_road_right | divided_road | 19 |
| no_parking_even_days | no_stopping | 19 |
| no_honking | no_left_turn | 19 |
| keep_right | keep_left | 19 |

## Most confused pairs - probe

| True sign | Predicted as | Count |
|---|---|---|
| no_parking_odd_days | no_parking | 29 |
| no_parking_even_days | no_parking | 22 |
| stop | no_entry | 19 |
| no_left_turn | no_right_turn | 19 |
| turn_right | go_straight_or_right | 15 |
| one_way | turn_left | 14 |
| workers_ahead | pedestrian_crossing_warning | 13 |
| workers_ahead | school_ahead | 12 |
| curve_right | curve_left | 12 |
| keep_right | turn_left | 11 |

## Most confused pairs - finetune

| True sign | Predicted as | Count |
|---|---|---|
| no_parking_odd_days | no_parking | 27 |
| one_way | turn_right | 26 |
| turn_right | curve_right | 23 |
| workers_ahead | school_ahead | 22 |
| turn_left | curve_left | 22 |
| pedestrian_crossing_warning | school_ahead | 22 |
| workers_ahead | pedestrian_crossing_warning | 7 |
| no_parking_even_days | no_parking | 6 |
| turn_left | go_straight_or_left | 5 |
| no_overtaking | no_trucks | 5 |
