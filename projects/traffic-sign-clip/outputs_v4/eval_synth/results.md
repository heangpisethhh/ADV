# Results on split `test_synth`

| Method | N | Top-1 | Top-5 | Macro-F1 | Wrong answers caught by 0.5 threshold |
|---|---|---|---|---|---|
| zeroshot | 1440 | 0.415 | 0.749 | 0.390 | 0.86 |
| probe | 1440 | 0.707 | 0.934 | 0.682 | 0.79 |
| finetune | 1440 | 0.839 | 0.978 | 0.816 | 0.63 |

## Robustness (Top-1 by condition)

| Condition | zeroshot | probe | finetune |
|---|---|---|---|
| angle (n=996) | 0.390 | 0.695 | 0.839 |
| blur (n=435) | 0.379 | 0.671 | 0.855 |
| clean (n=122) | 0.574 | 0.770 | 0.836 |
| faded (n=510) | 0.396 | 0.710 | 0.835 |
| far (n=276) | 0.243 | 0.533 | 0.775 |
| night (n=223) | 0.408 | 0.704 | 0.834 |
| occluded (n=213) | 0.319 | 0.662 | 0.836 |
| rain (n=159) | 0.377 | 0.686 | 0.805 |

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
| no_parking_even_days | no_parking | 21 |
| stop | no_entry | 20 |
| no_left_turn | no_right_turn | 19 |
| turn_right | go_straight_or_right | 17 |
| workers_ahead | pedestrian_crossing_warning | 13 |
| keep_right | turn_right | 13 |
| workers_ahead | school_ahead | 12 |
| one_way | turn_left | 12 |
| curve_right | curve_left | 11 |

## Most confused pairs - finetune

| True sign | Predicted as | Count |
|---|---|---|
| one_way | turn_right | 26 |
| turn_right | curve_right | 24 |
| no_parking_odd_days | no_parking | 24 |
| turn_left | curve_left | 23 |
| workers_ahead | school_ahead | 20 |
| pedestrian_crossing_warning | school_ahead | 17 |
| no_parking_even_days | no_parking | 13 |
| no_parking_even_days | give_way_oncoming | 10 |
| workers_ahead | pedestrian_crossing_warning | 9 |
| no_overtaking | no_trucks | 6 |
