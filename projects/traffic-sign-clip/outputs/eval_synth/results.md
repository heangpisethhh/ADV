# Results on split `test_synth`

| Method | N | Top-1 | Top-5 | Macro-F1 | Wrong answers caught by 0.5 threshold |
|---|---|---|---|---|---|
| zeroshot | 1410 | 0.454 | 0.761 | 0.414 | 0.87 |
| probe | 1410 | 0.701 | 0.935 | 0.675 | 0.77 |
| finetune | 1410 | 0.823 | 0.974 | 0.801 | 0.52 |

## Robustness (Top-1 by condition)

| Condition | zeroshot | probe | finetune |
|---|---|---|---|
| angle (n=976) | 0.430 | 0.691 | 0.829 |
| blur (n=426) | 0.411 | 0.664 | 0.831 |
| clean (n=118) | 0.610 | 0.763 | 0.797 |
| faded (n=501) | 0.429 | 0.707 | 0.814 |
| far (n=270) | 0.274 | 0.533 | 0.741 |
| night (n=219) | 0.452 | 0.694 | 0.804 |
| occluded (n=208) | 0.356 | 0.659 | 0.817 |
| rain (n=155) | 0.413 | 0.677 | 0.800 |

## Most confused pairs - zeroshot

| True sign | Predicted as | Count |
|---|---|---|
| workers_ahead | pedestrian_crossing_warning | 25 |
| no_right_turn | no_left_turn | 25 |
| no_parking_odd_days | no_stopping | 21 |
| no_parking_even_days | no_stopping | 19 |
| no_honking | no_left_turn | 19 |
| keep_right | keep_left | 19 |
| one_way | keep_left | 18 |
| no_parking | no_stopping | 18 |
| turn_left | keep_left | 17 |
| no_motorcycles | no_overtaking | 17 |

## Most confused pairs - probe

| True sign | Predicted as | Count |
|---|---|---|
| no_parking_odd_days | no_parking | 29 |
| no_parking_even_days | no_parking | 21 |
| stop | no_entry | 20 |
| no_left_turn | no_right_turn | 19 |
| turn_right | go_straight_or_right | 17 |
| workers_ahead | pedestrian_crossing_warning | 13 |
| one_way | turn_left | 13 |
| workers_ahead | school_ahead | 12 |
| keep_right | turn_right | 12 |
| curve_right | curve_left | 12 |

## Most confused pairs - finetune

| True sign | Predicted as | Count |
|---|---|---|
| pedestrian_crossing_warning | school_ahead | 28 |
| no_parking_odd_days | no_parking | 28 |
| turn_right | curve_right | 26 |
| one_way | turn_right | 26 |
| turn_left | curve_left | 24 |
| workers_ahead | school_ahead | 21 |
| no_parking_even_days | no_parking | 10 |
| no_overtaking | no_trucks | 9 |
| workers_ahead | pedestrian_crossing_warning | 7 |
| keep_right | turn_right | 7 |
