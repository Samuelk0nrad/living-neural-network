# Transfer pilot measurements

Each of 3 initializations used 4,096 episodes per pretraining condition.
Each row averages trial measurements. Compare rewards within a single scenario.
The first five seconds are the primary test. Higher rewards and lower errors are better.
See the [protocol](protocol.md), [paired trials](pilot.json) and [interpretation](README.md).

## Jointed arm

24 paired trials. Rewards range from −1 to +1. Crashes are per trial.

| Condition | First 5 s | All 20 s | Last 10 s | Crashes |
|---|---:|---:|---:|---:|
| Neutral commands | -0.739 | -0.803 | -0.853 | 0.00 |
| Random commands | -0.849 | -0.779 | -0.742 | 0.00 |
| Scratch | -0.256 | -0.198 | -0.228 | 0.00 |
| Varied, frozen | +0.094 | +0.123 | +0.103 | 0.00 |
| Varied, learning | +0.188 | +0.190 | +0.152 | 0.00 |
| Fixed, frozen | +0.103 | +0.119 | +0.131 | 0.00 |
| Fixed, learning | +0.164 | +0.162 | +0.114 | 0.00 |

Early reward differences subtract the named comparison from varied pretraining with learning.
The last column keeps training initializations separate, in seed order.

| Comparison | Wins | Ties | Losses | Mean difference | By initialization |
|---|---:|---:|---:|---:|---|
| Scratch | 24 | 0 | 0 | +0.443 | +0.374, +0.432, +0.524 |
| Varied, frozen | 20 | 0 | 4 | +0.093 | +0.046, +0.086, +0.148 |
| Fixed, learning | 11 | 0 | 13 | +0.024 | -0.008, -0.011, +0.091 |
| Neutral commands | 24 | 0 | 0 | +0.926 | +0.968, +0.734, +1.077 |

Prediction and motor-effect errors use the common action replay. Hits count trials
with a two-second block beating a zero motor-effect forecast. Time is the median
end of the first such block among hits. Source errors bracket separate control trials.
Each trial pools both channels and time into one RMSE in sensor units.

| Condition | Prediction | Motor effect | Hits | Time | Source before | Source after |
|---|---:|---:|---:|---:|---:|---:|
| No change | 0.0895 | 0.0829 | — | — | — | — |
| Scratch | 0.0830 | 0.0638 | 24 | 2 s | 0.0735 | 0.0776 |
| Varied, frozen | 0.0833 | 0.0523 | 24 | 2 s | 0.0299 | 0.0299 |
| Varied, learning | 0.0821 | 0.0596 | 24 | 2 s | 0.0299 | 0.0522 |
| Fixed, frozen | 0.0835 | 0.0531 | 24 | 2 s | 0.0304 | 0.0304 |
| Fixed, learning | 0.0814 | 0.0582 | 24 | 2 s | 0.0304 | 0.0530 |

## Arm with 100 ms delay

24 paired trials. Rewards range from −1 to +1. Crashes are per trial.

| Condition | First 5 s | All 20 s | Last 10 s | Crashes |
|---|---:|---:|---:|---:|
| Neutral commands | -0.739 | -0.803 | -0.853 | 0.00 |
| Random commands | -0.846 | -0.777 | -0.741 | 0.00 |
| Scratch | -0.767 | -0.781 | -0.752 | 0.00 |
| Varied, frozen | -0.570 | -0.518 | -0.512 | 0.00 |
| Varied, learning | -0.693 | -0.742 | -0.744 | 0.00 |
| Fixed, frozen | -0.468 | -0.384 | -0.335 | 0.00 |
| Fixed, learning | -0.645 | -0.669 | -0.686 | 0.00 |

Early reward differences subtract the named comparison from varied pretraining with learning.
The last column keeps training initializations separate, in seed order.

| Comparison | Wins | Ties | Losses | Mean difference | By initialization |
|---|---:|---:|---:|---:|---|
| Scratch | 16 | 0 | 8 | +0.074 | +0.194, -0.044, +0.071 |
| Varied, frozen | 6 | 0 | 18 | -0.123 | -0.120, -0.190, -0.058 |
| Fixed, learning | 11 | 0 | 13 | -0.048 | -0.000, -0.172, +0.028 |
| Neutral commands | 16 | 0 | 8 | +0.046 | +0.039, -0.175, +0.273 |

Prediction and motor-effect errors use the common action replay. Hits count trials
with a two-second block beating a zero motor-effect forecast. Time is the median
end of the first such block among hits. Source errors bracket separate control trials.
Each trial pools both channels and time into one RMSE in sensor units.

| Condition | Prediction | Motor effect | Hits | Time | Source before | Source after |
|---|---:|---:|---:|---:|---:|---:|
| No change | 0.0892 | 0.0000 | — | — | — | — |
| Scratch | 0.0876 | 0.0382 | 0 | — | 0.0735 | 0.0756 |
| Varied, frozen | 0.0919 | 0.0436 | 0 | — | 0.0299 | 0.0299 |
| Varied, learning | 0.0905 | 0.0642 | 0 | — | 0.0299 | 0.0640 |
| Fixed, frozen | 0.0917 | 0.0428 | 0 | — | 0.0304 | 0.0304 |
| Fixed, learning | 0.0900 | 0.0626 | 0 | — | 0.0304 | 0.0648 |

## Raw two-rotor drone

24 paired trials. Rewards range from −1 to +1. Crashes are per trial.

| Condition | First 5 s | All 20 s | Last 10 s | Crashes |
|---|---:|---:|---:|---:|
| Neutral commands | -0.819 | -0.813 | -0.810 | 9.00 |
| Random commands | -0.862 | -0.856 | -0.849 | 12.75 |
| Scratch | -0.869 | -0.879 | -0.878 | 14.12 |
| Varied, frozen | -0.867 | -0.864 | -0.857 | 13.50 |
| Varied, learning | -0.863 | -0.871 | -0.868 | 13.67 |
| Fixed, frozen | -0.879 | -0.874 | -0.859 | 13.71 |
| Fixed, learning | -0.876 | -0.875 | -0.868 | 13.88 |

Early reward differences subtract the named comparison from varied pretraining with learning.
The last column keeps training initializations separate, in seed order.

| Comparison | Wins | Ties | Losses | Mean difference | By initialization |
|---|---:|---:|---:|---:|---|
| Scratch | 13 | 0 | 11 | +0.005 | +0.040, -0.012, -0.013 |
| Varied, frozen | 16 | 0 | 8 | +0.003 | +0.009, +0.005, -0.004 |
| Fixed, learning | 13 | 0 | 11 | +0.012 | +0.038, +0.004, -0.005 |
| Neutral commands | 3 | 0 | 21 | -0.045 | -0.072, -0.046, -0.016 |

Prediction and motor-effect errors use the common action replay. Hits count trials
with a two-second block beating a zero motor-effect forecast. Time is the median
end of the first such block among hits. Source errors bracket separate control trials.
Each trial pools both channels and time into one RMSE in sensor units.

| Condition | Prediction | Motor effect | Hits | Time | Source before | Source after |
|---|---:|---:|---:|---:|---:|---:|
| No change | 0.0968 | 0.0086 | — | — | — | — |
| Scratch | 0.1018 | 0.0425 | 0 | — | 0.0735 | 0.0782 |
| Varied, frozen | 0.1091 | 0.0407 | 0 | — | 0.0299 | 0.0299 |
| Varied, learning | 0.1075 | 0.0712 | 0 | — | 0.0299 | 0.0599 |
| Fixed, frozen | 0.1091 | 0.0377 | 0 | — | 0.0304 | 0.0304 |
| Fixed, learning | 0.1067 | 0.0668 | 0 | — | 0.0304 | 0.0624 |
