# Why does the rover turn?

[Protocol](rover-history-design.md) · [Overview](README.md)

The earlier four schedules retain their original CPU files. The long and restart schedules use [GPU training](device-design.md). Cross-device comparisons describe the measured files.

Each controller drives for 20 seconds from the same 96 starts with both 0 and 40 ms motor delay. Only autonomous visits earn reward. Turns sum the absolute heading change every 20 ms, divided by 2π. A curved path and a spin in place can both add turns.

Saturation is the fraction of issued motor components above 0.95 in absolute value. Power is the mean squared command. Both include the last pending command at 40 ms delay.

| Controller | Reward | Saturation | Power | Turns | Saturation on parent history | Mean absolute command difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing (parent) | 0.61200 | 0.12901 | 0.32633 | 3.59767 | 0.12901 | 0.00000 |
| Familiar | 0.60314 | 0.14295 | 0.34603 | 3.83175 | 0.23096 | 0.49151 |
| Lag | 0.14224 | 0.39036 | 0.58334 | 8.77057 | 0.31391 | 0.63826 |
| Focus | -0.64694 | 0.83533 | 0.91400 | 14.87083 | 0.51214 | 0.80455 |
| Extended | 0.09290 | 0.47882 | 0.66735 | 9.87077 | 0.31532 | 0.63126 |
| Preserve | 0.18801 | 0.35965 | 0.58005 | 8.62993 | 0.23941 | 0.57499 |
| Varied | 0.21740 | 0.38138 | 0.58891 | 8.54840 | 0.24316 | 0.56835 |
| Ramped | 0.23557 | 0.34659 | 0.55490 | 8.12077 | 0.28399 | 0.62797 |
| Matched sum | 0.15447 | 0.37389 | 0.58042 | 8.70785 | 0.29214 | 0.62624 |

## Motor delay

| Controller | Delay, ms | Reward | Saturation | Power | Turns | Saturation on parent history | Mean absolute command difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing (parent) | 0 | 0.63307 | 0.12273 | 0.31412 | 4.01638 | 0.12273 | 0.00000 |
| Long Changing (parent) | 40 | 0.59092 | 0.13528 | 0.33853 | 3.17896 | 0.13528 | 0.00000 |
| Familiar | 0 | 0.61197 | 0.13814 | 0.33759 | 4.43325 | 0.23732 | 0.51139 |
| Familiar | 40 | 0.59432 | 0.14776 | 0.35446 | 3.23024 | 0.22460 | 0.47163 |
| Lag | 0 | 0.07780 | 0.43036 | 0.61718 | 9.71118 | 0.31697 | 0.64526 |
| Lag | 40 | 0.20667 | 0.35036 | 0.54949 | 7.82995 | 0.31084 | 0.63126 |
| Focus | 0 | -0.66812 | 0.82476 | 0.90576 | 14.73553 | 0.49616 | 0.80153 |
| Focus | 40 | -0.62576 | 0.84590 | 0.92223 | 15.00612 | 0.52812 | 0.80757 |
| Extended | 0 | 0.05268 | 0.52381 | 0.69491 | 10.77020 | 0.32631 | 0.65047 |
| Extended | 40 | 0.13312 | 0.43382 | 0.63978 | 8.97134 | 0.30432 | 0.61206 |
| Preserve | 0 | 0.15446 | 0.38846 | 0.60449 | 9.46193 | 0.23845 | 0.58312 |
| Preserve | 40 | 0.22155 | 0.33083 | 0.55562 | 7.79793 | 0.24036 | 0.56687 |
| Varied | 0 | 0.13911 | 0.43819 | 0.63863 | 9.89610 | 0.26080 | 0.59488 |
| Varied | 40 | 0.29569 | 0.32457 | 0.53919 | 7.20070 | 0.22552 | 0.54182 |
| Ramped | 0 | 0.13204 | 0.41459 | 0.60925 | 9.60048 | 0.28455 | 0.63680 |
| Ramped | 40 | 0.33910 | 0.27859 | 0.50056 | 6.64107 | 0.28344 | 0.61913 |
| Matched sum | 0 | 0.03165 | 0.44324 | 0.63815 | 10.06744 | 0.29006 | 0.63373 |
| Matched sum | 40 | 0.27729 | 0.30454 | 0.52269 | 7.34826 | 0.29421 | 0.61875 |

## What changes on identical inputs?

For each decision we replay the parent's observations, raw feedback, previous issued command, noise and timing. The candidate builds its own recurrent state. The final column above measures its absolute difference from the parent on the same history, averaged over all commands and motors.

Each difference below pairs starts and delays within a fit. The 95% intervals resample the 12 fits. These exploratory comparisons reuse the original coverage starts.

| Controller − parent | Reward | Turns | Power | Saturation, autonomous | Saturation, same inputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | -0.00885 [-0.04095, 0.02266] | 0.23408 [-0.08357, 0.54992] | 0.01970 [-0.00760, 0.04672] | 0.01394 [-0.00769, 0.03613] | 0.10196 [0.08246, 0.12657] |
| Lag | -0.46976 [-0.57876, -0.36315] | 5.17290 [4.39828, 5.97835] | 0.25701 [0.19964, 0.31933] | 0.26136 [0.19741, 0.33298] | 0.18490 [0.15125, 0.22079] |
| Focus | -1.25894 [-1.30982, -1.20819] | 11.27316 [10.54358, 11.92920] | 0.58767 [0.56219, 0.61343] | 0.70632 [0.66860, 0.74444] | 0.38314 [0.34181, 0.42522] |
| Extended | -0.51910 [-0.60678, -0.43425] | 6.27310 [5.33068, 7.14138] | 0.34102 [0.30648, 0.37449] | 0.34981 [0.29623, 0.39748] | 0.18631 [0.15645, 0.21457] |
| Preserve | -0.42399 [-0.49890, -0.34427] | 5.03226 [4.10818, 5.91041] | 0.25373 [0.20458, 0.29903] | 0.23064 [0.16742, 0.29139] | 0.11040 [0.08672, 0.13384] |
| Varied | -0.39460 [-0.46570, -0.32863] | 4.95073 [4.40785, 5.49800] | 0.26258 [0.22928, 0.29197] | 0.25238 [0.21309, 0.29102] | 0.11416 [0.08729, 0.14228] |
| Ramped | -0.37643 [-0.45097, -0.29569] | 4.52310 [3.50519, 5.44165] | 0.22858 [0.17591, 0.27865] | 0.21759 [0.16336, 0.26960] | 0.15499 [0.12738, 0.18034] |
| Matched sum | -0.45753 [-0.53058, -0.38270] | 5.11018 [4.41728, 5.82713] | 0.25409 [0.21840, 0.28946] | 0.24489 [0.19927, 0.29542] | 0.16313 [0.13919, 0.18769] |

## How much does the trajectory change saturation?

The history difference subtracts each controller's saturation on the parent history from its autonomous saturation. Together with the same-input difference above it adds to the total saturation change. This split depends on the reference path. It cannot establish that saturation causes turning or lower reward.

| Controller | History difference [95% interval] | Fits above zero | Reward at 0 ms | Reward at 40 ms |
| --- | ---: | ---: | ---: | ---: |
| Familiar | -0.08802 [-0.11965, -0.05481] | 2/12 | 0.61197 | 0.59432 |
| Lag | 0.07646 [0.01694, 0.14059] | 9/12 | 0.07780 | 0.20667 |
| Focus | 0.32319 [0.27384, 0.37111] | 12/12 | -0.66812 | -0.62576 |
| Extended | 0.16350 [0.12051, 0.20234] | 11/12 | 0.05268 | 0.13312 |
| Preserve | 0.12024 [0.06639, 0.17061] | 10/12 | 0.15446 | 0.22155 |
| Varied | 0.13822 [0.10429, 0.17718] | 12/12 | 0.13911 | 0.29569 |
| Ramped | 0.06260 [0.02245, 0.10823] | 10/12 | 0.13204 | 0.33910 |
| Matched sum | 0.08176 [0.03233, 0.13352] | 8/12 | 0.03165 | 0.27729 |
