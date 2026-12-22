# Can the model turn choices into better visits?

Every model drives from the same 96 starts on each body. It compares
5,000 proposed commands for 250 decisions over 20 simulated seconds.
Larger rewards are better. The first four columns average the main
seven bodies. The surprise delay begins at 10 seconds, and we score
the second half. Each failure column sums events from 96 ordinary
visits, including repeated events.

| Model | Ordinary | 40 ms | 60 ms | Surprise | Planar crashes | Cart falls | Quad crashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.07980 | -0.00541 | -0.11611 | -0.04061 | 1184 | 983 | 979 |
| Ridge | +0.07653 | +0.00142 | -0.11830 | -0.04943 | 1195 | 942 | 990 |
| Window | +0.06931 | -0.00473 | -0.12303 | -0.04464 | 1206 | 969 | 988 |
| Ridge + window | +0.05347 | -0.02933 | -0.14183 | -0.07157 | 1199 | 921 | 979 |
| Slope | -0.19471 | -0.31017 | -0.37185 | -0.32027 | 1283 | 1139 | 1024 |
| Ridge + slope | -0.22199 | -0.34347 | -0.39775 | -0.35045 | 1283 | 1136 | 1027 |
| Window + slope | -0.30810 | -0.40047 | -0.43952 | -0.40835 | 1289 | 1191 | 1026 |
| Matched | -0.30407 | -0.39070 | -0.43367 | -0.41139 | 1301 | 1170 | 999 |
| Local | +0.04920 | -0.03269 | -0.14120 | -0.05620 | 1186 | 941 | 999 |
| Cross | +0.05151 | -0.03119 | -0.14313 | -0.06233 | 1222 | 1067 | 996 |
| Matched + local | -0.09347 | -0.22051 | -0.28515 | -0.24205 | 1266 | 1134 | 948 |
| Matched + cross | -0.28303 | -0.39040 | -0.42141 | -0.36635 | 1289 | 1223 | 1019 |

## What rules out a recommendation?

An improvement needs positive mean reward changes and at least
ten winning fits out of twelve at both ordinary and 40 ms timing.
A loss on a protected measure in ten or more fits with a negative
mean vetoes a change. So does any increase in a category of
ordinary failures. Each row compares with Original. This test
does not choose a checkpoint for deployment.

| Model | Ordinary wins | 40 ms wins | Protected losses | More failures | Visit pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge | 5 | 7 | Crane, Ring, Ring feedback benefit, After reversal | Planar drone, Quad | No |
| Window | 3 | 7 | Arm, Ring, Ring feedback benefit, After reversal, Moving goal, Moving feedback benefit | Planar drone, Quad | No |
| Ridge + window | 3 | 4 | Polar arm, Tracker, Ring, Ring feedback benefit, After reversal, Moving goal, Moving feedback benefit | Planar drone | No |
| Slope | 0 | 0 | Polar arm, Planar drone, Cart, Tracker, Quad, Rover, Tray, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| Ridge + slope | 0 | 0 | Polar arm, Planar drone, Cart, Tracker, Rover, Tray, Moving goal, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| Window + slope | 0 | 0 | Polar arm, Arm, Planar drone, Cart, Tracker, Rover, Tray, Ring, Ring feedback benefit, After reversal, Moving goal, Moving feedback benefit, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| Matched | 0 | 0 | Polar arm, Planar drone, Cart, Tracker, Rover, Tray, Ring, Ring feedback benefit, After reversal, Moving goal, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| Local | 2 | 0 | Polar arm, Arm, Tracker, Rover, Motor reversal, last 10 s, Seven bodies with 60 ms delay, Tanks | Planar drone, Quad | No |
| Cross | 1 | 1 | Arm, Cart, Tracker, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s | Planar drone, Cart, Quad | No |
| Matched + local | 0 | 0 | Polar arm, Planar drone, Cart, Tracker, Rover, Tray, Moving goal, Moving feedback benefit, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart | No |
| Matched + cross | 0 | 0 | Polar arm, Planar drone, Cart, Tracker, Quad, Rover, Tray, Ring, After reversal, Moving goal, Motor reversal, first 2 s, Motor reversal, last 10 s, Seven bodies with 60 ms delay, New 60 ms delay, final 10 s, Tanks, Tanks after | Planar drone, Cart, Quad | No |

## Paired differences

Subtract the reference on the same fit and start. Each interval
uses 20,000 paired resamples of twelve training seeds. Wins count
training seeds with higher reward. The first three rows average
over the four paired settings of the other two switches.

| Change | Ordinary [95% interval] | Wins | 40 ms [95% interval] | Wins |
| --- | ---: | ---: | ---: | ---: |
| Ridge on average | -0.01059 [-0.03306, +0.01266] | 6 | -0.01032 [-0.02770, +0.00920] | 3 |
| Window on average | -0.05725 [-0.08403, -0.02400] | 1 | -0.04190 [-0.06384, -0.01592] | 1 |
| Slope on average | -0.32700 [-0.37442, -0.27972] | 0 | -0.35169 [-0.39666, -0.30705] | 0 |
| Ridge vs Original | -0.00327 [-0.01351, +0.00687] | 5 | +0.00684 [-0.00528, +0.01849] | 7 |
| Window vs Original | -0.01049 [-0.01845, -0.00184] | 3 | +0.00068 [-0.00893, +0.00961] | 7 |
| Ridge + window vs Original | -0.02633 [-0.06169, +0.00004] | 3 | -0.02392 [-0.06068, +0.00171] | 4 |
| Ridge + window vs Ridge | -0.02306 [-0.06409, +0.00550] | 4 | -0.03075 [-0.06689, -0.00644] | 3 |
| Ridge + window vs Window | -0.01584 [-0.05308, +0.01010] | 6 | -0.02460 [-0.06332, +0.00115] | 3 |
| Slope vs Original | -0.27451 [-0.33833, -0.21368] | 0 | -0.30475 [-0.36187, -0.24618] | 0 |
| Ridge + slope vs Original | -0.30179 [-0.35143, -0.25613] | 0 | -0.33806 [-0.38533, -0.29294] | 0 |
| Ridge + slope vs Ridge | -0.29852 [-0.34754, -0.25385] | 0 | -0.34490 [-0.39569, -0.29518] | 0 |
| Ridge + slope vs Slope | -0.02728 [-0.09255, +0.02066] | 3 | -0.03331 [-0.10268, +0.01617] | 4 |
| Window + slope vs Original | -0.38790 [-0.46877, -0.30953] | 0 | -0.39506 [-0.45953, -0.33274] | 0 |
| Window + slope vs Window | -0.37741 [-0.45637, -0.30010] | 0 | -0.39574 [-0.45950, -0.33394] | 0 |
| Window + slope vs Slope | -0.11339 [-0.20872, -0.03075] | 1 | -0.09030 [-0.17994, -0.01690] | 2 |
| Matched vs Original | -0.38387 [-0.45707, -0.31629] | 0 | -0.38529 [-0.43976, -0.33276] | 0 |
| Matched vs Ridge + window | -0.35754 [-0.43939, -0.27747] | 0 | -0.36137 [-0.43273, -0.28725] | 0 |
| Matched vs Ridge + slope | -0.08208 [-0.15702, -0.00397] | 2 | -0.04723 [-0.10406, +0.01269] | 2 |
| Matched vs Window + slope | +0.00403 [-0.08479, +0.08855] | 6 | +0.00977 [-0.04913, +0.06744] | 6 |
| Local vs Original | -0.03060 [-0.04535, -0.01431] | 2 | -0.02728 [-0.03878, -0.01684] | 0 |
| Cross vs Original | -0.02829 [-0.03567, -0.01944] | 1 | -0.02577 [-0.03521, -0.01684] | 1 |
| Cross vs Local | +0.00231 [-0.01334, +0.01823] | 5 | +0.00150 [-0.01248, +0.01465] | 6 |
| Matched + local vs Original | -0.17327 [-0.21005, -0.14533] | 0 | -0.21510 [-0.25947, -0.17625] | 0 |
| Matched + local vs Matched | +0.21060 [+0.12362, +0.29804] | 11 | +0.17019 [+0.08837, +0.24954] | 11 |
| Matched + local vs Local | -0.14267 [-0.18164, -0.11098] | 0 | -0.18782 [-0.23737, -0.14391] | 0 |
| Matched + cross vs Original | -0.36283 [-0.44951, -0.27782] | 0 | -0.38498 [-0.45554, -0.31229] | 0 |
| Matched + cross vs Matched + local | -0.18956 [-0.27711, -0.10428] | 1 | -0.16989 [-0.25193, -0.09118] | 1 |
| Matched + cross vs Matched | +0.02104 [-0.06847, +0.10557] | 7 | +0.00030 [-0.06403, +0.05914] | 7 |
| Matched + cross vs Cross | -0.33455 [-0.42293, -0.24652] | 0 | -0.35921 [-0.43087, -0.28418] | 0 |

[Results by body](transfer.md) · [All visits](data/visits.json) · [Identical decisions](decisions.md)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)
