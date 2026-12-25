# Would predicted consequences teach the same movement?

[Protocol and interpretation](actor-design.md) · [Loss comparison](interference.md) · [Overview](README.md)

Ordinary generated practice worlds, four layouts and twelve training blocks. Both teaching signals pass through the same command at the same time. Only one motor decision can change. Every physical measurement here is the mean over the four events beginning at that decision. These tiny probes never alter the installed models.

## Does the suggested update generalize to fresh practice worlds?

Reward changes are in millionths. A positive change favors a small step along the named direction compared with no change. Reassigned gives the predicted motor direction to the next life before computing the parameter update. The last two columns compare forecast and reassignment with paired intervals and counts over training blocks. The controller's earlier history and subsequent policy stay fixed in both tests.

| Training | Real | Forecast | Reassigned | Forecast − reassigned | Positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| First · Outcome | 5.269 [4.090, 6.374] | 3.535 [1.871, 5.294] | -0.604 [-2.185, 1.189] | 4.139 [2.580, 6.007] | 12/12 |
| First · Effect | 4.969 [3.398, 6.440] | 4.119 [2.686, 5.604] | -1.274 [-2.615, 0.223] | 5.393 [4.111, 6.736] | 12/12 |
| First · Sensitive | 5.609 [4.586, 6.660] | 3.370 [1.782, 4.940] | -0.883 [-2.820, 0.966] | 4.253 [3.066, 5.402] | 12/12 |
| First · Both | 5.633 [3.729, 7.676] | 3.648 [1.826, 5.523] | -1.594 [-3.235, 0.044] | 5.242 [3.565, 6.996] | 12/12 |
| First · Exchanged | 4.207 [2.925, 5.342] | 5.321 [3.967, 6.655] | 1.214 [-0.234, 2.646] | 4.107 [3.038, 5.314] | 12/12 |
| First · Amplified | 5.568 [3.959, 7.082] | 6.932 [5.616, 8.260] | 0.372 [-1.022, 1.832] | 6.560 [5.577, 7.463] | 12/12 |
| Combined · Steering | 4.375 [3.072, 5.649] | 6.665 [5.712, 7.641] | 1.846 [0.840, 2.808] | 4.819 [3.927, 5.778] | 12/12 |
| Combined · Together | 4.034 [2.502, 5.493] | 4.872 [3.932, 5.835] | -0.776 [-3.225, 1.389] | 5.648 [3.870, 7.606] | 12/12 |
| Combined · Reader | 6.092 [4.572, 7.845] | 6.316 [4.982, 7.534] | 1.914 [0.412, 3.549] | 4.401 [3.259, 5.484] | 12/12 |
| Combined · Paired | 4.911 [3.917, 5.996] | 5.342 [4.442, 6.264] | -0.084 [-1.728, 1.537] | 5.425 [4.323, 6.599] | 12/12 |
| Scaled · Long together | 7.076 [5.668, 8.427] | 5.905 [4.489, 7.318] | 0.919 [-0.378, 2.576] | 4.986 [3.838, 6.039] | 12/12 |
| Teaching · Learned | 7.238 [5.247, 9.547] | 5.860 [3.953, 8.244] | 0.485 [-1.221, 2.229] | 5.375 [3.206, 7.563] | 10/12 |
| Teaching · Equal | 5.027 [3.693, 6.570] | 5.590 [3.901, 7.576] | 0.136 [-1.869, 2.442] | 5.454 [3.668, 7.783] | 12/12 |
| Teaching · Mean | 6.399 [4.819, 8.082] | 5.072 [3.654, 6.658] | -0.321 [-1.853, 0.908] | 5.393 [4.015, 6.697] | 12/12 |
| Teaching · Shuffled | 6.304 [4.805, 7.879] | 4.226 [2.674, 6.071] | -1.700 [-4.177, 0.920] | 5.926 [4.328, 7.521] | 12/12 |

## How closely do the directions agree?

Command compares derivatives of reward with respect to the motor vector. Parameters compares the updates after passing those signals through the current decision. A cosine of one indicates the same direction. Lengths are relative to the simulator direction. Reassignment is a check on agreement due to shared biases. Undefined counts cover zero lengths across the 48 layout and run combinations and are excluded from ratios and cosines.

| Training | Space | Cosine | Relative length | Reassigned cosine | Reassigned length | Undefined forecast | Undefined reassigned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First · Outcome | Command | 0.0945 | 0.9771 | 0.0196 | 0.9771 | 0 | 0 |
| First · Outcome | Parameters | 0.2434 | 1.7758 | -0.0088 | 1.2895 | 0 | 0 |
| First · Effect | Command | 0.1167 | 0.7338 | 0.0083 | 0.7338 | 0 | 0 |
| First · Effect | Parameters | 0.2649 | 1.3609 | -0.0233 | 0.9804 | 0 | 0 |
| First · Sensitive | Command | 0.0930 | 0.9873 | 0.0164 | 0.9873 | 0 | 0 |
| First · Sensitive | Parameters | 0.2609 | 1.7133 | -0.0525 | 1.3448 | 0 | 0 |
| First · Both | Command | 0.1223 | 0.7338 | 0.0012 | 0.7338 | 0 | 0 |
| First · Both | Parameters | 0.2413 | 1.3892 | -0.0312 | 1.0405 | 0 | 0 |
| First · Exchanged | Command | 0.1279 | 0.7255 | 0.0028 | 0.7255 | 0 | 0 |
| First · Exchanged | Parameters | 0.2812 | 1.2667 | 0.0042 | 0.9126 | 0 | 0 |
| First · Amplified | Command | 0.2430 | 0.5050 | -0.0048 | 0.5050 | 0 | 0 |
| First · Amplified | Parameters | 0.4575 | 0.8572 | 0.0076 | 0.5623 | 0 | 0 |
| Combined · Steering | Command | 0.2433 | 0.4733 | 0.0036 | 0.4733 | 0 | 0 |
| Combined · Steering | Parameters | 0.4285 | 0.8426 | 0.0916 | 0.6215 | 0 | 0 |
| Combined · Together | Command | 0.2019 | 0.4450 | -0.0007 | 0.4450 | 0 | 0 |
| Combined · Together | Parameters | 0.3883 | 0.8601 | 0.0352 | 0.6078 | 0 | 0 |
| Combined · Reader | Command | 0.2183 | 1.5140 | 0.0074 | 1.5140 | 0 | 0 |
| Combined · Reader | Parameters | 0.5153 | 3.8660 | 0.1521 | 2.6968 | 0 | 0 |
| Combined · Paired | Command | 0.1863 | 1.1123 | 0.0041 | 1.1123 | 0 | 0 |
| Combined · Paired | Parameters | 0.4142 | 2.7591 | 0.1024 | 1.9878 | 0 | 0 |
| Scaled · Long together | Command | 0.2482 | 0.3713 | -0.0056 | 0.3713 | 0 | 0 |
| Scaled · Long together | Parameters | 0.3453 | 0.7130 | 0.0582 | 0.3529 | 0 | 0 |
| Teaching · Learned | Command | 0.1290 | 0.7977 | 0.0070 | 0.7977 | 0 | 0 |
| Teaching · Learned | Parameters | 0.3673 | 1.0200 | 0.0937 | 0.7572 | 0 | 0 |
| Teaching · Equal | Command | 0.1403 | 0.7799 | 0.0014 | 0.7799 | 0 | 0 |
| Teaching · Equal | Parameters | 0.3171 | 1.2726 | 0.0213 | 1.0337 | 0 | 0 |
| Teaching · Mean | Command | 0.1254 | 0.7880 | 0.0090 | 0.7880 | 0 | 0 |
| Teaching · Mean | Parameters | 0.3805 | 1.1413 | 0.1001 | 0.9353 | 0 | 0 |
| Teaching · Shuffled | Command | 0.1265 | 0.7810 | 0.0105 | 0.7810 | 0 | 0 |
| Teaching · Shuffled | Parameters | 0.2872 | 1.0971 | -0.0040 | 0.7871 | 0 | 0 |

## Does the derivative describe a small actual step?

The expected linear change on the original histories is the dot product of the true and proposed parameter gradients, divided by the proposed length and multiplied by 0.001. The symmetric measurement takes half the difference between the positive and negative steps. All values are again in millionths of reward.

| Training | Teacher | Linear | Source symmetric | Mean absolute difference | Source positive | Fresh symmetric |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First · Outcome | Real | 14.484 | 14.483 | 0.004 | 14.412 | 5.325 |
| First · Outcome | Forecast | 4.421 | 4.424 | 0.009 | 4.308 | 3.633 |
| First · Outcome | Reassigned | -0.360 | -0.359 | 0.009 | -0.500 | -0.480 |
| First · Effect | Real | 14.763 | 14.763 | 0.004 | 14.684 | 5.034 |
| First · Effect | Forecast | 5.008 | 5.012 | 0.007 | 4.915 | 4.207 |
| First · Effect | Reassigned | 0.113 | 0.113 | 0.012 | -0.007 | -1.169 |
| First · Sensitive | Real | 15.042 | 15.042 | 0.003 | 14.976 | 5.671 |
| First · Sensitive | Forecast | 4.231 | 4.231 | 0.006 | 4.120 | 3.467 |
| First · Sensitive | Reassigned | -1.408 | -1.409 | 0.007 | -1.545 | -0.756 |
| First · Both | Real | 16.007 | 16.020 | 0.014 | 16.012 | 5.712 |
| First · Both | Forecast | 4.638 | 4.641 | 0.007 | 4.558 | 3.746 |
| First · Both | Reassigned | -0.326 | -0.327 | 0.005 | -0.444 | -1.455 |
| First · Exchanged | Real | 15.031 | 15.031 | 0.004 | 14.961 | 4.302 |
| First · Exchanged | Forecast | 5.014 | 5.015 | 0.007 | 4.885 | 5.449 |
| First · Exchanged | Reassigned | 0.168 | 0.163 | 0.011 | 0.025 | 1.360 |
| First · Amplified | Real | 15.644 | 15.642 | 0.006 | 15.549 | 5.662 |
| First · Amplified | Forecast | 8.396 | 8.396 | 0.003 | 8.323 | 6.997 |
| First · Amplified | Reassigned | 0.436 | 0.439 | 0.004 | 0.348 | 0.446 |
| Combined · Steering | Real | 14.098 | 14.101 | 0.004 | 14.029 | 4.437 |
| Combined · Steering | Forecast | 7.037 | 7.038 | 0.001 | 6.984 | 6.730 |
| Combined · Steering | Reassigned | 2.025 | 2.026 | 0.003 | 1.926 | 1.951 |
| Combined · Together | Real | 13.604 | 13.604 | 0.001 | 13.553 | 4.088 |
| Combined · Together | Forecast | 5.751 | 5.750 | 0.001 | 5.703 | 4.918 |
| Combined · Together | Reassigned | 0.423 | 0.422 | 0.002 | 0.351 | -0.692 |
| Combined · Reader | Real | 14.280 | 14.278 | 0.002 | 14.197 | 6.177 |
| Combined · Reader | Forecast | 8.196 | 8.196 | 0.004 | 8.111 | 6.398 |
| Combined · Reader | Reassigned | 2.244 | 2.241 | 0.007 | 2.109 | 2.036 |
| Combined · Paired | Real | 13.554 | 13.553 | 0.003 | 13.508 | 4.957 |
| Combined · Paired | Forecast | 6.047 | 6.046 | 0.001 | 5.993 | 5.392 |
| Combined · Paired | Reassigned | 1.426 | 1.425 | 0.003 | 1.341 | -0.003 |
| Scaled · Long together | Real | 15.293 | 15.293 | 0.001 | 15.247 | 7.132 |
| Scaled · Long together | Forecast | 5.895 | 5.895 | 0.000 | 5.848 | 5.957 |
| Scaled · Long together | Reassigned | 1.207 | 1.207 | 0.001 | 1.163 | 0.975 |
| Teaching · Learned | Real | 17.080 | 17.078 | 0.003 | 16.955 | 7.311 |
| Teaching · Learned | Forecast | 7.098 | 7.097 | 0.002 | 6.992 | 5.931 |
| Teaching · Learned | Reassigned | 1.995 | 1.995 | 0.003 | 1.883 | 0.583 |
| Teaching · Equal | Real | 15.732 | 15.723 | 0.011 | 15.620 | 5.103 |
| Teaching · Equal | Forecast | 6.245 | 6.245 | 0.002 | 6.159 | 5.679 |
| Teaching · Equal | Reassigned | 1.091 | 1.090 | 0.003 | 0.972 | 0.264 |
| Teaching · Mean | Real | 15.570 | 15.569 | 0.003 | 15.495 | 6.481 |
| Teaching · Mean | Forecast | 6.545 | 6.544 | 0.003 | 6.464 | 5.150 |
| Teaching · Mean | Reassigned | 1.714 | 1.714 | 0.005 | 1.601 | -0.204 |
| Teaching · Shuffled | Real | 15.219 | 15.219 | 0.002 | 15.159 | 6.370 |
| Teaching · Shuffled | Forecast | 5.525 | 5.525 | 0.001 | 5.454 | 4.305 |
| Teaching · Shuffled | Reassigned | 0.213 | 0.214 | 0.002 | 0.112 | -1.592 |

Each controller generates its own visits. Different controls change the states visited. Differences between rows reflect both learning and the questions asked by those visits. These measurements cannot establish the advantage of a new deployed policy, ongoing adaptation or actual use of the forecast by the live network.
