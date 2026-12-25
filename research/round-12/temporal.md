# Can later steering teach the network how far to predict?

[Study design](temporal-design.md) · [Initial horizon test](time-credit.md) · [Loss weights](teaching.md) · [Overview](README.md)

A single forecast learns a weighted average over 32 possible durations. The next batch's control result changes the duration weights used in training. Each of twelve parents starts seven runs of 512 updates. The optimizer learns from 511 changes in steering. All controllers still send one command every 40 ms with the same network size and inputs.

## Steering on fresh starts

Short predicts the mean reward over 160 ms. Long uses 1.28 s. Uniform gives all 32 durations equal probability. Mean and Shuffled reuse the Learned schedules. Motor practices steering alone. Parent has no further training.

| Method | Seven main bodies | No lag | 40 ms lag | Four additional bodies |
| --- | ---: | ---: | ---: | ---: |
| Parent | 0.2516 | 0.2667 | 0.2364 | 0.0305 |
| Learned | 0.2555 | 0.2872 | 0.2238 | 0.0240 |
| Short | 0.2480 | 0.2745 | 0.2216 | 0.0308 |
| Long | 0.2579 | 0.2871 | 0.2287 | -0.0021 |
| Uniform | 0.2635 | 0.2879 | 0.2392 | -0.0096 |
| Mean | 0.2540 | 0.2779 | 0.2301 | 0.0310 |
| Shuffled | 0.2582 | 0.2901 | 0.2263 | -0.0013 |
| Motor | 0.2590 | 0.2870 | 0.2311 | 0.0264 |

### Learned minus each comparison

The seven comparisons on the main bodies form one Holm family. Intervals use 20,000 paired resamples of twelve training blocks. Results on the additional bodies are descriptive.

| Comparison | Main difference [95% interval] | Improved runs | Adjusted p | Passed | Additional difference [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0.0040 [-0.0049, 0.0126] | 8/12 | 1.00000 | No | -0.0066 [-0.0467, 0.0324] |
| Short | 0.0075 [-0.0029, 0.0182] | 7/12 | 1.00000 | No | -0.0068 [-0.0337, 0.0198] |
| Long | -0.0024 [-0.0227, 0.0182] | 6/12 | 1.00000 | No | 0.0261 [-0.0116, 0.0683] |
| Uniform | -0.0080 [-0.0188, 0.0041] | 4/12 | 1.00000 | No | 0.0335 [-0.0016, 0.0665] |
| Mean | 0.0015 [-0.0091, 0.0116] | 7/12 | 1.00000 | No | -0.0070 [-0.0431, 0.0266] |
| Shuffled | -0.0027 [-0.0149, 0.0093] | 6/12 | 1.00000 | No | 0.0253 [-0.0117, 0.0613] |
| Motor | -0.0035 [-0.0197, 0.0131] | 6/12 | 1.00000 | No | -0.0024 [-0.0364, 0.0306] |

No comparison cleared all the paired criteria. The Mean comparison asks whether changing the distribution while training helped beyond its average. Shuffled asks whether its order mattered within each layout slot.

## What the forecast learned to emphasize

Each duration averages all rewards from the start through its final event. A uniform choice of duration already gives early rewards more weight. The first time column averages the duration. The second weights each reward's time by its actual coefficient. The last two columns show shares of that weight.

| Training | Mean duration (ms) | Mean reward time (ms) | First 160 ms | After 640 ms |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 660.0 | 350.0 | 0.3719 | 0.1611 |
| First 64 | 649.5 | 344.8 | 0.3801 | 0.1568 |
| Last 64 | 646.3 | 343.1 | 0.3903 | 0.1601 |
| Overall | 663.8 | 351.9 | 0.3762 | 0.1669 |

Mean durations over entire runs ranged from 527.1 to 809.8 ms. The mean absolute derivative of the next batch's loss with respect to a duration logit was 0.00002483.

| Time (ms) | First 64 probability | Last 64 probability | Overall probability | Overall reward weight |
| --- | ---: | ---: | ---: | ---: |
| 40 | 0.033465 | 0.033833 | 0.032544 | 0.128871 |
| 80 | 0.032885 | 0.032105 | 0.031171 | 0.096328 |
| 120 | 0.032369 | 0.033237 | 0.031545 | 0.080742 |
| 160 | 0.032909 | 0.034623 | 0.032504 | 0.070227 |
| 200 | 0.033038 | 0.037078 | 0.033627 | 0.062101 |
| 240 | 0.032064 | 0.038441 | 0.033735 | 0.055375 |
| 280 | 0.031679 | 0.039461 | 0.034116 | 0.049753 |
| 320 | 0.032848 | 0.039424 | 0.034278 | 0.044879 |
| 360 | 0.032489 | 0.036680 | 0.033144 | 0.040595 |
| 400 | 0.032105 | 0.033545 | 0.031534 | 0.036912 |
| 440 | 0.031344 | 0.030327 | 0.029446 | 0.033758 |
| 480 | 0.030812 | 0.028364 | 0.028276 | 0.031081 |
| 520 | 0.031009 | 0.027894 | 0.028280 | 0.028725 |
| 560 | 0.030968 | 0.027594 | 0.028203 | 0.026550 |
| 600 | 0.030397 | 0.026992 | 0.027807 | 0.024535 |
| 640 | 0.030256 | 0.026594 | 0.027725 | 0.022681 |
| 680 | 0.031108 | 0.027274 | 0.028840 | 0.020949 |
| 720 | 0.030947 | 0.026516 | 0.028658 | 0.019252 |
| 760 | 0.031466 | 0.026108 | 0.028920 | 0.017660 |
| 800 | 0.031628 | 0.025063 | 0.028789 | 0.016138 |
| 840 | 0.031637 | 0.024602 | 0.028722 | 0.014698 |
| 880 | 0.031258 | 0.026105 | 0.029907 | 0.013331 |
| 920 | 0.029859 | 0.026129 | 0.029362 | 0.011971 |
| 960 | 0.029861 | 0.027129 | 0.029961 | 0.010695 |
| 1000 | 0.029826 | 0.028232 | 0.030540 | 0.009446 |
| 1040 | 0.029782 | 0.029353 | 0.031121 | 0.008225 |
| 1080 | 0.029911 | 0.030799 | 0.032069 | 0.007028 |
| 1120 | 0.030102 | 0.032227 | 0.033026 | 0.005840 |
| 1160 | 0.030387 | 0.033605 | 0.033964 | 0.004660 |
| 1200 | 0.030396 | 0.034802 | 0.034665 | 0.003489 |
| 1240 | 0.030577 | 0.036921 | 0.036081 | 0.002334 |
| 1280 | 0.030616 | 0.038944 | 0.037436 | 0.001170 |

These weights describe which training targets received emphasis. They do not measure how far the controller reasons about any particular decision. The model never reads a duration or chooses among simulated futures during these visits.
