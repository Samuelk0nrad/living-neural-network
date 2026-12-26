# Which kinds of continuity help?

[Design fixed before fitting](continuity-design.md) · [Lifetime comparison](lifetime.md) · [Memory intervention](history.md) · [Reproduction](reproduce.md)

Short and Long are the same controls used in the lifetime study. This comparison shares their test worlds. Training varies what crosses each 64-tick boundary. Every deployed controller starts from zero and drives without interruptions for 655.36 seconds.

| Practice | First 20 s | Full visit | Last half | Four extra bodies | Request fraction | Crashes/min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0.2434 | 0.1365 | 0.1200 | -0.2143 | 0.3550 | 12.077 |
| Carry memory | 0.2974 | 0.2877 | 0.2723 | -0.1549 | 0.7004 | 10.281 |
| Carry body | 0.2602 | 0.1555 | 0.1359 | -0.1434 | 0.3744 | 12.462 |
| Long | 0.2945 | 0.3068 | 0.3010 | -0.0482 | 0.6398 | 10.795 |
| Exchange memory | 0.2670 | 0.2808 | 0.2766 | -0.1784 | 0.7098 | 11.148 |

## Planned contrasts

The first two rows average the effect of changing one factor across both levels of the other. The third compares exchanging recurrent states between bodies with ordinary short practice. The three tests share one Holm correction across eight paired training runs.

| Training change | Reward Δ [95% interval] | Wins | Losses | Adjusted p | Passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Carry memory across practice boundaries | 0.15123 [0.11753, 0.17817] | 8 | 0 | 0.011719 | Yes |
| Continue physical and packet history | 0.01905 [0.00614, 0.03205] | 6 | 2 | 0.144531 | No |
| Exchange memory − Short | 0.14426 [0.10719, 0.17241] | 8 | 0 | 0.011719 | Yes |

## What the average effects can hide

Physical history includes the motor queue, previous measurements and feedback. The memory effect concerns only the recurrent tensor. Exchange moves the previous tensor between bodies with the same number of sensors and motors. A tensor's older history can eventually revisit a previous row.

| Comparison | Full visit [95% interval] | First 20 s | Last half | Four extra bodies |
| --- | ---: | ---: | ---: | ---: |
| Carry memory − Short | 0.15117 [0.11546, 0.17839] | 0.05403 | 0.15230 | 0.05939 |
| Long − Carry body | 0.15130 [0.11661, 0.18303] | 0.03430 | 0.16508 | 0.09520 |
| Carry body − Short | 0.01898 [-0.00347, 0.03857] | 0.01687 | 0.01590 | 0.07090 |
| Long − Carry memory | 0.01911 [0.00847, 0.03000] | -0.00286 | 0.02868 | 0.10671 |
| Change in memory effect with continuing bodies | 0.00013 [-0.01833, 0.02380] | -0.01972 | 0.01278 | 0.03581 |
| Exchange memory − Carry memory | -0.00691 [-0.02494, 0.01329] | -0.03039 | 0.00431 | -0.02345 |

## Transfer and training measurements

External task rewards are eight-second averages, weighted equally per task. The fraction clipped and mean multiplier refer to the global gradient limit before each optimizer step. These outcomes are descriptive.

| Practice | 14 tasks | 6 larger tasks | Fraction clipped | Mean multiplier |
| --- | ---: | ---: | ---: | ---: |
| Short | 0.11428 | 0.07268 | 0.0135 | 0.9983 |
| Carry memory | 0.12024 | 0.07221 | 0.1724 | 0.9633 |
| Carry body | 0.11877 | 0.07999 | 0.0036 | 0.9997 |
| Long | 0.11219 | 0.07274 | 0.1370 | 0.9667 |
| Exchange memory | 0.10568 | 0.07312 | 0.2365 | 0.9490 |
