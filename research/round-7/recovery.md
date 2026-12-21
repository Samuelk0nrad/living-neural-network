# What happened after a hidden change?

**All eight estimators improved on replay when a goal or motor reversed. All eight
did worse when a 40 ms motor delay appeared.** The direction held in all six fits of
each estimator over 12.8 seconds and in the final 2.56 seconds. It also held over
the full interval for every estimator in each of the four generated families.
Even with delay, all eight earned more average reward than zero or random commands.

Replay sends the commands from an unchanged twin through the changed world.
The twin can keep planning from observations without the new delay. Its actions
are an offline comparison unavailable to the live controller. Simply ignoring
feedback would not reproduce them. The gap persisted long after all pre-change
observations left memory. This makes stale observations alone an incomplete
explanation. The physical state can still carry consequences of earlier mistakes.

## Did attention help?

After a goal reversal, Attention 8 gained +0.4484 over replay during
0.40–1.68 s, ahead of Adaptive 8/16 at +0.3189. Over the full interval
the order reversed (+0.7594 against +0.9482).
The early advantage faded as the visit progressed.

Attention 18 earned lower average reward than Adaptive 8/16 after each change.
It had a smaller loss relative to its own replay under delay, where its replay
also scored lower. The table compares **changed reward** directly. Feedforward 18
has the same weight count as Attention 18.

| Change | Attention 18 minus Adaptive 8/16 | Attention 18 minus Feedforward 18 |
| --- | ---: | ---: |
| Hidden goal reversal | -0.127 [-0.174, -0.079] | -0.023 [-0.036, -0.009] |
| One reversed motor | -0.173 [-0.207, -0.133] | -0.043 [-0.075, -0.010] |
| 40 ms motor delay begins | -0.057 [-0.080, -0.026] | +0.002 [-0.034, +0.040] |

## Reading the results

The [protocol](recovery-protocol.md) was fixed at `a07c473` after the
[development decision](memory.md). Each estimator used the same six frozen
networks, four new starts per network and four generated families, giving
96 events per change. No weights or selection criteria changed.

Changed, unchanged and replay are 12.8 s mean rewards. Gain subtracts replay
from changed reward. The last four columns show gain at 0.08–0.40 s,
0.40–1.68 s, 1.68–10.24 s and 10.24–12.80 s. The first 80 ms always
had zero gain. First gives the median time before a different command was
issued, which can reflect ordinary feedback without explicit change detection.
All eight estimators eventually responded on every visit. Zero and random commands
always matched their unchanged twins.

Intervals use the 2.5th and 97.5th percentiles over all 46,656 ordered
resamples of the six paired training groups. Each group keeps its 16 worlds
together. These exploratory intervals omit correction for multiple comparisons.
New starts on familiar simulated families cannot establish transfer to new bodies.

## Hidden goal reversal

| Estimator | Changed | Unchanged | Replay | Gain | First (ms) | Early | Next | Late | Fresh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.2852 | +0.4002 | -0.5109 | +0.7962 | 80 | +0.0209 | +0.3407 | +0.8720 | +0.8922 |
| Adaptive 8/16 | +0.3956 | +0.5855 | -0.5526 | +0.9482 | 80 | +0.0020 | +0.3189 | +1.0287 | +1.1416 |
| Fixed 18 | +0.3347 | +0.6313 | -0.5568 | +0.8915 | 80 | +0.0168 | +0.1276 | +0.9670 | +1.1581 |
| Learned recency | +0.3563 | +0.5638 | -0.5524 | +0.9087 | 80 | +0.0212 | +0.2258 | +1.0032 | +1.0735 |
| Feedforward 18 | +0.2917 | +0.3949 | -0.5069 | +0.7986 | 80 | +0.0514 | +0.4232 | +0.8651 | +0.8824 |
| Attention 18 | +0.2690 | +0.3769 | -0.4899 | +0.7589 | 80 | +0.0513 | +0.3677 | +0.8246 | +0.8472 |
| Attention 8 | +0.2656 | +0.3710 | -0.4938 | +0.7594 | 80 | +0.0558 | +0.4484 | +0.8199 | +0.8244 |
| Attention 18, fixed goals | +0.3088 | +0.4768 | -0.5252 | +0.8340 | 80 | +0.0214 | +0.2764 | +0.9137 | +0.9742 |
| Zero | -0.6535 | -0.6075 | -0.6535 | +0.0000 | — | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| Random | -0.5670 | -0.5354 | -0.5670 | +0.0000 | — | +0.0000 | +0.0000 | +0.0000 | +0.0000 |

<details>
<summary>Paired differences and 95% resampling intervals</summary>

Mean changed reward minus each comparison over 12.8 s. The replay column uses each
controller's own replay. All other columns use the other controller's changed reward.

| Estimator | Replay | Fixed 8 | Adaptive 8/16 | Zero | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.796 [+0.738, +0.851] | — | -0.110 [-0.143, -0.079] | +0.939 [+0.895, +0.975] | +0.852 [+0.804, +0.900] |
| Adaptive 8/16 | +0.948 [+0.873, +1.023] | +0.110 [+0.079, +0.143] | — | +1.049 [+1.015, +1.091] | +0.963 [+0.908, +1.022] |
| Fixed 18 | +0.892 [+0.836, +0.948] | +0.049 [+0.016, +0.084] | -0.061 [-0.101, -0.025] | +0.988 [+0.927, +1.049] | +0.902 [+0.827, +0.978] |
| Learned recency | +0.909 [+0.849, +0.973] | +0.071 [+0.052, +0.089] | -0.039 [-0.076, -0.008] | +1.010 [+0.952, +1.061] | +0.923 [+0.865, +0.984] |
| Feedforward 18 | +0.799 [+0.712, +0.885] | +0.006 [-0.032, +0.039] | -0.104 [-0.160, -0.054] | +0.945 [+0.898, +0.985] | +0.859 [+0.818, +0.906] |
| Attention 18 | +0.759 [+0.693, +0.827] | -0.016 [-0.043, +0.011] | -0.127 [-0.174, -0.079] | +0.923 [+0.874, +0.959] | +0.836 [+0.793, +0.875] |
| Attention 8 | +0.759 [+0.677, +0.834] | -0.020 [-0.048, +0.006] | -0.130 [-0.174, -0.089] | +0.919 [+0.880, +0.952] | +0.833 [+0.786, +0.878] |
| Attention 18, fixed goals | +0.834 [+0.734, +0.926] | +0.024 [-0.028, +0.075] | -0.087 [-0.142, -0.026] | +0.962 [+0.902, +1.014] | +0.876 [+0.814, +0.935] |

Difference in gain relative to each reference, subtracting each controller's own replay first.

| Estimator | Gain vs Fixed 8 | Gain vs Adaptive 8/16 |
| --- | ---: | ---: |
| Fixed 8 | — | -0.152 [-0.183, -0.120] |
| Adaptive 8/16 | +0.152 [+0.120, +0.183] | — |
| Fixed 18 | +0.095 [+0.050, +0.137] | -0.057 [-0.097, -0.019] |
| Learned recency | +0.113 [+0.088, +0.139] | -0.039 [-0.075, -0.010] |
| Feedforward 18 | +0.002 [-0.040, +0.040] | -0.150 [-0.212, -0.091] |
| Attention 18 | -0.037 [-0.075, -0.001] | -0.189 [-0.253, -0.124] |
| Attention 8 | -0.037 [-0.093, +0.002] | -0.189 [-0.262, -0.135] |
| Attention 18, fixed goals | +0.038 [-0.025, +0.107] | -0.114 [-0.196, -0.026] |

</details>

## One reversed motor

| Estimator | Changed | Unchanged | Replay | Gain | First (ms) | Early | Next | Late | Fresh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.3866 | +0.4039 | -0.2469 | +0.6334 | 160 | -0.0095 | +0.2124 | +0.6670 | +0.8321 |
| Adaptive 8/16 | +0.5445 | +0.5828 | -0.2261 | +0.7706 | 160 | +0.0148 | +0.2939 | +0.8167 | +0.9735 |
| Fixed 18 | +0.5678 | +0.6285 | -0.1695 | +0.7373 | 120 | -0.0023 | +0.3384 | +0.7852 | +0.8920 |
| Learned recency | +0.5612 | +0.5636 | -0.1853 | +0.7465 | 160 | -0.0021 | +0.3370 | +0.8021 | +0.8822 |
| Feedforward 18 | +0.4145 | +0.4042 | -0.2599 | +0.6744 | 160 | +0.0065 | +0.3408 | +0.7240 | +0.7800 |
| Attention 18 | +0.3713 | +0.3818 | -0.2363 | +0.6076 | 160 | +0.0163 | +0.2598 | +0.6527 | +0.7233 |
| Attention 8 | +0.3395 | +0.3689 | -0.2388 | +0.5783 | 160 | +0.0026 | +0.2376 | +0.6187 | +0.7035 |
| Attention 18, fixed goals | +0.4681 | +0.4839 | -0.2366 | +0.7046 | 160 | +0.0118 | +0.3781 | +0.7375 | +0.8666 |
| Zero | -0.6088 | -0.6088 | -0.6088 | +0.0000 | — | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| Random | -0.5512 | -0.5394 | -0.5512 | +0.0000 | — | +0.0000 | +0.0000 | +0.0000 | +0.0000 |

<details>
<summary>Paired differences and 95% resampling intervals</summary>

Mean changed reward minus each comparison over 12.8 s. The replay column uses each
controller's own replay. All other columns use the other controller's changed reward.

| Estimator | Replay | Fixed 8 | Adaptive 8/16 | Zero | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.633 [+0.554, +0.713] | — | -0.158 [-0.170, -0.145] | +0.995 [+0.926, +1.048] | +0.938 [+0.881, +0.990] |
| Adaptive 8/16 | +0.771 [+0.713, +0.824] | +0.158 [+0.145, +0.170] | — | +1.153 [+1.089, +1.204] | +1.096 [+1.047, +1.144] |
| Fixed 18 | +0.737 [+0.672, +0.814] | +0.181 [+0.138, +0.227] | +0.023 [-0.023, +0.066] | +1.177 [+1.072, +1.262] | +1.119 [+1.026, +1.199] |
| Learned recency | +0.746 [+0.655, +0.822] | +0.175 [+0.132, +0.218] | +0.017 [-0.013, +0.050] | +1.170 [+1.117, +1.223] | +1.112 [+1.057, +1.166] |
| Feedforward 18 | +0.674 [+0.595, +0.753] | +0.028 [-0.007, +0.060] | -0.130 [-0.172, -0.091] | +1.023 [+0.947, +1.081] | +0.966 [+0.908, +1.016] |
| Attention 18 | +0.608 [+0.528, +0.673] | -0.015 [-0.050, +0.023] | -0.173 [-0.207, -0.133] | +0.980 [+0.933, +1.013] | +0.922 [+0.895, +0.942] |
| Attention 8 | +0.578 [+0.506, +0.645] | -0.047 [-0.090, -0.011] | -0.205 [-0.256, -0.158] | +0.948 [+0.863, +1.020] | +0.891 [+0.822, +0.954] |
| Attention 18, fixed goals | +0.705 [+0.644, +0.765] | +0.081 [+0.014, +0.149] | -0.076 [-0.149, -0.002] | +1.077 [+0.989, +1.170] | +1.019 [+0.937, +1.112] |

Difference in gain relative to each reference, subtracting each controller's own replay first.

| Estimator | Gain vs Fixed 8 | Gain vs Adaptive 8/16 |
| --- | ---: | ---: |
| Fixed 8 | — | -0.137 [-0.176, -0.092] |
| Adaptive 8/16 | +0.137 [+0.092, +0.176] | — |
| Fixed 18 | +0.104 [+0.065, +0.140] | -0.033 [-0.069, +0.000] |
| Learned recency | +0.113 [+0.034, +0.179] | -0.024 [-0.066, +0.016] |
| Feedforward 18 | +0.041 [-0.032, +0.116] | -0.096 [-0.182, -0.029] |
| Attention 18 | -0.026 [-0.078, +0.044] | -0.163 [-0.213, -0.112] |
| Attention 8 | -0.055 [-0.103, +0.023] | -0.192 [-0.250, -0.129] |
| Attention 18, fixed goals | +0.071 [-0.008, +0.160] | -0.066 [-0.142, +0.010] |

</details>

## 40 ms motor delay begins

| Estimator | Changed | Unchanged | Replay | Gain | First (ms) | Early | Next | Late | Fresh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | +0.0647 | +0.4055 | +0.3624 | -0.2977 | 160 | -0.0076 | -0.1451 | -0.3181 | -0.3517 |
| Adaptive 8/16 | +0.1509 | +0.5825 | +0.5049 | -0.3539 | 160 | -0.0065 | -0.1883 | -0.3768 | -0.4148 |
| Fixed 18 | +0.1799 | +0.6373 | +0.5614 | -0.3815 | 160 | -0.0091 | -0.1524 | -0.4151 | -0.4421 |
| Learned recency | +0.1831 | +0.5583 | +0.5083 | -0.3252 | 160 | +0.0003 | -0.1301 | -0.3519 | -0.3845 |
| Feedforward 18 | +0.0924 | +0.4038 | +0.3570 | -0.2646 | 160 | -0.0156 | -0.1419 | -0.2814 | -0.3091 |
| Attention 18 | +0.0944 | +0.3757 | +0.3241 | -0.2298 | 160 | -0.0138 | -0.1286 | -0.2353 | -0.2959 |
| Attention 8 | +0.1206 | +0.3711 | +0.3273 | -0.2067 | 160 | -0.0112 | -0.1364 | -0.2339 | -0.1817 |
| Attention 18, fixed goals | +0.1035 | +0.4820 | +0.4282 | -0.3248 | 160 | -0.0137 | -0.2203 | -0.3364 | -0.3872 |
| Zero | -0.6064 | -0.6064 | -0.6064 | +0.0000 | — | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| Random | -0.5351 | -0.5361 | -0.5351 | +0.0000 | — | +0.0000 | +0.0000 | +0.0000 | +0.0000 |

<details>
<summary>Paired differences and 95% resampling intervals</summary>

Mean changed reward minus each comparison over 12.8 s. The replay column uses each
controller's own replay. All other columns use the other controller's changed reward.

| Estimator | Replay | Fixed 8 | Adaptive 8/16 | Zero | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 8 | -0.298 [-0.338, -0.265] | — | -0.086 [-0.115, -0.066] | +0.671 [+0.611, +0.728] | +0.600 [+0.544, +0.648] |
| Adaptive 8/16 | -0.354 [-0.385, -0.321] | +0.086 [+0.066, +0.115] | — | +0.757 [+0.694, +0.820] | +0.686 [+0.628, +0.748] |
| Fixed 18 | -0.381 [-0.415, -0.344] | +0.115 [+0.093, +0.142] | +0.029 [+0.002, +0.062] | +0.786 [+0.711, +0.857] | +0.715 [+0.646, +0.777] |
| Learned recency | -0.325 [-0.355, -0.297] | +0.118 [+0.097, +0.139] | +0.032 [+0.003, +0.064] | +0.789 [+0.720, +0.856] | +0.718 [+0.652, +0.779] |
| Feedforward 18 | -0.265 [-0.311, -0.221] | +0.028 [+0.004, +0.053] | -0.059 [-0.110, -0.016] | +0.699 [+0.635, +0.758] | +0.627 [+0.565, +0.678] |
| Attention 18 | -0.230 [-0.282, -0.181] | +0.030 [+0.002, +0.059] | -0.057 [-0.080, -0.026] | +0.701 [+0.640, +0.754] | +0.629 [+0.570, +0.683] |
| Attention 8 | -0.207 [-0.259, -0.167] | +0.056 [+0.030, +0.080] | -0.030 [-0.055, -0.001] | +0.727 [+0.652, +0.798] | +0.656 [+0.588, +0.721] |
| Attention 18, fixed goals | -0.325 [-0.385, -0.265] | +0.039 [-0.002, +0.085] | -0.047 [-0.110, +0.013] | +0.710 [+0.612, +0.803] | +0.639 [+0.549, +0.718] |

Difference in gain relative to each reference, subtracting each controller's own replay first.

| Estimator | Gain vs Fixed 8 | Gain vs Adaptive 8/16 |
| --- | ---: | ---: |
| Fixed 8 | — | +0.056 [+0.022, +0.087] |
| Adaptive 8/16 | -0.056 [-0.087, -0.022] | — |
| Fixed 18 | -0.084 [-0.110, -0.058] | -0.028 [-0.072, +0.019] |
| Learned recency | -0.027 [-0.066, +0.004] | +0.029 [-0.007, +0.067] |
| Feedforward 18 | +0.033 [-0.008, +0.073] | +0.089 [+0.071, +0.107] |
| Attention 18 | +0.068 [+0.032, +0.107] | +0.124 [+0.100, +0.146] |
| Attention 8 | +0.091 [+0.054, +0.124] | +0.147 [+0.122, +0.173] |
| Attention 18, fixed goals | -0.027 [-0.057, +0.010] | +0.029 [-0.013, +0.070] |

</details>

## Reproduce

The [saved scores](data/recovery.json) include exact means by event and window.
Column names appear under `fields` and `scores`. Each inner score array follows
the declared `windows` order. The [validator](../../lab/continual/attention/recovery_results.py)
checks checkpoint identities against the [development data](data/memory.json),
event assignments, prefix agreement, timing and control invariants.

To verify this report from saved data, run

```sh
.venv/bin/python -m lab.continual.attention.recovery_results --check
.venv/bin/python -m unittest lab.tests.test_memory_recovery_results
```

To repeat the [evaluation](../../lab/continual/attention/recovery_study.py) with the
same base files and trained estimators in `lab/.cache/r7/trust`, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 10 .venv/bin/python -m lab.continual.attention.recovery_study --jobs 10 --output research/round-7/data/recovery.json
.venv/bin/python -m lab.continual.attention.recovery_results
```
