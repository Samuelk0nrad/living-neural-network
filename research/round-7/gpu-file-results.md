# Did the selected GPU file improve on new starts?

**Keep Adaptive 341 for mean reward and fixed 460 as the default.**
The [registered rule](gpu-files-protocol.md) tests the [single choice](gpu-files.md).
The file, feedback rule and two controls were fixed before this comparison.
No retraining or runner-up substitution enters the decision.

## Qualification checks

- Both primary intervals wholly above zero against Adaptive 341 — no
- Protected losses against Adaptive 341 — Reaction wheel
- Both primary intervals wholly above zero against fixed 460 — yes
- Both mean gains survive dropping each body against fixed 460 — yes
- Higher ordinary failure totals against fixed 460 — Quadcopter
- Protected losses against fixed 460 — none
- All 4,000 timed controller decisions within 80 ms — yes

Mean reward requires both interval checks against Adaptive 341. Real-time
use also requires zero missed deadlines. Replacing 460 additionally
requires the [full earlier checks](../round-6/selection-protocol.md) against
460 and no protected losses against Adaptive 341. A protected loss has
the entire 95% interval below −0.05 on any ordinary body, ring, reversal,
moving goal or either feedback benefit. Center and post-swap tank scores
are separate diagnostics.

## What the intervals cover

All three files used starts 95000–95095. The primary means weight the
seven original mechanisms equally. Tray, crane, tanks and wheel are
scored separately. Together the eleven bodies and two timings give
6,336 visits of 20 s each. A visit allows 250 decisions and 5,000 proposals.
The extra goal checks score the final ten seconds. Benefit subtracts
the same objective scored under center feedback.

Each 95% interval uses 20,000 paired resamples of 96 whole starts with
`default_rng(7313)`. Every body, timing and goal for a given start stays
together. Paired wins count individual comparisons, so the primary
denominator is 96 × 7. These intervals describe variation in starts for
these specific files. They cannot establish a better training method.

## Crashes and falls

| Controller | Extra delay | Planar | Cart | Quad |
| ---: | --- | ---: | ---: | ---: |
| Large original, Adaptive 8/16, fit 341 | 0 ms | 1180 | 1003 | 993 |
| Large original, Adaptive 8/16, fit 341 | 40 ms | 1216 | 1104 | 1015 |
| Adaptive 341 | 0 ms | 1186 | 974 | 975 |
| Adaptive 341 | 40 ms | 1183 | 1125 | 996 |
| Fixed 460 | 0 ms | 1188 | 1004 | 968 |
| Fixed 460 | 40 ms | 1175 | 1149 | 985 |

## Large original, Adaptive 8/16, fit 341 against Adaptive 341

| Test | Large original, Adaptive 8/16, fit 341 | Adaptive 341 | Change | 95% interval | Paired wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0713 | +0.0671 | +0.0043 | [-0.0066, +0.0154] | 356/672 |
| Telescoping arm | +0.6219 | +0.5830 | +0.0389 | [+0.0179, +0.0586] | 68/96 |
| Reaching arm | +0.1792 | +0.1522 | +0.0270 | [-0.0035, +0.0611] | 53/96 |
| Planar drone | -0.8595 | -0.8656 | +0.0062 | [+0.0011, +0.0112] | 56/96 |
| Cart and pole | -0.0727 | -0.0437 | -0.0291 | [-0.0816, +0.0226] | 44/96 |
| Tracker | +0.6653 | +0.6617 | +0.0036 | [-0.0095, +0.0163] | 51/96 |
| Quadcopter | -0.5211 | -0.5119 | -0.0091 | [-0.0211, +0.0030] | 43/96 |
| Rover | +0.4863 | +0.4939 | -0.0077 | [-0.0553, +0.0412] | 41/96 |
| Tilting tray | -0.8216 | -0.8043 | -0.0173 | [-0.0383, +0.0033] | 40/96 |
| Overhead crane | -0.8490 | -0.8445 | -0.0045 | [-0.0423, +0.0360] | 45/96 |
| Connected tanks | +0.6813 | +0.6976 | -0.0162 | [-0.0237, -0.0087] | 31/96 |
| Reaction wheel | -0.6150 | -0.5035 | -0.1115 | [-0.1552, -0.0685] | 28/96 |
| Center | +0.8162 | +0.8034 | +0.0129 | [+0.0006, +0.0253] | 237/384 |
| Ring | +0.5009 | +0.4896 | +0.0113 | [-0.0080, +0.0299] | 216/384 |
| After reversal | +0.3429 | +0.3272 | +0.0156 | [-0.0027, +0.0346] | 206/384 |
| Ring feedback benefit | +0.8533 | +0.8297 | +0.0237 | [-0.0002, +0.0468] | 218/384 |
| Moving goal | +0.3439 | +0.3386 | +0.0054 | [-0.0256, +0.0367] | 48/96 |
| Moving feedback benefit | +0.0860 | +0.0824 | +0.0036 | [-0.0277, +0.0355] | 45/96 |
| Tanks after target swap | +0.5686 | +0.5958 | -0.0272 | [-0.0421, -0.0126] | 30/96 |
| Tanks after target swap, 40 ms delay | +0.5182 | +0.5588 | -0.0406 | [-0.0783, -0.0118] | 42/96 |
| Seven bodies with 40 ms delay | -0.0244 | -0.0859 | +0.0614 | [+0.0477, +0.0753] | 426/672 |
| Telescoping arm, 40 ms delay | +0.2762 | -0.0633 | +0.3395 | [+0.2833, +0.3974] | 94/96 |
| Reaching arm, 40 ms delay | +0.1147 | +0.0783 | +0.0363 | [-0.0005, +0.0737] | 64/96 |
| Planar drone, 40 ms delay | -0.8622 | -0.8607 | -0.0015 | [-0.0059, +0.0028] | 44/96 |
| Cart and pole, 40 ms delay | -0.1853 | -0.2007 | +0.0154 | [-0.0157, +0.0457] | 54/96 |
| Tracker, 40 ms delay | +0.5924 | +0.5404 | +0.0520 | [+0.0393, +0.0646] | 75/96 |
| Quadcopter, 40 ms delay | -0.5360 | -0.5304 | -0.0055 | [-0.0168, +0.0059] | 46/96 |
| Rover, 40 ms delay | +0.4292 | +0.4353 | -0.0061 | [-0.0520, +0.0388] | 49/96 |
| Tilting tray, 40 ms delay | -0.8805 | -0.8718 | -0.0087 | [-0.0275, +0.0093] | 45/96 |
| Overhead crane, 40 ms delay | -0.7224 | -0.7320 | +0.0096 | [-0.0664, +0.0884] | 41/96 |
| Connected tanks, 40 ms delay | +0.6382 | +0.6633 | -0.0251 | [-0.0449, -0.0090] | 38/96 |
| Reaction wheel, 40 ms delay | -0.5543 | -0.5790 | +0.0246 | [-0.0106, +0.0622] | 51/96 |

Removing one body from the primary mean leaves the following changes.

| Omit | Ordinary | 40 ms |
| --- | ---: | ---: |
| Telescoping arm | -0.0015 | +0.0151 |
| Reaching arm | +0.0005 | +0.0656 |
| Planar drone | +0.0039 | +0.0719 |
| Cart and pole | +0.0098 | +0.0691 |
| Tracker | +0.0044 | +0.0630 |
| Quadcopter | +0.0065 | +0.0726 |
| Rover | +0.0062 | +0.0727 |

## Large original, Adaptive 8/16, fit 341 against Fixed 460

| Test | Large original, Adaptive 8/16, fit 341 | Fixed 460 | Change | 95% interval | Paired wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0713 | +0.0018 | +0.0696 | [+0.0544, +0.0855] | 428/672 |
| Telescoping arm | +0.6219 | +0.4085 | +0.2133 | [+0.1694, +0.2611] | 91/96 |
| Reaching arm | +0.1792 | +0.0419 | +0.1373 | [+0.0973, +0.1795] | 77/96 |
| Planar drone | -0.8595 | -0.8607 | +0.0012 | [-0.0033, +0.0058] | 46/96 |
| Cart and pole | -0.0727 | -0.0715 | -0.0013 | [-0.0495, +0.0464] | 53/96 |
| Tracker | +0.6653 | +0.6492 | +0.0161 | [+0.0015, +0.0307] | 59/96 |
| Quadcopter | -0.5211 | -0.5194 | -0.0017 | [-0.0127, +0.0094] | 47/96 |
| Rover | +0.4863 | +0.3641 | +0.1222 | [+0.0560, +0.1932] | 55/96 |
| Tilting tray | -0.8216 | -0.7842 | -0.0375 | [-0.0603, -0.0148] | 39/96 |
| Overhead crane | -0.8490 | -0.8399 | -0.0091 | [-0.0383, +0.0234] | 30/96 |
| Connected tanks | +0.6813 | +0.6537 | +0.0277 | [+0.0120, +0.0445] | 56/96 |
| Reaction wheel | -0.6150 | -0.5275 | -0.0875 | [-0.1348, -0.0407] | 30/96 |
| Center | +0.8162 | +0.7866 | +0.0296 | [+0.0156, +0.0436] | 260/384 |
| Ring | +0.5009 | +0.4033 | +0.0976 | [+0.0724, +0.1226] | 280/384 |
| After reversal | +0.3429 | +0.2701 | +0.0728 | [+0.0475, +0.0977] | 263/384 |
| Ring feedback benefit | +0.8533 | +0.7180 | +0.1354 | [+0.1087, +0.1615] | 292/384 |
| Moving goal | +0.3439 | +0.3592 | -0.0153 | [-0.0463, +0.0159] | 43/96 |
| Moving feedback benefit | +0.0860 | +0.1135 | -0.0275 | [-0.0631, +0.0070] | 41/96 |
| Tanks after target swap | +0.5686 | +0.5716 | -0.0030 | [-0.0229, +0.0166] | 49/96 |
| Tanks after target swap, 40 ms delay | +0.5182 | +0.5447 | -0.0264 | [-0.0668, +0.0050] | 41/96 |
| Seven bodies with 40 ms delay | -0.0244 | -0.1359 | +0.1115 | [+0.0963, +0.1270] | 439/672 |
| Telescoping arm, 40 ms delay | +0.2762 | -0.1840 | +0.4603 | [+0.4051, +0.5166] | 93/96 |
| Reaching arm, 40 ms delay | +0.1147 | +0.0023 | +0.1124 | [+0.0672, +0.1562] | 73/96 |
| Planar drone, 40 ms delay | -0.8622 | -0.8576 | -0.0046 | [-0.0091, -0.0001] | 38/96 |
| Cart and pole, 40 ms delay | -0.1853 | -0.2279 | +0.0426 | [+0.0080, +0.0784] | 49/96 |
| Tracker, 40 ms delay | +0.5924 | +0.4792 | +0.1132 | [+0.0979, +0.1281] | 91/96 |
| Quadcopter, 40 ms delay | -0.5360 | -0.5132 | -0.0228 | [-0.0371, -0.0080] | 34/96 |
| Rover, 40 ms delay | +0.4292 | +0.3498 | +0.0794 | [+0.0236, +0.1389] | 61/96 |
| Tilting tray, 40 ms delay | -0.8805 | -0.8529 | -0.0276 | [-0.0455, -0.0091] | 34/96 |
| Overhead crane, 40 ms delay | -0.7224 | -0.6664 | -0.0559 | [-0.1212, +0.0106] | 34/96 |
| Connected tanks, 40 ms delay | +0.6382 | +0.6276 | +0.0106 | [-0.0126, +0.0317] | 54/96 |
| Reaction wheel, 40 ms delay | -0.5543 | -0.5444 | -0.0100 | [-0.0409, +0.0238] | 38/96 |

Removing one body from the primary mean leaves the following changes.

| Omit | Ordinary | 40 ms |
| --- | ---: | ---: |
| Telescoping arm | +0.0456 | +0.0534 |
| Reaching arm | +0.0583 | +0.1113 |
| Planar drone | +0.0810 | +0.1308 |
| Cart and pole | +0.0814 | +0.1230 |
| Tracker | +0.0785 | +0.1112 |
| Quadcopter | +0.0815 | +0.1339 |
| Rover | +0.0608 | +0.1168 |

## Can this exact file run in real time?

The selected file missed 0 of 4,000 warm controller
deadlines on Intel(R) Core(TM) i7-14700K with one pinned logical CPU. Each layout
used 128 observations to fill memory and 50 warm-up cycles before 1,000
measured decisions. The 80 ms check includes generating proposals,
choosing a command and observing its consequences. Simulator physics
is separate. Including it gave 0 late loops. Among four first
decisions, 0 exceeded 80 ms. These extra measurements are
diagnostics. Other hardware and system loads can change timing.

| Layout | First ms | Median ms | p99 ms | Maximum ms | Misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rover | 4.5575 | 4.0604 | 4.7945 | 5.8581 | 0 |
| Arm | 9.2619 | 4.9123 | 7.7103 | 9.0242 | 0 |
| Quad | 24.0002 | 19.9892 | 32.0616 | 33.9305 | 0 |
| Generated | 16.0589 | 22.4892 | 32.1149 | 44.7267 | 0 |

A separate CPU diagnostic briefly shared the timed core, using about
0.65 seconds of CPU time during the first run. The decision above
keeps all first-run measurements. After moving the other process we
repeated the same test once as a sensitivity check. The
[repeat](./data/gpu-file-repeat.json) had 0 missed deadlines in
4,000 warm decisions. The slowest took 44.423 ms.

## Frozen controller identities

| Model | Fit | File setting | SHA-256 |
| --- | ---: | --- | --- |
| Large original, Adaptive 8/16, fit 341 | 341 | `large-original/adaptive` | `78a1bee8bad33a13e3d405206b605eceb85e353dc389fd590cb247bfeddc7834` |
| Adaptive 341 | 341 | `adaptive` | `b8b628fa8778b0ca329be925d2dc8e05cae639bac6d555b9ebb389ba14c2a7d5` |
| Fixed 460 | 460 | `fixed8` | `2c4b62f070dc060c314459e4bfc5ac32ed30722b48f8fb8faf0abded390048fa` |

[Saved visits](./data/gpu-file-confirm.json) · [Raw timings](./data/gpu-file-latency.json) ·
[Runner](../../lab/continual/attention/gpu_file_confirm.py) ·
[Checks](../../lab/continual/attention/gpu_file_results.py)

Check with `.venv/bin/python -m lab.continual.attention.gpu_file_results --check`.
