# Does practice with the wrong history help after a motor reversal?

[Round 12](README.md) · [Visits](local-study/visits/visits-stale-26.json.gz) · [Training record](local-study/screens/stale-mix-a.json.gz)

In the first two seconds after a reversal, both controllers trained with another life’s history lost less reward than their matched controls on average across three bodies. This held for both delays and both kinds of reversal. **All four continuations scored below the parent on flight and on the eight-body average.**

With no delay, reversing all motors changed mean reward by -0.0618 for Mixed and -0.2744 for the parent. Mixed finished 1/24 flights without crashing, compared with 7/24 for the parent. The reversal advantage also varied by body. With 40 ms delay, reversing one arm motor changed reward by -0.0383 for Stale and +0.0403 for Plain.

One training seed (2410000) was used for all four continuations from [long_run 1241](flight-budget/models/long_run-1241.npz), each with 1,536 goal updates. Plain (ordinary in the archive) used reward alone. Gentle also penalized squared changes in sensor readings with weight 0.25. Stale and Mixed used the Plain and Gentle objectives respectively, but one in four training lives began with the final recurrent state of another life.

Each frozen controller and the zero-command reference used the same 24 public starts per body and delay (5200000–5200023). Each visit lasted 20 s with commands every 40 ms. Test visits began fresh. The results are consistent with learning to discount misleading history. They cannot identify the internal mechanism or show that another training seed would repeat the gains.

Within each delay, the first table gives mean reward over undisturbed visits, weighting bodies equally. Flight uses direct rotor control. Clear counts flights without a crash out of 24. Crashes include repeats after relaunch.

At 10 s the arm, tracker and rover each branched from the same state and command queue. The second table averages reward from 10 to 12 s. All and One reverse all motor signs or one sign. Each change subtracts that controller’s undisturbed reward over the same seconds. Zero illustrates why a small change alone need not mean good control.

The final table subtracts matched controls within each start. The last two columns compare the changes after reversal, so positive means a smaller loss or a larger gain. Parentheses count positive differences out of 24 after averaging the relevant bodies within each start.

## 0 ms motor delay

| Controller | Mean | Polar | Tray | Flight | Arm | Tracker | Rover | Arm2 | Arm4 | Clear | Crashes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| long_run-1241 | +0.4796 | +0.8645 | +0.5822 | +0.2214 | +0.2431 | +0.8829 | +0.3820 | +0.3861 | +0.2747 | 7 | 57 |
| plain | +0.3258 | +0.7834 | +0.3307 | -0.4187 | +0.3452 | +0.8579 | +0.1439 | +0.3383 | +0.2259 | 1 | 172 |
| gentle | +0.2715 | +0.7241 | +0.1067 | -0.0990 | +0.2134 | +0.7676 | -0.0813 | +0.3315 | +0.2089 | 6 | 97 |
| stale | +0.4558 | +0.8749 | +0.7209 | -0.4442 | +0.3076 | +0.8717 | +0.6237 | +0.3903 | +0.3016 | 0 | 138 |
| mixed | +0.4646 | +0.8373 | +0.5593 | -0.4124 | +0.3133 | +0.8709 | +0.6732 | +0.5093 | +0.3658 | 1 | 130 |
| zero | -0.7620 | -0.6888 | -0.7468 | -0.8526 | -0.7728 | -0.4073 | -0.8575 | -0.8850 | -0.8850 | 0 | 216 |

| Controller | Undisturbed | All | All change | One | One change |
|---|---|---|---|---|---|
| long_run-1241 | +0.4933 | +0.2188 | -0.2744 | +0.2873 | -0.2060 |
| plain | +0.4554 | +0.2219 | -0.2335 | +0.3191 | -0.1363 |
| gentle | +0.1971 | +0.1067 | -0.0904 | +0.0755 | -0.1216 |
| stale | +0.5973 | +0.5050 | -0.0923 | +0.5620 | -0.0353 |
| mixed | +0.5650 | +0.5032 | -0.0618 | +0.5377 | -0.0273 |
| zero | -0.7070 | -0.7070 | +0.0000 | -0.7070 | +0.0000 |

| Paired difference | Mean | Flight | All | One |
|---|---|---|---|---|
| stale − plain | +0.1300 (19) | -0.0255 (13) | +0.1412 (19) | +0.1010 (16) |
| mixed − gentle | +0.1931 (20) | -0.3134 (8) | +0.0287 (16) | +0.0943 (16) |

## 40 ms motor delay

| Controller | Mean | Polar | Tray | Flight | Arm | Tracker | Rover | Arm2 | Arm4 | Clear | Crashes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| long_run-1241 | +0.4115 | +0.7322 | +0.7356 | +0.0039 | +0.2414 | +0.8632 | +0.3338 | +0.3982 | -0.0164 | 0 | 67 |
| plain | +0.2575 | +0.6988 | +0.4985 | -0.6975 | +0.2203 | +0.8204 | +0.1885 | +0.2744 | +0.0563 | 0 | 214 |
| gentle | +0.3075 | +0.7012 | +0.1931 | -0.5185 | +0.3683 | +0.8390 | +0.1736 | +0.5366 | +0.1670 | 1 | 169 |
| stale | +0.3442 | +0.7919 | +0.6479 | -0.7126 | +0.2496 | +0.8621 | +0.5615 | +0.3213 | +0.0323 | 0 | 188 |
| mixed | +0.3561 | +0.7177 | +0.4032 | -0.6327 | +0.2643 | +0.8571 | +0.5690 | +0.4070 | +0.2633 | 0 | 172 |
| zero | -0.7620 | -0.6888 | -0.7468 | -0.8526 | -0.7728 | -0.4073 | -0.8575 | -0.8850 | -0.8850 | 0 | 216 |

| Controller | Undisturbed | All | All change | One | One change |
|---|---|---|---|---|---|
| long_run-1241 | +0.3800 | +0.0843 | -0.2957 | +0.1395 | -0.2405 |
| plain | +0.3528 | +0.1903 | -0.1625 | +0.2402 | -0.1126 |
| gentle | +0.4199 | +0.1061 | -0.3139 | +0.1964 | -0.2236 |
| stale | +0.5676 | +0.4544 | -0.1131 | +0.4802 | -0.0874 |
| mixed | +0.5324 | +0.4112 | -0.1212 | +0.4521 | -0.0803 |
| zero | -0.7070 | -0.7070 | +0.0000 | -0.7070 | +0.0000 |

| Paired difference | Mean | Flight | All | One |
|---|---|---|---|---|
| stale − plain | +0.0868 (18) | -0.0150 (11) | +0.0494 (15) | +0.0252 (13) |
| mixed − gentle | +0.0486 (15) | -0.1142 (12) | +0.1927 (20) | +0.1433 (17) |

Offline check of 4,032 archived rows, including branches. Run `python -m lab.continual.loop.history_practice` to validate and print this report without replay.
