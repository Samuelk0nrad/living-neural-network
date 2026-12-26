# What the same controller can learn from longer lives

[Round 12](README.md) · [Local teaching](local-teaching.md) · [All generated flights](course-results.md) · [Arm reaches](arm-keep.md) · [Four-device experiment](four-device-design.md)

These are exploratory simulations. Each comparison here starts from fit 1241. The 96 starts measure variation between flights for those weights. They cannot establish how often training succeeds. No result here can change the earlier [locked selection](demo.md).

## Give a correction time to matter

One short flight can end before a bad decision becomes visible. In the first comparison each update uses 16 lives and 48 consecutive packets per life. One packet spans 40 ms. The shared controller gets 3,072 updates in every condition. In the row named `rattle`, a training-only search over eight packets supplies labels every two packets when the whole search fits. The label weight falls away during training. The student acts throughout. Its saved weights have no access to the search or to the vehicle's wiring.

At 12 readings, compare these schedules on the same generated starts.

| Schedule | Clear through 20 s | Stable for the last 19 s |
|---|---:|---:|
| Fresh life each update, `course-alone-a` | 1/96 | 0/96 |
| Four windows from the same world, restarting the body and memory at each boundary, `course-restart-a` | 3/96 | 0/96 |
| Carry the body, queue and memory through four windows, `course-flight-a` | 66/96 | 2/96 |

The last comparison holds the number of worlds and update windows fixed. It changes what states the learner sees and how much history it has. The gradient still ends after each 48-packet window. This supports continuing practice through difficult states. It leaves open how much credit goes to physical continuity and how much to recurrent memory. At evaluation replacing all four commands by their mean dropped the 66 clear flights to four.

## The cost of specializing

Alternating 12 and 38 readings in `course-twin-a` gave 37 and 41 clear flights respectively. Narrow-only practice yielded 66 and zero. Another 4,096 updates on the narrow interface gave `follow-slim-a-fade` 91 clear flights, including 28 continuous holds, at 12 readings. At 38 readings it cleared four with no continuous holds.

We also continued the narrow model on alternating widths for the same 4,096 updates. On the exploratory `practice` row, 92 of 96 at **each** width remained clear. Twenty-four and 21 stayed inside the strict limits for every sample after the first second. The matching `plain` continuation without further teaching still cleared 88 and 91. This control also started from a model taught during its first phase. It does not answer whether the initial teaching can be skipped.

The starting model held 57 of 106 arm targets through the last second. The narrow continuation held one. The alternating model held [one of 106](arm-mixed.md). Its other three training variants held zero to two. The improvement across sensor counts on the same simulated vehicle did not carry over to reaching. Including other bodies from the start in `course-broad-a-rattle` preserved 49 holds but cleared only seven narrow flights. These mixes devote fewer updates to flying the 3D craft. Check both retention and exposure before attributing the tradeoff to a capacity limit.

## Original simulator cross-check

We also ran the same frozen weights in the [original quad simulator](native-results.md). Each width has 32 launches, each run once with no motor delay and once with a 40 ms delay. These are 32 paired starts. The generated simulator uses a different set of starts. Neither set is a new training fit.

| Student | Clear for 20 s at 12 / 38 sensors | Strict hold at 12 / 38 |
|---|---:|---:|
| Narrow continuation, `follow-slim-a-fade` | 63 / 0 | 43 / 0 |
| Alternating, `follow-mixed-a-plain` | 61 / 62 | 25 / 24 |
| Alternating, `follow-mixed-a-practice` | 61 / 62 | 39 / 38 |

Each count is out of 64 flights. In the last row the strict hold count falls from 29 to 10 on 12 readings and from 28 to 10 on 38 readings when commands arrive one packet late. The pilot can often avoid contact despite an imperfect hover. These are target-at-launch tests in simulation. Neither wind tolerance outdoors nor real-time hardware control was tested.

## Can the same weights recover a previous skill?

After the alternating course, we continued training `follow-mixed-a-practice` for 6,144 updates. Each cycle includes four windows apiece of narrow 3D flight, wide 3D flight and planar flight, then two windows with a three-joint arm. Each update uses 16 lives. Four rows share the world draws. They differ in whether they receive just reward, additional practice predicting physical effects, a penalty for changing the command, or a weak temporary teaching signal on the 3D flights.

| Training | Arm holds out of 106 | Clear out of 96 at 12 / 38 sensors | Strict hold at 12 / 38 |
|---|---:|---:|---:|
| Start of continuation | 1 | 92 / 92 | 24 / 21 |
| Reward alone | 40 | 87 / 90 | 20 / 20 |
| Also predict effects | 25 | 84 / 82 | 23 / 19 |
| Penalize command changes | 32 | 88 / 93 | 19 / 18 |
| Temporary teaching | 28 | 91 / 94 | 15 / 16 |

The reward-only continuation came closest to the earlier planar parent's 57 arm holds. It touched as many targets as that parent, 65, yet [held 17 fewer](arm-retain.md). Their mean reach rewards differed by only 0.002. Average distance can hide a failure to stay at a target. Replacing the reward-only model's four flight commands by their average left five and four flights clear. Independent motor outputs mattered.

A different control trained at 12 readings for 12,288 updates. Its reward-only row cleared 91 narrow flights and just two wide flights, with five arm holds. The experiments differ in starting weights and schedule. They show which skills coexist in the measured checkpoints. They cannot isolate the effect of adding arm practice or establish a training law with a single fit.

## Hidden changes

Take the same `course-flight-a-rattle` weights. Train two more models for 3,072 updates each, using reward alone with the same seed and schedule. Give one model occasional hidden motor reversals. The second experiences matched steady practice. The test copies a flight at three seconds and changes zero, one or two motor signs. A command already in the queue is delivered unchanged. All counts below include starts that failed before the fork.

| Training | No change, clear to 8 s | One reversal | Two reversals |
|---|---:|---:|---:|
| Steady, `event-steady-a-plain` | 89/96 | 0/96 | 0/96 |
| Reversal, `event-reverse-a-plain` | 92/96 | 42/96 | 10/96 |

Of the 90 launches where both controllers reached the switch, 40 versus zero survived one reversal. Of the 95 that reached it under reversal training, 18 were continuously stable for the last second. The same weights held one arm target. Resisting a change and identifying the changed motor are different abilities. This test alone cannot distinguish them.

A further experiment uses a frozen copy of the starting controller during training. It sees the student's history with previous commands expressed in the original motor coordinates. The training loss compares that copy's command with the student's transmitted command. Both receive the same sensor data. The simulator supplies the mapping only to the loss and reference history. We exclude stopped periods and the first two decisions after the change, when the visible histories may still agree exactly but labels differ. An optional extra weight applies to the next twelve decisions. The references and mappings are absent when the student flies.

### Matched practice from a stronger narrow pilot

Starting from `follow-slim-a-fade`, we repeated the steady and reversal comparison. Both used the same 3,072 updates, 24 lives per update, four windows per visit and training seed 2474000. The plain row received reward only during this phase. All 96 steady-trained starts reached the change, then all 96 made contact after a single reversal. Of 93 reversal-trained starts that reached the switch, 66 avoided contact through the next five seconds. The other three starts had already failed. Forty held for at least one continuous second starting at least one second after the switch. Among 70 starts that had a full hold before the switch and lost it, 35 regained it before contact.

Adding the training copy throughout, emphasizing early recovery, or combining both yielded 51, 32 and 38 clear flights out of 96 after a single reversal. None improved on reward alone. Two simultaneous reversals still left only 15 of 96 starts clear for the reward-only row. These weights also cleared only one of 96 unmodified 38-reading flights. This is a narrow adaptation result.

See [the memory intervention](history-switch.md) and [the wrong-wire test](wire-specificity.md) for what memory contributes in a separate pair of controllers.

## Reproduction

Run `python -m lab.continual.loop.course_summary` for the tables. The command checks each panel's protocol, paired starts and model digests against [the archived training records](local-study/screens). The [launches](local-study/launches) and [reversal traces](local-study/changes) contain the observations used for the summaries. The [student weights](local-study/students) include the highlighted controllers for replay. Use [the arm test](../../lab/continual/loop/arm_keep.py) for retention. Generated and original simulators have different start distributions and are reported separately.

## What survives a return to several bodies?

The [native 20-second check](native-results.md) now includes the four `return-many-a` files. After broader practice the plain row kept 61 of 64 flights clear with 12 readings and 60 of 64 with 38. Requiring a steady hold on every tick after the first second cut those counts to 31 and 30. The preceding `follow-mixed-a-practice` held 39 and 38. In particular, with 40 ms of delay the plain return held only 7 and 4 of 32. The arm hold gain therefore came with a cost. Smoothing raised delayed holds to 13 with 12 readings but only 5 with 38.

The [replay comparisons](trajectory-replay.md) repeat short practice from the same incoming model. The [reversal-age test](reversal-age.md) uses separate students and a five-second recovery window. These tables use different launch panels and different definitions of success.
