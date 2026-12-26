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

## Hidden changes

Take the same `course-flight-a-rattle` weights. Train two more models for 3,072 updates each, using reward alone with the same seed and schedule. Give one model occasional hidden motor reversals. The second experiences matched steady practice. The test copies a flight at three seconds and changes zero, one or two motor signs. A command already in the queue is delivered unchanged. All counts below include starts that failed before the fork.

| Training | No change, clear to 8 s | One reversal | Two reversals |
|---|---:|---:|---:|
| Steady, `event-steady-a-plain` | 89/96 | 0/96 | 0/96 |
| Reversal, `event-reverse-a-plain` | 92/96 | 42/96 | 10/96 |

Of the 90 launches where both controllers reached the switch, 40 versus zero survived one reversal. Of the 95 that reached it under reversal training, 18 were continuously stable for the last second. The same weights held one arm target. Resisting a change and identifying the changed motor are different abilities. This test alone cannot distinguish them.

A further experiment uses a frozen copy of the starting controller during training. It sees the student's history with previous commands expressed in the original motor coordinates. The training loss compares that copy's command with the student's transmitted command. Both receive the same sensor data. The simulator supplies the mapping only to the loss and reference history. We exclude stopped periods and the first two decisions after the change, when the visible histories may still agree exactly but labels differ. An optional extra weight applies to the next twelve decisions. The references and mappings are absent when the student flies.

## Reproduction

Run `python -m lab.continual.loop.course_summary` for the tables. The command checks each panel's protocol, paired starts and model digests against [the archived training records](local-study/screens). The [launches](local-study/launches) and [reversal traces](local-study/changes) contain the observations used for the summaries. The [student weights](local-study/students) include the highlighted controllers for replay. Use [the arm test](../../lab/continual/loop/arm_keep.py) for retention. Generated and original simulators have different start distributions and are reported separately.
