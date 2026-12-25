# Do the viewer controllers keep control after the first round?

Recorded on 25 December before running any of the 96 starts below. We had seen the [earlier twenty-second comparisons](frequency-fixed.md), the [failure-count correction](stability-design.md) and long visits with different controllers or reading schedules. This is a follow-up on the actual frozen files. It does not change the default controller or the original qualification criteria.

## Why measure this?

A viewer can watch a good first round, leave the same body running, then see several failures. A high score can also come from better recovery after a crash. We want to know how long the first uninterrupted stretch lasts and how ordinary reward evolves as the controller stays in the same world. These are separate questions.

## Match the real viewer

Use the seven main bodies, both original motor delays (0 and 40 ms) and fresh seeds 1260000–1260095. Each file gets the same 96 starts per body and delay. Use the actual viewer pilot in frozen mode. Continue eight consecutive rounds of 250 frames, each 80 ms, on the same body. Preserve the environment, pending motor commands and controller history exactly as the viewer does. Native falls and crashes still incur their usual recovery and physical restart. No experimenter resets, motor reversal, user input or hidden goal intervention. Each pilot runs independently.

| File | Role |
| --- | --- |
| Fit 460 | Current default |
| Rank | Earlier learned scorer |
| Joint | Short physics, goal and online practice |
| Mixed | Earlier installed goal mixture from a separate seed |
| Long | Four times the initial training budget |
| Long Mixed | Long with hidden changes in 20% of extra practice lives |
| Long Changing | Same Long parent and extra practice budget, with changes in 60% |

The two earlier controllers choose from their native menus every 80 ms. The five direct controllers issue commands every 40 ms. The comparison measures each complete controller as served. It cannot attribute a difference between the two families to the architecture alone. All weights, the viewer settings and the two files behind Rank must match their previous identities. Check the first window on previously archived starts and check a second round against the actual viewer. Record action and observation-outcome fingerprints for exact replay.

## Outcomes and uncertainty

The primary outcome is mean reward over seconds 80–160. Each body and delay has equal weight. Estimate the three paired advantages of Long Changing over Rank, Fit 460 and Long Mixed in one family. Form twelve blocks of eight matched starts. Use the existing [paired analysis](../../lab/continual/loop/statistics.py) with a 95% block bootstrap interval and a one-sided sign test adjusted by Holm over three comparisons. Require positive gain, a positive lower bound, at least ten positive blocks and adjusted p below 0.05. These blocks vary starts for fixed files. They cannot establish variation across training runs.

Also show the first 20 seconds, each subsequent round, the whole 160 seconds and each body's mean. Changes within a run can reflect an altered world as well as an altered neural state. The [memory intervention](history-design.md) tests the two more directly.

On the cart and pole, quad and raw drone, record the first frame reporting a fall or crash and the number of events in each round. Report time through the end of that frame, or 160 seconds if no failure occurs. This restricted mean can overstate time to the first event by up to 80 ms. Report event-free fractions through 20, 80 and 160 seconds separately, including failures in the final frame. Count later events even after a physical restart. These measures are descriptive. A body with no failure mechanism must never contribute artificial survival time.

Every recorded visit must replay exactly. Reproduce the arrays from the frozen files and check both the score records and trace digests. No training, new controller logic or additional input to the network is part of this test.

## Clarification after implementation review

The pilot instances and controller state are separate. Fit 460 and Rank generate the **same menu values** from the same seed, visit, dimensions and sampling procedure. Direct controllers have no menu. The trace fingerprint covers both commanded actions for a direct controller, the sampled options for a menu controller, each 80 ms frame's initial readings and frame reward. It does not record the direct controller's intermediate sensor packet separately. The clarification changes no experiment, statistic or threshold.
