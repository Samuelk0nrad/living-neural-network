# Which physical experience transfers, and which previous skills survive?

[Physical practice](coverage-design.md) · [Blind transfer](blind-design.md) · [Flight measurements](flight-design.md) · [Overview](README.md)

## Why run this follow-up?

A collaborator's small experiment with longer histories suggested that the training simulator might omit an important kind of motion. Their separate, early pilot let our team check that its gains were real on a second set of starts. We then changed the parent, training worlds, and schedule for the registered coverage experiment. The first independent training block had begun its official evaluation when we wrote this follow-up. We used the **development** measurements below to set priorities. All follow-up starts and both sealed bodies are unused at registration. This is a new family of questions. Nothing here changes the hypotheses or the preselected candidate in the earlier studies.

One parent, fit 1240, on 24 development starts 1280000–1280023. Visits last 20 seconds. Entries on each side of a slash show 0 and 40 ms motor lag respectively. The last three columns average both delays. Larger rewards are better.

| Practice | Planar reward | No crash | Crashes | Polar | Arm | Tray |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | −.854 / −.855 | 0 / 0 | 259 / 270 | .853 | .329 | .672 |
| Familiar | −.845 / −.852 | 0 / 0 | 253 / 271 | .782 | .317 | .514 |
| Fresh | −.715 / −.822 | 0 / 0 | 136 / 179 | .717 | .267 | .131 |
| Continuous | −.642 / −.812 | 1 / 0 | 111 / 183 | .724 | .277 | .234 |
| Clear | −.703 / −.816 | 0 / 0 | 146 / 201 | .707 | .248 | −.167 |
| Lag | −.568 / −.746 | 1 / 0 | 112 / 151 | .704 | .287 | .349 |
| Focus | −.044 / −.349 | 10 / 4 | 41 / 72 | .485 | −.109 | −.036 |

Focus gained in flight while sacrificing previous skills. The learning rate alone might be too aggressive, or the half schedule might supply too little useful experience. At 1,024 of 4,096 updates on a longer cosine schedule starting at 0.0004, one development run achieved −.625 / −.773 in flight and .154 on Tray. That early point cannot separate duration from rate. Also, the original training family changed far more than lift. Related mechanisms can help tell us what the network learned.

## Training plan

Keep every independent parent 1240–1251. Continue each original Long Changing file directly. All six continuations use exactly the [Lag](coverage-design.md) draw stream, 80 rows, 64 packets per update, half ordinary practice, 40 ms motor intervals, and the same four-window lives and motor delays on new mechanisms. Each short run has 5,242,880 simulated intervals, each extended run 20,971,520. Every checkpoint has the original 101,640 parameters. Select the last scheduled update. No tuning on evaluation results.

| File | Mechanism on the other half | Updates | Initial rate | Parent penalty |
| --- | --- | ---: | ---: | ---: |
| Lag, existing | Tilt redirects the common force | 1,024 | .0007 | 0 |
| Twin | Direct translation, sprung angular sensor | 1,024 | .0007 | 0 |
| Swing | Translating carriage with a hanging load | 1,024 | .0007 | 0 |
| Gentle | Same as Lag | 1,024 | .0004 | 0 |
| Extended | Same as Lag | 4,096 | .0004 | 0 |
| Preserve | Same as Lag | 4,096 | .0004 | .1 |
| Varied | Repeating groups of Tilt, Twin, Tilt, Swing | 4,096 | .0004 | .1 |

**Twin and Swing** use the original thrust distribution, signs, drag, balance, travel limits, calibration, velocity, target, delay queue, recovery, sensor order and reward. Vertical force always points up. A 0.1 m scale converts the differential angular drive to direct lateral acceleration. Twin's sprung angle responds to that drive and stays visible to the controller. It cannot change the force or trigger a fall. Consequently this contrast changes the failure criterion as well as the coupling. Swing suspends 20% of the moving mass on a 0.6 m rigid rod from the carriage. The coupled equations include the reaction on both axes and pivot friction. The angle measures deflection from downward vertical. Excessive swing ends an attempt. Position, travel and score refer to the carriage. There is no separate payload collision. Neither world copies the test environment.

**Preserve and Varied** penalize mean squared differences between the student's issued motor commands and those of a frozen copy of its own parent on ordinary generated batches. Both receive the student's actual delivered packets, noise, action and decision history. The parent maintains independent recurrent state, follows the student's sampled call schedule, and creates no extra environment. Its commands never drive the body. The loss can still act through the student's earlier states, motor requests and physics. The parent receives no gradients and is discarded after training. The experiment controls optimizer steps and environment experience. Behavioral rehearsal costs extra forward passes.

We chose 0.1 from an independent gradient check using short practice runs from fit 1240. On eight generated layouts after four or twenty rig-only updates, it changed the median gradient vector by about 20% or 41% of its original norm. At 0.5 the changes were 96% and 126%. This is a scale check. The chosen value still dominated one layout. A penalty can also preserve past errors, and a missed old state receives no protection. [CLEAR](https://proceedings.neurips.cc/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html) motivates the behavior term alongside continued practice. Our implementation uses generated histories and a fixed training reference.

## Measurements and decisions

Use 96 new starts per body and delay. The eight consecutive starts in each block belong to one independent parent. The native panel begins at **1400000**, the 14 outside tasks at **1410000**, the six larger ones at **1420000**. Use Long Changing, Lag, Focus and all six new continuations on every panel, alongside Rank on native tasks, zero commands throughout and privileged references where available. Record all 11 native bodies, both delays, the original 21 protection checks, hidden goal reversals, 20 and 60 second planar flight outcomes, command and initial observation checks on the two outside suites, and exact replays.

All endpoints below are equal means over the two delays, starts and listed bodies within a block. Use the same 20,000 paired block resamples with seed 12009 and one-sided exact sign tests dropping ties as in [coverage](coverage-design.md). Treat the following eight comparisons as one Holm family. Require ten positive blocks, a positive lower endpoint and adjusted p below .05. Two-sided intervals are marginal.

1. Does practicing tilt help planar flight more than the directly translating Twin? Lag minus Twin on 20-second planar reward.
2. Does practicing a suspended load also help flight? Swing minus Twin on planar reward.
3. Does practicing tilt help other coupled mechanisms? Lag minus Twin on the mean of crane and cartpole.
4. Does the smaller step protect old skills? Gentle minus Lag across the ten native bodies other than planar flight.
5. Does more experience improve flight? Extended minus Gentle on planar reward. The whole cosine schedule stretches, including the number of updates near the starting rate.
6. Does keeping past behavior help old skills? Preserve minus Extended on the ten other native bodies.
7. Does broadening mechanics improve old skills? Varied minus Preserve on the ten other native bodies. Varied also spends less time on tilt.
8. Does that breadth help the second simulator? Varied minus Preserve on the mean of the 14 standard outside tasks.

The averaged endpoints can hide particularly bad losses. Keep the ten individual paired lower bounds above −.05 against the parent as a separate retention requirement, along with the original 21 checks against Rank. Report both delay-specific margins against zero and the parent on the quad. Show crash counts, crash-free visits and time at risk on the planar aircraft, along with results at each delay in each simulator. A better average alone never triggers adoption. Comparisons among additional candidates on the [sealed tasks](blind-design.md) are exploratory, including any candidate with a better observed score than Lag. This experiment makes no claim about operating real hardware.
