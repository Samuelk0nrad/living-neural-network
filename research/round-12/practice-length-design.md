# Follow the same simulated worlds for longer

In [the width experiment](capacity-design.md), each final training visit lasts 64 × 40 ms. A test lasts 500 × 40 ms. An independent reviewer saw a change over time in [when networks requested readings](cadence-design.md). An exploratory replay of the first six available pairs (1240, 1241, 1244–1247) then found that the wider model led over 2.56 seconds yet trailed over 20 seconds, **inside the training simulator**. This suggested testing the duration of a life before attributing the wider model's difficulties to differences between simulators.

## What stays the same

Reuse all eight pairs of Longer and Wider + longer checkpoints and the three [training variations](refit-design.md). The [length intervention](exposure-design.md) adds three more continuations from the original wide online weights, for eight controllers in total. Keep weights frozen and use the exact online training transition on a CPU. Use 80 fresh lives per layout in each fit. One six-batch cycle covers four sensors and two motors, two and two, five and one, eight and two, then the first two layouts again. This preserves the training mixture. Compare 480 matched worlds per fit. Seed the CPU generator with 87370000 + fit. Make the ordinary price draw and replace it with 0.25. Deliver every requested reading. These settings match the timing comparison.

Generate the original 64 ticks. Keep the same physics, hidden state, body, goal, observations and random tapes. Add 436 ticks of identical dynamics with a second generator seeded by 87380000 + fit. Append noise, command draws and request and arrival draws in that order. The ordinary goal drift, boundary collisions, occlusions, switches and reversals scheduled during generation still apply. The extension schedules no extra events. Frequency and time since an event therefore change with age. No age or end signal reaches the controller.

First run the short visit separately with the auxiliary losses enabled. Then run the extension without measuring the auxiliary losses. Confirm every individual reward and request through step 64 is identical to the separate run. The same code computes the return, updates and sensor delivery in training and in both replays. Store the identity of the checkpoint and a digest over the extended worlds and their random draws. Require an exact common digest across controllers for each fit. Rebuild and compare all stored measurements on replay.

## What the numbers mean

Use physical reward before the call fee, and the fraction of optional midpoint calls requested. Save eight periods with tick boundaries 0, 64, 128, 192, 250, 320, 384, 448 and 500. Combine them in proportion to duration. Show the first 2.56 seconds, the full 20 seconds and the last ten seconds. Give each training seed equal weight. Check two overlapping subsets. One excludes continuous target drift but can still include a discrete goal change. The second keeps only stabilization worlds with a fixed target at the origin.

The first six results informed this check. It measures generalization over time. Later observations, the age of memory and the kinds of states visited all change together. A drop in requests could be a cause or an effect. A change in the relationship between widths over time would motivate a direct training intervention. It cannot establish that intervention works.

[Code](../../lab/continual/loop/practice_length.py) · [Results](practice-length.md) · [Reproduction](reproduce.md)

## What if later readings were always available?

The first six repeated tests included 917 stabilization lives. Over their last ten seconds Longer scored +0.146 and the wider controller +0.024. That observation prompted a separate [reading intervention](later-readings.md) on the original two widths and all eight pairs. The effect of extra learning remains separate from this test. Use exactly the same weights, quotes and generated worlds as the initial measurement.

Keep every actual request through 64 physical ticks. Starting with the next interval, change just the comparison draw for the simulated midpoint. A value of −1 guarantees every comparison succeeds. A value of 1 guarantees it fails. Neither value reaches the neural network. All other random draws stay in place. Check every prefix tick and request against its independent short run, then check every later call count. Also let the same worlds evolve under zero commands from the start to measure passive stability.

Report mean physical reward during the last ten seconds after first averaging within each fit. Compare the forced schedule with each controller's ordinary requests. This is exploratory. A forced call can change subsequent state, control, observations, elapsed time and feedback. The cost and number of calls differ. The test can reveal the effect of this intervention. It cannot say that the controller should follow a fixed schedule, or isolate the value of information from computation.

[Intervention code](../../lab/continual/loop/later_readings.py)
