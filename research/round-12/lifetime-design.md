# How long should one experience last?

Recorded on 25 December, before training the five continuations or measuring their parent on the new starts. This is a new test motivated by the [short and extended practice results](practice-length-design.md). The [separate gradient test](exposure-design.md) remains unchanged.

## Question

A model can succeed at the start of an encounter and struggle after it has to live with the consequences of its own decisions. Does the same network learn better sustained control if it encounters those states during training? Can a mix of lengths preserve performance near the start as well?

Long visits could also hurt. They may keep the controller in an unrewarding part of the world for most of its experience. [Evidence on exploration and resets](research.md) motivates keeping a short control and measuring recovery.

## What changes during learning

Use the eight existing Wider + longer models, runs 1240–1247. Each already completed 8,192 physics, 24,576 goal and 12,288 online updates. Clone each parent's weights for five treatments. Keep the 399,880-parameter cell, all inputs, costs, attention, objectives and motor outputs identical. The network gets no duration indicator, countdown, extra memory or reset signal.

Each update contains 16 independently drawn backgrounds. A background specifies one body with a sensor layout and motor wiring for 4,096 ticks. Only the times at which the pose and controller restart vary between treatments.

| Practice | Ticks per visit | Seconds | Visits per update |
| --- | ---: | ---: | ---: |
| Short | 64 | 2.56 | 1,024 |
| Medium | 256 | 10.24 | 256 |
| Long | 1,024 | 40.96 | 64 |
| Very long | 4,096 | 163.84 | 16 |
| Mixed lengths | All four | Equal time per length | 340 |

Mixed lengths contain 256 short, 64 medium, 16 long and four very long visits every update. Randomly keep a quarter of the 16 entire streams intact. Split the rest into four pieces each, keep a third, then repeat with a half and finally keep all remaining short pieces. Shuffle the pieces within each background. Balance elapsed time so a single long visit cannot overwhelm the mixture. The randomization uses no information about the agent or its performance.

- Every treatment gets exactly 240 AdamW updates, 3,840 background draws and 15,728,640 simulated ticks per run. That is about 174.76 hours of simulated time at 40 ms per tick. The learning rate starts at 0.000175 with the usual cosine schedule. There are four unique layouts on a six-entry cycle. They occur equally often across treatments.
- Stream ID 1220000 plus fit determines each draw. CPU event seed is 100000 times the ID plus the zero-based update number. A separate generator with an offset of 50000 picks reset times. Each block of 64 ticks draws fresh events, perturbations, occlusions, midpoint availability and decision samples. All five treatments see the same draws, world parameters, stabilization category, quotes and external goal path. A motor reversal persists across boundaries until another reversal. A drift component reverses before a block if it would otherwise move a target outside the position bounds. Staying inside the box does not guarantee reachability.
- At a reset sample the position appropriate to that body, restore its **original** orientation, clear velocity, drive and pending commands, and initialize the recurrent state, previous observation and feedback exactly as for a new life. The price, goal and current motor sign continue. Other rows carry all physical, sensor and recurrent values. A controller that changes the body's angle can still change its own effective action map. Decisions, realized perturbation effects, messages and the states reached are free to differ.
- Stop derivatives every 64 ticks in every treatment. Keep the weights fixed across all 64 blocks. Backpropagate each local loss at its original scale, average the resulting parameter gradients, apply one common norm limit of 0.5 and take one optimizer step. Averaging the loss before each backward pass would alter how strongly the local derivative limits bind. Log the fraction of updates clipped and the mean multiplier for each group of twelve. The second reward column in the training history averages the final eight ticks of **each block**.

## Evaluation fixed before fitting

Freeze the five treatments, their untouched parent and the original smaller Longer model. For every run use eight fresh starts, beginning at 1230000 plus eight times the zero-based run index. Pair them on the seven main and four additional native bodies and both 0 and 40 ms motor delays. Each visit lasts **655.36 seconds**, four times the longest supervised life. Use the ordinary requested readings at price 0.25, with fresh packets available. The physics runs throughout. Keep natural crash recoveries, including their costs. Never clear controller state at the measurement boundaries.

Save cumulative results at 2.56, 10.24, 20, 40.96, 163.84, 327.68 and 655.36 seconds, the exact schedule of extra readings and a digest over both commands, interval reward and calls. Rerun the first 20 seconds from a fresh start and require exact equality of all eight recorded metrics and every call. Independently replay the full visit and require exact equality of scores, schedule and digest. Pair the time horizons within each visit. Longer holds do not create extra independent observations.

The primary outcome is reward across the entire 655.36 seconds, equally weighted across main bodies, delays and starts. Compare each of the four longer or mixed treatments with the short continuation. Use eight paired differences per comparison, 20,000 paired bootstrap resamples with seed 12009, a one-sided exact sign test on non-ties and Holm adjustment over four comparisons. Require positive mean, lower interval endpoint above zero and adjusted p below 0.05. Passing supports an effect of practice length **within this design**.

Secondary measures describe performance in the first 20 seconds, the last 327.68 seconds, individual bodies, crashes per minute, request rates, extra bodies and differences against both original controllers. Also run the frozen networks through the established eight-second transfer tests on 14 standard and six larger MuJoCo tasks with fresh paired starts beginning at 1231000 and 1232000 respectively. Equal-weight tasks within each suite. These diagnostics cannot qualify a new default controller or select a winner for the primary test.

## Interpretation

This varies both physical and recurrent continuity. It includes a real cost of long practice, fewer fresh positions. It does not isolate a particular memory mechanism, extend gradient credit past 2.56 seconds or demonstrate learning during deployment. Its update size, total training and world refresh process differ from the separate 256-tick experiment. Compare the arms **within** this test. Any claim that longer practice fixes the width gap needs a comparison against the smaller controller as well as against short practice.

[Training](../../lab/continual/loop/lifetime.py) · [Continuous worlds](../../lab/continual/loop/lifetime_training.py) · [Evaluation](../../lab/continual/loop/lifetime_eval.py) · [Review](review.md) · [Reproduction](reproduce.md)
