# Does it matter which experiences share an update?

[Short branch test](practice-order.md) · [Original training](coverage-design.md) · [Learning from falls](recovery-design.md)

## Why try it?

In the short branch test, ordinary practice improved its own score in nine of sixteen forks. Four subsequent flight updates erased that gain in six of them. In the reverse direction, one of seven early flight gains disappeared. We have also seen five of the twelve original coverage blocks and one longer development run. More focused flight experience often cost ordinary control and goal adaptation. We cannot tell from these observations whether the order caused that tradeoff. This study starts again from the same twelve Long Changing parents.

Joint training on recent and replayed examples worked well in [Chaudhry and colleagues' supervised experiments](https://arxiv.org/abs/1902.10486). [Rolnick and colleagues](https://arxiv.org/abs/1811.11682) combined replay and imitation during reinforcement learning. Here both kinds of experience come from the network itself. We can change the grouping without adding a replay store, a teacher or an objective.

## Keep the examples and training budget fixed

Every row uses the same 1,024 optimizer steps, 80 lives per step, 64 intervals of 40 ms per life segment and original Lag schedule. In each group of eight steps, F1 through F4 refer to four consecutive segments on the same 80 rigs, with their recurrent and physical state carried forward. O1 through O4 are independent batches of 80 generated ordinary worlds. The draws, sensor and motor layouts, external events, delays, exploration and availability draws have their original batch identities. The actual actions, rewards and state will diverge as the weights change.

| Method | Sequence of updates in each group |
| --- | --- |
| Lag, existing | F1 F2 F3 F4 O1 O2 O3 O4 |
| Reversed | O1 O2 O3 O4 F1 F2 F3 F4 |
| Alternating | F1 O1 F2 O2 F3 O3 F4 O4 |
| Blended | First 40 rows of F1 and O1 together, last 40 together, then similarly for pairs 2, 3 and 4 |

For Blended, average the two half-batch objectives before the shared optimizer step. Use the same derivative limits per row as in a full batch. Apply the same global gradient norm limit once after combining the two gradients. Each half carries its own state across physical windows. No gradients cross these boundaries. The two interleaved methods put exactly two optimizer steps between consecutive observations of each continuing rig at segment boundaries. In Lag and Reversed there is one. The learning rate follows optimizer position, so order also changes which examples see the highest rates in each group. Blended may take longer because it processes different sensor layouts separately.

Every continuation gets the original AdamW setup and learning-rate schedule, including the same restart from weights with an empty optimizer. No new terms enter the loss. Keep the original treatment of impact observations. Use the scheduled last update for every network. A file exported for evaluation contains one shared recurrent controller with 101,640 parameters.

## What counts as an improvement?

Run the [ordinary, hidden-goal and physical visits](coverage-design.md) and [20 and 60 second flight tests](flight-design.md) on **1440000–1440095**. Each block pairs eight starts with one training seed, 1240–1251. Include Rank, Long Changing, Lag, the three new continuations and the same zero, hover and expert controls as the refinement panel. Verify the 20-second flight prefix and replay all visits. These are familiar bodies on fresh starts. The 19-entry [sealed panel](blind-design.md) remains unchanged.

Use four paired comparisons, each on two endpoints. Compare Reversed with Lag, Alternating with Lag, Blended with Alternating and Blended with Lag. Report the mean reward over the ten bodies other than planar flight, with equal weights for bodies and delays. Separately test the reward in the ten seconds following an unseen goal reversal, with current feedback, averaged across the four families. The test family consists of all eight comparisons. Use twelve paired training blocks, 20,000 paired block resamples with seed 12009, exact one-sided sign probabilities excluding ties and Holm correction. Require a positive mean and lower 95% limit, at least ten positive blocks and adjusted p below .05. Each improvement applies to the named endpoint.

A gain on an earlier skill only counts as retaining it **while keeping flight** if the lower limit for the difference in 20-second planar reward is above −0.05 at **each** delay against the same comparison file. Require this condition for both endpoints. Report which previous bodies individually fail the −0.05 retention margin versus Long Changing. Also report the existing 21 checks against Rank. Show the difference in airborne failure rate and uninterrupted flights. A better average alone cannot qualify a file for the viewer. This study has no promotion rule.

## Amendment before any order training

In a fixed-weight check on a separate stream, changing a matrix calculation from 80 rows to two groups of 40 made some contact times diverge after many recurrent updates. All physical inputs and random draws started identically. Add **Split**, the Alternating schedule using two 40-row calculations of each original batch. Both halves in Split come from the same type of world. Accumulate their equally weighted losses for one optimizer update. The two halves of each simulation carry independent state.

Report Split minus Alternating and Blended minus Split on both earlier skills and both flight delays with descriptive paired intervals. The first contrasts arithmetic at a fixed schedule. The second keeps the batch dimensions fixed while changing which rows the optimizer sees together. The original eight tests stay unchanged. For conclusions about combining experiences, check whether the sign of the improvement survives matching these dimensions. Small changes in how gradients are added can remain. No case enters the sealed comparison.

The same files and starts support a [separate comparison of the learning-rate ramp](restart-design.md). The additional files play no role in the order tests.
