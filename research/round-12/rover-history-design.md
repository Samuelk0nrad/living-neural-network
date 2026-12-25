# Why do the rover's commands become extreme?

[Practice design](coverage-design.md) · [Refinements](refinement-design.md) · [Restart schedules](restart-design.md)

An independent collaborator spotted a large fall in rover reward while we were testing flight. In their development run, the rover turned much more and the motors often reached nearly full power. I checked the first four training runs. Average reward on the original rover starts fell from +.636 for Long Changing to +.148 for Lag and −.605 for Focus. This is a retrospective diagnosis. We chose the body after seeing those scores. No result here qualifies a new model.

## Separate changed commands from changed experience

Run the following comparison for Long Changing and each continuation below. Use the same 12 fits, eight starts per fit from 1300000 to 1300095 and two motor delays as the [physical practice test](coverage-design.md). Pair every continuation with its own parent.

1. Let the parent drive for 20 seconds. Record the input to each of its 500 neural updates, including observations, earlier commands, feedback, timing, price and random draws.
2. Let the continuation drive autonomously from the same start. Measure its reward, motion and commands. Compare the first update with the parent's inputs. Check the noise and timing throughout.
3. Recompute the continuation's answers to the parent's recorded inputs in chronological order. Carry the continuation's own neural state throughout. The prior command in each packet is what the parent actually issued. The continuation cannot influence these inputs. Never send these diagnostic outputs to a body, score them as a policy or supply later measurements.

The parent must exactly reproduce its own commands. Replaying a continuation on the parent's history tests how different its commands would be with the same evidence. If it produces extreme commands even then, a change in the weights suffices on those histories. If the autonomous rate rises further, the different histories also matter. The second difference combines changes in sensors, feedback and previous commands. These histories cannot tell us which change caused the effect, or whether the same responses would occur on another body.

## What to measure

- Record the mean reward and squared motor command, the fraction of all issued motor components with absolute value strictly above .95, and total absolute heading change in turns. Measure turns every 20 ms while allowing for wraparound. They include steering through curves. Distinguishing a spin in place requires position data too.
- Report command saturation on the parent's inputs and the mean absolute deviation of those commands from the parent's. Count both motors on every interval, including the final command still in the queue at 40 ms delay.
- Include the parent, Familiar, Lag, Focus, Extended, Preserve, Varied, Ramped and Matched sum. Report the two delays separately and together. Give descriptive paired intervals with one independent unit per training fit. Reconcile all overlapping autonomous reward and power measurements against the original archive. Save input and output digests and replay every file.
- Expand the [development curves](development.md) to all eleven bodies on the same 24 previously used starts. Show saturation and reward by delay for every saved intermediate point and the six existing weight mixtures. Keep all original flight measures and the three original transfer columns.

Saturation describes an output. It does not measure a learning gradient. A controller can need a strong command. A drop in saturation by itself is not evidence of better control. These measurements add no rules, hidden inputs, extra training targets or deployment logic. None of these starts belongs to the sealed test.
