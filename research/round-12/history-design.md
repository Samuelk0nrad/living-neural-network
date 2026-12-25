# Does older memory help the next twenty seconds?

Defined on 25 December after inspecting trajectories of the two unchanged parent models, before intervening at any registered start. This is a diagnostic on the same starts. It supplies no independent confirmation of the decline that motivated it.

## Change one thing in a copy

A bad decision ten seconds ago can leave the body in a difficult state. It can also leave the network in an unhelpful internal state. We can examine the second possibility by keeping the first fixed at the instant of comparison. Use the smaller Longer model and the wider Wider + longer model from [the lifetime study](lifetime-design.md). No training is involved.

On all eight runs, eleven native bodies, two delays and eight starts per run, fork the uninterrupted visit after 2.56, 20, 163.84 and 327.68 seconds. Finish the current pair of 40 ms events and wait until immediately before the next sensor receipt. Measure the next 20 seconds in three copies.

1. Keep all recurrent state.
2. Clear the recurrent tensor once.
3. Rebuild the recurrent tensor from the preceding 2.56 seconds of actual receipt history. Begin the reconstruction 32 intervals before the fork. Set only the recurrent tensor to zero at that earlier boundary. Replay the actual sensor readings, differences, feedback, elapsed times, motor signals, noise, prices and midpoint decisions, always supplying the commands the original controller issued. This preserves the preceding reading, reward and command at the reconstruction boundary.

All three leave the physical world and all other controller variables intact. In particular, the first delayed command is already on its way. The model still receives the correct previous packet, current feedback and time since receipt. Post-intervention readings, commands and requests evolve freely under matching noise and random draws. No reset rule is installed in a real controller.

The recent commands and the states they led to can still carry information from earlier times. Rebuilding tests the direct dependence on the old recurrent tensor. It does not impose a strict 2.56-second limit on information. Only the branches within a given model start at exactly the same physical state. The two widths can steer into different situations.

## Controls and interpretation

Replay the last 32 intervals from the **original** recurrent tensor as well. This must reconstruct the actual state exactly at every fork. Rebuilding the first 32 intervals from zero must do the same, and both corresponding continuations must agree. Check the no-change copy against uninterrupted driving, including commands, rewards and requests. The whole uninterrupted run must recover its stored call schedule and action and reward digest. Independently rerun all forks.

Report the difference from the uninterrupted copy after 2.56 seconds, over the whole 20-second continuation, and in its last ten seconds. Average across seven main bodies, both delays and starts within each training block. Show separate results on the four extra bodies. Use 20,000 paired block resamples and report signs descriptively. Averages at different times share both models and visits. Do not pool them into extra observations. Report extra call fractions to make changes in reading behavior visible.

A benefit from rebuilding suggests that, at these exact physical states, replacing old neural context can help. A loss can reflect the cost of a new context or genuine useful memory. None of these comparisons isolates a particular neuron, proves saturation, or justifies a periodic reset. New training should improve the existing network's ability to decide what to carry forward.

[Original controls](scaling.md) · [Reading intervention](later-readings.md) · [Long visits](lifetime-design.md)
