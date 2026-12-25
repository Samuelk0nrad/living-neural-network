# What does another call buy with the weights held fixed?

Recorded 23 December 2026 after the initial direct-control comparisons and an off-study check of the measurement code. This is a descriptive extension to the [scaling study](capacity-design.md) and each [action study](consequence-design.md). The original decision criteria stay unchanged.

## Computation and incoming evidence

Take all final online checkpoints in the scaling study and all controllers in the action studies, including every shared parent. In each comparison reload the **same weights**, reset memory and hold the simulator clock, initial state, wiring and private noise draws fixed. Give every model the same cost input of 0.25. The evaluator assigns calls irrespective of the request output.

| Condition | First 40 ms | Next 40 ms | Evidence used for the next interval |
| --- | --- | --- | --- |
| Once | Observe and issue an action | Keep that command | New sensors and both rewards averaged |
| Private | Observe and issue an action | Call the same recurrence again, with no new observation or feedback | New sensors and both rewards averaged |
| Fresh | Observe and issue an action | Call the same recurrence with the halfway observation and reward | New sensors and the second reward |

The private call reuses the known packet and noise, with zero sensory deltas and elapsed input. The world still moves. The update can change the command after 40 ms and carry a new state forward. Each motor delay applies to both commands. No action gets substituted retroactively. A difference between Private and Once measures the joint effect of an extra update and the opportunity to issue a correction before another packet arrives. A difference between Fresh and Private measures the benefit of the extra packet at matched call count, including the change in feedback timing.

Use the seven primary bodies at 0 and 40 ms delay for 250 intervals of 80 ms, or 20 seconds. For each training seed i, use eight starts beginning at 690000 + 8 × (i − 1240). Score actual reward with equal weight on bodies, starts and delays. Keep separate failure counts by body and delay. Several failures can occur in one visit. A controller trained to receive every packet may be poorly prepared for missing readings. This comparison alone cannot establish that the model learned to plan or to allocate its own computation.

## Responding to a shove

Use 128 held-out cable worlds per training seed, starting at 700000 + 1000 × (i − 1240). The simulator and controller take two physical 40 ms steps per interval, with a neural call on each step. After fourteen warm-up intervals, give one glimpse of a target displaced by 0.48 in a random direction. Mask the two goal wires and reward beginning at the next 40 ms update. One interval after the glimpse, apply a velocity impulse of magnitude 1.6 in an independent random direction.

Keep the goal and feedback hidden through eight 80 ms intervals following the impulse. Motion measurements remain available. Restore all readings for the next twelve intervals. Report the mean of the reward sampled at the **end** of each 80 ms interval, separately over the 640 ms response and 960 ms recovery periods. Power averages squared motor commands over both halves. This follows the earlier [interruption test](../../lab/continual/loop/interrupt.py).

* **Free** receives the impulse and acts normally.
* **Quiet** receives no impulse and acts normally.
* **Replay** receives the impulse but the evaluator transmits Quiet’s commands during the hidden period. Its controller still gets its own masked sensor stream and the actual commands sent. Once the goal is visible it resumes independent steering.

Free minus Replay measures the value of responding to disturbed motion. During recovery it measures the downstream consequences of the earlier intervention. Free minus Quiet measures the effect of suffering the disturbance while responding freely. Both differences include any trajectory changes and history effects. The proprioceptive readings and feedback omit any evaluator-only sign, target label or timing alert.

## Reporting and reproduction

Average paired differences within a training block before resampling the eight scaling or twelve action blocks. Report descriptive 95% percentile intervals over 20,000 draws with seed 12009. The extra starts and cable lives are repeated measurements of one fitted network. The same parent can appear in more than one study and must reproduce exactly across those studies. The portable files preserve native measurements by start, body and delay and the two cable windows by arm and life.

Use the [CPU environment](reproduce.md). Run each series separately. For newly trained files use `--evaluate --resume` in place of `--replay`. Restrict either command with `--cases` and `--fits` if needed. Each replay compares all measurements with zero relative tolerance and absolute tolerance 10⁻⁸. The final inventory check also requires exact equality for the repeated shared parents.

```sh
for series in $(.venv/bin/python -c 'from lab.continual.loop import consequence; print("capacity", *consequence.SERIES)'); do
  .venv/bin/python -W error -m lab.continual.loop.followthrough --series "$series" --replay --jobs 8
done
```
