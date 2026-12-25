# When does old neural state help or hurt?

[Motor reversal prediction](motor-memory-design.md) · [Rover histories](rover-history-design.md)

A collaborator found that clearing memory on one previously examined tracker helped after both motors reversed. A reset can also change the score on an unchanged body. This diagnostic separates those effects. A simulator clock tells the experimenter when to intervene. The controller never receives this clock signal or a change flag. It would be inappropriate to require that information in a real controller.

## Paired interventions

Use the original 96 physical starts at zero added delay on the arm, tracker and rover. At 10 seconds either reverse the signs of both motors or leave them alone. Independently, choose among these three conditions.

- Leave all state intact.
- Erase only the recurrent tensor immediately before the first receipt at 10 seconds.
- Erase that same tensor at 11.04 seconds. A full update cycle lasts 80 ms, so the intervention comes 13 cycles later.

Preserve sensors, body state, motor inertia, previous commands, timing, random draws, previous readings and last feedback at each intervention. Keep using both 40 ms command intervals. Compare the parent, Familiar, Continuous, Clear, Lag, Focus, Extended, Preserve and Varied. Clear here names the training procedure. All nine policies receive the same test interventions.

Collect by copying the simulation and controller state at the branch points. Repeat every condition independently from birth and check the resulting scores, received histories, noise, commands and state digests. Reconcile all overlapping intact visits with the original switch scores.

## Reading the results

Report mean reward during seconds 10–12, 10–20 and 14–20. The first interval includes 13 unaffected cycles before a late reset. For each controller, body, interval and reset, measure the gain over intact state on reversed wiring. Subtract the gain that same reset gives on unchanged wiring. Give descriptive 95% intervals by resampling twelve paired training blocks. Inspect both component effects too. A positive difference can arise when erasing state hurts ordinary control more.

This test can identify the consequence of replacing the recurrent tensor on those trajectories. It cannot establish that the tensor stores a particular belief, that the system can detect the change unassisted or that a clock-based reset would help on other bodies. No reset enters training or live control as a result of this experiment.
