# Can it follow a target as well as stay airborne?

[Practice design](coverage-design.md) · [Physical references](anchors-design.md) · [Reviewer checks](review.md)

## Why add these outcomes?

This amendment was written while the first block was training, before any of the 96 registered coverage starts, their outside tests or their 60-second extensions were run. We had seen pilot outcomes on older starts and the first Continuous and Focus files on separate development starts 1280000–1280023. In the independent pilot, aiming the privileged script at the launch point could finish every flight without pursuing the moving target. Crashes also force a pause, reducing time available to crash again. The original four comparisons, training budgets, inclusion rules and multiplicity correction stay unchanged. These additional endpoints have their own scope.

## Measurement

Use the same twelve blocks of eight starts at 1300000, two motor delays, all seven coverage files per block including Long Changing, zero commands, existing privileged expert and one hover-only reference. Run for 60 uninterrupted seconds. The hover reference uses the same privileged script with the desired point fixed at its own launch position. The original target still moves and the episode is scored against it. Neither reference provides any learning signal. Check that the entire first 20-second mean reward and crash count reproduce the independently collected native panel for each shared controller and both original references.

At every simulator tick of 20 ms, count time at risk when the aircraft was airborne **at the beginning of the tick**. Count a crash on that tick, then exclude every forced recovery tick, including the relaunch tick, from the exposure denominator. Record the first crash time capped at each window end. Count a flight as clear only when no crash was recorded. Report native reward over all ticks, including recovery. Also report the mean distance to the true current target on ticks completed in flight, omitting crashes and downtime. Normalize by total eligible ticks, so the distance is conditional on successful time in the air. Report its denominator. A smaller conditional miss can coexist with more crashes. For the two motor wires, record whether the public cable signs agree by applying the same positive request to each through the cable in a read-only check. Never expose this label to the models.

## Additional comparison and interpretation

The additional test compares **Fresh minus Continuous crash rate** at zero delay over the first 20 seconds. Inside each fit, divide the total number of crashes by the sum of time at risk in minutes. Compare twelve paired rates using a 20,000-resample block bootstrap with seed 12009 and a one-sided exact sign test on non-ties. Report the unadjusted value, and also a Holm correction across this comparison and the original four for sensitivity. This new endpoint cannot rescue a failed original test. Treat 60-second outcomes, motor sign strata, learning curves and near-versus-far control as descriptive.

We will claim a four-rotor transfer gain only if the corresponding reward exceeds both the parent and zero input at **each** delay with paired lower 95% endpoints above zero. Improved reward relative to an active controller alone could simply mean less damage. For retention, compare Lag with its parent on **each of the ten other native bodies**, including the tilting tray, using means over both delays. A lower 95% endpoint above −0.05 on every body is a deliberately strict descriptive check. Report each interval, even if the primary mean improves. This margin was suggested by the independent reviewer. It is an experimental choice and has no physical safety interpretation.

## Development and further tests

The intermediate checkpoints are used only on the separate development starts. Keep the final scheduled file for each registered comparison even when an earlier snapshot did better. A follow-up may extend training if the end of the development curve is still improving. We will not adjust the four original comparisons in response. A matched change to the physics and a separate blinded transfer study need their own designs.
