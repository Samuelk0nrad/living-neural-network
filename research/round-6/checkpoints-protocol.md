# Checking the exact files used by Live 3D

The [training comparison](control-protocol.md) passed for the new
80 ms controller on 11 of 12 fits ordinarily and all 12 with delay.
The [full table](control-results.md) compares matched initializations.
The first 80 ms fit, reserved in advance for Live 3D, was the exception
in ordinary conditions. It trailed the retrained 100 ms control with
the same initial weights by 0.0136. The earlier live file uses a
different initialization.

## Compare the fixed weights

Before looking at fresh starts 58000–58095, compare only these files.

- `control-ends-460.npz` with the selected 80 ms proposal distribution.
- `reach-zero-380.npz` with the preceding 100 ms immediate planner.

Each of the 96 starts uses the same wiring and body for the two
controllers, once with immediate actuation and once with 40 ms
delay. Measure 20 seconds per trial with 5,000 commands considered
and fixed weights. Score all ten bodies. Keep the primary seven
equally weighted, with tray, crane and tanks separate. Report the
tank score after the target swap and count all three failure types.
Give paired wins and 95% descriptive intervals from 20,000 draws
of entire starts with replacement using `default_rng(614)`.

This is a diagnostic of the deployed files. One pair of weights does
not measure training variability. The result cannot change which
fit represents a recipe. It also cannot reverse the training
comparison or select another candidate. The [runner](../../lab/continual/checkpoint_trials.py)
uses fresh starts and never modifies a checkpoint.
