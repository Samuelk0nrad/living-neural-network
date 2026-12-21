# Do reward and motion need the same amount of history?

21 December 2026. A separate follow-up to the [fixed files](file-results.md)
and [history experiments](capacity.md). Recorded after testing fit 341
with eight observations, before testing any other reward windows.

Fit 341 improved the ordinary and delayed means over fit 460, with
no increase in ordinary crashes or falls. Its **ring feedback benefit**
fell by 0.0719. That measures how much it improves when shown the
correct reward for a ring instead of the center. The 95% resampling
interval ended only 0.0002 below the −0.05 cutoff. We keep the original
decision unchanged. With a longer input history during training, the
capacity study saw gains on the ring but losses on moving targets and
ordinary control.

## Change one assumption

Keep the original weights, histories for motion and sensor gains, and
two-step planning. Change only how many real outcomes enter the
[temporary reward fit](context-learning.md) and its slope calibration.
Try 4, 6, 8, 10, 12, 16, 24 and 32. At 80 ms these span 320 ms to
2.56 seconds. A longer fit uses more memory and a larger linear solve.
Keep the same penalty. This also reduces the relative strength of the
penalty as more measured rows arrive. The model still learns with
eight rows during pretraining. Test weights stay fixed.

## Select on the six development files

Use selection files 340–345, four starts per fit from 44000–44023.
Compare each setting to eight rows on the same weights. Require

- improved ring score and ring feedback benefit on average, with
  positive benefit changes on at least five of the six fits,
- ordinary and delayed means each within 0.02 of the reference or better,
- reversal, moving score and moving benefit each within 0.05 or better.

Select the largest smaller gain of the ring score and benefit,
breaking ties by the larger sum of ordinary and delayed gains, then
the shorter window. Report all candidates and stop if none qualify.

## Independent comparison

Commit a single window before testing it on fit 341 with starts
66000–66095. Use the same eleven bodies, timing, goals, resampling
units and checks as the [individual file test](selection-protocol.md)
with `default_rng(618)`. Compare with **both** original files, 341
and 460, each with its usual eight outcomes. All use the same commands
as proposals. A model chooses without seeing which one will be best.

Require the full decision rule against 460. Against 341, require
the 95% interval for the change in ring feedback benefit to be above
zero, both average control changes to be above −0.02, and no new
clear ordinary loss larger than 0.05 on any body or changed-goal
check. Keep the existing default if any check fails. Even a pass is
evidence for a particular file and runtime setting. It does not show
that extending the window will improve every training run.
