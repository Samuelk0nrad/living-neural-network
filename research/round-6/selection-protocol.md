# Selecting a controller for use

21 December 2026. Recorded before scoring the common starts or
seeing the new six-fit comparisons. The [first release](checkpoints.md)
uses the first fit of the winning recipe. This is a fair illustration
of a training comparison. It can still leave a user with a weak
individual controller. We now ask two separate questions.

## Can we pick a better individual model from the same training recipe?

Consider all six existing 80 ms development files trained from starts
340–345. All use mixed delay, eight passes, 4,058 parameters, the
two-step objective, calibration 0.001 and scaled commands. The
[reference](control.md) is the published 80 ms file at 460. No
weights change. Previous studies assigned different starts to each
fit. We now give all seven files **the same 16 starts** from 61000–61015.

Use the same seven main bodies, both ordinary and 40 ms motor delay,
with 20 s visits and 5,000 proposals. Run the existing center, ring,
reversal and moving-goal checks as diagnostics. Compute the difference
in average reward against 460 for ordinary and delayed trials separately.
Rank the six candidates by the smaller of those gains, then the equal
mean of the two gains, then the smaller initialization number. Use the
highest-ranked file for one test even if the development margin is small.
Do not consider the tray, crane, tanks, wheel or confirmation starts
during selection.

Commit the choice before evaluating fresh starts 62000–62095. Test the
one nominated model against 460 and the previous 100 ms file at 380.
Keep all seven main bodies equally weighted. Score tray, crane, tanks,
wheel, changed goals and benefits of correct feedback separately.
For each score resample 96 whole starts with replacement 20,000 times
using `default_rng(617)`. Include failures, paired wins and the effect
of leaving out each primary body. No change of candidate after the test.

To become the suggested live file, require the following against 460.

- The lower end of both 95% resampling intervals on the seven-body
  means is positive. Both means stay positive after removing any
  one of the seven bodies.
- No increase in any ordinary failure total. No clear ordinary loss
  larger than 0.05 reward on any of the eleven bodies, ring, reversal,
  moving goal or the two benefits of correct feedback. Here a clear
  loss means the entire interval lies below −0.05.

Keep the original file available for all its published comparisons.
The test can justify recommending a particular checkpoint. It cannot
establish an improvement in the training method. A new sample from
the same generators also cannot establish transfer to new physics.

## Which new recipes warrant an independent training comparison?

Four parallel studies change the training command history, the
history length or model width, the stability of generated dynamics,
or the way the model learns reward. These use the same six development
seeds 340–345 and previously used starts 44000–44023. Confirm that
every reference reproduces the [earlier measurements](./data/control-selection.json).

Compare each setting to its matched reference. Require both ordinary
and delayed gains above zero, positive changes on at least four of
six fits for **each** timing and a positive equally weighted gain
after dropping each of the seven bodies in turn. Rank by the fewest
consistent ordinary losses (negative average and at least five
negative fits across the usual [checks](motion-protocol.md)), then
fewest increased ordinary failure counts, then largest smaller
gain across the two timings. Break ties by study and setting name.
Include all settings and stop if none qualify.

If a candidate qualifies, commit the choice before retraining at
500–511 on new starts 64000–64095. Use the original 80 ms recipe as
the matched reference regardless of the separate fixed-file outcome.
Apply the [same decision rule](motion-protocol.md) using all eleven
bodies, delays from the start and halfway through, and the same goal
and motor tests. Keep all four extra bodies outside the primary mean.
These are new fits and visits on known mechanisms. The same six
development starts have been reused across many studies, so a failed
confirmation ends the comparison.
