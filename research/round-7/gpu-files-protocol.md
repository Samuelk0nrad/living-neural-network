# Which GPU-trained model should be available to watch?

This is a fixed-file study. The [training comparison](scale-protocol.md)
separately decides which recipe deserves fresh training runs. One excellent
file can be useful even when its training recipe is inconsistent. Never
select a file using those fresh training runs or their evaluations.

We wrote this after seeing partial development visits from the GPU study.
The new common starts below have not been opened. Do not select, reject
or change any candidate based on the four additional mechanisms.

## Reduce 216 controllers to six

Use all 108 GPU files and both feedback rules in the development study.
Within each of the six training seeds, every option saw the same four
starts. Choose exactly one option per seed according to the smaller
of its two gains over the double-precision Adaptive control for **that**
seed, on the ordinary and delayed seven-body means. Break ties by
fewer kinds of increased ordinary failures versus that control, larger
average gain, fewer parameters and finally the full case name. This
avoids using the different, possibly easier four starts of another seed
as evidence against a file. These six choices are exploratory.

## Retest on identical starts

Commit the shortlist first. Compare those six controllers with
Adaptive 341 and the live default 460 on starts 94000–94015, using
the same seven bodies, 20 seconds, 5,000 proposals and two timings
as the [earlier exact-file screen](checkpoint-protocol.md). Select
one GPU file by the larger minimum of its two changes from Adaptive
341. Break ties by fewer kinds of increased ordinary failures versus
460, then larger combined reward, fewer parameters, lower training
seed and case name. Stop if its two differences are not both positive.
Report scores and all crashes and falls for all eight options.

## Confirm the selected file once

Commit the choice and its weight digest before using 95000–95095.
Test against Adaptive 341 and fixed 460 on all eleven bodies at both
timings. Use the same feedback tests and the same [fixed-file
decision](checkpoint-protocol.md). Use 20,000 paired resamples of
complete starts with `default_rng(7313)`. To recommend the new file
for mean reward, require the lower ends of both 95% resampling intervals
for the seven-body gains over Adaptive 341 to exceed zero.

To replace 460 also require [all previous checks](../round-6/selection-protocol.md)
against 460 and no clear ordinary loss larger than 0.05 on any protected
body or goal check against Adaptive 341. Require no missed 80 ms control
deadlines in the four-layout, 1,000-decision-per-layout test of the
**actual** selected checkpoint before offering it for real-time use.
If the file fails, do not try a runner-up. The old weights and every
previous experiment link remain available in either case.
