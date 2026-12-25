# Does the flight gain survive retraining?

[Original one-run study](device-design.md) · [Flight measurements](flight-design.md) · [Round 12](README.md)

Registered after seeing the planar flight part of the one-run development study, before collecting these starts or training a second 16,384-update file. This is a separate replication. The original [fixed-file](physical-fixed-design.md) and [sealed](blind-design.md) panels, their candidates and the live default stay exactly as registered.

## Why repeat this comparison?

On 24 familiar starts, fit 1240 improved from −0.415 to +0.367 in mean 20-second planar flight reward when training for 16,384 instead of 4,096 updates. All 24 paired differences were positive after averaging the two motor delays. The number of crash-free visits improved from 5 to 14 out of 48. A controller can get much better at recovering and still fail to stay in the air. We have seen only this training seed at the longer budget. Those 24 starts cannot establish how often other independently trained controllers improve.

## Freeze the only treatment difference

Use **eight other starting networks**, the consecutive fits 1241–1248, without filtering. For each, compare the ordinary Long Changing parent, the registered Extended file trained for 4,096 updates and a separate continuation from the **same parent** trained for 16,384. Use the same input stream, physical practice and optimizer as Extended. Use its cosine learning rate decay over the full length of each schedule, from .0004. Neither continuation starts from the other. Compare the endpoints. This changes the number of examples, optimizer steps and rate schedule together. The original one-run study examines intermediate points.

As a separate check on the specific discovery files, run the three corresponding fit 1240 files on all the new starts. Never combine this repeated fit with the other eight. It cannot provide additional independent training runs.

## New visits

Use starts **1500000–1500063**. Give each new fit the next eight in order. At each start all matched models receive identical initial worlds, wiring and external events, with fresh controller memory. Use the native 20 ms physics clock, issue a command every 40 ms and test both 0 and 40 ms motor delays. Use the existing [60-second flight procedure](flight-design.md) without resetting at 20 seconds. Save every crash tick and compare each 20-second prefix with the ordinary rollout. Include zero commands, the existing privileged controller and the hover reference for context.

Also measure 20-second reward and failures for each of the ten other native bodies, and separately report their equal-weight mean reward. Keep the four-rotor drone visible. Repeat the tracker reversal and four hidden goal changes on these starts with the existing paired controls. Show true and stale feedback separately. These checks are descriptive. A gain in one kind of flight cannot establish transfer across bodies. No new controller receives task labels or privileged information. Verify every visit by replaying from the beginning.

## One primary question

Does going from 4,096 to 16,384 updates improve average 20-second planar flight reward by more than **0.10** across independently trained controllers? This uses the threshold set before training the first long file. Average both delays and all eight starts within each fit, then subtract the shorter score from the longer one. Report the eight differences, their mean and percentile limits from 20,000 bootstrap resamples of the eight paired fits, with NumPy default_rng seeded at 1500064. For a directional sign test count differences above and below +0.10, excluding ties. Require at least seven above, one-sided p below .05 and the lower 2.5th percentile above +0.10 to confirm the improvement. The sign test concerns how often the improvement exceeds the threshold. The interval describes uncertainty in its mean. No separate test can rescue a failure.

Report both delays, the 60-second outcome, clear visits, failures per active minute, the number of flights reaching 20 seconds without a crash that last the full minute, and the breakdown by whether the two motor signs agree. A file can improve reward while still crashing. Show whether gains cost earlier skills and how they compare with the original parent. Keep all starts, even if a particular wiring is hard. There is no deployment decision, additional blind candidate or change to the original experiment.
