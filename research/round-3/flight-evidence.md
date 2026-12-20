# Where the drone loses a flight

The flight score rewards being airborne as well as being near the target.
These checks use the record of a full measured flight. They never supply
a label, an obstacle map or a target coordinate to the brain. The question
is whether the next idea should improve approach, holding position or
avoidance.

## What the two rooms separate

The lead repeated the six `reflex2:inner='tumble'` trials. The repeat
matched the builder's metrics, curves and all shared diagnostics. The
[recording](../../lab/README.md#replay-a-measured-flight) adds measurements
of each crash and target hit. This controller holds random requests while
its feedback improves. It is the strongest simple steering control so far.

In the final ten minutes per seed, the open room had seven hits and one
crash. The obstacle room had two hits and 52 crashes. The body respawns
after a second, so it could spend 97% of the time up and still crash 18
times in ten minutes.

The closest surface at impact in the obstacle room was an internal obstacle
37 times, the floor 14 times and a wall once. The recorder samples on the
impact tick. Positions and shapes are rounded to millimetres. A difference
of at most 3 mm between the two closest surface categories counts as unclear.
None of these 52 classifications were that close.

### How far each approach got

Count a target only if it appeared and was resolved in the same window,
either by a hit or expiry. Each target has up to 30 seconds. A hit requires
a continuous second within 0.4 m. The final target may still be active when
the measurement ends. A target present at halftime can also be excluded
from this table but included in the actual hit count.

| Last ten minutes, pooled seeds 0–2 | Resolved | Within 1 m | Entered 0.4 m | Held 0.5 s | Held 1 s |
|---|---:|---:|---:|---:|---:|
| Open room | 61 | 14 | 7 | 7 | 7 |
| Obstacles | 58 | 8 | 2 | 2 | 2 |

These are nested counts. Sampling at 10 Hz can miss a short visit. Every
successful hold is counted because the recorder captures each hit on the
actual tick. The small number of observed entries makes it hard to estimate
the chance of staying there. The stronger evidence concerns the difficulty
of getting close in the first place.

## Would the sensors permit a warning?

[Lee's braking analysis](https://pubmed.ncbi.nlm.nih.gov/1005020/) motivates
asking how soon contact is likely. [Gabbiani, Krapp and Laurent](https://pmc.ncbi.nlm.nih.gov/articles/PMC6782150/)
measured a locust neuron's response during approach. [Gandhi, Pinto and
Gupta](https://arxiv.org/abs/1704.05588) used past flight successes and
crashes to learn navigation. Here the available input is a set of distance
readings. A short change in a reading is one possible cue. A moving or
rotating sensor can also produce a large change when no collision is coming.

The diagnostic uses the clean mixed room. A physical distance can be
reconstructed as proximity from each recorded ray. It uses no geometry of
the room in computing a warning. The noisy room is excluded because its
true distances would give the analysis cleaner observations than the
controller received. These probes are outside the controller. A general
learner would still have to discover which input values predict trouble.

1. Retain the regular 10 Hz samples with 0.2 seconds of uninterrupted air.
   The extra samples at exact impacts never enter the signal.
2. Compare the highest proximity across all rays, that same peak plus
   half a second of positive linear extrapolation, extrapolating each ray
   separately before taking the maximum, and a 15-second-old peak.
3. Use only the first ten minutes of seeds 0–2 to set each threshold.
   Take the 99th or 95th percentile of samples with a fully observed
   crash-free second ahead. The old-peak control reuses the peak cutoff.
   The two percentages are calibration choices. The actual fraction of
   false alarms can change in a new room or time window.
4. Evaluate in the second ten minutes. Count a crash once if there was
   any alert 0.2 to 1 second beforehand. Keep later warnings separate.
   Count false alarms as the share of otherwise clear samples above
   threshold. Samples close together are correlated. This percentage is
   neither an alert count nor the probability a warning is wrong.

| Calibration | Signal | Early warnings / 52 | Of 37 obstacle contacts | Only in last 0.2 s | False alarm time |
|---|---|---:|---:|---:|---:|
| 1% | Peak | 18 | 17 | 6 | 0.46% |
| 1% | Peak plus change | 5 | 0 | 19 | 0.71% |
| 1% | Each ray plus change | 10 | 4 | 12 | 0.98% |
| 1% | Old peak | 1 | 0 | 0 | 1.12% |
| 5% | Peak | 27 | 26 | 7 | 2.83% |
| 5% | Peak plus change | 38 | 27 | 14 | 2.89% |
| 5% | Each ray plus change | 25 | 11 | 8 | 4.34% |
| 5% | Old peak | 2 | 1 | 0 | 3.95% |

At the looser cutoff most of the extra warnings from extrapolation were
for contacts with the room itself. Obstacle coverage rose by just one.
At the stricter cutoff extrapolation did worse. A warning by itself
does not identify the right action or show it can prevent a crash.

## Next test fixed before inspecting the new seeds

Keep the four signals, both cutoffs, the 0.2 to 1 second window and the
original calibration. Apply them first to fresh seeds 3–5 using the same
controller, then to the `steady` pilot on the original three seeds. Report
all rows including unfavorable ones. Compare the number of early warnings
per seed, obstacle-only coverage and false alarm time. A timing advantage
over stale readings would justify an action test. It would provide no
evidence that a correction works yet.

If that result holds, try L52 by comparing short, reversible corrections
in copies of the same state. Keep a no-change action and a random matched
intervention as controls. Count collisions over several horizons together
with progress to the target. Stopping all motion can reduce impacts while
making navigation useless.

### Results on fresh flights

The [next six recorded flights](../results/reflex2-tumble-fresh.json)
used seeds 3–5. The signals and thresholds stayed as recorded in commit
`3b75051`. Over the final ten minutes per seed, the open room had one
target hit and six crashes. The mixed room had one hit and 90 crashes.
The nearest surfaces there were 38 internal obstacles, 27 floors, 22 walls
and three ceilings. Only four of 58 targets introduced and resolved in the
late window were observed within a metre. One reached the scoring zone and
stayed long enough. These three obstacle layouts proved difficult for
the same reason as the first group in at least one respect. Sustained
approaches were rare.

| Calibration | Signal | Early by seed (26, 19, 45 crashes) | Early / 90 | Of 38 obstacles | Only in last 0.2 s | False alarm time |
|---|---|---|---:|---:|---:|---:|
| 1% | Peak | 8, 8, 7 | 23 | 17 | 13 | 0.56% |
| 1% | Peak plus change | 1, 6, 5 | 12 | 5 | 40 | 0.89% |
| 1% | Each ray plus change | 6, 9, 7 | 22 | 11 | 24 | 1.09% |
| 1% | Old peak | 1, 0, 0 | 1 | 1 | 2 | 1.43% |
| 5% | Peak | 12, 13, 12 | 37 | 27 | 19 | 3.11% |
| 5% | Peak plus change | 17, 18, 21 | 56 | 31 | 32 | 3.43% |
| 5% | Each ray plus change | 11, 9, 24 | 44 | 14 | 11 | 4.51% |
| 5% | Old peak | 2, 1, 1 | 4 | 2 | 2 | 4.81% |

The weaker performance of extrapolation at the strict cutoff repeated.
The looser peak-plus-change alert still gave more early warnings than
the peak alone on all three seeds. Even then, 32 crashes were flagged
only in the last fifth of a second. Treating every alarm as an instruction
to brake could still be harmful.

## Can an action still help?

The [copy experiment](../tools/flight_actions.py) samples the first loose
peak-plus-change warning after halftime, then the next eligible warning
at least four seconds later. Each window must fit in the flight. Selection
uses the recorded cue alone, including alarms that turn out to be false.
The same threshold is used on both groups. The earlier warning counts
allowed many warnings per approach and counted each crash once. The action
experiment counts windows instead. It asks a different question.

From each point, copy the world, reflex, pilot and their random streams.
Leave the original trajectory alone. Continue each copy for four seconds,
changing only the first half-second of the request to the balance loop.
The loop still learns and controls individual rotors. Raw motor commands
are never replaced by these probes. If there is a crash, the intervention
ends. Compare the following choices.

- Continue with the original pilot. Check position, velocity, attitude,
  spin, thrust, target, crash, target count and valence at every step
  against the uninterrupted simulation.
- Ask for no movement, negate the last request, or choose random signs and
  a permutation of the same request, preserving its size.
- Play back the last half-second of requests in reverse order with the
  signs flipped. Shuffle those same requests to isolate the effect of order.
- Try both signs of each individual request direction. The best outcome
  from any of the copies, including continuing unchanged, estimates how much
  room for improvement this particular menu gives a perfect selector. The
  selector sees the future and cannot itself be deployed.

Count windows with at least one collision after one and four seconds.
Count both avoided and newly caused collisions over four seconds and the
change in average valence, including the cost of lying on the floor.
These are local interventions on the original route. Acting continuously
would change the route and the future warnings.

```sh
export PYTHONPATH=.
uv run python research/tools/flight_paths.py reflex2-tumble
uv run python research/tools/flight_warnings.py reflex2-tumble
uv run python research/tools/flight_warnings.py reflex2-tumble --test reflex2-tumble-fresh
uv run python research/tools/flight_warnings.py reflex2-tumble --test reflex2-steady
uv run python research/tools/flight_actions.py --run 0 1 2
uv run python research/tools/flight_actions.py --run 3 4 5
```

### Development results for the requests

Across seeds 0–2 there were 117 eligible alerts. Balance was engaged at
107 of them. Every one of the 23,400 ticks in the unchanged copies matched
the uninterrupted flight. A crash here means a window with at least one
impact, even if it contained more.

| Request | By one second | By four seconds | Avoided by four seconds | New by four seconds | Change in mean valence |
|---|---:|---:|---:|---:|---:|
| Unchanged | 23 | 39 | 0 | 0 | 0 |
| Release | 15 | 39 | 2 | 2 | −0.00113 |
| Negate last | 16 | 35 | 9 | 5 | +0.00566 |
| Random, same size | 20 | 40 | 2 | 3 | −0.00740 |
| Reverse and negate history | 16 | 35 | 9 | 5 | +0.00625 |
| Shuffle and negate history | 16 | 35 | 9 | 5 | +0.00638 |
| Best in hindsight, including individual axes | 13 | 26 | 13 | 0 | +0.03181 |

Negating the last request avoided 2, 1 and 6 windows while causing 1, 3
and 1 new windows, respectively. On seed 1 it made things worse. Negating
the last request and the two history variants all changed exactly the same
windows at both cutoffs. The order of recent requests adds no evidence of
a benefit on this test. Release looks more useful over one second than
over four. Counting only the first second can reward postponing a crash.
The balance loop never received the alternative during the half-second
intervention in 11 of the 23 windows with an impact by one second.

### How early could one of these actions help?

The [timing study](../tools/flight_timing.py) uses the known crash times
in the original flights. It explicitly gives the experiment two advantages
a flying robot would lack. It knows when the impact will happen and it
can select the best of several futures. The intervention itself has no
such information. It uses the same fixed half-second commands as above.

In the second half of six trials there are 68 impacts with at least three
seconds since both the midpoint and the latest launch. For **each of the
same 68 impacts**, start the intervention 0.5, 1, 2 and 3 seconds beforehand.
Keep the other 74 impacts in a separate group at 0.5 seconds only. A shorter
flight cannot be tested at all four lead times. Require an intact four-second
copy even at the shortest lead. No late impacts in these six recordings
are lost to that requirement.

Count a success only if no impact occurs through one second after the
original crash. An earlier crash also counts as a failure. Check the
natural trajectory tick by tick, including the overlaps, and require the
first impact in every unchanged copy to occur at exactly the planned tick.
Measure the largest distance between the unchanged and any changed copy,
only up to the first collision in either, then take the median across
incidents. A request can reach the balance loop and still have little
effect. Zero request calls and small displacements are distinct diagnoses.

```sh
export PYTHONPATH=.
uv run python research/tools/flight_timing.py --run 0 1 2
uv run python research/tools/flight_timing.py --run 3 4 5
```

### Fresh layouts and the limit of a short intervention

On seeds 3–5 the same cutoff produced 141 windows. In 117 the balance
loop was active at the start. In all 28,200 unchanged ticks the simulated
state matched the original flight. The absolute counts follow.

| Request | By one second | By four seconds | Avoided by four seconds | New by four seconds | Change in mean valence |
|---|---:|---:|---:|---:|---:|
| Unchanged | 37 | 64 | 0 | 0 | 0 |
| Release | 30 | 64 | 4 | 4 | −0.00302 |
| Negate last | 30 | 57 | 12 | 5 | +0.01285 |
| Random, same size | 33 | 68 | 3 | 7 | −0.00500 |
| Reverse and negate history | 29 | 55 | 12 | 3 | +0.01509 |
| Shuffle and negate history | 29 | 55 | 12 | 3 | +0.01515 |
| Best in hindsight, including individual axes | 26 | 49 | 15 | 0 | +0.03016 |

On the three individual seeds, negating the last request prevented 7, 5
and 0 windows and caused 4, 1 and 0 new ones. In 24 of the 37 original
one-second impact windows the alternative never reached the balance loop.
In seed 5 none of the 27 windows with a four-second impact could be
completely cleared, even by choosing in hindsight. The shorter one-second
test made six of those windows look salvageable.

Across both sets the reversed and shuffled sequences agreed on **every**
binary collision outcome at one and four seconds. This closes the claim
that sequence order helped in this test. Reversing the most recent request
had a smaller net benefit than either history variant, but only two out
of 258 four-second window outcomes differed. These paired rows share
flights and must not be treated as 258 independent experiments.

### Changing the rest of the route

A request can divert the pilot away from a wall and toward another one.
To check that, keep one uninterrupted first half and branch at minute ten.
Compare the original pilot, release, negating the last request and the
random size-matched control. Keep the four-second spacing, half-second
intervention and threshold calibrated on seeds 0–2 unchanged. The primary
test is negating the last request against the original pilot. Count actual
crashes across the entire remaining ten minutes. Also report targets
reached, average valence, time airborne and changes by seed. The request
pilot is `reflex2:inner='tumble'` throughout.

This test uses the real range readings at full precision. It deliberately
selects the range channels and excludes the low feeling of a collision
or relaunch from the three samples needed to issue a warning. Consequently
its alert times can differ slightly from the earlier reconstruction from
rounded video. It neither looks at a future frame nor changes motor
commands directly. It is an experiment with a known sensor layout,
outside the general learner. Validate the entire unmodified second half
against uninterrupted play at each tick. Use the original six seeds,
then a separate set of six unused layout seeds 12–17 with the same choices.
Seeds 6–11 remain available to evaluate future controllers.

Run the route comparison with the following commands. Each output file
includes the results for every intervention on one layout.

```sh
export PYTHONPATH=.
uv run python research/tools/flight_follow.py --run 0 1 2 3 4 5
uv run python research/tools/flight_follow.py --run 12 13 14 15 16 17
```

### Early timing results

For the first 28 matched incidents, a perfect selector of these requests
could avoid 15, 18, 22 and 22 impacts at 0.5, 1, 2 and 3 seconds of lead,
respectively. The median best displacement grew from 8 to 33 centimetres.
Negating the most recent request avoided 11, 11, 12 and 13. In the 24
short flights, 22 did not pass a request to the loop in the last half
second. Only one could be kept clear through the following second. A
warning can only help if some action is still possible.

### Following the changed flight for ten minutes

The first six routes produced a reversal. Negating the last movement
request reduced four-second windows with collisions on the old path, but
led to **45 more actual impacts** on the continuing flights. The target
count stayed at three. The first six trials span one hour of control per
choice. Each unchanged copy matched 30,000 original ticks.

| Request | Crashes by seed | Total crashes | Targets | Airborne | Mean feeling | Alerts |
|---|---|---:|---:|---:|---:|---:|
| Unchanged | 18, 18, 16, 26, 19, 45 | 142 | 3 | 96.03% | −0.02285 | 258 |
| Negate last | 41, 17, 16, 48, 11, 54 | 187 | 3 | 94.79% | −0.06922 | 338 |
| Release | 14, 19, 20, 48, 27, 69 | 197 | 4 | 94.50% | −0.05418 | 336 |
| Random, same size | 39, 19, 11, 17, 17, 46 | 149 | 3 | 95.84% | −0.04997 | 295 |

Two layouts improved under reversal, one tied and three got worse.
The changed routes triggered more warnings. That alone cannot distinguish
a worse route from repeated bad launches or an unfortunate approach to the
next target. The controller does not use this rule. The experiment keeps
exactly the same four treatments for its last six layouts. See [the rationale](evaluation.md#which-test-can-select-a-maneuver).

### Timing check on the three fresh seeds

Of 90 late impacts on the new layouts, 50 came within three seconds of
a launch. Not one of the half-second alternatives reached the balance loop
for any of those 50. Of the 40 remaining approaches, the best request in
hindsight could avert 19 at half a second, 23 at one second, 28 at two
seconds and 25 at three seconds. Having more lead does not guarantee that a
fixed half-second push is useful. On seed 5 alone there were 34 short
flights. The crashes are concentrated in a few sequences.

Together the two timing studies matched 69,200 unchanged ticks across
346 copies. All 74 short cases really did follow a launch within three
seconds. None was classified short just because it crossed the midpoint.
Use the same 68 longer approaches in every row labelled matched.

| Cases | Lead | Impacts | Loop never received request | Median largest displacement | Negate last, rescues | Best in hindsight, rescues |
|---|---:|---:|---:|---:|---:|---:|
| Short | 0.5 s | 74 | 72 | 0 cm | 1 | 1 |
| Matched | 0.5 s | 68 | 7 | 7.1 cm | 25 | 34 |
| Matched | 1 s | 68 | 2 | 15.5 cm | 24 | 41 |
| Matched | 2 s | 68 | 0 | 22.5 cm | 31 | 50 |
| Matched | 3 s | 68 | 0 | 30.2 cm | 32 | 47 |

| Cases | Floor | Internal obstacle | Wall | Ceiling |
|---|---:|---:|---:|---:|
| Short | 33 | 22 | 18 | 1 |
| Matched | 8 | 53 | 5 | 2 |

The first engineering question is whether a learned motor loop can take
control promptly after a restart. The second is whether a pilot already
in control can choose a better route. Penalize both failures during
evaluation, but separate them when diagnosing the cause. The larger
counts in hindsight rely on future information and are not scores for
a usable avoidance controller.

```sh
PYTHONPATH=. uv run python research/tools/flight_timing.py --show 0 1 2 3 4 5
PYTHONPATH=. uv run python research/tools/flight_follow.py --show 0 1 2 3 4 5
```

### Six new routes after a warning

The fixed rule failed its second ten-minute test. Negating the most
recent request helped on four of the six new routes, saving 2, 12, 5 and
3 crashes. It added 40 on seed 13 and 38 on seed 15. A count of wins
would hide those two large losses.

| Request | Crashes on seeds 12–17 | Total crashes | Targets | Airborne | Mean feeling | Alerts |
|---|---|---:|---:|---:|---:|---:|
| Unchanged | 14, 40, 24, 17, 21, 11 | 127 | 6 | 96.47% | +0.00241 | 267 |
| Negate last | 12, 80, 12, 55, 16, 8 | 183 | 3 | 94.92% | −0.02346 | 326 |
| Release | 15, 49, 18, 39, 21, 17 | 159 | 4 | 95.58% | −0.03148 | 248 |
| Random, same size | 19, 88, 20, 54, 22, 16 | 219 | 2 | 93.91% | −0.05227 | 321 |

Across twelve routes, all 360,000 steps of the unchanged second halves
matched. Leaving the pilot in charge gave 269 impacts and nine targets.
Negating the request gave 370 impacts and six targets. Release gave 356
and eight. Random changes gave 368 and five. Each choice accumulated two
simulated hours after the shared warmup.

Close this particular warning response. Keep the warning as a diagnostic
and require trials that continue after each decision. We cannot infer
from these counts whether the extra impacts came from repeated failed
launches or from steering into new obstacles. The next experiments must
record those separately. Seeds 6–11 remain unused by this test.

```sh
PYTHONPATH=. uv run python research/tools/flight_follow.py --show 12 13 14 15 16 17
```

### When the next takeoff fails

The observer sees the exact launch tick. A failure here means a crash
strictly before three seconds have elapsed since the launch. At three
seconds the timing study can already try all four lead times. This
definition counts from the launch even when it was before minute ten.

Across seeds 0–5 the second halves contain 143 relaunches on the course.
One followed a crash just before the midpoint. All had a known outcome.
Of the 142 with a preceding crash also in the second half, 60 of 74 after
an early crash failed again. Just 13 of 68 after a later crash did. The
first group includes 27 consecutive failures on seed 5. Treat the six
routes as the replicates. Adjacent relaunches are highly dependent.

The simulator chooses a clear spot near the last impact, keeps the
heading, and places the drone level with the rotors at rest. The learner
may also decide to try the motors again after a crash. To separate these,
make four disposable copies at **every** second-half relaunch. Cross
the actual spot with the initial clear spot in the same room, and normal
learning with blocking the start of a new deliberate motor test after
a fall attributed to the controller. Leave existing tests and earlier
learning in place. Keep heading, target, time and random streams fixed.
Check the unchanged trajectory on every tick for three seconds. Compare
early failures prevented and introduced against that copy, by layout.
Use seeds 0–2 first, then 3–5 with no changes to the interventions.
This is a diagnostic. The controller will never receive a special launch
signal or a free move to the centre of the room.

```sh
PYTHONPATH=. uv run python research/tools/flight_recovery.py reflex2-tumble reflex2-tumble-fresh --by-seed
```

### Position and motor tests at launch

The original copies agreed on all 21,450 steps of the three-second
windows. These include overlapping steps after fast repeated failures.
Each trial used an identical heading, controller history and current
target for its four copies. The table counts a collision strictly before
the third second in each copy. No treatment introduced a new early
failure in any of these 143 cases.

| Change at launch | 0–2, out of 52 | 3–5, out of 91 | All, out of 143 |
|---|---:|---:|---:|
| Unchanged | 24 | 50 | 74 |
| Put it at the initial clear spot | 23 | 50 | 73 |
| Block a new deliberate re-test | 21 | 48 | 69 |
| Both changes | 20 | 48 | 68 |

The observer also read the controller state **before** the next motor
command. The reflex had already dropped its learned motor model at 67
of the 74 failed launches and only one of the 69 successful ones. In
72 failures it tried the motors again. Blocking deliberate questioning
after a fall cannot recover a model already lost. These trials locate a
failure mode. They do not prove that the earlier controller would still
work, or that a change at one launch helps over the rest of the route.

```sh
PYTHONPATH=. uv run python research/tools/flight_launch.py --show 0 1 2 3 4 5
```

### Can the last controller still hold the body?

For each of those 68 launches without a motor model, repeat the unchanged
three-second window. In a copy give the reflex its most recent set of
motor predictions, gains and request mapping from an earlier flight when
it was in charge. Retain the current sensor history, evidence of model
failure, inner controller, learned data and random states. Let the usual
checks decide when to engage or drop the loop. Never change the actual
scored controller.

Compare these two copies again after secretly weakening one rotor and
after reversing one motor command. The first outcome is a crash strictly
before three seconds, including both newly caused and avoided crashes.
Also record engagement and whether the model was dropped again. The
same protocol applies to seeds 0–2 and 3–5. Even a useful recovery on an
unchanged body needs a way to reject a broken motor mapping.

### What the last motor model could still do

All 68 missing-model launches reproduced, with 10,200 matched steps.
The copies returned the last accepted motor model, feedback gains and
request mapping to the learner. Its usual test of readiness near rest
still had to engage the loop. The original controller remained unchanged.
The weakened rotor came from the simulator's existing event. Reversal
changed the sign on the first command in the hidden wiring.

| Motors | Development seeds 0–2, failures before → after | Other seeds 3–5 | Total failures before → after |
|---|---:|---:|---:|
| Unchanged | 20 → 0 | 47 → 14 | 67 → 14 |
| One rotor weak | 20 → 20 | 48 → 48 | 68 → 68 |
| One command reversed | 20 → 20 | 48 → 48 | 68 → 68 |

The loop took control in all restored copies. With altered motors it
let go again in every case. The unchanged motors lost control again
14 times, all on seed 5. The gain is concentrated in a small number
of events. Group the launches by seed and last tick under control.
Only 14 groups remain. On the first available launch of each group,
the original failed all 14 times and the restored controller failed
once. This grouping was an additional check chosen after seeing the
concentration. A single sequence of rescues cannot supply dozens of
independent confirmations.

```sh
PYTHONPATH=. uv run python research/tools/flight_launch.py --last-loop --run 0 1 2
PYTHONPATH=. uv run python research/tools/flight_launch.py --last-loop --run 3 4 5
PYTHONPATH=. uv run python research/tools/flight_launch.py --last-loop --show 0 1 2 3 4 5
```

### Continuing after a recovered launch

Use the same six layouts. At minute ten continue unchanged, weaken a rotor
or reverse the first motor command for the entire second half. Within each
of these conditions compare normal learning with offering the last
controller at every actual relaunch missing its motor model. Include a
third treatment permitting at most one offer per accepted fit, so a failed
fit cannot keep trying without new evidence. Only the diagnostic knows
the launch tick. Keep every other decision and update live.

The primary count is impacts in the entire second half, with repeated
offers on unchanged motors compared to the natural continuation.
Also record targets, early impacts, feeling, time airborne and number of
offers. Repeat on the two motor changes even if the damaged drone never
recovers. The original copy must match all 30,000 unchanged steps per seed.
These conditions measure the consequences of intervening with perfect
knowledge of launch times. They cannot establish that the learner could
detect a launch, especially with noisy readings.
