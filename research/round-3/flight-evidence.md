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
