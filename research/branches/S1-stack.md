# S1 · combined controller

## What to try

Start a fresh controller in the obstacle course.

```sh
uv run -m lab.watch stack --world "quad:course='mixed'" --seed 0
```

Bring up the live view first and watch the four rotor commands change as
the controller learns. An initial crash is common. The simulator relaunches
the body after a crash. It does not choose the motor commands. Follow both
the number of targets reached and time airborne.

Switch to a tracker with microphones or a small picture. The switches attach
and detach ports in the same brain. A move back to a visited body restores
the body and its wiring. A fresh brain starts a new life. Use a fresh brain
when comparing a newly measured single-body trial to the benchmark.

## What runs at each tick

1. **Eyes and ears.** The outside layer maps images and audio to shorter
   lists of numbers. A colour camera uses frozen visual features plus a
   mapping learned from the feeling signal in this life. Small images and
   sound use the simpler encoders. Ordinary vector readings pass through.
2. **Balance.** The reflex looks for repeated losses of control and rescues.
   It sees motion readings before missing values are filled. After learning
   a loop it treats a motor command from inside as a movement request.
3. **Belief.** The estimator can keep a prediction alive when a signal
   disappears or borrow evidence from another sensor.
4. **Steady.** The core fits models of movement and feeling, compares
   possible actions and sends its choice back through the same layers.

Each component keeps its state. This is a systems check of the four existing
experiments. There is no input describing what world is present. The sampling
order matters. The picture front end also compresses the quadcopter's small
range image. The inner core's request can differ from what the motors do
when the reflex is holding the vehicle. Both effects could make a combination
worse than a component on its own.

## How to separate the effects

The commands below use distinct result names so they do not replace the
published measurement. Use the same seeds and lengths for each comparison.

```sh
uv run -m lab.bench stack --lives pilot,course --resume combined --name combined-flight --jobs 3
uv run -m lab.bench "stack:estimate=None" --lives pilot,course --resume no-estimate --name combined-no-estimate --jobs 3
uv run -m lab.bench "stack:vision='senses'" --lives camera --resume simple --name combined-simple --jobs 3
uv run python research/tools/paired.py combined-no-estimate combined-flight
```

## Verification log

On 20 December, seed 2 ran the 24 public lives at 0.004 of their normal
durations with no controller exception or command fault. A separate test
kept one brain across a tracker, an arm, a quadcopter, a colour scene,
audio and the original tracker. Short replays matched the benchmark
commands exactly in four bodies. These checks cover interfaces and timing.
A full run is required to judge learned behavior.

Two conditions outside the ordinary lives broke the first integration.
Starting with only an unopened camera gave the core a zero-length vector.
Replacing equipment on a socket could apply an old layout to new data.
The encoder now collects frames while the downstream learner has no
connected inputs or outputs. A socket with a changed shape, modality or
role gets separate internal wires. A returning device reuses its slots.
Retaining those slots uses more memory as new equipment appears. The same
socket and layout do not identify two different physical units.

Tests now cover an idle birth, camera-only startup, 64 to 96 to 64 pixel
images, motor and sensor substitutions, and malformed inputs rejected
before detaching a working device. For unchanged layouts the commands and
forecasts agreed exactly with the corresponding manually connected layers
in a test with a vector, a motor, a colour camera and two microphones.

On 20 December, [one continuous run](../tools/data/continuous-stack.json)
kept the same controller for 10,000 ticks (200 simulated seconds). The
tracker gained a motor, sonar, microphones and a retina. A microphone
failed and returned. The brain then moved to an arm, a quadcopter among
obstacles, a noisy drone and a colour camera task. It returned to the
quadcopter, arm and original tracker. The test applied 21 events, including
swapping motor cables, a gust and a damaged rotor. At the end the original
body objects and initial wiring were still present. There were no command
faults or malformed forecasts. This checks continuity and signal integrity.
It gives no estimate of retained skill.

The run took about 24 minutes 32 seconds on this machine with the other
bench jobs active. That includes all three comparison policies, physics
and checks at every tick. It is not a single-core speed measurement. In
particular, sustaining the 50 Hz simulation clock in real time across
this many devices remains unproven. See L80 for the cost of old layouts.

The full comparison, including the colour lives and the separate exam,
started with the exact layer choices above before any adjustment to the
combination. Each of the 28 lives uses three seeds and a fresh brain,
unlike the continuous exercise.

### Keeping a live learner

Use `uv run -m lab.watch stack --keep bird --world "quad:course='mixed'"`.
The same command resumes the last saved tick, including the other bodies
and their wiring. See [the viewer guide](../../lab/README.md#keep-a-life-between-sessions).
Starting a different learner from the results page preserves the original
life. A new learner is temporary. Benchmark trials remain separate.

The first check returned from a paused quadcopter to an earlier tracker.
Both copies saw exactly the same raw sensor arrays, forecast the same
next readings and sent identical commands at every step. The longer
[restart check](../tools/resume_life.py) reuses the continuous plan,
with an extra restart during camera learning. It compares all of the
above plus the actual motor outputs, feeling and comparison trajectories
against one uninterrupted session. The files it writes are temporary.

### Memory across many bodies

Each body gets its own wiring in the viewer. Keeping all those wires can
make the model allocate a matrix for pairs of features that have never
been active together. This can prevent a long session from continuing.
Two representations in the [live viewer](../../lab/watch/storage.py)
preserve the existing calculations.

- Steady already sets links between its active and inactive features
  to zero on a change of layout. The viewer stores each surviving square
  section and its column numbers, and supplies the prior diagonal for
  columns without updates. Planning may read an arbitrary subset without
  changing that partition. A learner that keeps its cross terms continues
  to use dense storage.
- Belief needs those cross terms. For each sensor it stores every pair of
  columns that sensor has ever used, including earlier combinations it
  does not currently see. Wires that have never participated in an update
  for that sensor still have their initial uncertainty. The first update
  involving one allocates its row and column.

The [inventory](../tools/data/live-storage.json) followed the viewer menu
in order, spent six ticks on each of 22 layouts and returned to the first
tracker. All 138 ticks had correctly sized finite commands and forecasts
where supplied, with no wiring faults. These short visits test allocation.
The colour cameras are still exploring at six ticks. They have not opened
the learned visual features. The two camera tasks and the long restart
test examine those separately.

| Number of layouts | Controller dense MiB | Controller stored MiB | Estimator dense MiB | Estimator stored MiB |
|---:|---:|---:|---:|---:|
| 1 | 0.18 | 0.18 | 0.007 | 0.008 |
| 5 | 23.04 | 2.85 | 7.76 | 0.75 |
| 10 | 160.25 | 5.10 | 36.45 | 0.89 |
| 15 | 1,540.56 | 9.58 | 335.42 | 3.37 |
| 22 | 5,939.77 | 13.17 | 942.56 | 5.04 |

The numbers cover only covariance matrices and their indexing arrays.
The dense columns are calculated from the original dimensions and item
size. The stored columns count actual array bytes. Other costs remain.
For instance, Steady's model weights alone occupied another 49.34 MiB at
the last new layout. An earlier sizing pass assumed both colour encoders
had opened. That would have required about 6.5 GiB just for the two dense
controller matrices. The table reports the actual six-tick protocol.

```sh
PYTHONPATH=. uv run python research/tools/live_storage.py
PYTHONPATH=. uv run python -m unittest lab.tests.test_storage
```

The independent repeat matched the inventory byte for byte. The dense
learner remains the control in the benchmark. Tests compare every weight
and uncertainty after partially overlapping layouts, a full return,
random subsets, new sensors, failures, a save and restoration. Covering
all devices used at once would still require large dense blocks.
