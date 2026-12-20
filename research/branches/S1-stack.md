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
