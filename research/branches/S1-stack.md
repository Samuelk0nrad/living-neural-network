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
