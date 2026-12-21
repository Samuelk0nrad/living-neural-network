# The lab

A test bench for brains that are meant to live: run forever, learn all the time, take
whatever sensors and motors are plugged in, and work in any body.

**Two evaluation tracks.** The [current study](../research/round-5/README.md)
uses `lab.continual` to measure return visits, control with different wiring,
and scaling pretraining. It builds on the [pilot](../research/round-4/README.md)
in `lab.transfer`. The original `lab.bench` still starts each core from
scratch and has separate scores, rules and saved lives.

## Watch the current model

Open [Live 3D](http://127.0.0.1:8770/live.html). Start the local lab with
`uv run --locked -m lab.watch --live-3d` if needed. The [viewer guide](../research/round-5/live.md)
lists the quick trials and explains their scores. Use **Body or circuit**
to choose a single body or follow a learner across six visits. Pick a
saved network and a comparison, then watch their actions and measured
reward. They share the starting conditions and exploration schedule.
The ghost has its own physics. **Check other commands** evaluates
alternatives on independent simulator copies. **Save round** exports the
actual ticks and scores for up to 200 decisions.

Each open viewer owns its own temporary learner. Closing it discards
online weight updates. Opening it never replaces the classic session at
`/` or changes any checkpoint. The classic command line options `brain`,
`--world`, `--seed` and `--keep` still refer to that original session.

## Find an experiment

Open [Living Lab](http://127.0.0.1:8770/dashboard.html) on the running lab
or use `uv run --locked -m lab.watch --dashboard` from the repository root.
`--results` also opens this page. Choose **Benchmark archive** or use
`--bench-results` to open the original results directly.

- **Overview** compares learned control with no motor input. The lab tab
  shows the 48-trial sensor study. Generated bodies use the earlier
  12-trial development comparison. Select a row to inspect a body.
- **How it works** shows one recorded decision. Select any proposed
  pair of motor commands to see its two predicted rewards.
  Choose **Learned memory** to see how the state on each wire changed.
  **Signal weights** opens a tracker decision. **One lifetime** lets you
  inspect each command and forecast. **Rover replay** lets you compare
  the paths of two learners with weight updates on or off.
- **Learning & memory** separates the reserved family, repeat trials,
  development configurations and fresh arrivals. Select **Flexible wires**
  to compare fixed history and learned memory at the same training budget.
  **Body control** covers
  anonymous wires and changing goals. **Pretraining** separates the
  number of weights, examples, training steps and physical families.
- **Model tests** groups the [follow-up comparisons](../research/round-5/comparisons.md)
  by question, including an offline prediction test with recorded hardware.
- **Notebook** includes [measurements](../research/round-5/results.md)
  and the [reproduction commands](../research/round-5/reproduce.md).
  Save a chart's numbers as JSON. The address preserves the current filters.

The dashboard reads saved measurements. **Watch live in 3D** starts a
new model trial for the selected example. The original benchmark's
**Watch it live** action changes the classic session.
Use `uv run --locked -m lab.continual.offline` to write a self-contained
copy of the current study to `lab/.cache/living-lab.html`.

## Run the original benchmark

```sh
uv run -m lab.bench noise                       # all lives except the exam, 3 seeds
uv run -m lab.bench noise --lives tracker,arm   # only some lives
uv run -m lab.bench noise --scale 0.25          # every life four times shorter
uv run -m lab.bench "name:option=1.5" --name x  # constructor options, own result file
uv run -m lab.bench noise --lives arm --per-seed # also print every seed alone
uv run -m lab.bench senses --lives camera       # the lives with a real colour picture
uv run -m lab.bench senses --lives all,camera   # groups and single lives can be mixed
uv run -m lab.bench stack --lives pilot,course --resume flight --jobs 3 --name stack-flight
uv run -m lab.bench stack --lives camera --first-seed 3 --seeds 3 --resume fresh-camera
```

Results are printed and saved to `research/results/<name>.json`. Each life also has
individual measurements (`per_seed`) and brain diagnostics (`stats_per_seed`).
Within a run, every seed uses the same pooled expert and baseline values. Compare
brains using matching sets of seeds and durations. For nonlinear quantities such
as memory, applying a ratio to averages can differ from averaging the ratios.
An asterisk on a printed score marks a partial group. Overall requires complete
coverage of all eight standard groups.

In **Results**, open one brain and pick a comparison under **Lives**.
Expand **Changes on the same seeds** to see how much the first brain gained
or lost on each trial. The left name is the brain being inspected. A change
of −2 crashes means two fewer crashes. The table leaves out incompatible
memory windows and runs with invalid commands or conflicting simulator versions.

The results page lists active `lab.bench` commands on the same machine.
It refreshes their counts every 20 seconds while visible. One trial is one
life on one seed. Completed checkpoints count when the bench accepts them.
The tables retain the last saved measurements until a run writes its result.

With `--resume LABEL`, a completed life and seed are saved under `lab/.cache/runs/`.
Repeat the command to reuse compatible trajectories. Use separate labels for a
builder and an independent reproduction. A changed world, life, brain, model
weight file, seed, scale or runtime can invalidate a checkpoint. Changing only
the scoring can reuse it. A stopped life starts again from birth. The cache
stores its observations and summary, never a trained brain. Use a distinct
`--name` when measuring a subset to keep an existing full result.

New runs of `pilot`, `course` and `rough_pilot` include `flight_per_seed`.
The observer counts targets and crashes, time airborne and the longest
uninterrupted flight. It also measures targets, crashes, percentage airborne
and average speed toward the current target while airborne over the second
half. These measurements do not affect the score or the controller. Older
runs without these counters show no count. Missing data do not imply zero
targets.

### Replay a measured flight

Select **Recorded flights** in Results, choose a controller and room, then
choose a seed. The same links are on the individual flight cards. You can
orbit the drone, look down on the obstacles or enable the distance rays.
The timeline marks reached targets in green. Amber marks crashes under
three seconds from launch and red marks later ones. Choose an event to
watch from three seconds before it. The crash list includes each flight's
duration. **Second half** skips to the evaluation window. When two or more
relaunches in that window end quickly in succession, the **quick crashes**
button starts at the beginning of the longest such sequence.
Space toggles playback and
the arrow keys move five seconds when a control is not focused.

To record a new controller, run

```sh
uv run -m lab.bench stack --lives course,pilot --record-flights --jobs 3 --resume my-flight --name my-flight
```

The optional recorder samples the actual simulator 10 times a second and
on each crash, relaunch and target hit. The player interpolates the observed
poses between samples. Score and flight counters still cover all 50 steps
per second. The rays show the physical sensor geometry, even in a run
where noise or delay affected the readings delivered to the brain. No
expert is drawn in a recording. The replay page never controls the live
session. Keep the referenced files under `research/flights/` alongside
the results. The bench can restore them from a recording checkpoint.

## Watching a brain live

```sh
uv run -m lab.watch planner --world drone       # opens http://127.0.0.1:8770
uv run -m lab.watch planner --world "tracker:blink=True" --seed 3
uv run -m lab.watch stack --world "quad:course='mixed'" --seed 0
uv run -m lab.watch stack --bench-results
```

One brain in one body, drawn in the browser while it lives. The page shows the body,
the cables between body and brain, the valence, and the brain's performance on the
bench's scale (0 = doing nothing or flailing, 1 = the expert). From the page you can
pause, step and speed up time, move the brain into another body and back, reverse or
swap motor cables, kill and heal sensors, trigger the world's events (plug in a
thruster, swap food and poison, ...), let the expert drive for comparison, and start
over with a newborn brain.

For a fresh single-body run the first body, controls and random baseline match
the benchmark for the same options and seed. The live performance display looks
back 30 seconds. The bench scores whole segments, pools references over seeds and
introduces scheduled events. Switching bodies manually keeps the brain and the
state of each body. Time in another body does not advance the old one.

### Keep a life between sessions

```sh
uv run -m lab.watch stack --keep bird --world "quad:course='mixed'" --seed 0
# Stop the server with Ctrl+C, then continue later.
uv run -m lab.watch --keep bird
```

The first command creates a local life called `bird`. If it already exists,
its saved brain, seed, current body, other visited bodies and charts take
precedence over the starting options. Pausing, moving into another body
and changing the wiring all stay in the same life. The server keeps running
when the browser tab closes. No simulated time passes while the server is off.

The **Saved life** control shows the last saved tick. Click **Save now**,
or let the server save every minute and at orderly shutdown. **Fresh brain**
and **Watch it live** from the results page first preserve the old life,
then switch to a temporary one. Restart with the same name to return to the
saved learner. Use another name for an independent life. A stopped learner
cannot replace a healthy save. A forced shutdown can lose progress since the
last save.

Saving is optional and available on POSIX systems. The viewer keeps a private
file and authentication key in `$XDG_STATE_HOME/living-neural-network/watch`
(by default `~/.local/state/living-neural-network/watch`). Keep these local
and private. Never install someone else's files or keys there. These files
contain Python objects, including the trained parameters and random streams.
They require the same Python, NumPy and simulation sources. The viewer checks
the file before decoding it and refuses a second writer. A snapshot can grow
large if many devices have been connected. The standard bench always starts
a new learner for each life and never uses a viewer slot.

To check continuity across separate Python processes, run
`PYTHONPATH=. uv run python research/tools/resume_life.py stack`.
It uses a temporary slot, follows the five-body plan and compares each tick
with a second, uninterrupted simulation.

### Combined controller

The `stack` specification is built from existing layers. Readings go through
`eyes`, `reflex2`, `belief`, then `steady`. The balance loop needs the raw
motion readings to detect a fall before the estimator fills gaps. Commands
travel back the other way. For comparisons, use e.g.
`"stack:vision='senses',estimate=None"` or `"stack:balance=None"`.
The keywords are `vision`, `balance`, `estimate` and `core`. The first three
can be disabled separately. Keep a picture front end for the colour camera.
An unprepared dense model would try to allocate a matrix over all 49,152
pixel values. The viewer and bench check this before attaching the scene.
Custom brains that can handle such frames directly can declare
`accepts_large_images = True`.

The combined controller can start with no devices. Call `attach` on a
replacement device, even when the socket name stays the same. The stack
recognizes each layout by name, kind, size, modality and shape. A different
layout gets new internal wires. Plugging the old layout back in reuses its
wires. Two physically different devices with identical descriptions need
distinct names if they should keep separate state. Supply image dimensions
as `(height, width[, channels])` and audio as `(samples,)` or
`(microphones, samples)`. Values still arrive in flat arrays.

To exercise one brain across five bodies and 21 changes in the viewer's
simulation, run `PYTHONPATH=. uv run python research/tools/continuous.py stack`.
This checks the commands and forecasts at every step. It does not measure
how much skill the controller retains.

Run the short tests with `uv run python -m unittest discover -s lab/tests`.

## What a brain is

A class in `lab/brains/<name>.py`, exported as `BRAIN`, derived from `lab.api.Brain`:

```python
def attach(self, port)            # port.name, .kind ("sensor" | "actuator"), .size, .modality, .shape
def detach(self, name)
def step(self, senses, valence, dt) -> commands   # dicts of name -> vector; commands in [-1, 1]
```

`step` is called 50 times per simulated second (`dt` = 0.02) for the brain's whole
life. `valence` is the only task signal: one number from the body, good when positive,
bad when negative. A brain may set `self.prediction` to what it expects `senses` to be
at the next step (a dict with the same names); the bench then scores its forecasts.

`lab/plugs.py` has the bookkeeping most brains need: `Plugboard` (one long vector for
all sensors, one for all motors, stable slots), `Scaler` (running normalisation) and
`grown` (enlarge an array when a port appears).

## The rules

These rules govern the original benchmark. For the pretraining experiment
use the [transfer protocol](../research/round-4/protocol.md).

1. **No knowledge of the worlds.** A brain must not import `lab.worlds`, and must not
   guess the world from port names, sizes or value ranges. Port names are opaque and
   the elements of vector ports are shuffled and sign-flipped differently in every
   life. Using a port's kind, size, modality and shape to build generic machinery is
   fine.
2. **One set of numbers for everything.** The same code and the same hyperparameters
   in every world and every life.
3. **It lives.** Created once, never reset, learning never switched off, nothing
   loaded from an earlier run. One exception, for front ends: a ready-made network
   whose weights were trained elsewhere, on data that has nothing to do with this lab
   (a public picture network trained on photographs, say). Its weights are read once
   from a file in `lab/brains/weights/`, stay frozen for the whole life and are never
   tuned on the lab's lives; where they come from is written next to them.
4. **Honest randomness.** All random numbers come from `self.rng`.
5. **Speed** is not a goal, but a tick should stay under about 5 ms on one core (10 ms
   in the bodies with many senses: `forager`, `see`, `hear`, `quad`; 20 ms in `scene`,
   where a picture network has to look at 128×128 pixels) so that the bench remains
   usable.

## The worlds (`lab/worlds/`)

| world | body | senses | motors | feels good when |
|---|---|---|---|---|
| `tracker` | puck with two thrusters | target offset, own velocity; or instead of the offset a 9×9 picture (`retina`) or four microphones (`ears`), with a decoy around | 2 | it sits on the moving target |
| `cartpole` | cart with a pole | pole angle and spin, cart position and speed | 1 | the pole stands; a fall hurts for a second |
| `drone` | planar drone with a flight controller | tilt, spin, velocity, target offset, height | 2 (tilt, throttle) | it hovers at the target; a crash hurts |
| `forager` | two-wheeled creature | 16-pixel colour eye, bumper | 2 wheels | it eats green food, not red poison |
| `arm` | two-joint arm | joint angles and speeds, hand-to-target offset | 2 | the hand is on the target |
| `scene` | the tracker's puck under a camera | own velocity, and a 128×128 colour picture taken from above, centred on the puck: a patterned floor, the target and three other things, camera noise | 2 | it sits on the moving target (which thing that is, it is not told) |
| `quad` | quadcopter in a 3D room with obstacles; four raw rotors, no flight controller, no self-levelling | spin rates, direction of up, own velocity, direction to the target, 26 distance rays; all in its own frame | 4 rotors | it is at the floating ball; touching anything hurts for a second |

The exam worlds `boat`, `beam` and `shower` (in `lab/worlds/exam.py`) are not listed
here on purpose; see "The exam" below.

`rough` (in `lab/worlds/rough.py`) is not a body of its own but a wrapper that makes any
of the bodies above behave like a real machine: a random error on every sense value at
every tick (`noise`, default 0.05), senses that arrive late (`delay`, default 2 ticks),
motors that need time to follow a command (`lag`, default 0.1 s), and for the
quadcopter a rescue that is never the same twice (`toss`: up to 5 degrees of tilt,
0.3 m higher or lower, a little spin and speed). The body, its valence and its expert
are unchanged, and the expert still sees the true state. The live viewer offers the
four rough bodies of the bench and draws each as the body behind its noisy nerves
(`--world "rough:body='drone'"`); the wires panel shows what the brain is given. A
script makes one with `WORLDS["rough"](seed=0, body="drone")`. It refuses
the tracker, because a rough tracker is one of the exam's bodies.

`scene` (in `lab/worlds/scene.py`) is the tracker again, with the same target path
and the same valence, but the brain is not told where the target is: it gets a colour
picture and has to find out which thing in it matters. The picture is wide enough to
hold the target wherever the puck is. Every thing has a shape, two
colours and a pattern; which look the target has is drawn anew for every life. With
`twin=True` one other thing has the target's shape and colours and differs only by its
pattern. The picture has 49,152 numbers per tick, so a brain needs a front end for
pictures to live here at all. The live viewer shows the table beside the picture the
brain is given (`--world scene`).

None of them has episodes. When the pole falls or the drone crashes the body is put
back after a second; the brain only feels it.

## The lives (`lab/suite.py`)

A life is one or more phases in some body, with events on the way. Performance is
always measured against two references run through the same life: 0 is the better of
"do nothing" and "flail randomly", 1 is a hand-written expert that sees the true state.

| life | what happens | what it shows |
|---|---|---|
| `tracker`, `cartpole`, `drone`, `forager`, `arm` | 20 minutes in one body | can it learn the body, and how fast |
| `see` | 20 minutes in the tracker, steered by a raw 9×9 picture instead of the camera; a decoy wanders in the picture too | can it make sense of an image |
| `hear` | 20 minutes in the tracker, steered by raw sound from four microphones; target and decoy hum at different pitches | can it make sense of sound |
| `look` | 20 minutes in `scene`: the tracker steered by a real colour picture, 128×128, from a camera above a patterned floor with three other things on it | can it find what matters in a real picture |
| `look_twin` | the same, and one of the other things has the target's shape and colours and differs only by its pattern | can it tell things apart by more than colour |
| `pilot` | 20 minutes in the quadcopter in an empty room | can it learn to fly with nothing but raw rotors |
| `course` | 20 minutes in the quadcopter among pillars, a wall with a doorway, a bar and a box | can it fly around obstacles |
| `motor_flip` | a thruster is reversed at minute 10 and put back at minute 20 | adapting, and remembering the old wiring |
| `arm_flip` | a joint motor is reversed at minute 10 | adapting |
| `rule_swap` | food and poison trade places at minute 20 | changing its mind |
| `plug_sensor` | a precise camera is added to a rough sonar at minute 10 | using a new sensor |
| `lose_sensor` | the camera dies at minute 10, the sonar is left | falling back on what remains |
| `plug_motor` | the second thruster arrives at minute 10 | using a new motor |
| `junk` | a noise sensor and a dead motor are plugged in from the start | ignoring useless devices |
| `two_bodies` | tracker, arm, tracker, arm | still knowing a body it returns to |
| `blink` | the target disappears for about a second at a time | inner state: acting on what it cannot see |
| `rough_drone`, `rough_arm`, `rough_cartpole` | 20 minutes in that body with noisy senses (0.05) that arrive two ticks late, and motors that need a tenth of a second | coping with the senses and motors of a real machine |
| `rough_pilot` | 20 minutes in the quadcopter in an empty room, with a little noise on the senses (0.01), one tick late, and put back a little differently after every crash | flying without a tidy simulator |
| `exam_boat`, `exam_beam`, `exam_shower`, `exam_rough` | 20 minutes in a body no brain was tuned on (only the project lead runs these) | how general the brain is |

Eight scores between 0 and 1 come out, and their mean is the overall score:

- **competence**: performance in the last 5 minutes of the five single-body lives
- **speed**: performance averaged over those whole lives, so early learning counts
- **adaptation**: performance after a motor is reversed or the rule changes
- **plug**: gain from a new sensor, use of a new motor, surviving a lost sensor (against what a hand-written controller gets from the sonar alone), ignoring junk
- **memory**: average of the skill recalled in the first five seconds multiplied by the skill retained over seconds 5–30, for each of three returns. Unlearned skills score zero. This measure was installed on 20 December 2026
- **state**: tracking while the target is invisible
- **senses**: performance in the last 5 minutes of `see` and `hear`, steering by raw picture and raw sound
- **flight**: performance in the last 5 minutes of `pilot` and `course`, flying the raw quadcopter
- **overall**: the mean of the eight scores above
- **rough**: performance in the last 5 minutes of the four `rough_` lives. Added on 19 December 2026 and reported beside the others, but not yet part of overall, because the brains measured before that day were not built with these lives. An expert whose commands come two ticks late still reaches 0.96 to 1.00 in all four, so the lives are possible
- **camera**: performance in the last 5 minutes of `look` and `look_twin`. Added on 19 December 2026. Not part of `--lives all` (run it with `--lives camera`) and not part of overall: only a brain with a front end for pictures can hold 49,152 numbers per tick
- **exam**: performance in the last 5 minutes of the exam lives; only there when they were run, and never part of overall

## The exam

Brains are tuned on the bodies above, so their scores say little about a body nobody
has prepared them for. The exam lives put a brain into four such bodies:

- `exam_boat`: a boat with a left and a right propeller that cannot move sideways and
  should stay at a buoy that jumps every 10 to 20 seconds
- `exam_beam`: a ball on a beam whose tilt the brain drives; the ball should sit on a
  mark that moves, and rolling off an end hurts
- `exam_shower`: a mixing valve whose water is felt 0.6 s late and mixes slowly, while
  other users disturb the temperature; the wanted temperature changes now and then
- `exam_rough`: the tracker with noisy senses that arrive two ticks late and sluggish
  thrusters

**The rule: whoever builds or tunes a brain does not run, read or tune on the exam**
(not `lab/worlds/exam.py`, not the `rough` option, not their lives). Only the project
lead runs it:

```sh
uv run -m lab.bench planner --lives exam
```

`--lives all` (the default) leaves the exam out (and the camera lives, see above). A result with exam lives gets the
score `exam`, which is printed and saved with the others but not part of `overall`.
