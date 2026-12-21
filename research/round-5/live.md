# Watch a trained model in 3D

Open the [live viewer](http://127.0.0.1:8770/live.html) on the running lab.
To start a server from the repository root, use the following command.

```sh
uv run --locked -m lab.watch --live-3d
```

Add `--no-browser` to print the addresses without opening a tab.
The default address is local to this computer. The viewer uses the
repository's copy of Three.js and the local Python simulator. No cloud
account, model service, camera, physical robot or Internet connection
is required once dependencies are installed.

## Which page should I open?

- **[Live 3D](http://127.0.0.1:8770/live.html)** loads trained weights and
  runs new decisions. Each tab owns separate agents, physical bodies and
  random streams. Closing or restarting discards that tab's learning.
- **[Research](http://127.0.0.1:8770/dashboard.html)** reads published
  measurements. Choose a lab body on the overview or open a model example.
  **Watch live in 3D** starts a fresh run of that setup.
- **[Classic viewer](http://127.0.0.1:8770/)** controls the original
  benchmark session, including any life selected with `--keep`.
  [Bench results](http://127.0.0.1:8770/results.html) can restart that
  session. The research viewer has no access to the saved life.

## Why the viewer has its own session

The research question is whether the same learned computation transfers
across bodies. A saved animation could show the path we measured, but
could not answer what happens on a different seed or after a motor
change. The [live simulator](../../lab/watch/experiment.py) loads one of
the [twelve pretrained checkpoints](reproduce.md#saved-models) and uses
the existing action schedule and physics. The browser requests one
decision at a time. This bounds the work when playback pauses and keeps
each chart synchronized with the rendered motion.

The default is the 4,058-weight centered model with fixed weights.
The [new arm result](center-path.md) did not pass the quadcopter crash
criterion. The [reversal study](motor-switch.md) missed its replication
threshold. Both experiments remain available in the viewer. Changing
the model, camera or comparisons adds no steering logic to a controller.

## First things to try

| Quick trial | What to watch |
|---|---|
| [Reaching arm](http://127.0.0.1:8770/live.html?body=arm&model=centered&seed=27100) | The arm first explores. Watch the tip and orange goal as the goal jumps. The ghost receives zero commands. |
| [Moving target](http://127.0.0.1:8770/live.html?body=tracker&model=centered&seed=27100) | Pause on a planned action. See how the four sensor weights differ. |
| [Rover circuit](http://127.0.0.1:8770/live.html?body=rovers&model=learned&reference=fixed&method=slow&seed=24000) | Compare learned memory and a fixed history on the first reserved rover life. The second rover delays each command by 100 ms. |
| [Lab circuit](http://127.0.0.1:8770/live.html?body=lab&model=wire&reference=frozen&method=slow&seed=14000) | Compare online training against a frozen copy of the same starting model across the arm, planar drone and tracker. |
| [Cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=ranking&seed=41000&stop=1) | Check what the first model from the [command test](candidates.md) overlooked. All commands can tie during a reset. |
| [Quadcopter](http://127.0.0.1:8770/live.html?body=quad&model=centered&seed=27100) | See raw rotor control, obstacle impacts, failed flights and automatic resets. Zero commands can still generate thrust. |
| [Motor reversal](http://127.0.0.1:8770/live.html?body=tracker&model=switched&reference=steady&seed=40000&reverseAt=101&stop=1) | Both copies have their motor signs reversed at exactly ten seconds. One trained on silent changes. Neither receives a warning. |
| [Telescoping arm](http://127.0.0.1:8770/live.html?body=polar&model=path&reference=teacher&seed=42000&stop=1) | Compare two-step and one-step training on a new mechanism with a mass sliding along a rotating boom. |

The examples use the first training initialization and first corresponding
simulation seed. A single life may favor either controller. Use
[the full comparisons](comparisons.md) to check generalization.

## What is actually measured?

Every decision starts with the model's real sensor history. The usual
planner forecasts two 100 ms steps for each of 25 possible commands.
It selects the highest summed predicted reward. The first eight commands
are random, followed by 15% random exploration. During exploration the
viewer may report a prediction for the action already chosen by the
schedule. The forecast never overrides the exploration draw.

Each body holds the chosen command over five 20 ms physics ticks.
The viewer receives those five actual poses. It never gives pose data,
unselected outcomes or the comparison controller's state to the agent.
The displayed body is a 3D representation of the motion. Only the quad
flies in three dimensions. The arm, tracker and rover operate horizontally.
The cart and two-rotor drone move in a vertical plane. The drone room uses
the simulator's rounded view coordinates, obstacle geometry and rotation
matrix. In the follow camera, the inset places both quads and the
target on a map of the room and reports the main quad's height in
metres. If one quad reaches a goal early, its next target can differ
from the other quad's. A violet marker shows the second target when
they differ. Meshes, rotor disks, trails, lighting and camera motion
are visual aids. If WebGL fails, a labeled 2D projection uses the same live ticks.

**Performance** is the mean reward over completed commands in the current
round or visit. A higher number is better. The signed difference subtracts
the comparison mean. The graph shows each command's measured reward. A
crash or fall can make the score negative while the simulator resets.
Use these numbers to compare controllers on the same body. They are
neither success percentages nor the normalized scores in the classic lab.

**Last decision** shows the motor values on anonymous wires before any
physical remapping. The forecast covers the next 100 ms. Actual reward
is the mean of the five tick rewards. Model and comparison see the same
initial conditions, draws and candidate sets. Their later states can
diverge. Both streams are simulated independently. **Ghost** affects only
visibility. The comparison continues when hidden.

**Inside the model** shows pre-action readings. Centered motion assigns
each reading a learned multiplier from 0 to 2. A high value alone does
not prove causal importance. See the [signal interventions](assignment.md).
The proposal bars rescale total predicted rewards within this decision.
The [goal offset model](switch-training.md) instead receives two goal
offsets and a supplied distance objective. Its motor proposals come from
the original fixed grid. It has no reward forecast to display.

## Inspect a decision

Use **Pause & check other commands** to stop on a completed plan. A
reset can make every outcome equal. The viewer reports an uninformative
tie in that case. If
the latest action was random, the viewer selects the most recent planned
action in that round. The pause slider lets you select earlier commands.
**Latest** returns to the current simulated time. Playing again continues
from that time. Inspecting an earlier command never rewinds the learner.

The [inspection code](../../lab/watch/experiment.py) reconstructs the
body from its state at the start of the round and the commands actually
applied. Each proposal gets a private simulator copy. Hold that command
twice and measure the mean over 200 ms. The chosen proposal's first
100 ms must reproduce the real reward exactly. The second step is a
hypothetical continuation because the live controller can change its
mind. The table shows both measurements, the original prediction and
the available alternatives. **Best in hindsight** only measures the
opportunity inside this candidate set and time horizon. Future simulator
outcomes never train the controller. See the [ranking test](candidates.md).

## Change a trial

- Drag to orbit, scroll or pinch to zoom, and use the camera menu or
  reset button to frame the scene again. Speed changes only the requested
  pace. A slower machine can take longer. No physics ticks are removed.
- The first round runs for 20 simulated seconds. A single body continues
  with the same model, memory, physics and random streams in later rounds.
  **Pause at round end** stops at the boundary. The round table keeps
  the latest 30 completed rounds. Each circuit runs six visits in the
  order A, B, A, C, B, A, then stops. Returning bodies resume where they
  paused. Different wire counts clear incompatible short-term state.
- The seed, model, body, comparison and **Update weights** settings
  start a fresh run. The seed button advances to the next seed. A
  shared address reproduces the setup from the beginning. An arbitrary
  combination is an exploratory trial. Only named protocols support
  evaluation claims.
- **Update weights** applies the experiment's slow Adam updates to a
  private model. With fixed weights, recurrent memory or recent reward
  fitting still responds to experience. A model comparison normally
  uses the same update setting on both sides. **Same model · frozen**
  explicitly holds the comparison weights fixed.
- **Reverse motors** flips all motor signs immediately before the body
  receives the next command. Both controllers keep their original history
  and see only the actual consequences. Turn it off to restore the
  cables. Orange shading marks affected commands. Reversing once labels
  the rest of the run as modified. The intervention changes only the simulated wiring. The
  dashboard can also start a trial with the motors reversed from the
  first command.
- **Save round** exports the current window as JSON with the setup,
  starting poses, readings, commands, rewards, per-tick poses and any
  inspected branches. It does not save optimizer state or a resumable
  life. Hidden tabs stop requesting decisions. A lost connection requires
  a fresh run, so a disconnected page cannot silently show a new learner.

| Key | Action |
|---|---|
| Space | Pause or play |
| Right arrow | Advance one 100 ms decision or one recorded step during review |
| R | Restart this seed |
| C | Reset the camera |
| F | Expand or restore the viewer |

The [viewer tests](../../lab/tests/test_live_experiment.py) compare live
actions, scores, crashes, sensor weights and rover poses with the original
measurements. The [reproduction guide](reproduce.md) explains how to
retrain and verify the checkpoints.
