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
change. The [live simulator](../../lab/watch/experiment.py) loads
the same trained weights, action schedule and physics as the research
runs. The browser requests one decision at a time. This bounds the
work when playback pauses and keeps the charts synchronized.

The [default model](../round-6/control.md) has 4,058 weights. It
learned from synthetic worlds with and without motor delay. It plans
from the first decision. The weights stay fixed by default while a
temporary reward correction uses up to eight past observations.
[Earlier models](reproduce.md#saved-models) remain available for the
original studies. The camera, rendering and ghost never steer the model.

## First things to try

| Quick trial | What to watch |
|---|---|
| [Adaptive 341](http://127.0.0.1:8770/live.html?body=rover&model=adaptive&reference=candidate&seed=66000&stop=1) | Compare the best [average reward](../round-6/adaptive-results.md) in the latest test with fit 460. In **Inside the model**, watch the mix of short and longer reward history change after the first eleven decisions. |
| [Same weights, different feedback](http://127.0.0.1:8770/live.html?body=tracker&model=adaptive&reference=selected&seed=66000&stop=1) | Both copies use fit 341. The second keeps just the last eight rewards. Their decisions can diverge once the first copy has enough observations to compare histories. |
| [Fit 341 against fit 460](http://127.0.0.1:8770/live.html?body=rover&model=selected&reference=candidate&seed=62000&stop=1) | Both use the same 80 ms training recipe. Compare the rover's heading and distance to the goal. [Fit 341](../round-6/file-results.md) scored higher on average but used ring feedback less effectively. |
| [Connected tanks](http://127.0.0.1:8770/live.html?body=tanks&model=candidate&reference=original460&seed=56000&stop=1) | Watch both water levels and orange targets. Water moves through a connecting pipe. After ten seconds the levels must trade places. |
| [Reaction wheel](http://127.0.0.1:8770/live.html?body=wheel&model=effect&reference=original480&seed=60000&stop=1) | Watch the arm angle and the separately spinning wheel. It swings continuously without resetting. [Neither controller sustained balance](../round-6/wheel-balance.md). |
| [Released files](http://127.0.0.1:8770/live.html?body=rover&model=candidate&reference=immediate&seed=58000&stop=1) | Run the exact 80 and 100 ms releases together. The older file drove the rover better on average. |
| [Late motors](http://127.0.0.1:8770/live.html?body=tracker&model=candidate&reference=immediate&delay=40&seed=58000&stop=1) | The same two files control the tracker with delayed commands. |
| [Tilting tray](http://127.0.0.1:8770/live.html?body=tray&model=candidate&reference=neutral&seed=56000&stop=1) | Watch the rolling ball, servo angles and impacts. |
| [Overhead crane](http://127.0.0.1:8770/live.html?body=crane&model=practice&reference=base&seed=50000&stop=1) | Compare extra practice against the original weights on a swinging payload. |
| [Reaching arm](http://127.0.0.1:8770/live.html?body=arm&model=centered&seed=27100) | The arm first explores. Watch the tip and orange goal as the goal jumps. The ghost receives zero commands. |
| [Moving target](http://127.0.0.1:8770/live.html?body=tracker&model=centered&seed=27100) | Pause on a planned action. See how the four sensor weights differ. |
| [Rover circuit](http://127.0.0.1:8770/live.html?body=rovers&model=learned&reference=fixed&method=slow&seed=24000) | Compare learned memory and a fixed history on the first reserved rover life. The second rover delays each command by 100 ms. |
| [Lab circuit](http://127.0.0.1:8770/live.html?body=lab&model=wire&reference=frozen&method=slow&seed=14000) | Compare online training against a frozen copy of the same starting model across the arm, planar drone and tracker. |
| [Cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=ranking&seed=41000&stop=1) | Check what the first model from the [command test](candidates.md) overlooked. All commands can tie during a reset. |
| [Quadcopter](http://127.0.0.1:8770/live.html?body=quad&model=centered&seed=27100) | See raw rotor control, obstacle impacts, failed flights and automatic resets. Zero commands can still generate thrust. |
| [Motor reversal](http://127.0.0.1:8770/live.html?body=tracker&model=switched&reference=steady&seed=40000&reverseAt=101&stop=1) | Both copies have their motor signs reversed at exactly ten seconds. One trained on silent changes. Neither receives a warning. |
| [Telescoping arm](http://127.0.0.1:8770/live.html?body=polar&model=path&reference=teacher&seed=42000&stop=1) | Compare two-step and one-step training on a new mechanism with a mass sliding along a rotating boom. |

Examples of a training method use its first training initialization and
first corresponding simulation seed. The separate [file choice](../round-6/file-choice.md)
used 16 development starts to select fit 341. Its example uses the first
of 96 new starts. A single life may favor either controller. Use
[the training comparison](../round-6/control-results.md), [fixed
files](../round-6/file-results.md) and [earlier studies](comparisons.md)
to check how often the result repeats.

## What is actually measured?

Every decision starts with the model's real sensor history. The
current planner alternates between 19 and 21 possible commands,
including zero. It predicts two steps ahead, ranks their summed
predicted rewards and sends just the first command. The first
step lasts 80 ms. The second prediction uses its own forecast of
the first step. [Inspect one of those choices](http://127.0.0.1:8770/dashboard.html#model).

The current model completes 250 decisions in 20 seconds. The
previous immediate planner uses 200 decisions of 100 ms, with 25
proposals each. Both consider 5,000 commands per trial. Older
scheduled models replace the first eight decisions and about 15%
of later decisions with random commands. During exploration the
viewer may report a prediction for the action already chosen by
the schedule. The forecast never overrides the exploration draw.

Each step contains four or five actual 20 ms physics ticks. When
two models act at different rates their clocks advance independently.
At each frame the viewer shows the same elapsed time for both. The
ghost may be partway through its current command. The viewer never
gives pose data, unselected outcomes or the comparison controller's
state to the agent. The displayed body is a 3D representation of the motion. Only the quad
flies in three dimensions. The arm, tracker and rover operate horizontally.
The cart and two-rotor drone move in a vertical plane. The drone room uses
the simulator's rounded view coordinates, obstacle geometry and rotation
matrix. In the follow camera, the inset places both quads and the
target on a map of the room and reports the main quad's height in
metres. If one quad reaches a goal early, its next target can differ
from the other quad's. A violet marker shows the second target when
they differ. Meshes, rotor disks, trails, lighting and camera motion
are visual aids. If WebGL fails, a labeled 2D projection uses the same live ticks.

**Performance** is mean reward over elapsed simulated time in the
current round or visit. A higher number is better. The signed difference subtracts
the comparison mean. The graph shows each command's measured reward. A
crash or fall can make the score negative while the simulator resets.
Use these numbers to compare controllers on the same body. They are
neither success percentages nor the normalized scores in the classic lab.

**Last decision** shows the motor values on anonymous wires before any
physical remapping. The forecast covers one native decision. Actual
reward is the mean of the underlying tick rewards. Model and comparison
start in the same conditions. The number and size of proposals can
differ between planners. Their later states can diverge. Both streams are simulated independently. **Ghost** affects only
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
twice and measure the mean over 160 or 200 ms. The chosen proposal's
first step must reproduce the real reward exactly. The second step is a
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
- Select a **motor delay** when available to keep applying the
  previous command for 40 or 60 ms after the next request. The
  60 ms delay can also start ten seconds into a trial. Both bodies
  get the same delay. Neither controller sees a signal telling it
  what changed. The graph and late reward reveal the effect.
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
| Right arrow | Advance one decision or one recorded step during review |
| R | Restart this seed |
| C | Reset the camera |
| F | Expand or restore the viewer |

The [viewer tests](../../lab/tests/test_live_experiment.py) compare live
actions, scores, crashes, sensor weights and rover poses with the original
measurements. Reproduce the [current comparisons](../round-6/reproduce.md)
or the [earlier checkpoints](reproduce.md).
