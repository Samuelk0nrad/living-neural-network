# Round 7 handoff · 21 December 2026

**Round 7 is complete. Research is paused.** The default is still
**Fixed 460**. **Adaptive 341** is the current choice for average reward.
**Large 341** is the strongest tested file to try when commands arrive
40 ms late. No new method passed the full replacement criteria.

[Open the new models in Live 3D](live.md) ·
[Compare the three saved files](http://127.0.0.1:8770/dashboard.html#overview?set=gpu&body=polar&delay=40) ·
[Inspect the training studies](http://127.0.0.1:8770/dashboard.html#research?group=widthConfirm) ·
[Reproduce the results](reproduce.md)

## What changed

We trained a single controller to work across bodies without being told
which body it controls. The experiments changed how that shared network
uses memory, how we generate experience and how we update the weights.
We kept the same controller at deployment across all eleven bodies.
There are no new body-specific control rules.

We tested a transformer for weighing previous rewards, attention and
signed combinations of previous movements, longer histories, different
model sizes, changed motor physics, more simulated lives, sensor counts,
smaller learning steps and two goals for one trajectory.
The [full results](README.md) include unsuccessful methods.

The GPU studies produced **804 distinct trained weight files** on one
RTX 4080 SUPER. The development studies account for 720 and the four
independent tests for another 84, counting shared weights once.
We also trained 48 fresh CPU reference models for those four tests.
The live viewer includes **16 new examples** from development, all from
training seed 341. It also retains the separately evaluated Large 341.
The [guide](live.md) explains what changes in each pair.

## What the model does now

1. **Pretrain in generated worlds.** A procedural simulator varies the
   dynamics, motor and sensor wiring, delays and goals. From two copies
   of a state, try a command and zero drive. Learn the changes in the
   readings and reward, including how much the command helped.
2. **Predict twice with the same network.** Predict the outcome at
   80 ms. Put the predicted movement in a private history and predict
   the outcome at 160 ms with the same command. Both errors update the
   network together. The second error also trains the first prediction.
   This is the [two-step objective](../round-6/two-step.md) in one
   training run.
3. **Choose and measure.** Score 19 or 21 commands, send the most
   promising one for 80 ms and choose again with real simulator feedback.
   Adaptive 341 uses the last two prediction errors to decide how much
   to rely on windows of eight and sixteen rewards. The new viewer
   models keep their weights fixed. Their temporary memory changes as
   they act.

The 3D view shows the simulation from the outside. The models receive
numeric channels, actions and reward. They do not see the rendered scene.

## What held up

**One saved file.** The [fixed-file test](gpu-file-results.md) compared
the same three controllers on 96 fresh starts per body. The primary
score gives equal weight to seven bodies. The tray, crane, tanks and
reaction wheel are separate checks. Large 341 gained **0.0614** over
Adaptive 341 under 40 ms delay (95% paired interval +0.0477 to +0.0753).
It won 94 of 96 delayed trials on the telescoping arm. Excluding that
arm reduced the gain to +0.0151. Its ordinary lead was only +0.0043
(−0.0066 to +0.0154). It lost 0.1115 on the reaction wheel against
Adaptive and crashed the quadcopter 25 more times than Fixed 460.

**Training from scratch.** Each row below uses 12 new training pairs,
each tested on eight matched starts per body. The numbers are changes
in mean reward over the listed control. Parentheses give the number of
training pairs that improved. Different studies used different starts.

| Change tested | Control | Ordinary | 40 ms delay |
| --- | --- | ---: | ---: |
| [Small signed network](scale-confirm.md) | Adaptive CPU | +0.0091 (9/12) | +0.1073 (12/12) |
| [Change motor direction in training](physics-confirm.md) | Same GPU model, unchanged motors | +0.0006 (6/12) | −0.0064 (3/12) |
| [More practice and larger batches](volume-confirm.md) | Same GPU model, smaller batches | +0.0171 (9/12) | +0.0014 (8/12) |
| [Smaller updates at one million weights](width-confirm.md) | Same GPU model, original updates | +0.0144 (9/12) | +0.0020 (6/12) |

All four beat their Adaptive CPU reference under delay in all twelve
pairs, but those comparisons change several things at once. The last
three rows isolate the changes more closely. The million-weight model
beat Adaptive by +0.1168 under delay and +0.0197 without it, with
**53 more cart falls and 26 more quadcopter crashes** in ordinary
conditions. The cost in failures matters even when the average improves.

## What is missing or still fails

- **Good forecasts can lead to bad actions.** More history helped on
  generated worlds and hurt on the seven evaluation bodies. The
  [action audit](transfer-audit.md) found that movement prediction
  improved while ranking commands by actual reward got worse.
- **Goals compete.** A [second reward on different sensors](twin-audit.md#which-goal-improved)
  improved short decisions for that goal in all 18 small model pairs
  and worsened them for the original goal in all 18. Full visits lost
  about 0.25 reward. The combined short score concealed the tradeoff.
- **Scaling has limits.** At [equal GPU time](compute.md), a medium
  network improved both timings over the small original. Larger
  networks lost ordinary reward. Eight times as many distinct training
  worlds [did not establish a benefit](volume.md) over repeated practice.
- **Transfer is still limited.** New starts can share familiar physics.
  Unexpected delay, unstable bodies and sensor duplication remain
  problems. Running two million-weight models together can also slow
  real-time playback on the quadcopter.
- **No physical deployment or lifelong learning.** The world generator
  is programmed. We have no learned scene generator, camera controller
  or evidence of safe real-world control. A recent-average baseline beat
  the models on long forecasts from [two real drive recordings](drives.md).
  The new demos do not retain what they learned across sessions.

## What I would do next

These are proposals. No further round has started.

1. **Train for the decision the model actually makes.** Use simulator
   copies to score a whole set of plausible commands from the same
   state. Train the existing network to rank those commands and estimate
   the cost of a bad choice. Compare with the current command-versus-zero
   objective at equal simulator and training budgets. [Rationale](decision-evidence.md).
2. **Preserve the original goal.** Test whether balancing the reward
   differences across goals keeps one goal from dominating the update.
   Report each goal separately. Require gains on the original task and
   the new one before claiming transferable learning.
3. **Reserve genuinely unfamiliar tests.** Hold out whole families of
   dynamics and wiring, including abrupt changes partway through a
   visit. Measure recovery time, reward, falls and crashes. Only then
   consider a controller that carries learned changes across visits,
   with checks for forgetting earlier bodies.
