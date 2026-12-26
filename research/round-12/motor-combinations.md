# Can the shared network learn joint motor effects?

[Measured physical coupling](hand-coupling.md) · [Single-motor forecasts](hand-response.md) · [Network](architecture.md)

## Why try it

On the public three- and five-joint arms, interactions account for about 1.5% and 2.1% of the RMS hand response to a simultaneous signed command after 40 ms, but 30.7% and 40.9% after 320 ms. Those percentages refer to signal amplitude. The earlier forecasts chained predictions and synthetic feedback. Here we separately ask the same cell for an observation after a held command.

One private call is an additive function of current motor commands for a fixed history. Each sensor-motor pair sees one current command. Averaging the resulting sensor predictions over motor wires cannot produce a current-command interaction. Earlier actions can still interact in memory. A second private call uses that same cell and its updated state, so information can cross wires before the readout. The private state is always discarded. The network that drives a body remains unchanged.

[Graph networks for physical simulation](https://proceedings.mlr.press/v80/sanchez-gonzalez18a.html) and [learning to simulate particles](https://arxiv.org/abs/2002.09405) motivated testing the number of exchanges. Their state representations differ from anonymous sensor and motor wires. [Sobolev training](https://arxiv.org/abs/1706.04859) uses derivative targets. Here four actual simulator outcomes give a finite contrast that requires no differentiable simulator label.

## Four training branches

At a question we sample two distinct motor ports A and B uniformly without replacement. Keep every other motor at its recorded command. From the same physical state and pending command, hold the four combinations ++, +−, −+, −−. A minus reverses the recorded command on the indicated port. Retain the readings after 1, 4 and 8 ticks. Only the original command advances the actual history for one tick. Random choices reuse the ordinary two intervention draws and remain matched across fits. The two evaluation durations longer than one tick have private elapsed codes −0.5 and −0.75. No intervention label enters the real observation stream.

Each anonymous sensor target is five times the change from the current reading. Split these four outcomes into their mean, two signed main effects and the interaction (Y++ − Y+− − Y−+ + Y−−)/4. Forecast errors on those components sum to the ordinary average corner error when all weights equal one. No reward or surprise label is used for these questions. Average the losses over durations and query positions.

For the signed row the interaction weight is eight times the ratio of average main-effect energy to interaction energy. Add 0.0025 to both energies and clip the ratio to [1, 16]. The balanced row averages losses for both signs of the same interaction label, keeping target energy, curvature and computation while canceling its signed gradient. Both rows use two private calls. The corners row uses unit weights. The once row uses the signed weights but reads after the first private call.

The balanced row cancels only the chosen pair's conditional mixed term. If one port from another interacting pair stays at its recorded value, that other interaction can still enter the mean or main effects. A benefit would show the value of explicit mixed supervision. A tie would not rule out learning interactions from ordinary examples.

## First comparison

Fixed before the first fit. Each panel starts four replicas together, runs 1,024 open-loop updates and then 512 ordinary goal updates. The training seed is 2493100. Each update uses 12 lives with 16 steps, questions at zero-based steps 3, 7, 11 and 15 and seven extra tape entries. Alternate 11 readings with three motors and 17 readings with five motors. A warm panel begins at `long_run-1241` with width 128, physics rate 0.00035 and goal rate 0.0002. A fresh panel begins at width 64 with rates 0.001. The panels differ in initialization and schedule. They cannot isolate width.

The primary test compares signed and balanced at the physics endpoint on 320 ms, using all sensor readings and exactly second-order sign terms. Require positive skill relative to predicting no pair effect and a gain over balanced on both arms before treating this as evidence for interaction learning. Report all higher orders together, effects on hand coordinates alone, other durations and main effects as diagnostics. Paired intervals reflect variation across starts. A first panel is exploratory until repeated with other weights.

The scorer selects the first 32 common feasible targets among public candidates 6020000 through 6020127. Each motor takes both signs at amplitude 0.7 in the full combination grid. Evaluate after 15 random commands to match the training phase and after 16 for a new exploration draw. The same starting weights get both one- and two-call reads. The second call uses no additional physics step. The scorer alone identifies hand coordinates. Recheck after goal training and measure direct arm holds separately. Strong private forecasts alone would not demonstrate better control.

## Verification

Run the corner, motor fork and joint probe unit tests. They cover matched actions and random draws, detached physical labels, gradients, packing, recorded configuration and a comparison of the independent NumPy forecast with both Torch training implementations. To regenerate a direct comparison, supply repeated `--weight NAME=PATH` arguments to `python -m lab.continual.loop.joint_probe --history 15` and repeat with 16. Put the balanced checkpoint first for paired differences. Use the same order within each stage.
