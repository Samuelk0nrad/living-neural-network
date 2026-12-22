# Round 10 · When should feedback change an action?

22 December 2026. Recorded before scoring the post-training methods. [Rationale and retrospective checks](../external/when-to-trust-feedback.md) · [Round 9](../round-9/README.md)

## Question and boundaries

Does a network learn **which action benefits from feedback**, even when a surprising outcome might be a one-off error? The current estimator produces an initial reward prediction using a shared model and a correction from the last eight or sixteen reported outcomes. The archived replay found that a reduction in raw forecast error accompanied 94.6% of harmful switches. Merely choosing the more accurate predictor on recent observations failed a matched reassignment check.

Hold the existing 4,073-parameter motion and reward network fixed in the first experiment. Post-train the scoring calculation. One set of parameters serves every body, action and situation. No body ID, terrain, wiring identity, simulator seed, clock, event, true goal, hidden state or unchosen outcome enters the model. The simulator can use hidden information to generate labels. Do not select a controller from hindsight calculations.

## Evidence available before acting

Each decision has at most sixteen completed records, zero padded from the left. Each record contains a validity bit, the reported reward, the prior and corrected one-step forecasts of reward, both estimates evaluated at the observed next readings with their **old fit**, the root mean squared motion error and the root mean squared predicted displacement. Store the forecast before executing the action. Record errors before fitting the next correction. The frozen predictor still uses its ordinary eight motion and eighteen reward slots. All methods use the same underlying network, forecasts and action proposals.

A menu has 19 or 21 commands. Each command supplies a validity bit and the prior and corrected scores at both 80 ms and 160 ms. Neither candidate order nor padding should matter except for exact ties, where the original first maximum wins. Each new learner receives the same history, menu and simulator scores, with eight passes at batch size 256. Record parameter counts, run times and the limits of any comparison that differs in resources.

## Parallel tests

- **Choice.** Predict the signed benefit of taking the corrected winner instead of the prior winner. Compare with predicting only who wins and with excluding historical evidence.
- **Sequence.** Learn how the order of previous surprises changes the value of the correction. Compare with a control that loses the ordering.
- **Relative scores.** Compare one trust value for a whole menu with a shared transform applied to each command. Test whether a loss targeting the command decision helps more than matching reward differences.
- **Horizon.** Compare training that holds the command for two steps with executing it once, observing the resulting reward and replanning using the same controller in each branch. Include a longer continuation. A held command for 160 ms is an evaluation convention. Real decisions are 80 ms apart.

## Data

Use exploratory Original files from Round 9 for engineering and pilot work only. Generate fresh post-training histories in the four original physics families and four training layouts. Randomize delays, mechanics and goals. Include unchanged goals, a hidden goal reversal, a single false reward that looks exactly like the reversal, reward noise, drifting targets, a transient or persistent sensor offset, weaker motors and changes to gravity. The outcome scored for training is the underlying environmental reward even when the reported feedback is corrupted. A pair with identical past observations must get identical predictions until new evidence arrives.

Use 32,768 example menus for the first pilot. Fit entirely new Original and Fit cross networks for confirmation with seeds 1000–1011 using the Round 9 training procedure. Use 65,536 new post-training examples per seed for the main study. Keep the four transfer bodies and all seven main evaluation bodies out of the training generator. Reserve the cable simulator and new port counts for a separate stress test. Later adjustments after inspecting a result must be labeled as follow-ups and given their own data.

## Tests and controls

Freeze the pilot choices and confirmatory contrasts before scoring the new fits. Include Live, prior alone, the best fixed blend selected on generated development worlds, the recent-error comparison, Fit cross, and controls for when feedback is used. On fixed histories compare a learned method with a shuffled assignment or shuffled evidence that preserves the relevant group. Report the exact control and what it can establish. Repeated decisions share observations and weights, so use whole training seeds as the independent unit.

On starts 170000–170095, eight per fit, replay the [Round 9 choice protocol](../round-9/deployment-protocol.md) using the Original driver. Score the same eight checkpoints at 0 and 40 ms on seven main bodies, with four additional mechanisms reported separately. Use the same candidate draws for every observer. The 160 ms cost is the gap between the chosen and the best measured command in that menu. Keep all ties and crashes. Report body omissions and the held-out group independently. Pair 20,000 bootstrap draws over seeds with seed 10109, one-sided paired sign tests excluding ties and Holm correction across the declared primary contrasts. Require a mean decrease, upper 95% bound below zero, at least ten paired wins and adjusted p below 0.05. These tests alone cannot qualify a controller.

Evaluate full 20-second visits at ordinary timing and with motor delays. Include new goals, ring, moving targets, reversals, motor flips and ordinary failures. Retain the [earlier driving checks](../round-9/protocol.md#what-counts-as-evidence). Gains at both main timings need ten wins each. Veto consistent harm on protected tests or increased ordinary crashes or falls. Look for false reactions to single bad observations and slow recovery from real changes separately. For a live default change also require a direct comparison with the actual installed default. Temporary adaptation within a visit establishes no lifetime retention or physical robot performance.
