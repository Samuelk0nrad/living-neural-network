# Round 8 · Training on the whole set of actions

Registered before training on 21 December 2026. [Research behind the design](evidence.md).

**Question.** If the simulator spends the same amount of work on
alternative futures, can the existing predictor learn to make better
decisions by comparing commands with one another? A positive answer
requires an improvement over the previous method **and** over the same
data trained with comparisons against zero.

## What stays fixed

Use the [Round 7 GPU settings](../round-7/scale-protocol.md). Cross
Small, Medium and Large with the original, attention and signed models.
Train the entire shared network from scratch. Use the same initialization,
32,768 generated visits, 32 recorded commands per visit, four layouts,
four physical families, 0/40 ms motor delays and goal transform in
every arm of the experiment. No evaluation body is used in training.
Fit with Adam at 0.002, 8,192 updates, 32-bit arithmetic and 0.01 reward
regularization. Deploy the existing Adaptive 8/16 rule at 0.001. No
change to inference, reward design or proposal sampling.

## Allocate the simulator budget differently

Every branch inherits the physical state, including the pending request.
Score the same command after 80 and 160 ms. The two-step neural forecast
uses its own first prediction. No measured branch endpoint can enter
the prefix, the real path, or the choice of a reached goal.

| Per fit | Original | All new methods |
| --- | ---: | ---: |
| Visits | 32,768 | 32,768 |
| Ordinary forks per visit | 8 | 3 |
| Full menus per eight visits | 0 | 3 |
| Simulated 80 ms commands | 1,835,008 | 1,835,008 |
| Paired examples per update | 256 | 130 |
| Full menus per update | 0 | 12 |
| Two-step action forecasts per update | 512 | 512 |
| Two-step action forecasts per fit | 4,194,304 | 4,194,304 |

One ordinary fork costs three extra commands. The first factual command
is already recorded. Repeat it once and run zero twice. At a sampled
fork keep its two zero outcomes, draw ten independent uniform motor
vectors, multiply each by its largest absolute coordinate and add their
negatives. Run those 20 commands twice each. This is the live menu
at the odd, zero-based decisions available at the training forks.
On average `32 + 3 × 3 + (3/8) × 40 = 56` commands match `32 + 8 × 3`.

Balance fork times inside each family and delay. Shuffle pairs and
menus separately without replacement, reshuffling on exhaustion. The
new data contain fewer distinct prefixes, more actions at those prefixes
and different replay counts. Record wall time separately. An equal
forecast count does not guarantee identical runtime or floating-point work.

## What each loss teaches

All treatments use both measured displacements and both rewards for
**every** candidate. For each, the base loss is mean
`sqrt(1 + normalized_displacement_error²) − 1` plus half the mean
squared reward error. Add 30 times the decision term below. Average
pair and menu losses by their action counts (260 and 252 per update).
Keep the original squared half-gap for the ordinary pairs.

For a menu let `y` be the vector of measured two-step mean rewards,
`p` the predictor's corresponding means, `e = p − y`, `K = 21` and
`b` the index of the highest measured reward. Ties in the regret loss
share the reference equally. Centering always stays inside one menu.

| Method | Decision term for a whole menu |
| --- | --- |
| Zero | Mean `((e[i] − e[0]) / 2)²` over all nonzero proposals. The control gets every new label. |
| All pairs | Mean `((e[i] − e[j]) / 2)²` over unordered pairs. Compute as `K / (2(K−1))` times population variance. |
| Soft ranking | `K / (K−1) × τ² × KL(softmax(y/τ) ‖ softmax(p/τ))` with `τ = 0.03`. |
| Regret | `((max(2p − y) − (2p[b] − y[b])) / 4)²`. Focus on an overrated competitor. |
| Effects | All pairs plus a change to menu motion. Average the original motion loss and the same loss on errors after subtracting their mean across actions per sensor and time. |

The first two rules coincide on two actions. Soft ranking approaches
the all-pairs loss when all scores are close on the temperature scale.
The temperature comes from the [prior proposal](../round-7/decision-evidence.md)
and the [scale of measured action effects](../round-7/command-audit.md).
For the model's pick `j`, the regret expression before dividing and
squaring is at least `2(p[j] − p[b]) + y[b] − y[j]`, hence at least
the actual loss of the choice. This need not hold after rescaling.
The experiment compares methods empirically.

## Development and selection

Use fits 340–345, four starts per fit (44000–44023), the seven primary
bodies, both timings and the prior changed-goal checks. Reuse the
archived original GPU and CPU reference runs only after matching their
identities. One visit has 250 decisions and 5,000 proposals over 20 s.
The 270 new training runs cover nine predictors and five losses. Only
the four nonzero-reference losses can advance.

For each contender compare with the original training and Zero for that
same architecture, and Fixed 8 and Adaptive CPU. Apply the [prior
screen](../../lab/continual/attention/physics_choice.py) to each
comparison. Require positive mean gains, at least four of six positive
paired fits at both timings, and a positive combined gain after omitting
any one body. Rank by fewest failed reference screens, then fewest
consistent losses, fewest increases in ordinary failure categories,
highest worst mean gain across all references and timings, then name.
Report every outcome. Advance one method only. If none pass all four
screens, the fresh run is explicitly exploratory and cannot promote
the method. A six-fit development win is never sufficient.

## Fresh test and measurement of decisions

For the one selected recipe retrain from scratch on seeds 800–811.
Compare with freshly trained Zero, original GPU, Fixed 8 and Adaptive
CPU, plus a no-drive diagnostic. Test on eight fresh starts per fit
(110000–110095). Use the [prior test](../round-7/width-confirm.md)
with all eleven bodies, the same seven-body primary score, 0/40 ms,
60 ms and surprise delay, goal and motor changes. Keep both timings
separate. Use 20,000 paired resamples of twelve whole training fits,
seed 8118. Require mean improvements and at least ten wins in twelve
at **both** timings against **each** reference. Veto any higher ordinary
failure total by mechanism or consistent loss on a protected measure
under the [existing decision rule](../../lab/continual/attention/confirm_results.py).
Do not select a saved file from this test.

Independently, let the original GPU network drive the seven primary
bodies on the shared starts under both main timings. Compare all
observers on its identical pre-decision histories after 8, 31, 32, 63,
64, 127, 128 and 223 commands, covering both menu sizes. Record predictions
before trying each command twice on an independent simulator copy.
Primary decision measure is actual regret, best measured two-step mean
minus that of the predicted winner. Also inspect the best-choice rate,
relative reward errors, movement effects and random-choice cost. These
checks explain the decisions and have no vote in selection. Full visits
let each controller choose again every 80 ms.

Do not change the default live file on this evidence alone. A change
of default requires the separate saved-file and latency evidence used
in [Round 7](../round-7/gpu-files-protocol.md).
