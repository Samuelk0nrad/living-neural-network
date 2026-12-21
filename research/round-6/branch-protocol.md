# Can one short predictor learn the value of its first command?

21 December 2026. A separate training comparison after the
[pair diagnostic](pair-audit.md). On new simulator copies, using
both 160 ms and 1.20 seconds of evidence to choose between a random
command and zero reduced mean loss in all eight conditions. All
four intervals for the generated families included zero. This
justifies an experiment. It does not show the labels are learnable.

## Supervise the same 80 ms controller

Keep the standard 4,096 generated episodes, the same two forecasts,
4,058 weights, eight passes and 8,192 updates. Use the same reached
and shifted goals. The model still learns from random histories and
sees no evaluation trajectory. Apply the same ordinary 80 ms planner,
eight-outcome reward history, regularization of 0.001 and scaled
proposals at evaluation. There is no long rollout in the viewer.

In every episode take two of the eight training forks. Balance the
positions across families for each layout. Keep the two original short
branches. Reuse just their first outcomes to start two other futures.
In these futures the same frozen [fit 460](control-ends-460.npz) can
react to what its own branch did for 14 more decisions. The first
command is still the actual uniform training command or zero. Copy
pending inputs as well as positions. Use matching future options in
each pair and repeat on three independent menu sequences. The planning
model sees only the histories and feedback available at each step.

Let `a` be the true mean reward difference when repeating each
command twice. Let `b` be the mean difference over all 15 outcomes,
averaged over the three sequences. Let `g = (a + b) / 2` and let `p`
be the difference between the network's two predicted mean rewards.
Positive favors the random command. Test two ways to use `g`.

1. **Regression** keeps the two original short endpoint losses for
   movement and reward. At selected forks change just the additional
   supervised contrast from `60 (p − a)² / 8` to `60 (p − g)² / 8`.
2. **Preference** keeps all current losses. At selected forks add
   `30 T |g| log(1 + exp(−sign(g) p / T))` with `T = 0.03`.
   Average over the full batch, including inactive zeros. At a tie
   its derivative with respect to `p` is `−15g`, the derivative of
   the regression contrast at the same tie.

## Controls and cost

- Keep the ordinary short reference and reproduce its previous
  measurements. Train an extra control on 16,384 short episodes with
  two passes. This control can run in parallel with implementation.
- For each method also replace every teacher choice with the same
  uniform random command on both branches at that step. Keep the
  timing, initial commands and total simulation budget unchanged.
- For each method shuffle the mixed label among selected forks within
  each family, layout, delay and fork position. This retains the
  distribution and removes the pairing with its particular action.

Each ordinary episode costs 32 commands and 8 × 3 extra commands for
branches. Each long treatment adds 2 × 2 × 3 × 14 = 168 commands.
Thus the 16,384 short episodes and 4,096 extended ones each use
917,504 simulator commands. This excludes computation by the frozen
teacher, whose weights already exist. Its 688,128 extra choices per
fit and the cost of training those weights must be counted separately.
Share generated examples across treatments wherever possible.

## Selection

Use the same six development seeds and visits as the [experience
study](experience-protocol.md). No training for this test uses
74000–74063 or any evaluation measurements as examples. Confirm only
a setting that passes the [established rule](selection-protocol.md#which-new-recipes-warrant-an-independent-training-comparison).
Eligible candidates are Regression, Preference and the larger short
control. For each of the first two also require its mean across the
two timings to exceed those of its matched random and shuffled
controls and the larger short control. The latter can qualify on
its own. Apply the established ordering among qualifying settings,
breaking ties alphabetically. Report every result, including failures.
No second round of tuning on the selection starts.

Record at most one nominee before testing on 560–571, each with
eight starts from 76000–76095. Follow the [motion confirmation
design](motion-protocol.md#confirm-on-fresh-fits-and-a-new-body)
against the ordinary 80 ms model with all eleven bodies and
`default_rng(622)` for resampling. All mechanisms have now been seen
during evaluation. Stop without confirmation if no candidate qualifies.
Any decision here concerns training and does not change the separate
[comparison of existing live files](adaptive-results.md).
