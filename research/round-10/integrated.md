# Four-tick reward condition

22 December 2026. This exploratory condition in the [replication plan](replication-plan.md) addresses a timing difference found in the [protocol audit](audit.md). The original synthetic worlds score the endpoint of each 80 ms command. The eleven native test bodies average the rewards from four 20 ms physics ticks. The distinction matters when momentum or a queued motor command keeps a body moving in its previous direction during a turn.

## What changes

The [integrated scene](../../lab/continual/trust/integrated.py) records the first one or two physical goal coordinates after each tick of the existing simulator step. It scores each of the four readings separately with the existing nonlinear reward function and takes the arithmetic mean. This gives early and late ticks equal weight. The controller still sees one final observation and one reported reward per command. There are no additional inputs or controller parameters.

The [shared scene](../../lab/continual/trust/scenes.py) keeps the hidden target fixed for that command, including the first reversed command or a single increment of target drift. A false report uses the average for the opposite target on that command only. The true score remains the average for the real target. Noise is added once to the averaged report and clipped. A sensor fault changes the observation presented to the learner after reward calculation. A motor or gravity change uses the ordinary physics and preserves the pending drive from a previous command.

The [generator](../../lab/continual/trust/generate.py) can use `factory=integrated.Scene` in `generate.menus`. Forks retain the same scoring convention, mechanics, command queue, hidden target and exogenous draws. A held label averages two four-tick scores, covering eight ticks or 160 ms. An outlier and a genuine reversal have the same first reported surprise in the twins. No hidden event flag reaches the learner.

## Reading the comparison

The [replication](../../lab/continual/trust/replication.py) compares `average` with `rank` and `average-menu` with `menu`. The latter pair blanks the additional sixteen records while keeping both current forecasts. Matching the seed preserves the body, proposed commands, visitor choice and event schedule. Feedback-dependent visitors can steer differently after receiving different reports. Consequently these comparisons measure the joint effect of altered labels and altered experience. A label-only effect would require holding the visitor's trajectory fixed. Matching the time average also leaves differences in the physical mechanisms, objectives and observation scales.

## Verification

An independent test records the ordinary simulator's physical positions after every tick, reconstructs the signed goal coordinates and recomputes both actual and reported rewards. The checks cover all generated interventions, all four training families, a synthetic cable fixture and motor delays of 0, 20, 40 and 60 ms. They also compare hidden physical state on identical commands, confirm the first surprise is indistinguishable in the paired worlds, and replay alternative actions from a copied delay queue. The cable fixture is used only in tests.

In the small CPU generator test, visitors choosing random commands received different feedback and candidate payoffs at all eight checkpoints. Their proposals, initial forecasts and motion-error histories remained equal. The default endpoint implementation also reproduced the original fit 980 CUDA mini dataset exactly. All 2,048 rows, including metadata, matched the saved array digest `262ea3c31acba79c36e94a21e14a6d23d7fcd2bb03550b7b155c80bc9dc20303`. This checks reproducibility of the original stream. It provides no evidence of improved driving.

Run `python -W error -m unittest -v lab.tests.test_trust_integrated` from the repository root. All three [tests](../../lab/tests/test_trust_integrated.py) pass in the optional training environment on CPU. The NumPy-only environment runs the physics and fork checks and skips the batched generator test.
