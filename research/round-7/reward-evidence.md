# Can the model learn which readings matter from the rewards it receives?

**Give exactly the same movements two different objectives.** In our
generated worlds a position error always earns the reward. A controller
could learn to recognize position from how a wire moves, then infer a
target from feedback without ever learning which quantity matters.
This is a testable shortcut. It cannot explain every failure.

## What the simulator teaches

The [generator](../../lab/continual/worlds.py) signs the readings and
permutes the position coordinates and the extra channels separately.
The [standard layouts](../../lab/continual/data.py) give it a strong
statistical regularity.

| Sensors | Direct inputs to reward | Other readings in the same visit |
|---:|---|---|
| 1 | One position error | None |
| 2 | Both position errors | None |
| 4 | Two of four | Two velocities divided by four |
| 6 | Two of six | The same velocities and two absolute positions |

With six sensors, each absolute position is an exact signed, translated
copy of a goal coordinate. Their changes can match perfectly even when
one wire is absent from the scoring formula. Velocities help predict the
next position. A complete permutation alone cannot test this shortcut.
In the [copy experiment](redundancy.md), reversing wire order changed
no decisions, while four copies changed 317 of 1,310 outside ties.
[Changing the pooling rule](density-protocol.md) tests sensitivity to
counts. It leaves the source of reward fixed.

The [labels](streams.md) use `2 / (1 + d² / 0.6²) − 1` at each command
endpoint. Half the visits translate the position readings so a sampled
point on the recorded path is optimal at zero. The other half use an
independently drawn hidden target, centered about one third of the time.
The rule stays fixed for 32 commands and every fork. A reached goal can
depend on [later recorded actions](limits.md#three-shortcuts-to-rule-out).

The [trained reward estimate](../../lab/continual/attention/accelerated.py)
gives each sensor a gain based on recent movements. The loss trains
these gains, but the gain calculation has no reward input during a
visit. The initial estimate sums features over sensors and
divides by √S. A temporary ridge fit uses actual rewards and separate
features for every wire, so feedback *can* change their relative influence.
Eight correlated examples may barely distinguish position from velocity,
let alone two translated copies. [Adaptive 8/16](../../lab/continual/adaptive_reward.py)
also checks whether older evidence predicted the last two outcomes well.

## How the seven transfer bodies differ

The 80 ms controller receives a final observation and the mean of four
20 ms rewards. Even the same final reading can accompany different paths.
[Public wiring](../../lab/continual/wired.py) hides labels, signs and
order. Physical units still affect feature scale.

| Body | What generates the reward |
|---|---|
| [Rover](../../lab/continual/rover.py), 2 | Both offsets matter. Heading is hidden. There is no spare channel to misidentify. |
| [Telescoping arm](../../lab/continual/polar.py), 4, and [tracker](../../lab/worlds/tracker.py), 4 | Two offsets matter. Endpoint velocity is unscaled on the arm, while the tracker exposes half its own velocity and follows a moving target. |
| [Reaching arm](../../lab/worlds/arm.py), 8, and [planar drone](../../lab/worlds/drone.py), 8 | Two offsets among joint or inertial readings. The arm changes targets. The drone divides offsets by two and penalizes crashes. |
| [Cart and pole](../../lab/worlds/cartpole.py), 5 | Unequally weighted angle and cart displacement penalties, trigonometric angle readings and a fall penalty. |
| [Quadcopter](../../lab/worlds/quad.py), 38 | Three scaled, clipped body-frame beacon readings among 26 range and nine other readings. Reward uses physical distance, target changes and crashes. Range readings can warn of collisions. |

The first five bodies use [hyperbolic tangent distance scores](../../lab/worlds/base.py)
in normal motion. Most still reward position. Too much variation could
erase a useful prior, especially during the first commands.

## What the evidence supports

- [Round 5](../round-5/findings.md) varied smooth functions of the same
  goal coordinates. Ring prediction error fell from 0.1459 to 0.1369
  with eight outcomes, yet ring control improved in only three of six
  fits and center reward fell 0.056. [Round 6](../round-6/reward-shape.md)
  kept the ordering and bent the score curve. All three variants lost
  delayed and moving-goal reward. Earlier [unit changes](../round-6/diverse-training.md)
  rescaled auxiliary sensors while leaving the objective untouched.
- [Round 7 physics](physics.md) averaged training feedback over four
  ticks on half the visits. Across three predictors the mean changes
  were −0.00374 ordinary and −0.00153 delayed. Changing force direction
  helped attention at both timings but hurt reversal. Timing alone
  has weak support in this comparison.
- In the [transfer audit](transfer-audit.md), longer motion history
  reduced regret on known distance formulas in every fit but worsened
  native reward ranking in all four aggregate comparisons. Substituting
  measured endpoints helped every model rank commands. The rover lost
  the most reward and its motion forecasts worsened. Both motion and
  reward inference remain plausible bottlenecks.

[Frans et al., ICML 2024, Fig. 5](https://arxiv.org/pdf/2402.17135#page=8)
found the best aggregate result at equal budget from mixing goal,
linear and neural rewards. Their encoder received 32 labelled offline
samples, and [goal prompts included a success](https://arxiv.org/pdf/2402.17135#page=12).
Our short on-policy histories have no such guarantee.
[Jeen et al., 2025, Figs. 2–3](https://arxiv.org/pdf/2506.15446#page=5)
separately corrupted task and state inference on Walker. Simply stacking
observations [hurt on Cheetah](https://arxiv.org/pdf/2506.15446#page=7).
[Grigsby et al., 2026 preprint, Fig. 8](https://arxiv.org/pdf/2611.10553#page=9)
trained on 10,000 Walker variations with one walking objective. Their
supervised baseline struggled with unfamiliar goals such as walking
backwards. Broader inference helped there but was weaker on walking,
and adaptation used multiple episodes. None establishes that an
anonymous controller can infer arbitrary objectives in eight steps.

## A paired test, proposed before training

The [learning protocol](learning-protocol.md#show-the-same-experience-with-different-goals)
compares Small and Large across all three predictors with their
unchanged GPU controls. Keep the commands, measurements, motion labels,
starting weights, minibatches and update count. Score each visit twice
with identical readings and each objective's own past rewards.

- **Opposite** reverses the hidden displacement on independent goals.
  The same coordinates matter. Centered and reached labels stay fixed.
- **Source** retains the target and formula. On the independent half
  of four- and six-sensor visits, draw two distinct visible wires uniformly,
  excluding the original pair in either order. Use this same assignment
  for all history and fork outcomes. All other visits stay fixed.

[Both label sets](../../lab/continual/attention/twin_data.py) share one
motion loss. **Labels** averages the ordinary reward and command-advantage
losses for the two goals. **Contrast** shifts weight from shared advantage
error to differences between goals on changed rows. A gain over the
single-goal baseline could come from the additional labels. Compare
Contrast directly with Labels before crediting the new loss.

Only completed outcomes enter the history. Unchosen branches supply
training targets. The assignment, anchor index and body identity stay
hidden. Source changes a quarter of
visits. Opposite changes about a third. The distributions of reward gaps,
units and achievable targets can differ. Report them and compare the
common affected subset separately. The contrast is informative but cannot
isolate every consequence of changing the objective.

**Follow-up diagnostic outside selection.** On fresh generated paths with independent
targets, replay identical commands and readings with each reward history.
Use [matched menus](command-audit-protocol.md) and score each decision
under both objectives on simulator copies. Measure mean regret with the
correct and exchanged history, including ties. Also report disagreements
between true winners, results with measured endpoints offline, and the
original goal score. Before the first reward, both choices must agree.
If correct-history regret fails to improve over both controls, or the
feedback advantage grows only because exchanged feedback became worse,
the study gives no evidence for better inference. If the diagnostic
improves but the [three-reference control test](physics-protocol.md)
fails, reject a transfer claim. Report failures and changing goals
separately and require fresh confirmation before deployment.
