# Is our learning objective sufficient for general physical intelligence?

[Round 12 overview](README.md) · [The shared network](architecture.md) · [Training code](../../lab/continual/loop/online.py) · [Prediction targets](../../lab/continual/loop/learning.py)

**My assessment is no.** A high score in our current training worlds is compatible with a controller that cannot identify an unfamiliar mechanism, gather missing evidence or make a costly move for a distant payoff. A single shared network can learn some of these skills if the experience and returns make them useful. Our present score gives it too many ways to succeed without them. That is a limit on the inference we can draw from success. It does not show that the network has reached its limit or that a reward-based objective is inherently insufficient.

## What gets rewarded

* **Physics pretraining** asks the recurrent network to predict changes in sensory readings and feedback after commands from a supplied stream. It also predicts the magnitude of its feedback error. The network gets credit for predicting consequences without choosing those commands. A useful short-term predictor can still confuse two forces that happen to have similar effects under the observed actions.
* **Goal practice** rewards actual simulated outcomes. A controller that gets close to a moving target can do well by correcting current errors. The distance function, tolerances, collisions and resets define what counts as success. The optimizer has no direct access to what a person watching the body hoped it would do.
* **Online practice** in the reference continuation minimizes minus mean simulated reward plus 0.065 times the auxiliary loss plus 0.02 times the average price paid for optional updates. Some studies change those terms. The auxiliary targets include the difference from a random command on the same initial conditions and a forecast of the chance of beating it. The motor command has already been selected when those labels are made. The network can improve those predictions without acting on them.
* **Within a visit**, previous feedback can influence future decisions through the recurrent state. The published controllers keep their weights fixed. Retaining information across independent lifetimes or recovering a skill after weights change is a separate capability.

The measurement window, the duration of a life and the length of the gradient path are three different choices. In the 64-tick physical practice window a tick lasts 40 ms. A later window can reward a consequence of an earlier action even if the derivative stops at the boundary. That makes assigning credit difficult. If the reward arrives only after the scored life ends, there is no reward for that consequence at all.

## A case that separates the problems

Imagine two bodies with opposite hidden motor wiring. Both initially look identical. A small test motion reveals which one we have. It costs a little reward now and makes a much larger reward possible later.

1. If every scored visit ends before the later payoff, a controller that never probes can be the best controller under the score. More accurate optimization can make it less likely to probe.
2. If the payoff counts but all training bodies have the same wiring, a fixed response can win every time. The missing ingredient is variation in experience.
3. If both wirings occur, probing helps and the payoff counts, a controller can still fail because it forgets the observation, rarely discovers the useful motion or cannot assign the later gain to the earlier action.
4. If the two bodies give identical observations and feedback under every available intervention until a commitment is required, neither a larger network nor more data can resolve the ambiguity on that trial.

These are reasoning examples. They add no probe rule or training condition to Round 12.

## What our evidence distinguishes

| Question | Existing evidence | What it leaves open |
| --- | --- | --- |
| Can practice alone change what the controller uses? | [Changing hidden goals in 60% instead of 20% of practice lives](frequency.md) improved reversal reward by 0.1601 across twelve fits. Ordinary control fell by 0.0260. Stale feedback dropped the 60% model from +0.5932 to −0.5642 after a reversal. | The network uses recent feedback. That does not establish an explicit model of the goal or an ability to seek information. |
| Can an auxiliary score improve while control suffers? | On matched histories [additional action lessons](consequences.md) improved reward-weighted pair ordering by 14.1 percentage points. Ordinary reward fell by 0.0473 and reversal reward by 0.0639 at the longer budget. | This is evidence against choosing a controller by ranking accuracy. Loss interference and optimization remain possible causes. |
| Is the network simply too small? | [Four times the practice](scaling.md) improved the smaller model in eight of eight fits. Wider models had some better forecasts. Doubling width alone did not establish a control gain. [Changing the reading schedule](cadence.md) narrowed the gap. | The wider model may need different optimization or more varied experience. Size alone has not resolved this. |
| Is a better training score portable? | More frequent changes improved recovery here but cost [0.0105 across fourteen tasks in another simulator](frequency-transfer.md). The six larger tasks showed no clear difference. | A different simulator still gives no evidence of real hardware performance. |
| Is the gradient reliable? | [Agreement between groups](gradient-share.md) fell from 10.17% to 1.03% during one flight continuation. | This can happen when useful gradients conflict, when estimates are noisy or as the mean gradient gets small. A high agreement score alone does not establish that the direction helps. |

### A skill the flight score lets the controller neglect

We checked the same six exploratory CPU fits throughout this example, 1240–1245. Focus spent all its practice on flight, with fixed motor directions within each flight. Its training reward rose in all six fits, averaging −0.739 in the first 128 updates and −0.523 in the last 128. On the [physical trials](coverage-design.md), Focus flew better than its parent. On a different body, the tracker, it paid a much larger penalty when the two motors reversed. Each column below averages the same 48 starting seeds.

| Controller | Planar flight, 0 / 40 ms | Steady tracker | Reversed tracker | Reward lost |
| --- | ---: | ---: | ---: | ---: |
| Parent | −0.820 / −0.840 | +0.848 | +0.678 | 0.170 |
| Lag | −0.527 / −0.686 | +0.817 | +0.454 | 0.364 |
| Focus | −0.298 / −0.505 | +0.813 | −0.299 | 1.112 |

Flight covers 20 seconds. Tracker reward covers seconds 10–12 with either normal wiring or a reversal at second 10. Reward lost is steady minus reversed within each pair. The training figures use different draws as practice progresses. They describe the training log, not a held-out comparison.

Steady tracker performance stayed close while recovery changed substantially. A belief that motor directions stay fixed can work throughout flight practice. That makes missing variation a plausible cause. These six discovery fits do not isolate the effect of changing wiring in training. The [registered follow-up](changing-design.md) compares matched practice schedules and protects normal performance as well.

## How much experience did the longer network actually get?

The [longer recipe](../../lab/continual/loop/capacity.py) used 8,192 physics updates × 256 lives × 48 transitions. That makes **100,663,296 transitions**. At the nominal 80 ms cadence, this adds up to 93.2 simulated days, spread across 2,097,152 short lives. One lasts only 3.84 seconds. The generated equations use discrete steps. The day count is a way of picturing the volume, with no claim of equivalence to real-world experience.

Increasing all three training budgets together helped control by 0.0528 in the [eight-fit comparison](scaling.md). It changed the amounts of physics, goal and online practice simultaneously. We still do not know what increasing **only physics pretraining** would buy with goal practice held fixed. The [earlier controls](pretraining-design.md) test a smaller budget. The [warm-up experiment](warmup-design.md) trains a single motor row and its bias, just 129 parameters, during the freeze. This is a much narrower intervention than training a latent action encoder and conditioning layers in [CoLA-World](https://proceedings.mlr.press/v306/wang26kz.html).

### A proposal for the next round

First check whether the worlds give a real advantage to predicting further ahead. Start from exactly the same states, give each comparison the same actions, information, search procedure and compute budget, and vary which future outcomes count. Score eventual reward, failures and time to recover. A simulator with privileged access can estimate headroom separately. Its advantage can include information the controller could never obtain.

Then cross two changes in a four-condition experiment. Use the existing or a broader set of physical mechanisms during prediction practice. Use the existing goals or goals with delayed consequences during control practice. Keep the shared network, optimizer, number of examples and decision interface fixed. Reserve entire mechanisms for testing, check both motor delays, and retest earlier skills. Compare the advantage of broader pretraining with and without the need for foresight. A positive interaction would be a reason to test whether a richer objective makes more of what the network learned.

In separate comparisons vary the volume of physics experience, the commands used to collect it and the prediction horizon, one at a time. Check forecasts after both random commands and the network's own actions. Match action diversity and effect size before attributing a fall in correlation to lost knowledge. Evaluate control on untouched bodies even when prediction improves. These are proposals, outside the registered Round 12 tests.

For later inspection, keep open the request to see actual generated training worlds. A useful inspection would follow a recorded draw from its seed through forces, commands, observations, rewards and target labels. The existing native viewer shows deployment examples. It cannot settle whether the training generator contains the right experiences.

## What would change my mind

First compare feasible behaviors on the **same hidden situation** using a private simulator copy. Score both the existing objective and an independently defined long-run outcome. Give each behavior only information it could actually obtain. Keep a separate privileged upper bound to detect cases where the observations are insufficient.

* **Objective problem.** A feasible behavior reliably improves the desired outcome, but even its exact expected training score is worse or tied. Change only what consequences count or their horizon, with worlds and capacity fixed. A reversal of both preferences and behavior on untouched tasks would be strong evidence.
* **Experience problem.** Both scores favor the desired behavior when the right situations appear. Increasing the number of such situations, with the same loss and total training budget, improves held-out performance. Use new physical mechanisms and distinguish more unique worlds from more updates on the same data.
* **Optimization problem.** A policy expressible by this same network scores better on the same draws, yet the learner rarely reaches it. Test update size, gradient length and variance independently. Measure changes in actual return, including other skills, across fresh fits.
* **Capacity or representation problem.** Even on a small, well-covered set the smaller network cannot fit an achievable behavior under several credible training settings. A larger shared model consistently closes the gap under both matched experience and matched compute comparisons. Check the observation and readout limits before concluding that more parameters are needed.

The strongest next target is **a single shared controller that maximizes consequences over sufficiently long, varied lives**. Make useful exploration, delayed effects, changing mechanisms and recovery pay through the worlds themselves. Keep forecasts only where they improve held-out behavior. A programmer should never have to tell the live controller which test motion to execute, when its memory is obsolete or which strategy to use.

The distinction has precedent. [Shah and colleagues](https://arxiv.org/abs/2210.01790) demonstrate how training success can coexist with pursuing an unintended goal in new situations. [DeepMind's XLand study](https://arxiv.org/abs/2107.12808) varied tasks and training objectives in generated environments. [Zintgraf and colleagues](https://proceedings.mlr.press/v139/zintgraf21a.html) studied exploration under sparse feedback, and [AMAGO](https://arxiv.org/abs/2310.09971) trained across long sequences. These results motivate the checks above. They do not establish which bottleneck dominates in this controller.
