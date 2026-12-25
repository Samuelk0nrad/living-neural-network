# Can we teach the network to improve its own motor commands?

Recorded 23 December 2026 after the [motor teaching pilots](slope-design.md) and before training DE–DP. The network continues to act directly. Everything below happens during training or in a diagnostic copy of the simulator. No extra policy, decision rule or signal from the future reaches the live controller.

## What went wrong

In the comparison of seven commands, fifteen of the twenty-one pairs compare unrelated random actions. Just six ask whether a random alternative would improve the network’s chosen action. The latter is a considerably more demanding comparison.

For example, BY on its own trajectories recognized about 91% of the total harm from inferior challengers and 31% of the total available gain from superior ones with ordinary motors. The corresponding figures with delay were about 86% and 28%. If we ask BY which of its own action and **one** uniform challenger to keep, it scores worse than always predicting its own action wins. This problem already exists before the risk of picking the largest of six noisy forecasts.

We use a simple check. Let the true gain from replacing the sent action be d. Count forecast ties as half a change. Then the mean real gain from following the forecast in this two-action comparison equals the mean absolute value of d multiplied by the difference in gap-weighted ordering accuracy from always keeping the sent action. A zero gap contributes neither reward nor weight. This identity is tested on generated examples.

In another exploratory check, the highest BX forecast among W’s sent command and two small opposite changes gave +0.000376 over W without delay and +0.000163 with delay. One cart-and-pole failure accounts for much of the first number. This test used W’s histories, offering no assurance that BX could improve its own commands.

## Study

Follow the same W checkpoint, draw order, learning rate, 48 lives, 64 events, 3,072 updates and six branches as [BX](slope-design.md). The first query uses the issued command, the next two are alternatives and the last three are independent uniform reference actions. Use the same three uniform references in every arm for both the estimated advantage baseline and the probability of beating a random action. BX previously used all five alternatives to train the probability. DE controls for the change. The additional signals use the same local update as BX with all preceding packets detached.

| Two alternatives | Forecast only | Measured improvement | Predicted improvement | Exchanged prediction |
| --- | --- | --- | --- | --- |
| Independent uniform draws | DE | DF | DG | DH |
| Two nearby changes | DI | DJ | DK | DL |
| Identical nearby changes with stronger gap training | DM | DN | DO | DP |

Nearby changes add and subtract 0.1 times independent random signs on each motor and clip to the ordinary command range. The signs use the existing random tape. All conditions keep the remaining three draws, simulator state, later feedback, layout and initial action matched at identical weights. Behavior can diverge after training. The stronger loss scales BX’s squared gap term by the ratio of the two nominal perturbation variances, 1/3 divided by 0.1². Actual clipping, subtraction from the sent action and action correlations can change this ratio. The comparison tests whether a weaker gradient explains the outcome.

In the measured arm, compute each alternative’s positive advantage over the original in the four-event mean reward. In the predicted arm, use the same network’s private predictions, converted back into reward units. Multiply each positive advantage by the displacement toward that alternative. Sum the two vectors and divide by the nominal variance. The resulting detached teaching direction is the gradient direction of a weighted motor regression at the issued action. The exchanged arm gives this entire vector to another life in the same minibatch. An unavailable improvement contributes zero. There is no gradient into the advantage estimate or the private command trials from this objective. Each arm retains the original full-trajectory motor loss.

## Scale check before training

The initial coefficient of 4, as in the derivative study, yielded a median local self-teaching gradient norm of 0.44% of the bounded motor gradient at W. We raised it to 64 to give the teaching signal a measurable role. The new ratio was 7.09% on the small changes and 14.11% on the wide changes. This coefficient is common to all teaching arms. The existing overall auxiliary weight is 0.065. These are one-step measurements before optimization. The actual change in the weights depends on the optimizer and other gradients.

Use the training environment from [reproduction](reproduce.md). This measures each local gradient by subtracting that arm’s matched forecast-only gradient. For each row ending in base the reported fraction is the size of the forecast gradient itself relative to the motor gradient.

```python
import numpy as np
import torch
from lab.continual.loop import effects, exercises, interference, online
from lab.continual.loop import development
from lab.continual.loop.practice import Practice
from lab.continual.loop.config import CORRECTIONS

def measured(net, clock, layout, seed):
    cfg = effects.schedule(clock)
    torch.manual_seed(seed)
    env = Practice(cfg.batch, cfg.steps, *layout, "cpu", variety=4, fast=1)
    loss, stats = online.live(net, env, cfg)
    gradients = torch.autograd.grad(loss, tuple(net.parameters()))
    return torch.cat([g.flatten() for g in gradients]), stats[:3]

for name in ("w3072", "bx3072"):
    net = interference.network(exercises.checkpoint(name, development.ROOT))
    norm = {k: [] for k in CORRECTIONS}
    for i, layout in enumerate(interference.LAYOUTS):
        samples = {k: measured(net, k, layout, 746100 + i) for k in ("motor_only", *CORRECTIONS)}
        motor, score = samples["motor_only"]
        for key,(reach,teacher) in CORRECTIONS.items():
            gradient, check = samples[key]
            torch.testing.assert_close(score, check, rtol=0, atol=0)
            baseline = motor if teacher == "base" else samples[reach+"_base"][0]
            norm[key].append(float((gradient - baseline).norm() / motor.norm()))
    print(name, "Median gradient norm ratios relative to motor training")
    for k, row in norm.items():
        print(k, *[round(v,5) for v in (min(row), np.median(row), max(row))])
```

## Decision criteria

Run W, BX, BY, CM and all twelve new versions on 337000–337015. Keep the primary endpoint the 20 s seven-body reward with both motor timings weighted equally. Measure the seven-command forecasts on each model’s actual trajectory and again on W’s identical histories. Report the four additional bodies, failure counts, and the gain from keeping the best predicted action among the original and the two small changes. For the latter, use separate own-trajectory starts 338000–338015. Keep the original forced choice between the two changes as a different measure. A private copy is never allowed to steer the actual visit.

Compare predicted teaching with no teaching, measured teaching and exchanged teaching at each range. Compare the three ranges at each teaching method. Treat results from this single development parent as exploratory. A control gain must repeat across independent training runs before it can support a recommendation. Useful correction under a 160 ms metric alone does not establish a good strategy for a long visit. The [research note](research.md) gives the papers and scope of the analogy.
