# How to learn from the actions we did not take

Literature review and design rationale, 21 December 2026. Completed
before training. [Experiment plan](protocol.md)

## Why try this now?

Our planner chooses one command from 19 or 21. Previously the network
saw a random command against zero. Yet [Fixed 8 chose zero in only
0.085% of the generated decisions](../round-7/command-audit.md). On
the [actual simulated bodies](../round-7/transfer-audit.md), more
accurate movement forecasts sometimes made the controller worse at
choosing the action that earned the highest reward. [Binary preferences
and longer returns](../round-6/branch-choice.md) have already been tried.

Keep the physics predictor, reward estimator, memory and planner.
Change the training examples and what their errors mean. Compare
forecasts of the **same alternatives from the same state**. Training
can afford to clone a simulator. At deployment the model still sees
only its own measurements.

## What other researchers found

1. **Learn both order and distance.** [Mandi, Bucarey, Mulamba and
   Guns, ICML 2022, §§4.3–4.4 and 5](https://proceedings.mlr.press/v162/mandi22a/mandi22a.pdf)
   trained models on alternatives available to an optimizer. Regressing
   pairwise cost differences worked particularly well in matching and
   scheduling. A probability distribution over the set also worked
   well on some problems. Their problems are discrete optimization
   tasks. We use both losses on the predicted two-step return from
   each candidate motor command. The first preserves the units of
   reward. The second weights competition near the top more heavily.
   [Rusu et al., Policy Distillation](https://arxiv.org/abs/1511.06295)
   provide an earlier RL example of transferring relative action values.
   Here the simulator supplies short returns directly. No teacher policy
   or long-horizon action values are available.
2. **Penalize a costly choice.** [Elmachtoub and Grigas, Smart
   “Predict, then Optimize”](https://arxiv.org/abs/1710.08005) construct
   a surrogate for the cost incurred by optimizing predicted scores.
   Selecting exactly one alternative is a simple special case. Apply
   their maximization rule to predicted returns and measured returns.
   Square and rescale it to fit the existing squared error terms. This
   last transformation is ours. We do not assume their statistical
   results extend to a partly observed simulator.
3. **Isolate what a motor can change.** [Chen, Wang and Li, Counterfactual
   Quotient Models](https://arxiv.org/abs/2608.22092) remove variation
   common to all alternatives at a state. Their preprint reports
   improved action ranking in controlled physics experiments. Our
   network also needs absolute predictions for the second step and
   for changing goals. We test centered displacement errors alongside
   the existing absolute targets. This requires no new weights.
4. **Test what the controller selects.** [Zhang and Li](https://arxiv.org/abs/2609.05461)
   show how replanning can conceal weak selection when one looks only
   at eventual success. [Qiu et al.](https://arxiv.org/abs/2609.30264)
   found that how much reward a planner left on the table among its
   finalists was more informative in a cube task than the ordering of
   the entire candidate set. Our planner commits to one choice, so our
   primary diagnostic measures that choice against the actual best
   return available. We also measure the outcome of full visits.
   These are recent preprints on other systems.
5. **Do not assume the best action is predictable.** [Robust Losses
   for Decision-Focused Learning, IJCAI 2024](https://ijcai.org/proceedings/2024/538)
   highlights how fitting each realized optimum can overemphasize
   uncertain targets. Here some different physical states produce the
   same short history. A unique winner can be largely unobservable.
   [Wei et al.](https://arxiv.org/abs/2609.33030) also report that the
   advantage of conditioning generation on the planning query diminished
   on new objectives in their experiments. Keep the forecast and
   absolute reward tasks and check transfer on changed goals.

## What these studies cannot tell us

None tested this particular controller. The best 160 ms command may
be poor over 20 seconds. A good command may be absent from the sample.
A correctly forecast endpoint can conceal an impact or a reset. A
model can gain reward on an arm and still crash a drone more often.
The trial therefore measures whole visits, individual bodies and
failures. Only comparisons against the same examples and proposal
budget can isolate the effect of the training objective.
