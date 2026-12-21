# Do large differences drown out smaller choices?

Final exploratory post-training test, 21 December 2026. Recorded
after inspecting the original fresh comparisons, the stage study
and decision audits, before training this variant. The test reuses
the same evaluation starts. It cannot change the method selected,
promote a checkpoint or serve as independent evidence of a gain.

## Evidence and risk

Across the six development training pools we regenerated all
73,728 menus. Sort by the standard deviation of the 21 measured
two-step mean rewards. The top tenth accounts for 55.55% of the
squared pair differences and 30.49% of the loss of choosing uniformly
at random. This is a property of the **targets**. It does not say
that exactly 55.55% of any trained model's error comes from those
situations. [Earlier goal comparisons](../round-7/twin-audit.md)
also found that scores averaged across goals could conceal a loss
on the goal with less variation in reward.

Reward scale is an old problem. [Van Hasselt et al., Pop-Art](https://arxiv.org/abs/1602.07714)
adapted the scale of learning targets while preserving outputs.
[DreamerV3](https://arxiv.org/pdf/2301.04104#page=6) limits its return
scaling to avoid amplifying almost constant rewards. Research on
language model post-training offers a warning for our setting.
[Dr. GRPO](https://arxiv.org/pdf/2503.20783#page=6) shows that scaling
by the spread within each group can change the relative weight of
questions. A [study of local curvature](https://arxiv.org/abs/2601.23135)
also gives conditions under which normalization helps policy gradients.
We are fitting supervised differences. None of those results establishes
that this change will help in our setting. Overweighting small or noisy
differences could cost more on the important decisions.

## One change to goal training

Reload each of the twelve designated [physics checkpoints](stages-protocol.md).
Use the same 4,096 updates of goal training as Physics first, including
the original data, optimizer reset, order, pairs, movement and absolute
reward losses. Keep reward gradients through the motion model.
Change only the weight of the comparison between alternatives within
each 21-command set.

For each set let `s` be the population standard deviation of the
measured mean returns across its 21 actions. Over the actual menu
draws in that fit's second half, including repeats, set `m` to their
median `s`. Multiply each set's All pairs loss by

```
w = c / max(m, s)
c = sum(s²) / sum(s² / max(m, s))
```

At predicted ties the total All pairs loss is unchanged, since
each set's contribution is proportional to `s²`. Large spreads
now count approximately linearly there. The median bounds the
effect on small spreads and preserves finite weights for ties.
Compute the two constants on the training pool alone and verify
them against regenerated examples. Actual rewards and predictions
stay in their original units. The controller gets no new input,
rule, parameter or inference step.

## Evaluation

Use the [original fresh protocol](protocol.md) for all eleven bodies,
96 starts, four timing conditions and goal and motor changes. Compare
against Physics first, with the original joint model with a restart
and the original GPU method for context. Recheck the 10,752 decisions
on the original driver. A positive conclusion requires a mean gain and
at least ten positive training pairs out of twelve in both main timings
against Physics first, with the original protected measures and ordinary
failure vetoes. Record missed reward and forecast quality separately.
Stop after this comparison, with no search over thresholds or powers.
