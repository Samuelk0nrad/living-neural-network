# Which training changes held up across bodies?

**No setting qualified for a fresh training comparison.** We compared 25 settings in four parallel
experiments. Every reference run reproduced the same 80 ms
controller on all development trials. Each setting uses the
same six training seeds, four starts per fit, seven mechanisms,
5,000 proposals per visit and 8,192 training updates. Network
sizes and computation can change in the capacity study.

Ordinary and 40 ms give mean reward changes. Fits gives the number
of improvements out of six at each timing. The minimum column
drops one body at a time and shows the lowest equal average change
across the six others and both timings. Failure changes list planar
drone crashes, cart falls and quad crashes. A positive count is worse.
Losses count ordinary outcomes that fell on average and in at least
five fits. The [selection rule](selection-protocol.md) was fixed at
`9ac2d3a` before scoring these comparisons.

These starts informed model development. They cannot establish
transfer to an unseen mechanism or the value of a particular
[viewer file](file-choice.md).

## Capacity

[Design and interpretation](capacity.md) · [All trials](./data/capacity.json)

| Setting | Ordinary | 40 ms | Fits | Minimum | Failure changes | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| h4 | -0.08554 | -0.06907 | 0 / 1 | -0.09966 | +10 / -27 / -9 | +7 / -4 / -14 | 9 |
| h6 | -0.01944 | -0.03359 | 1 / 1 | -0.03264 | +6 / -3 / -4 | -3 / +0 / -10 | 6 |
| h12 | -0.02450 | -0.03752 | 0 / 0 | -0.03849 | +8 / +25 / -2 | +7 / +26 / -7 | 4 |
| h16 | -0.00887 | -0.06529 | 3 / 0 | -0.04329 | -5 / +11 / +0 | -6 / +12 / +0 | 3 |
| w24 | -0.00220 | -0.02802 | 2 / 2 | -0.01755 | +6 / +13 / +2 | +0 / +24 / +0 | 0 |
| w72 | -0.00961 | -0.00260 | 2 / 3 | -0.01408 | -1 / +6 / -5 | +2 / +16 / -8 | 1 |
| w96 | -0.01024 | -0.02286 | 2 / 2 | -0.02240 | +4 / +10 / +1 | +3 / +19 / +0 | 2 |

## Command history

[Design and interpretation](command-history.md) · [All trials](./data/command-history.json)

| Setting | Ordinary | 40 ms | Fits | Minimum | Failure changes | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| hold2 | -0.06291 | -0.14073 | 0 / 0 | -0.12153 | -1 / +22 / -2 | +4 / +29 / -12 | 6 |
| hold4 | -0.33110 | -0.36569 | 0 / 0 | -0.40809 | -3 / +54 / -2 | -3 / +26 / -11 | 10 |
| sticky | -0.03131 | -0.06918 | 1 / 1 | -0.05830 | +0 / +15 / +3 | +1 / +12 / -9 | 6 |
| coast | -0.02178 | -0.04303 | 2 / 1 | -0.04340 | -4 / +24 / +6 | +4 / +20 / +2 | 4 |
| scale | +0.00344 | -0.03011 | 3 / 1 | -0.01918 | +7 / +6 / +2 | +4 / +15 / -2 | 3 |
| reverse | +0.01063 | -0.02890 | 4 / 1 | -0.01794 | +7 / -1 / -2 | +0 / +14 / -5 | 5 |

## Train penalty

[Design and interpretation](train-penalty.md) · [All trials](./data/train-penalty.json)

| Setting | Ordinary | 40 ms | Fits | Minimum | Failure changes | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| matched | -0.01159 | -0.01829 | 2 / 1 | -0.01774 | -5 / -2 / +0 | +4 / +0 / +0 | 5 |
| absolute | -0.01919 | -0.06096 | 3 / 1 | -0.04904 | +3 / +8 / +1 | +3 / +15 / -6 | 0 |
| ridge-0.003 | +0.01066 | +0.00117 | 4 / 2 | -0.00246 | +0 / +3 / +1 | +2 / +8 / +2 | 2 |
| ridge-0.03 | -0.00621 | -0.02362 | 2 / 2 | -0.02068 | +3 / +14 / +2 | +8 / +13 / -5 | 3 |
| ridge-0.1 | -0.00945 | -0.01730 | 1 / 2 | -0.01673 | +7 / +10 / -2 | +6 / +5 / +3 | 0 |
| relative-20 | -0.02458 | -0.03463 | 2 / 1 | -0.03514 | -1 / +23 / +3 | +0 / +3 / +1 | 5 |
| relative-180 | -0.00672 | -0.00454 | 3 / 3 | -0.01461 | -4 / +17 / +0 | -1 / +6 / -6 | 2 |

## Unstable training

[Design and interpretation](instability.md) · [All trials](./data/unstable-training.json)

| Setting | Ordinary | 40 ms | Fits | Minimum | Failure changes | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| hill-quarter | -0.00486 | -0.01169 | 2 / 1 | -0.01153 | -3 / +5 / -1 | +5 / +8 / -5 | 0 |
| hill-half | -0.01452 | +0.00123 | 1 / 3 | -0.00856 | +2 / +15 / -4 | +7 / -11 / -7 | 1 |
| well-half | -0.00786 | +0.00167 | 2 / 3 | -0.00857 | +0 / +23 / +5 | +4 / +9 / -1 | 3 |
| steep-hill | -0.00593 | +0.00097 | 3 / 4 | -0.00662 | +3 / +6 / -5 | +1 / +7 / -8 | 0 |
| steep-well | -0.00607 | -0.01461 | 2 / 3 | -0.01488 | -1 / -12 / -2 | -5 / +5 / -1 | 3 |
