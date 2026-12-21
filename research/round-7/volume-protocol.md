# Do we need more different worlds or more practice in the same worlds?

The [first scaling study](scale-protocol.md) held the number of optimizer
updates fixed. Training error generally fell with increasing size up to
roughly 277,000 weights. Development scores so far do not rise in the same
order. We wrote this protocol after seeing partial development visits and
before the first large-batch run. An [equal GPU time test](compute-protocol.md)
asks how much short training buys. Here the question is what happens when
we give a model considerably more simulated experience per update.

## Compare three amounts of experience

Use the original, attention and signed movement predictors at two
sizes. Small uses 4,058 or 4,073 parameters. Large uses 277,818 or
276,602. This includes the smallest models and the ones with the lowest
final training losses in the first study. The million-weight models
took much longer per decision. Keep Adaptive 8/16 on every file. In
each case use Adam, a rate of 0.002, 8,192 updates, 32-command lives,
four simulation families, four sensor layouts and the same [two-step
objective](../round-6/two-step.md).

| Setting | Unique episodes | Fork pairs per batch | Passes | Pairs processed |
| --- | ---: | ---: | ---: | ---: |
| Earlier GPU control | 32,768 | 256 | 8 | 2,097,152 |
| Repeat | 32,768 | 2,048 | 64 | 16,777,216 |
| Expand | 262,144 | 2,048 | 8 | 16,777,216 |

The first eight blocks per layout in Expand are exactly the earlier
examples. Check their hashes for every seed. Repeat and Expand have
equal optimizer steps, batch size, examples processed and architecture.
Changing the number of distinct examples changes both the shuffle and
how often each example recurs. Relative to the earlier GPU control,
Repeat changes both batch size and the amount of practice. Do not
attribute that difference to data diversity. Record GPU time, memory,
weights, training traces and all visits.

For each of 340–345, evaluate all twelve new options with exactly the
same starts, goals and motor delays as the first GPU experiment. Check
the six matching controls against its archive. Summarize the direct
Expand vs Repeat differences for each model, including failures,
paired fit counts, the weakest result after dropping one body and the
effect on the goal tests. Report ordinary and delayed results separately.
These 24 development starts have been reused many times.

## Decide before fresh training

A new recipe needs to clear the [development rule](physics-protocol.md)
against three references. Use fixed eight and Adaptive 8/16 on the
original CPU fit, and the GPU control of the same size and type with
batch 256. Require positive means and at least four of six positive
pairs at both timings as well as a positive combined gain after omitting
any one body. Rank survivors by fewer consistent losses, fewer failure
types with increased ordinary totals, largest minimum gain across the
six comparisons, then case name. Count losses and increases across
the three references. Separately, claiming that more diverse worlds
helped requires Expand to clear those same checks against Repeat.

If a method qualifies, lock the single nominee in Git first. Repeat
with twelve fresh training seeds 700–711 and 96 new starts 98000–98095.
Use the same [independent decision](scale-protocol.md) against all three
references with 20,000 paired resamples of twelve fits and
`default_rng(7319)`. The four additional mechanisms and all later checks
are excluded from nomination. Gains at both timings must be consistent,
with no increases in any ordinary failure total or consistent losses in
the transfer checks. Do not select a checkpoint from fresh tests.
Without a nominee, keep the current method. This study cannot replace
a failed [fixed-file candidate](gpu-files-protocol.md).
