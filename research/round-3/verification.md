# What the independent runs can establish

The unit of replication is one full life from birth with a specified seed.
A controller keeps its state when equipment changes inside that life.
Thousands of adjacent ticks in the same flight are correlated. They do
not turn a three-seed test into thousands of independent replications.

## Comparisons decided on 20 December

| Question | Main comparison | What could defeat it |
|---|---|---|
| Does the estimator help on its own? | `belief:inner='steady'` against `steady` on loss of a sense, extra senses, hidden motion, rough and ordinary bodies | The estimator can hide a sudden change or a fall. Check sign reversals and every seed |
| Does the picture network add something? | `eyes` against its identical architecture with random frozen filters, and `senses:inner='steady'` on both colour lives | The motor exploration also changes. Only the random network controls for that. Check steering by sound and the small picture separately |
| Is it steering or surviving? | `reflex2` with the planner, steady and tumble on both rooms | See [flight evidence](flight-evidence.md). Compare counts of targets and crashes, and then inspect individual flights |
| Does command history help? | `echo` and `steady` with and without `belief` on the three rough vector bodies, plus the same clean bodies for the cores | An early gain can disappear after a few minutes. The longer plan can also harm clean control, fast adaptation or retained skill |
| Can the pieces live together? | The fixed combination in [S1](../branches/S1-stack.md), tested on all 28 lives | Compression can hide obstacle information. Corrections can make the planner's prediction wrong. Compare each component and the strongest simpler combination |

### Frozen configurations

The initial combination and component sources are available at Git commit
`28759b6`. The current scoring code checks the first five seconds of return,
then seconds 5–30. Existing archived results retain their old scores for
comparison. Earlier flight runs without an observer have no outcome counters.
A missing count is unknown.

When a builder freezes a new brain, run it independently with a separate
checkpoint label. Check matching seed lists, parameters, duration, per-seed
values, pooled metrics, ten-second curves, events, prediction scores, jerk
and shared diagnostics with `research/tools/compare.py --verify`. Preserve
the submitted file as `*-builder.json`. A run with invalid commands or a
controller exception fails verification. Wall-clock time depends on CPU
contention and is excluded from that check.

On 20 December the flight observer changed the bench checkpoint format.
For unobserved, non-flight lives already running, the lead retained
identical raw records from the same label after checking the brain,
world, seed, duration, complete arrays, finite valence, absence of faults
and byte identity. No flight counters were inferred from old traces. No
builder checkpoint was used as an independent repeat.

### Seeds and scale

- **Seeds 0–2** are development seeds. A repeat on these checks whether
  the result can be reproduced. It does not show generalization.
- **Seeds 3–5** are reserved for the lead's fresh controller checks. The
  simple picture front end had already been measured on the six camera
  seeds, so their difficulty was partly known. Report that comparison as
  a check on new filters, with that limitation.
- For camera controls, measure all six seeds together and compare rows
  3–5 on the common six-seed reference scale. Also verify the three-seed
  hand-in on its own three-seed reference scale.
- For the flight warning study, keep the same thresholds when changing
  seeds or pilots. Counts of impacts and targets are in physical units.
  For scores, compare only experiments with matching reference cohorts.
- For action history, test the fixed code on the three fresh seeds on
  the rough vector bodies. Report any reversal of a development gain
  together with ordinary-body controls and effects of adding the estimator.
- Only the lead evaluates the separate exam. It is never a training set
  or a source of examples for tuning. The score for the ordinary lives
  stays separate from the exam, camera and rough groups.

### Choosing the next experiment

Report both the parent and the strongest simple control. Prefer a change
that helps several seeds and bodies and does not erase a learned skill.
If gains collide, compare the variants independently. A specialized win
can justify a layer experiment even if a different core stays the current
general baseline. Every parked idea belongs in the [tree](../TREE.md).

### Do two good changes work together?

Measure all four conditions on the same initial bodies and compare
before averaging. The table lists the two planned comparisons.

| Base | Only A | Only B | A and B |
|---|---|---|---|
| Planner | Steady | Reflex2 over Planner | Reflex2 over Steady |
| Steady | Belief over Steady | Echo | Belief over Echo |

The first separates a change to the core from a change to the balance
loop. Repeat Planner on the six common lives under `planner-controls`.
The original aggregate record lacks some individual scores. Check its
existing curves and metrics before using the repeat. The second asks
whether smoothing helps a model that already carries recent readings and
commands. Report it on noisy bodies and separately when a sensor is lost
or changes. The new cohort for the second cross is seeds 3–5 on the three
rough vector bodies. Record the two original comparisons alongside it.

For each body, calculate the change from adding A on top of B and subtract
the change from adding A on its own. This is the interaction. A negative
value alone is insufficient to reject the combination. Both additions can
help the same examples and leave little room for the second. Inspect
the combined score relative to each component on each seed. Do not mix
a new seed cohort or a new simulation length into a single contrast.

```sh
export PYTHONPATH=.
uv run python research/tools/interaction.py planner-controls steady reflex2 reflex2-steady
uv run python research/tools/interaction.py steady belief-steady echo echo-belief
uv run python research/tools/interaction.py steady-fresh belief-steady-fresh echo-fresh echo-belief-fresh
```

### Comparing individual trials on the dashboard

Select a result and add another under **Lives**. **Changes on the same
seeds** subtracts each matching trial of the comparison from the first
run. The flight rows use the second half for all three quantities. Positive
crash counts mean more impacts. Changes in time airborne are percentage
points. Do not interpret a large difference on one seed as evidence across
routes. Check the original values and the other seeds too.

The dashboard omits a comparison when the scale, seed sequence or known
simulator version differs, either learner issued invalid commands on that
life, or one run lacks the corresponding observations. Earlier records
without a version label get a warning. A missing version alone does not
demonstrate a mismatch. For memory, the old first 30 seconds cannot be
subtracted from the new first five seconds.
