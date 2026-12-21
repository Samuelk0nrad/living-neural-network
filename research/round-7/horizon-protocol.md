# Does a 128-step motion history improve control?

This is a development test of the [joint predictor](motion-protocol.md).
The longest earlier training visits lasted 128 commands. The last fork
in those visits had only 127 completed transitions. Here we give half
the forks a full 128-step history, or 10.24 seconds of evidence. We
keep the reward fit at eight outcomes and the planning horizon at two
commands throughout.

## Seven settings on identical data

| Motion model | Past transitions | Local width | Projection size | Parameters |
| --- | --- | ---: | ---: | ---: |
| Original dense | 8 | 48 | 0 | 4,058 |
| Attention | 8, 32, 128 | 41 | 16 | 4,073 |
| Signed matching | 8, 32, 128 | 41 | 16 | 4,073 |

Use the [same generator](streams.md) for all seven settings. For each
training seed, draw 512 visits of 256 commands each, with 32 visits
per combination of four layouts and four physics families. Hold each
command for four 20 ms ticks. Keep the existing mixture of zero and
40 ms hidden delays and the same reached-goal relabeling. At each
fourth command, compare the proposed random command with zero, holding
each twice on copies of the same state. Only the original path supplies
later history. Every visit has 64 forks after 3, 7, …, 255 completed
transitions. The last 32 forks can use all 128 rows.

Every model sees the same 229,376 simulated commands including forks,
32,768 paired examples, eight passes and 8,192 updates in batches of
32. Match minibatch order and use identical initial weights for all six
retrieval settings within a training seed. Train all weights jointly
with the existing two-step position, reward and command contrast losses,
including the gradient through the first prediction. Exclude padding
from each temporal match. Add the first predicted movement to the private
history used for the second forecast. Keep the temporary reward fit on
the latest eight measured outcomes at both steps.

The simulation and update counts match. Longer histories cost more
arithmetic. Record process CPU seconds separately for fitting and
assessment, under one BLAS thread per worker. Concurrent jobs and
different CPU cores can affect these times. They do not measure the
deadline for a single decision.

## Paired development test

Use all six training seeds 340–345, four starts per fit in order from
44000 through 44023, for 42 new fits. Use the same seven primary bodies,
ordinary and 40 ms delayed motors, 20-second visits, 5,000 radius-square
proposals, full-slope calibration and a 0.001 inference ridge penalty.
Keep all weights frozen during assessment. Include center, ring, reversed
and moving goals with the existing feedback checks. Average each visit
first and give every primary body equal weight. Report all settings,
including crashes and falls at each timing, loss checks and fit costs.

Compare every setting with the [existing fixed and adaptive rules](memory.md)
trained on 4,096 shorter visits. These comparisons change the diversity
of training worlds. The new dense control measures the effect of longer
visits alone. To isolate motion history, compare each 128-step model
with **both** its 8-step and its 32-step counterpart on the same
256-command visits. The two matching rules are separate experiments.

## Decision fixed before training

Only the two 128-step settings can qualify. For each of the four paired
comparisons per setting, require all three conditions below.

1. Both ordinary and delayed mean reward differences must be positive.
2. At least four of six training pairs must improve at each timing.
3. The mean advantage across both timings must stay positive when
   any one primary body is omitted.

Apply both within-model comparisons first. Rank the survivors
against both short-visit references with [the existing rule](memory-protocol.md#what-justifies-further-testing)
implemented by `choice.choose`. Favor fewer consistent losses, then
fewer types of increased ordinary failures, then the greatest worst
mean gain, then the case name. A consistent loss requires a negative
mean and at least five negative fit differences. Count the body and
goal checks separately for each reference. Record the direct comparisons
even if both settings fail.

These are reused development starts. If a candidate qualifies, commit
the choice before any independent test. Reserve 12 new training seeds
640–651 and 96 starts 91000–91095 for that separate test. No result here
changes the live controller or establishes transfer to new starts.
