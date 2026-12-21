# Does the controller recover from an unannounced change?

The [recovery suite](../../lab/continual/attention/recovery.py) tests whether acting on new evidence helps after a hidden change. It complements the [memory comparison](memory-protocol.md). The same procedure applies to any deterministic 80 ms model supported by [ContextAgent](../../lab/continual/context.py). The tests use generated worlds only.

## One past, three futures

Each seed gives one visit in each of the four [training families](../../lab/continual/worlds.py). All have five scrambled readings and three motors. One hidden target gives a scalar reward at the end of each command, using the [usual distance score](../../lab/continual/goals.py) on the first two physical readings before scrambling. Each target coordinate starts at either −0.45 or +0.45. No position in the scrambled input is designated as the target.

A reference visit runs unchanged for 352 commands. Three separate copies each experience **one** persistent change. The event times are drawn independently for each family and change, uniformly after 128 through 191 completed commands (10.24–15.28 s). The event draws use a different random stream from physics, wiring and proposals. Simultaneous draws are allowed. Each copy inherits the exact reference history up to its own event. The changes never accumulate.

| Event | What changes after the current action is chosen | First possible evidence |
| --- | --- | --- |
| `goal` | Negate the two hidden target coordinates for scoring. Keep the physics and sensor origin fixed. | New scalar reward, with exactly the same movement as the unchanged twin. |
| `motor` | Reverse the sign on one uniformly drawn motor. | Movement or reward after the command reaches the motor. |
| `delay` | Apply the preceding request for 40 ms, then the current one for 40 ms. Keep doing this for each subsequent command. | Movement or reward after a change in commanded drive. |

Each event produces three scores over the same 160 commands (12.8 s).

- **Changed** uses the controller's actual decisions and the altered task.
- **Unchanged** continues the original task with the same controller. This measures the cost of the event, including any change in difficulty.
- **Replay** sends the unchanged twin's commands into a second copy of the altered task. This copy receives exactly the same change, target, pending motor request and initial physical state as the changed controller. Replay actions are offline controls. They never enter the controller's memory or planner.

**Gain** is changed reward minus replay reward. It asks whether responding to the altered experience helped relative to continuing the original commands. Raw reward can improve after a goal switch even for a controller that does nothing. Both zero commands and random commands drawn independently of feedback must have exactly zero gain. Compare absolute changed reward as well. A poor replay can make a weak policy look especially responsive.

## Timing, memory and scoring

Each command lasts four 20 ms physics ticks. The controller gets a single endpoint reading and scalar reward. It receives the requested action in its history even if the simulator inverted or delayed it. The first reward input of a life is zero. Only a new family visit starts with empty memory. At the event the benchmark copies the entire agent context, prior command, physical drive and last reading. It provides no reset, change flag, time, body label or true motor map. The model weights stay frozen.

Each decision keeps the [19/21 alternating proposals](../../lab/continual/command_interval.py), [radius-square scaling](../../lab/continual/proposal_sampling.py) and two-step forecast. A second proposal bank extends the original stream after command 250 without resetting the life. Paired paths see the same menu at each absolute step. One seed costs 3,328 planned decisions across four families, plus 1,920 commands in replay. The 12 rows share prefixes within a family.

Offset zero is the first action **exposed** to the event. The agent chooses it on the unchanged evidence. The first changed outcome is available only at offset one. Some changes remain invisible for longer, for example when the reversed motor stays at zero.

| Window | Command offsets, start included and end excluded | Elapsed time after onset |
| --- | --- | --- |
| `impact` | [0, 1) | 0–0.08 s |
| `early` | [1, 5) | 0.08–0.40 s |
| `next` | [5, 21) | 0.40–1.68 s |
| `late` | [21, 128) | 1.68–10.24 s |
| `fresh` | [128, 160) | 10.24–12.80 s |
| `all` | [0, 160) | 0–12.80 s |

At the beginning of `fresh`, even a 128-outcome memory contains only post-change outcomes. The physical state can still reflect earlier decisions. The first five windows partition the visit after onset. Take the average over commands for `all`, weighting those windows by their lengths.

## Calling and reading the suite

```python
from lab.continual.attention import recovery

# net is already configured for inference. No weights are fitted here.
rows = recovery.suite(net, seed)
zero = recovery.suite(None, seed)
random = recovery.suite(None, seed, control="random")
```

The random control chooses the first nonzero proposal, a fresh symmetric draw each step. Each call returns twelve JSON-compatible rows in family then change order. `seed`, `family`, `change`, `onset` (commands completed) and `motor` (zero-based index for a reversal, otherwise null) identify a pair. `pre` averages the preceding sixteen measured rewards. `prefix_equal` records the required agreement on the first decision and on the changed and replay impact outcomes, with the entire prefix shared by construction. A mismatch fails the run. `first_response` is the first offset at which the issued command differs from the unchanged twin, or null if they never differ. It measures a behavior change without identifying when the model inferred the cause. `windows[name]` contains `changed`, `unchanged`, `replay` and `gain`.

Report each change separately. Average across matched worlds within a training fit before comparing fits. Report both early response and sustained reward. Recovery on these four familiar families cannot establish transfer to new mechanisms, lifelong learning, or recovery after crashes. This diagnostic adds no selection criterion.

The [tests](../../lab/tests/test_memory_recovery.py) check physical changes against independent single-tick simulation, compare complete agent histories at each fork, reconstruct score windows, and verify both feedback-free controls. They require no checkpoint.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest lab.tests.test_memory_recovery
```

## First diagnostic group

Take all eight estimators in the [development study](memory.md)
on the same six base networks. Give each four new seeds in order,
starting at 82000 for fit 340 and ending at 82023 for fit 345. This
gives 96 events of each kind per estimator. Use both open-loop
controls as checks. For each estimator separately, give mean changed
and replay scores, mean gain, immediate and sustained responses. For
comparisons to the fixed and adaptive rules, resample six entire
training groups with replacement. These are exploratory checks for
transfer of a behavior. The selection outcome was already fixed
before running them.
