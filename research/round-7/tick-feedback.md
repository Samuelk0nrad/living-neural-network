# Does the timing of the reward label matter?

The [transfer audit](transfer-audit.md) found that longer history
improved average movement prediction while worsening command rankings
under the evaluation bodies' rewards. One difference worth testing is
that [pretraining](../../lab/continual/attention/streams.py) scores the
last reading of each command, while the evaluation bodies average
reward across the four 20 ms physics ticks. The same final reading can
follow different paths during those 80 ms.

## Paired data control

The [label function](../../lab/continual/attention/tick_feedback.py)
accepts one complete layout at a time.

```python
readings, rewards = tick_feedback.score(init, layout, path, commands, ticks, average=True)
```

For length **L**, there are **F = L / 4** forks and **K = L + 4F**
command intervals. The raw `path` contains an initial reading, L endpoints,
then four endpoints at each fork in order of command once, command twice,
zero once and zero twice. The `ticks` array has shape
`(visits, K, 4, sensors)`. Its fourth reading for each interval must match
the corresponding endpoint in `path[:, 1:]`. The preceding three readings
must come from that same physical branch, including any pending request.

- `average=False` preserves the usual endpoint score.
- `average=True` averages four scores in chronological order. Each score
  uses the same nonlinear distance function. Averaging the readings
  first would change the objective.

Both use the original [shifted goals](../../lab/continual/goals.py) and
[reached targets](../../lab/continual/diverse_training.py). The seed,
visit count and channel counts stay fixed. Half of the visits use a target
drawn from their main trajectory's endpoints 1 through L. The remaining
visits keep the original shifted or centered target. Appending intermediate
frames **after** the full endpoint array keeps them outside the anchor
draw. This retains the existing retrospective use of a visited training
endpoint, which can occur later than the training query.

The returned readings are identical across conditions. Only the scalar
labels change, including the feedback in histories of later decisions.
The [physics experiment](../../lab/continual/attention/physics.py) applies
the averaged labels to half the visits in each family and delay group,
keeping endpoint labels for the rest. The network still receives one
reading and one reward per completed command. The first held interval
duplicates the corresponding main-path interval, including all four tick
scores. A change to a tick
inside a fork cannot alter the controller's recorded history.

## Verification

The [tests](../../lab/tests/test_attention_tick_feedback.py) independently
advance a one-tick simulator on all four layouts and families with both
motor delays. They compare the endpoint condition byte for byte with the
existing stream generator, recompute each scalar score from independently
drawn matching goals, and perturb one intermediate branch frame to check
that only its label changes. This validates the data control. It makes no
claim about the effect on a trained controller.

```sh
.venv/bin/python -W error -m unittest lab.tests.test_attention_tick_feedback
```
