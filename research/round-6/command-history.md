# Which motor commands help the model learn?

**Keep drawing independent commands during pretraining.** Repeating
the commands that preceded an attempt made it much harder to control
new bodies. Holding them for four steps reduced ordinary reward by
0.3311 and added 54 cart falls. Simply holding for two steps also
hurt in every one of six development pairs. Both branches at the
actual comparison points stayed identical in command and duration.

## What changes during exploration?

Each training episode lasts 32 decisions. Keep the first command and
every fourth command (4, 8, …, 32) unchanged. At these eight fork
points, try the same independent random command and zero from copies
of the current state, holding each for two decisions. Resume the
parent after its first real step. No later command can influence the
recorded history. This preserves the alternative actions we want the
model to compare.

Change only the intervening commands in the parent trajectory.

- `hold2` repeats each two-step block's first command. Blocks start
  at even decision numbers, so decision 1 stands alone.
- `hold4` repeats each fork's command until the next fork. The
  initial three decisions all use the first command.
- `sticky` reuses the previous command with probability one half.
- `coast` sends zero with probability one half.
- `reverse` negates the previous command with probability one half.
  These three tests share the same random choices of when to intervene.
- `scale` multiplies each command by its largest absolute component.
  This matches the small-command transform used for live proposals.

Each method starts with the same initial physics, delay, goals rule
and weights. The commands change the paths. This can change the
goals relabeled from those paths, the branch starting states and the
targets at the endpoints. These trials cannot attribute an effect to
temporal correlation alone.

## What happened on the six development files?

Each number is a change from the original 80 ms controller on the
same starts. Fits count improvements in the equal average of both
timings. Cart falls and rover scores use ordinary timing. Higher cart
counts are worse.

| History | Ordinary | 40 ms | Fits | Cart falls | Rover | Moving goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hold2 | -0.0629 | -0.1407 | 0/6 | +22 | -0.0318 | -0.1189 |
| hold4 | -0.3311 | -0.3657 | 0/6 | +54 | -0.2071 | -0.6066 |
| sticky | -0.0313 | -0.0692 | 0/6 | +15 | -0.0218 | -0.0737 |
| coast | -0.0218 | -0.0430 | 1/6 | +24 | +0.0088 | -0.0436 |
| scale | +0.0034 | -0.0301 | 1/6 | +6 | +0.0583 | -0.0514 |
| reverse | +0.0106 | -0.0289 | 2/6 | -1 | +0.0866 | -0.0528 |

The ordinary gain from smaller commands disappeared with delay.
The [full comparison](refinements.md) shows the stability of each
gain when leaving out a body. The next test worth trying is to
preserve the variety in command histories while simulating repeated
disturbances. Holding commands reduces the number of independent
changes that can identify the motors.

## Reproduce

The [runner](../../lab/continual/command_history.py) uses the same
4,096 generated episodes per fit, eight passes, 8,192 updates,
4,058 weights and two-step objective as [the control](control.md).
Six fits per method, four starts per fit, seven main bodies, two
timings and the changed-goal checks all use the standard selection
seeds. The [tests](../../lab/tests/test_command_history.py) check
causality and replay both branches, including the hidden motor delays.
The six control files and their results match earlier runs exactly.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.command_history --jobs 4 \
  --output lab/.cache/r6/check-history.json
cmp lab/.cache/r6/check-history.json research/round-6/data/command-history.json
```

[Raw trial summaries](./data/command-history.json) · [Test design](selection-protocol.md)
