# Can training on silent reversals help when the motors change?

**We saw a short-lived gain in four of six training runs. We required
five.** Keep the original training recipe as the reference. The effect
varied across bodies and the average gain disappeared over the next
eight seconds.

[Watch the first tracker trial](http://127.0.0.1:8770/live.html?body=tracker&model=switched&reference=steady&seed=40000&reverseAt=101&stop=1)
on a running lab. Both sets of motors reverse at ten seconds. This
particular trial favored ordinary training. The switch-trained model
averaged −0.969 over the first two seconds after the change, compared
with −0.456 for ordinary training. [Compare the six training runs](http://127.0.0.1:8770/dashboard.html#experiments?study=motor-switch)
before drawing a conclusion.

## Protocol defined before fitting

A model can cope with a different wiring at the start of every life
and still struggle when the meaning of its commands changes during a
life. We tested the latter by silently changing the sign of every motor
command halfway through a visit.

Train two copies of [centered motion](center-check.md) with 4,058
weights, the same initial values, physical trajectories, rewards,
batch order and 8,192 optimizer steps. Each sees eight passes over
4,096 generated episodes of 32 commands.

- **Steady wiring** uses the usual [shifted rewards](goals.md) and
  unchanged motor labels.
- **Switch training** uses an independent random stream to select half
  of the episodes of each shape. Draw a cut uniformly from 8 through
  24, keep that many opening commands, then negate every motor label
  in the rest of the episode. Rebuild the input history with the
  relabeled commands. This gives a physically consistent example of a
  cable reversing while the recorded motion and rewards stay intact.
  The network receives no flag to announce a change.

Use six training seeds, 300 through 305. For each, use four consecutive
evaluation seeds beginning at `40000 + 4 × (init − 300)`. Start each
20-second test with empty memory and fixed weights. Keep the same
opening conditions, exploration draws and proposed commands across
both training conditions. Test the public arm, moving target and
[rover](rover.md). All three have been studied before.

For each body and seed, run three copies of each trained network.

1. Keep the original wiring throughout.
2. Invert all motors immediately before the body receives command 101
   and keep them inverted through command 200.
3. Invert the motors before the first command and leave them inverted.

The learner records the command it issued and the outcome it actually
observed. It receives no reset at the switch. We check that the first
100 rewards of the first two copies match exactly. Record mean reward
and crashes for commands 101–120, 121–200 and the full 200. Compare
each reversed condition with its own unchanged copy over all 200 steps.

## Paired decision rule

The primary outcome is reward on commands 101–120 in the halfway
reversal test. Average the 12 differences between switch training and
steady wiring within each training seed. Require a positive median
and improvement in at least five of the six seeds. Each training seed
counts once. The 72 individual visits share trained models.

For recovery, compare each reversed trajectory with its unchanged
copy. Find the first ten-command window after reversal whose mean is
at least the unchanged mean over those same commands minus 0.10.
Require that the next ten commands meet the same criterion. Record
the end of the first window. The earliest possible result is command
110, confirmed by 111–120. The latest is 190, confirmed by 191–200.
Leave the result empty if no window qualifies.

Keep both checkpoints from the first initialization, 300, regardless
of the scores.

## Results

The primary differences for seeds 300 through 305 were **−0.2729,
+0.0587, +0.3707, +0.0038, +0.2546 and −0.1107**. The median was
+0.03124. Four were positive. These are replications under a fixed
rule, without a significance claim.

| Mean reward | Steady wiring | Switch training | Change | Fits improved |
|---|---:|---:|---:|---:|
| First 2 s after reversal | −0.15249 | −0.10178 | +0.05071 | 4/6 |
| Next 8 s after reversal | +0.17336 | +0.13599 | −0.03738 | 2/6 |
| Reversed halfway, full visit | +0.05282 | +0.05649 | +0.00367 | 3/6 |
| Unchanged, full visit | +0.07172 | +0.08975 | +0.01803 | 5/6 |
| Reversed at start, full visit | +0.10342 | +0.08445 | −0.01897 | 2/6 |

| First 2 s after reversal | Steady wiring | Switch training | Change | Fits improved |
|---|---:|---:|---:|---:|
| Arm | −0.31689 | −0.35844 | −0.04155 | 2/6 |
| Moving target | −0.32897 | −0.21679 | +0.11218 | 5/6 |
| Rover | +0.18841 | +0.26990 | +0.08150 | 4/6 |

Relative to its own unchanged trajectory, steady training lost 0.01890
mean reward over the full visit when the motors reversed halfway.
Switch training lost 0.03326. Reversing at the start changed the two
means by +0.03170 and −0.00530 respectively. No crash was recorded on
any of these three bodies.

Both methods met the recovery threshold in 71 of 72 visits. Among
those visits, the median qualifying command was 125 with steady wiring
and 116 with switch training, 2.5 and 1.6 seconds after reversal.
The steady arm at seed 40013 and the switch-trained rover at seed 40004
never qualified. A low unchanged score can make this threshold easy
to reach. The two bodies also follow different paths. The time alone
cannot establish that the agent inferred the new wiring or retained
that skill.

## Reproduction

Run from the repository root. The [runner](../../lab/continual/motor_switch.py)
saves [steady](centered-motion-300.npz) and [switch-trained](motor-switch-300.npz)
weights as well as the [visits](./data/motor-switch.json). Independent
retraining matched all three files byte for byte.

```sh
uv run --locked -m lab.continual.reproduce --jobs 6 --only motor-switch
```
