# Does it help to average possible futures?

21 December 2026. A second diagnostic on new states. In the
[first audit](replanning.md), the first command with the best
measured return over 1.20 seconds often lost to a choice made
with perfect knowledge of just 160 ms on generated bodies.
A command may have won simply because the next menus of possible
actions were unusually favorable. We can test that explanation
before changing how the network learns.

## One sequence against four

Keep the same [design](replanning-protocol.md), including the eight
snapshot times, frozen files, physics, first menu and conditions.
Use 16 new development starts from 70000 through 70015 on all eleven
bodies in that study. Reproduce the original 15 rewards for each live
command on its own sequence. Compare four choices of first command.

1. Fit 460's actual choice.
2. The best measured return over two repetitions of an action.
3. The best measured 15-step return on the original sequence with
   fit 460 replanning from the second step.
4. The best mean 15-step return across **four** menu sequences. The
   first is the original sequence. Add 2, 3 and 4 million to the
   seed for the other three. All commands see the same sequences.
   Only the menus after the first command change.

Keep the same tie rule. Score all four first actions on a fifth
sequence, adding one million to the seed. Repeat with fit 341 taking
over after the first action. Neither this fifth sequence nor the
choices of 341 can affect selection. All agents start with identical
recorded history and observe only their own outcomes thereafter.

## Decision

Compare 1.20 second mean reward on the new continuation with all
three alternatives. For a useful training signal require improvement
over all three on the seven-body and four-family means with both
models replanning. Report every body and changes in crashes and
falls. Repeated states within each visit share history. These are
diagnostics of a possible source of supervision. A success would
justify testing whether the shared predictor can learn it. No model
can see the simulator copies in ordinary operation. No training
file or live setting will be selected by this test.
