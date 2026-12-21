# Does the same evidence on more wires change a command?

The model learns on one to six sensors. The quadcopter presents 38. A
different number of measurements can represent a genuinely different
problem. Here we can isolate the effect of repetition. Replay the same
state, actions, reward, candidate commands and measurements, copying
every sensor the same number of times. No copy contains additional
information. This is a diagnostic on existing files and starts. It
does not qualify a model for deployment.

## Before collecting results

Use the six CPU Adaptive 8/16 controllers, seeds 340–345, with their
original starts 44000–44023 on the seven evaluation bodies. Require
all ordinary and 40 ms visit scores, crashes and proposal counts to
match [the archive](data/memory.json). Repeat the [action audit](transfer-audit.md)
on the driver's state after 9, 32, 128 and 223 completed commands.
Report all four, giving the same weight to each state.

1. Reconstruct the driver's decision from the measured prefix. Reverse
   sensor order throughout the history to check permutation symmetry.
2. Repeat each entire sensor vector twice and four times. Reward and
   actions still occur once each. Compare the predicted movement, scalar
   score and top action with the original ones. Report choice changes
   separately from numerical ties, where either top-two gap is at most
   0.00000001 on mean predicted reward over the two steps.
3. Isolate the cause. Repeat the score calculation on the original
   history, multiplying only the prior's output vector by the square
   root of the copy count. Also divide that vector by the same factor
   when using the copied sensors. Check both identities. Duplicating
   measurements leaves the mean movement features and the normalized
   regression kernel unchanged. The prior sums features and divides by
   the square root of the number of readings, so copying every feature
   multiplies its pre-activation contribution by the square root of the
   copy count. Refit the entire temporary correction for each variant.
4. Evaluate every proposed command on its own copy of the complete
   state. Hold it for two 80 ms steps and calculate mean measured reward.
   Report the difference from the best measured choice on that menu.
   Also report the loss from choosing uniformly. A choice can change
   with little cost. A one-decision change cannot establish how well a
   different controller would act for an entire visit.

Any change after repeating sensors identifies dependence on redundancy.
If four copies change at least one in ten decisions outside ties, test
alternative normalizations in a separate training experiment. A smaller
effect suggests this is a lower priority than improving how the network
learns the link between actions and goal-relevant readings. Either way
we need separate tests of physical transfer before recommending a change.
