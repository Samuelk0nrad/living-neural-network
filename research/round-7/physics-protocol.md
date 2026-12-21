# Do broader simulated motor dynamics transfer?

The [longer-history experiment](reached-states.md) improved control in
the training families. It lost on several of the seven other bodies even
over the same duration. [Measured action effects](transfer-audit.md)
show why average motion error is insufficient. We observed better raw
predictions across bodies with worse native rankings. In particular,
small motion errors on one reading can matter more than large errors
on a dozen others.

The current training worlds use an evenly spaced fan of fixed motor
axes, forces with similar inertial responses and a goal scored at the
last tick. A controller can become very confident in that combination.
Change the generated experience without giving the model any new inputs,
planner, behavior rule or permanent wire identities. Use only simulated
experience and evaluate transfer on the same seven bodies.

## Test three assumptions

Each block starts with the same four synthetic families, four layouts
and two delays. Retain the same commands, fork points, starting states,
sampling of goals and feedback rule. Draw a new random half of the
episodes within each family, layout and delay cell, independently of
commands. Use this same half in each intervention. Leave the other half
unchanged. Goals drawn from the trajectory can change numerically when
the body moves differently. No branch sees future motion in its inputs.

1. **Direction.** Allow the map from motor commands to force to change
   with a hidden state. Vary how strongly each dimension of the initial
   motor map responds, from almost one-dimensional to full rank. Motor
   requests also drive a hidden angular velocity with randomized response
   time and wiring. Rotate the net force by its integral. Keep the original
   actuator lag, mass, inertia and contacts. Delay all command effects
   together, including the hidden rotation.
2. **Response.** Vary the drag and drive strength together so that the
   speed approaches a commanded value at a range of faster time scales.
   Keep the same random axes, measured channels, physics and delay.
3. **Feedback.** Switch the training reward to the mean of the same
   goal score at the four physical ticks of the 80 ms interval.
   Keep only endpoint sensor readings as inputs. Use this change on the
   same half of episodes. Reference trajectories and goal choices must
   match exactly when this is the only intervention.

Compare the unchanged generator, direction, response, direction and
response together, averaged feedback, and all three together. These six
settings test combined and isolated effects. They do not identify
every interaction. Confirm exact equality on unaffected episodes.
Test continuation of the hidden state and of delayed actions through
both branches. Do not copy the dynamics of an evaluation body.

## Training and decision

For each of those six settings train all three small GPU predictors from
the [scaling comparison](scale-protocol.md). Median per-step cost is
much lower than the million-weight models and these controls already
exist. Use 32,768 generated episodes per fit, in 8 blocks of 4,096,
with 8,192 updates of 256 pairs. The eight passes use the same optimizer,
seeds 340–345, loss and shuffle. Use the fixed Adaptive 8/16 rule on
every file and the same two-step planner. This is 90 new fits plus
18 unchanged GPU controls. Require the unchanged packed training arrays
to match all six earlier data hashes. Match all unchanged GPU controls
to the [scale data](scale-data.md) at the weight and visit level.

Compare with the same GPU model on earlier data and with the original
double-precision fixed and adaptive references. Use the same seven-body
means, timings, checks, proposals and development starts 44000–44023.
To qualify, a variant needs a higher ordinary and delayed mean with at
least four of six positive pairs on each timing against **all three**
comparisons. The combined gain must survive dropping any one body against
each reference. Rank survivors by fewer consistent losses, fewer failure
types with increased ordinary totals, maximum worst timing gain across
these three comparisons, then case name. No selection on the four extra
mechanisms or on any control-only diagnostic.

If a variant qualifies, commit the choice, then train 12 independent
pairs with it and the matching GPU control on seeds 680–691. Test on
96000–96095, using [the same independent checks](scale-protocol.md)
against the GPU control and both CPU references. Use `default_rng(7316)`.
Do not choose a live checkpoint from that test. If none qualify, retain
the existing recommendation.

## Why these hypotheses?

[Peng et al.](https://arxiv.org/abs/1710.06537) transferred a simulated
pushing policy after randomizing dynamics. This is evidence for an
experiment with variation across worlds. It does not show that arbitrary
simulation errors are harmless. A [recent system identification study,
Table 3](https://arxiv.org/pdf/2610.13411#page=20) found that matching
the input distribution alone reduced prediction error on a different
simulated process. Matching the process too helped further. Here, using
our own commands in the generated families did not remove the transfer
gap. That motivates changing dynamics and feedback while keeping the
command distribution fixed.

[Kinetix](https://arxiv.org/abs/2410.23208) studies procedural diversity
across a much larger space of physics tasks. Our measurements are
specifically about transfer from four families with anonymous wires.
The [control study by example](https://arxiv.org/pdf/2611.07291#page=5)
also depends on an expert per training instance. We have no such expert.
The simulator supplies consequences for alternative commands and the
network has to learn which changes matter.
