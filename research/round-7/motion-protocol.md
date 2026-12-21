# Which past commands help predict the effect of this one?

The [reward weighting experiment](memory.md) failed its development
test. The [new recovery check](recovery-protocol.md) exposed an
additional weakness. All eight controllers lost reward relative to
the unchanged twin's commands after a hidden 40 ms motor delay,
even after replacing their entire histories. The twin still observes
a world without the delay. Replaying its requests is an offline
measurement unavailable to a controller.

## Learn motion and reward together

Before fitting the following alternatives, keep the same generated
physics, timing, centered sensor gains, loss, feedback fit, proposal
menus and two-step planner. Train **all** weights jointly from random
initialization with the original NumPy optimizer. The second forecast
must still send gradients through the first. Measure how well this
works before adding any learned reward weights.

The original motion predictor processes eight steps independently
for each motor and sensor before pooling. In the new versions the
hidden units can also retrieve evidence about the proposed action
from another part of the measured history. Each query sees the
proposal and three previous values on that motor. A key sees the
corresponding four-command history ending at a measured transition.
Matching scores sum over the actual motor wires. The corresponding
values are four recent movements on each sensor. Learned projections
are shared across wires. No motor or sensor has a permanent identity.

Compare four-head scaled dot-product attention to an identically
parameterized signed sum. The latter uses a bounded signed match
divided by the square root of the number of real rows, so one
observation can cancel another. Use zero evidence with an empty
history and ignore padding. At forecast step two, append the same
proposed command and its first predicted change to a private copy.
Use the latest eight real rewards throughout.

## Which comparisons are fair?

Use all four channel layouts and four training families. Every fit
has 229,376 simulated commands including forks, 32,768 matched pairs,
8,192 updates in batches of 32, and eight passes through the data.
Compare the same new examples across model types in each group.

| Paths × commands | Model | Motion history | Dynamics width | Projection size |
| --- | --- | ---: | ---: | ---: |
| 4,096 × 32 | Original | 8 | 48 | — |
| 4,096 × 32 | Attention, signed | 8 | 41 | 16 |
| 4,096 × 32 | Wider original | 8 | 96 | — |
| 4,096 × 32 | Attention, signed | 8 | 82 | 32 |
| 1,024 × 128 | Original | 8 | 48 | — |
| 1,024 × 128 | Attention, signed | 8 and 32 each | 41 | 16 |

The two small alternatives have 4,073 weights against 4,058. The
larger pair has 12,506 against 12,410. Check these counts in code.
Match the original and wider references to previous weights and scores.
The attention and signed pair share the same initial values. They
change only the normalization of the match. The existing model has
lower arithmetic cost even at similar size. Measure the actual cost.
Runtime stress tests can additionally try 128 previous outcomes and
approximately 50,000 weights. Report untrained measurements separately.

Changing visit length also changes the diversity of worlds and which
goals a random path reaches. Attribute a gain to a longer history only
against the **same model trained on the same long visits** with eight
past observations. The [longer generator](streams.md) checks cold starts
and masks. We do not train on any evaluation trajectories.

## Selection

Use the [same paired screening rule](memory-protocol.md#what-justifies-further-testing)
against both the existing fixed and adaptive rules. Apply it to the
ten alternatives to the two earlier references, including longer
visits with the original model. Include failures, timing and goal
checks. For a history or attention claim additionally look for a
positive change at each timing against its direct control. Report
all results regardless of outcome. These are development studies
on 340–345 only.

If a candidate qualifies, commit the choice before a fresh comparison
using 12 matched training seeds 620–631 and 96 starts 86000–86095.
Require the same independent gains and failure checks as for learned
reward weighting. An individual live checkpoint requires a separate
decision. A good result on synthetic prediction alone cannot qualify.
