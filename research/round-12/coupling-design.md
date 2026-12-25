# Can the same network learn how its motors interact?

Recorded 23 December 2026 after the independent architecture audit and before training or testing the two-call pilots. The [first effect experiment](effect-design.md) and [derivative experiment](slope-design.md) keep their original definitions.

## A restriction that scaling alone cannot remove

In a forecast, the network starts with an observed history and a hypothetical command vector. The recurrent cell first averages the existing states across motors. It receives each **current** motor value only in that motor's column. When one call is used, each column can therefore depend on the complete past and its own proposed motor value. It has no information about the simultaneously proposed values of the other motors.

The return forecast averages a scalar over those columns. At a fixed history its form is a constant plus a sum of functions of one motor each. For two motors the mixed difference

```text
Q(high, high) − Q(high, low) − Q(low, high) + Q(low, low)
```

must vanish in exact arithmetic. In particular, changing the second motor cannot reverse the first motor's preferred direction. Adding more features or examples to that one-call forecast cannot change this result. The same issue affects the mean forecast of each sensor. It does **not** make this prediction rule true of real physics, the recurrent state across events or the network's ability to coordinate its actual commands.

## One change to communication

Reuse the very same recurrent update a second time on the same proposed command, without advancing the physical clock. The second update now has access to a summary of all the proposed values, as represented in the first update's hidden activations. It can apply nonlinear functions to that summary. The model still has 101,640 parameters. The cost of the private query doubles. The number of calls needed to issue a real command stays unchanged. All losses still train the same weights.

We separate the effect of this extra communication from two other possibilities. One is that any extra update helps. Another is that simply showing the same motor its own command twice helps.

| Query | Pass one | Pass two |
| --- | --- | --- |
| Single | Candidate | None |
| Prepare | Zero command | Candidate |
| Joint | Candidate | Candidate, including information from all first-pass columns |
| Local | Candidate | Candidate, with the other motors' proposed values withheld |

Local has the same two calls with the same candidate. When forming the second motor mean for column j, replace every other motor's state with its value before the first call. Its own contribution remains current. This recovers the additive restriction even though each motor saw its proposed value twice. Local and Prepare are research controls. They prescribe no behaviors for the acting network.

| Training loss | Single | Prepare | Joint | Local |
| --- | --- | --- | --- | --- |
| Stronger gap loss | BX | CD | CE | CJ |
| Learn the derivative | BY | CF | CG | CK |
| Learn the derivative and use it to teach the motor | BZ | CH | CI | CL |

Use the [same schedules](slope-design.md) in all rows and columns. W is the original parent, BO the reference with the basic effect loss. CA and CB check simulator and exchanged teaching signals. Every private call receives the same recent measurement, feedback, random draw and zero elapsed time. The shared real state is unchanged by a private query. There are no motor identities, physical labels or interaction coefficients.

## Paired measurements

1. Test the [four-corner intervention](interaction-design.md) on W's histories. Compare the three Joint variants with their Prepare and Local controls at each lag, particularly 160 ms. Test their own weights again with communication removed only during the probe. Any difference in this last pair comes from changing what crosses between columns. The inputs may then lie outside the trained distribution. A nonzero interaction alone could be useless noise. Look for an error below always predicting zero and correct sign reversals.
2. On these same 16 starts, compare native unassisted reward across seven primary and four extra bodies, failures, sensor substitution, ordering under broad random alternatives and small nudges about W. Only the diagnostic copies see other outcomes.
3. On 16 separate starts beginning at 329000, center small nudges on **each model's own command**, and let the corresponding model follow the consequences. Here the policies visit different states. The test addresses local accuracy where a model acts. Finite changes at test time can still differ from an infinitesimal training derivative.
4. For the 160 ms ordering calculation on W's history, show the range of scores obtained by leaving out one body at a time. Show how often commands are clipped and how often the predicted direction ties. Split checks into the first 32 cycles and later cycles. The training life lasts only 64 events, or 32 cycles. The largest scaling experiment multiplies the number of lives, keeping that online duration fixed.

The interaction measurement distinguishes **being able to express** a relationship, **actually learning** it and **benefiting from** it in steering. All pilots share one parent. None establishes a benefit that generalizes across independent training runs. Repeated private calls here are a controlled architectural comparison. The inference policy has no manually programmed planner or test of whether a particular maneuver should be attempted.
