# What did the model learn from its own experience?

**Choosing where to practice helped. We kept the earlier controller
as the default.** One extra round improved the seven-body average from
+0.0025 to +0.0226. It won 372 of 672 paired visits and 9 of 12
training runs. The [predeclared threshold](practice-protocol.md) was
10, with no increase in any failure count. The cart fell 44 fewer
times. Planar and quadcopter crashes increased by 10 and 17.

[Compare practice in 3D](http://127.0.0.1:8770/live.html?body=crane&model=practice&reference=base&seed=50000&stop=1) ·
[Dashboard](http://127.0.0.1:8770/dashboard.html#overview?set=practice) ·
[All comparisons and intervals](practice-results.md)

## Two questions with different answers

1. **Is the original model better after extra training?** The average
   gain was +0.0201. The 95% resampling interval was +0.0053 to
   +0.0353. This suggests a gain while missing our stricter rule for
   changing the default. Against ordinary extra training, the gain
   was +0.0100 and its interval included zero.
2. **Does it matter how the training states were reached?** Use
   the same 1,024 synthetic worlds, goals, pairs of probe actions,
   starting weights, 512 updates and optimizer. Change only how the
   controller reached those states. The model's own histories beat
   random histories by +0.0369, with an interval of +0.0099 to +0.0773,
   in 10 of 12 fits. The matching random control itself did worse than
   the original model. This comparison alone cannot establish that
   extra practice beats the previous controller.

These results come from 12 independently initialized networks (400–411)
and 96 visit seeds (50000–50095). The choice was committed at
`3a8f52c` before evaluation. All 48 numeric checkpoints and the full
[visit archive](./data/practice-check.json) matched a second run from
scratch. The [selection runs](adaptation.md) came earlier.

## What changes during a visit?

The new [overhead crane](../../lab/continual/crane.py) has a motorized
trolley, a rigid rod and a passive swinging load. It gives the model
five scrambled readings, a single anonymous command and a scalar reward.
Its speed servo has a lag. The trolley stops at the rails, while the
load can keep swinging. The simulator scores load position against
the target under the rail. The pivot follows a prescribed speed, so
the load cannot push the trolley back. The viewer shows both measured
positions. No crane entered development or training for this test.

Practice lost 0.0181 on the crane, with a wide interval spanning zero.
It improved the benefit of the correct ring reward by +0.0698. On a
separate test, we silently flipped the motors at ten seconds on the
reaching arm, tracker and rover. Relative to unchanged wiring, the
post-switch cost was 0.0740 after practice and 0.0541 before. The
difference of −0.0199 had a 95% interval from −0.0440 to +0.0010.
We have no evidence here of better recovery after the flip.

## What about more cautious commands?

A secondary controller used the original weights and a command cost
fit from forecast errors in generated worlds. It reduced failures in
all three groups, from 1,204 to 1,068 on the planar drone, 1,102 to
1,044 on the cart, and 968 to 783 on the quad. Its average rose only
from +0.0025 to +0.0074. It was never eligible to become the default
in this experiment. [Inspect command costs](http://127.0.0.1:8770/live.html?body=quad&model=cautious&reference=base&seed=50000&stop=1)
shows the predicted rewards and the actual adjusted ranks separately.

The weights are fixed throughout every visit. This experiment measures
an extra round of **offline** training on experience collected by
the model. It does not show that learning lasts between visits.
