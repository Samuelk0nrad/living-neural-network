# Can training on variable motor delay improve both conditions?

21 December 2026. Locked before training or testing initializations
440–451. This study follows the [timing comparison](timing.md).

## Decision on the selection data

Use 80 ms commands and train the same 4,058 weights on episodes split
equally between **zero and 40 ms of additional motor delay**. This was
the only setting in the [selection study](./data/latency-selection.json)
that beat the current 100 ms recipe on all six fits under **both**
conditions. The ordinary gain was 0.0550 and the delayed gain was
0.0535. Four extra ordinary planar crashes, two extra delayed quad
crashes and wide variation across fits are concerns.

Simulation is the only change relative to matched 80 ms training.
Preserve reached goals, two-step alternative futures, 8,192 updates,
temporary calibration and immediate planning. Fork the pending
actuator input with the physical state. The model never receives the
delay as a feature. Score 5,000 proposals over 20 s for each policy.

## Selection record

Training seeds 340–345, four visits per body per fit, seven bodies.
See [development](latency-training.md) for all distributions. Period
is the command interval in ms during training and evaluation. Compare
each mean, paired gain, number of positive fits and changes in failure
counts to clean 100 ms. Equal mean gives both conditions equal weight.
The highest equal mean came from training exclusively at 40 ms delay
with 100 ms commands. It lost ordinary control on four of six fits.
[Runner](../../lab/continual/latency_selection.py)

| Distribution | Period | Ordinary | Gain | Fits | Planar | Cart | Quad | 40 ms | Gain | Fits | Planar | Cart | Quad | Equal mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 80 | +0.0468 | +0.0482 | 6/6 | -5 | -46 | 0 | -0.2244 | -0.0414 | 2/6 | 6 | 7 | 3 | -0.0888 |
| clean | 100 | -0.0013 | +0.0000 | 0/6 | 0 | 0 | 0 | -0.1829 | +0.0000 | 0/6 | 0 | 0 | 0 | -0.0921 |
| mixed | 80 | +0.0418 | +0.0431 | 5/6 | 5 | -41 | -7 | -0.1368 | +0.0462 | 6/6 | 2 | -11 | 1 | -0.0475 |
| mixed | 100 | +0.0255 | +0.0268 | 5/6 | 5 | -13 | -10 | -0.0989 | +0.0840 | 6/6 | 2 | -1 | 0 | -0.0367 |
| ends | 80 | +0.0537 | +0.0550 | 6/6 | 4 | -41 | -7 | -0.1295 | +0.0535 | 6/6 | -3 | -15 | 2 | -0.0379 |
| ends | 100 | +0.0183 | +0.0196 | 4/6 | 2 | -15 | 0 | -0.0924 | +0.0906 | 6/6 | 8 | -2 | 3 | -0.0370 |
| heavy | 80 | +0.0036 | +0.0049 | 4/6 | -1 | -28 | -4 | -0.1190 | +0.0639 | 5/6 | 1 | -24 | 3 | -0.0577 |
| heavy | 100 | -0.0110 | -0.0097 | 5/6 | 8 | -19 | -12 | -0.0843 | +0.0986 | 5/6 | 5 | -23 | 5 | -0.0476 |
| light | 80 | +0.0430 | +0.0443 | 4/6 | -4 | -25 | -13 | -0.1684 | +0.0145 | 4/6 | -7 | 0 | -5 | -0.0627 |
| light | 100 | +0.0251 | +0.0264 | 5/6 | 10 | -12 | -10 | -0.1412 | +0.0418 | 6/6 | -3 | 0 | 2 | -0.0580 |
| one | 80 | -0.0186 | -0.0173 | 4/6 | 5 | -26 | -5 | -0.1445 | +0.0384 | 4/6 | -1 | -27 | 1 | -0.0815 |
| one | 100 | +0.0192 | +0.0206 | 4/6 | 3 | -22 | -7 | -0.0971 | +0.0859 | 6/6 | -6 | -8 | -2 | -0.0389 |
| two | 80 | -0.0563 | -0.0550 | 0/6 | 6 | -3 | -6 | -0.0596 | +0.1234 | 6/6 | 9 | -36 | 0 | -0.0579 |
| two | 100 | -0.0184 | -0.0171 | 2/6 | 7 | -4 | -6 | -0.0237 | +0.1592 | 6/6 | 11 | -22 | -2 | -0.0211 |

## New paired comparisons

- **Variable** is the proposed 80 ms controller with delays at both
  ends of the training range.
- **Original** is the immediate 100 ms controller without added
  training delay, retrained with the same initial weights.
- **Fast** is matched 80 ms training without added delay. This
  isolates the value of changing the simulation.
- **Constant** is matched 80 ms training with a fixed 20 ms delay.
  This matches the proposed mean training delay. Only a consistent
  advantage over this control on the equally weighted average
  supports varying the delay at fixed mean.
- **Highest joint mean** is 100 ms training with fixed 40 ms delay.
  Keep it as a secondary comparison.
- **Zero** sends zero on every wire. Delay has no effect on a stream
  of identical zero commands. Evaluate it once per body and start.

Pair initialization, world, motor wiring and overlapping proposal
directions. Generate the same command streams and starts, allowing
physics to change trajectories and reached goals. Each fit gets eight
visit seeds starting at `54000 + 8 × (init − 440)`. Freeze weights
and clear memory before each visit. Reserve fit 440 and seed 54000 for
illustrations.

## Measurements

- Compare all five controllers on the seven main bodies, tray and
  crane, with zero and 40 ms added delay. Match physical time as in
  the [timing protocol](timing-protocol.md). Report the seven-body mean
  per condition and the equally weighted average.
- Test **60 ms**, never used in development, on variable, original,
  fast and constant. Use the same nine bodies. In a separate trial
  start the 60 ms delay without warning halfway through. Hold the
  previous command during the added lag. Score the last ten seconds,
  also relative to identical starts without the change.
- On variable and original, repeat the ring, reversal, moving goal,
  feedback benefits and silent motor flips from the preceding study.
  These secondary checks use ordinary motor timing.
- Count all planar crashes, cart falls and quad crashes separately
  for each static timing condition. Record all 20 s including resets.
  Report paired wins and 95% descriptive intervals from 20,000
  resampled blocks of 12 fits, using `default_rng(610)`. Consistency
  means the overall sign and at least 10 of 12 fit signs agree.

## Adoption

Compare only variable to the retrained original. Require consistent
gains **both without delay and with 40 ms delay**, no increase in
any of the three ordinary failure totals and no consistent losses on
any of the nine ordinary bodies, either new seven-body 60 ms score,
ring, ring benefit, reversal, moving goal, moving benefit or either
motor flip window. Report all delayed failures regardless of the
decision. A policy can win on average and still be worse for a given
mechanism. This is a simulator test, with no safety or hardware claim.
