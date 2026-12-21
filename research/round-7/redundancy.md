# Can a copy of a sensor change the command?

**Four identical copies changed 317 of 1310 decisions outside ties.**
This meets the [predeclared threshold](redundancy-protocol.md) for a training test.
All 336 original visits reproduced the measured rewards and failures exactly.
No physical state, command, objective or noise source changed. These are
decisions from the original controller's history. The copies never
controlled the next state.

## Did the number of copies matter?

Each row repeats the entire sensor vector throughout each of 1,344 histories.
Original and copied scores come from the same two-step menu. A change
outside ties requires both top-two gaps to exceed 0.00000001. Regret is
the mean reward lost against the best measured action on that menu.
Lower regret is better. The last two columns count strictly better and
worse measured outcomes, including ties in the model's forecasts.

| Copies | Changed | Outside ties | Original regret | Copied regret | Random regret | Better | Worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 219/1344 | 216/1333 | 0.021877 | 0.021557 | 0.036156 | 124 | 68 |
| 4 | 322/1344 | 317/1310 | 0.021877 | 0.021336 | 0.036156 | 179 | 105 |

## Is the reward prior responsible?

Reversing the wire order changed 0 commands. The largest
change in a predicted reading was 8.9e-16 and
the largest score deviation was 2.5e-12.
Repeating the evidence changes one part of the mathematical model.
The [initial reward prediction](channel-density.md) sums features
and divides by the square root of the sensor count. With k copies
that term grows by √k. The temporary adjustment then sees a different
initial prediction and must itself be fitted again.

On the original inputs, multiply just the prior output vector by √k.
The reproduction column checks agreement with copied evidence.
On the copied inputs, divide the same vector by √k and compare with
the original controller. Each number is the largest absolute difference
over all menus and both predicted endpoints.

| Copies | Sensor forecast | Score | Reproduction error | Restoration error |
| --- | ---: | ---: | ---: | ---: |
| 2 | 8.88e-16 | 1.52 | 2.9e-12 | 2.51e-12 |
| 4 | 8.88e-16 | 1.89 | 5.4e-12 | 4.68e-12 |

## Four copies by body

| Setting | Changed | Outside ties | Original regret | Copied regret | Random regret | Better | Worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | 36/192 | 36/192 | 0.017099 | 0.015828 | 0.030313 | 24 | 12 |
| Reaching arm | 89/192 | 89/192 | 0.058244 | 0.063825 | 0.098528 | 44 | 45 |
| Planar drone | 40/192 | 38/189 | 0.009544 | 0.009591 | 0.008591 | 11 | 12 |
| Cart and pole | 54/192 | 51/189 | 0.015093 | 0.011788 | 0.018389 | 42 | 8 |
| Tracker | 17/192 | 17/192 | 0.032758 | 0.030215 | 0.063590 | 14 | 3 |
| Quadcopter | 46/192 | 46/164 | 0.002402 | 0.002393 | 0.002091 | 14 | 15 |
| Rover | 40/192 | 40/192 | 0.018001 | 0.015712 | 0.031590 | 30 | 10 |

## Four copies by timing

| Setting | Changed | Outside ties | Original regret | Copied regret | Random regret | Better | Worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 163/672 | 162/657 | 0.027624 | 0.027039 | 0.047675 | 98 | 49 |
| 40 ms delay | 159/672 | 155/653 | 0.016130 | 0.015633 | 0.024637 | 81 | 56 |

## Four copies by history

| Setting | Changed | Outside ties | Original regret | Copied regret | Random regret | Better | Worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 real commands | 106/336 | 104/334 | 0.014624 | 0.014535 | 0.026782 | 70 | 32 |
| 32 real commands | 76/336 | 76/323 | 0.020814 | 0.021600 | 0.039462 | 39 | 26 |
| 128 real commands | 69/336 | 67/325 | 0.024888 | 0.023812 | 0.038693 | 36 | 23 |
| 223 real commands | 71/336 | 70/328 | 0.027183 | 0.025397 | 0.039686 | 34 | 24 |

## Four copies by training seed

| Setting | Changed | Outside ties | Original regret | Copied regret | Random regret | Better | Worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 340 | 56/224 | 56/219 | 0.021546 | 0.019937 | 0.036140 | 32 | 20 |
| Fit 341 | 49/224 | 48/214 | 0.018450 | 0.019145 | 0.033773 | 22 | 16 |
| Fit 342 | 51/224 | 50/223 | 0.022731 | 0.020166 | 0.033702 | 32 | 12 |
| Fit 343 | 53/224 | 52/216 | 0.026171 | 0.024136 | 0.038473 | 31 | 20 |
| Fit 344 | 56/224 | 54/218 | 0.019969 | 0.018240 | 0.035758 | 32 | 16 |
| Fit 345 | 57/224 | 57/220 | 0.022397 | 0.026393 | 0.039089 | 30 | 21 |

## What this tells us

An exact digital copy carries no new evidence. Real sensors can carry
independent information. This test cannot tell us whether the quadcopter
would fly better with fewer sensors or how a changed reward prior would
affect a whole visit. A command that wins over 160 ms can still lose
over 20 seconds.

These six Adaptive 8/16 files use the same [development starts](memory.md)
as earlier. Each row of `cells` corresponds to one time in `checks`.
It contains the `control` fields followed by one array in `fields` order
for each requested copy count. Choice numbers index the same menu.

[Saved decisions](data/redundancy.json) · [Code](../../lab/continual/attention/redundancy.py) · [Reproduction](reproduce.md)
