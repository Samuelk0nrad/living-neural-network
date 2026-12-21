# Can we improve predicted movement?

Selected **small16** by the [rule](motion-protocol.md) committed at `c1762d2`.
All scores are changes against the same 80 ms controller in that group.
The ordinary and delayed means each cover seven bodies with equal weight.
Fits count positive changes averaged over the two timings. Rover reports
the ordinary change. Failure counts are changes in planar crashes, cart
falls and quad crashes. A positive failure change is worse.

## Motor physics on three development fits

We started with the four usual generated families. In separate variants
we varied motor directions independently, weakened a random axis by
70–100%, rotated the directions with position, increased drag or cut
the available force to 15–65%. The mixed generator draws uniformly
between these and unchanged physics. All share the same initial conditions,
command draws, length, goal procedure, delays and paired loss. The actual
trajectories change, so the achieved goals and goal-relative histories
can differ too. Only the loss variants below keep all training rows fixed.
[Motor trials](./data/motor-geometry.json)

| Setting | Ordinary | 40 ms | Paired fits | Rover | Failures | Delayed failures |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| base | +0.0000 | +0.0000 | 0/3 | +0.0000 | +0 / +0 / +0 | +0 / +0 / +0 |
| independent | -0.0087 | -0.0639 | 0/3 | -0.2091 | -7 / -25 / -1 | -8 / +0 / -4 |
| compressed | -0.0154 | -0.0668 | 0/3 | -0.2651 | +0 / -23 / -6 | -7 / -1 / -6 |
| turning | -0.0258 | -0.0639 | 1/3 | -0.2560 | +1 / -21 / +2 | -4 / +8 / +1 |
| drag | -0.0354 | -0.1788 | 0/3 | -0.1139 | +1 / -13 / +2 | +2 / +11 / -3 |
| weak | -0.0070 | -0.0788 | 0/3 | -0.0488 | +6 / -22 / +0 | +1 / +0 / -7 |
| mixed | -0.0067 | -0.0497 | 0/3 | -0.0801 | +1 / -18 / +1 | -5 / -3 / -5 |

## Extra loss on three development fits

Keep the original physics. Try the three ways to weight differences in
movement. The number in each setting is the coefficient. All models
use 8,192 parameter updates and the same two-step planner. Quiet and
small also change the average strength of the training signal. Equal
coefficients therefore cannot isolate the effect of weighting alone.
[Development trials](./data/motion-development.json)

| Setting | Ordinary | 40 ms | Paired fits | Rover | Failures | Delayed failures |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| base | +0.0000 | +0.0000 | 0/3 | +0.0000 | +0 / +0 / +0 | +0 / +0 / +0 |
| fixed1 | +0.0069 | +0.0205 | 3/3 | -0.1157 | -1 / -23 / -1 | -7 / +2 / -3 |
| fixed4 | +0.0300 | +0.0203 | 3/3 | -0.0412 | +2 / -22 / +0 | +0 / +1 / -2 |
| fixed16 | +0.0236 | +0.0532 | 3/3 | -0.0830 | -2 / -31 / +3 | -5 / -4 / -3 |
| fixed64 | +0.0081 | +0.0182 | 3/3 | -0.0633 | +1 / -12 / +2 | -4 / +5 / +0 |
| fixed256 | -0.0607 | -0.0160 | 0/3 | -0.3778 | +0 / -14 / +0 | -1 / +1 / -1 |
| quiet1 | +0.0190 | +0.0571 | 3/3 | -0.0503 | -4 / -19 / -1 | -4 / -16 / -2 |
| quiet4 | +0.0106 | +0.0464 | 3/3 | -0.0984 | -2 / -18 / +0 | -2 / -6 / -1 |
| quiet16 | -0.0015 | +0.0543 | 3/3 | -0.1113 | +1 / -17 / +0 | -1 / +2 / -5 |
| small1 | +0.0318 | +0.0395 | 3/3 | +0.0555 | -1 / -25 / -2 | -2 / +5 / +1 |
| small4 | +0.0409 | +0.0619 | 3/3 | +0.0194 | +3 / -23 / -6 | +3 / -2 / -2 |
| small16 | +0.0248 | +0.0511 | 3/3 | +0.0199 | +0 / -12 / -2 | -2 / +0 / +0 |

## Extra loss on six selection fits

Repeat the full grid on the six selection fits. A loss needs both a
negative mean and five or more negative fit differences to count.
These visits informed selection and cannot confirm the method.
[Selection trials](./data/motion-selection.json)

| Setting | Ordinary | 40 ms | Paired fits | Rover | Failures | Delayed failures | Consistent losses |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| base | +0.0000 | +0.0000 | 0/6 | +0.0000 | +0 / +0 / +0 | +0 / +0 / +0 | none |
| fixed1 | +0.0059 | -0.0062 | 4/6 | -0.0058 | +0 / +9 / +0 | +3 / +17 / -6 | arm, cartpole |
| fixed4 | -0.0057 | +0.0112 | 3/6 | +0.0259 | +1 / +16 / +3 | +7 / +22 / -2 | moving_benefit |
| fixed16 | -0.0072 | +0.0316 | 3/6 | +0.0014 | +2 / +21 / +6 | +5 / +17 / -1 | arm, quad, moving, moving_benefit |
| fixed64 | -0.0474 | +0.0236 | 3/6 | -0.1296 | +1 / +15 / +8 | +6 / +11 / +0 | arm, ring, moving |
| fixed256 | -0.0457 | +0.0203 | 2/6 | -0.0289 | -2 / +29 / +3 | +4 / +17 / -3 | arm, cartpole, tracker, feedback |
| quiet1 | +0.0023 | +0.0147 | 3/6 | -0.0180 | +2 / -2 / +0 | +3 / +12 / -3 | ring, moving |
| quiet4 | +0.0020 | +0.0514 | 5/6 | +0.0449 | -4 / +3 / +3 | +0 / +14 / +0 | arm, ring, reversal, moving_benefit |
| quiet16 | +0.0047 | +0.0230 | 4/6 | +0.0602 | +7 / +7 / +3 | +4 / +20 / -3 | ring, feedback |
| small1 | -0.0101 | +0.0385 | 5/6 | +0.0323 | +5 / +8 / +0 | -1 / +14 / -2 | arm, ring |
| small4 | -0.0073 | +0.0637 | 5/6 | +0.0136 | +6 / +23 / +6 | +6 / +12 / +0 | cartpole |
| small16 | +0.0043 | +0.0541 | 5/6 | +0.0676 | +5 / +4 / +4 | +11 / +13 / -3 | arm |

## Goals on the selection fits

Here the scores are absolute. Benefit subtracts performance with the
original center feedback. Reversal and moving goals use the final ten seconds.

| Setting | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | +0.8168 | +0.3700 | +0.6926 | +0.2629 | +0.4146 | +0.1633 |
| fixed1 | +0.7991 | +0.3575 | +0.6717 | +0.2575 | +0.3797 | +0.1091 |
| fixed4 | +0.8269 | +0.3521 | +0.6880 | +0.2744 | +0.4156 | +0.1507 |
| fixed16 | +0.8111 | +0.3634 | +0.6743 | +0.2473 | +0.3725 | +0.1165 |
| fixed64 | +0.7854 | +0.3399 | +0.6291 | +0.2494 | +0.3718 | +0.1400 |
| fixed256 | +0.7588 | +0.3559 | +0.6268 | +0.2334 | +0.3930 | +0.1436 |
| quiet1 | +0.8215 | +0.3547 | +0.6804 | +0.2658 | +0.4037 | +0.1573 |
| quiet4 | +0.8211 | +0.3645 | +0.6888 | +0.2436 | +0.3982 | +0.1385 |
| quiet16 | +0.8083 | +0.3527 | +0.6680 | +0.2500 | +0.4026 | +0.1420 |
| small1 | +0.8294 | +0.3459 | +0.6922 | +0.2717 | +0.3420 | +0.1243 |
| small4 | +0.8340 | +0.3825 | +0.7300 | +0.2568 | +0.3773 | +0.1255 |
| small16 | +0.8236 | +0.3889 | +0.7165 | +0.2810 | +0.4182 | +0.1672 |
