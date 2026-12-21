# Can four possible futures teach us more than one?

**Keep the current two-step target.**
We tested the [rule agreed before scoring](averaged-protocol.md)
at `9359c50` on 16 new development starts per body. We did not
train a new network. The simulator lets us measure consequences
which the controller cannot see when it actually chooses a command.

Fit 460 made a full visit. At eight recorded moments we tested every
first command on copies of the world. The controller replanned from
each copy's measurements every 80 ms. We selected the best first
command over 1.20 seconds, averaging across four different sequences
of possible future commands. The first menu was always identical.

## Did the choice hold up on a fifth sequence?

Each column subtracts an alternative from the **four-sequence**
choice. Positive is better. Live is the command the controller sent.
Short is the best measured 160 ms return from holding a command twice.
One is the best measured 1.20 second return on the original sequence.
Changed counts different first commands compared with One.
After that command, fit 460 or 341 takes over on the same new menus.

| Body | Changed | 460 vs live | vs short | vs one | 341 vs live | vs short | vs one |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | 552/896 | +0.06036 | +0.03382 | +0.00982 | +0.03446 | +0.01256 | +0.00460 |
| Telescoping arm | 83/128 | +0.07110 | +0.03198 | +0.01745 | +0.04758 | +0.01812 | +0.01525 |
| Reaching arm | 82/128 | +0.03749 | +0.00647 | +0.01191 | +0.02010 | -0.00134 | +0.00539 |
| Planar drone | 77/128 | +0.02896 | +0.02736 | -0.00188 | +0.01164 | +0.00313 | -0.00025 |
| Cart and pole | 58/128 | +0.18635 | +0.10219 | +0.02512 | +0.09384 | +0.03250 | -0.00592 |
| Tracker | 79/128 | +0.03500 | +0.00982 | +0.00118 | +0.02260 | +0.00109 | -0.00116 |
| Quadcopter | 82/128 | +0.03755 | +0.03632 | +0.00593 | +0.03864 | +0.02823 | +0.01981 |
| Rover | 91/128 | +0.02608 | +0.02258 | +0.00902 | +0.00682 | +0.00619 | -0.00091 |
| Generated mean | 337/512 | +0.02074 | +0.00619 | +0.01061 | +0.01307 | -0.00331 | +0.00290 |
| Sliding body | 84/128 | +0.02439 | +0.00280 | +0.00619 | +0.00985 | -0.00166 | -0.00724 |
| Spring joints | 92/128 | +0.02025 | +0.00463 | -0.00075 | +0.01576 | +0.00184 | +0.00175 |
| Paired rotors | 74/128 | +0.01045 | -0.00286 | +0.02223 | +0.00204 | -0.03070 | +0.01048 |
| Colliding discs | 87/128 | +0.02789 | +0.02018 | +0.01478 | +0.02464 | +0.01727 | +0.00662 |

## How stable are the differences?

The decision uses the signs of the twelve mean differences above,
six for each group. As a sensitivity check, these 95% intervals
resample 16 starting seeds together across all bodies in a group
and retain all eight snapshots of each visit. They describe only
these two frozen controllers and four training families.

| Group | Replans | Relative to live | Relative to short | Relative to one |
| --- | ---: | ---: | ---: | ---: |
| Seven-body mean | 460 | [+0.04927, +0.07106] | [+0.02307, +0.04488] | [+0.00392, +0.01615] |
| Seven-body mean | 341 | [+0.02330, +0.04645] | [+0.00339, +0.02248] | [-0.00136, +0.01076] |
| Generated mean | 460 | [+0.00855, +0.03452] | [-0.00385, +0.01806] | [+0.00100, +0.02217] |
| Generated mean | 341 | [+0.00256, +0.02483] | [-0.01158, +0.00395] | [-0.00517, +0.01100] |

## Falls and crashes

Reward changes compare with live outside any reset countdown.
Event changes count all sampled windows. Negative is fewer events.

| Body | Active states | 460 reward | 341 reward | 460 events | 341 events |
| --- | ---: | ---: | ---: | ---: | ---: |
| Planar drone | 47 | +0.05138 | +0.04220 | -11 | +3 |
| Cart and pole | 60 | +0.28783 | +0.17252 | -17 | -7 |
| Quadcopter | 62 | +0.05604 | +0.05374 | -8 | -6 |

Four sequences beat all three alternatives on the seven-body
mean with either model replanning. On the generated families,
the advantage over short switched from +0.00619 with 460 to
−0.00331 with 341. Both intervals include zero. That misses one
of twelve checks. Keep the [two-step forecast](two-step.md) and
[test changing its examples](experience-protocol.md) first.

These outcomes are from simulator copies with immediate motors and
the original goals. No simulated outcome entered a live choice.

[First study](replanning.md) · [Raw measurements](./data/averaged.json) ·
[Simulator](../../lab/continual/replanning_audit.py) ·
[Analysis](../../lab/continual/replanning_results.py) · [Reproduce](reproduce.md)
