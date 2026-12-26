# Which reversal histories help after a motor changes sign?

[History swap](history-switch.md) · [Training comparison](practice.md)

The reversal-trained controller used recent history to stay airborne. On flights without a motor queue, it also gained substantial stable time. With a 40 ms queue, the stability gain was small even when the controller avoided contact more often. A separate test on an undisturbed body showed that the identity of the reversed wire mattered.

## On the body that actually changed

Use the same 112 generated launches as the history swap, with 16 per seed from 6017000 through 6017006. Both plain checkpoints saw the same bodies, noise and sampled wires. Three seconds after launch, a single hidden motor sign changed on newly issued commands. The controller continued to remember its original commands. Each model also flew an unchanged twin.

After 240 or 480 ms, keep the disturbed body and its reversal. Compare its own recurrent state with the unchanged twin's state immediately before processing the next packet. Both branches start with the same observations, differences, feedback, previous command, noise and pending motor signal. After that, each flies closed loop for one second. The gain counts additional stable 20 ms ticks before first contact, converted to milliseconds. A flight survives if it avoids contact throughout that second.

| Time | Queue | Eligible / launched | Reverse-trained gain, ms [95% interval] | Steady-trained gain, ms | Paired gap, ms [95% interval] | Reverse-trained survivors, own / steady memory |
|---|---|---:|---:|---:|---:|---:|
| 240 ms | Both | 104 / 112 | 61.2 [29.8, 96.7] | −2.9 | 64.0 [33.3, 99.8] | 95 / 79 |
| 240 ms | 0 ms | 57 / 60 | 111.9 [56.5, 177.9] | −1.8 | 113.7 [58.6, 178.2] | 51 / 41 |
| 240 ms | 40 ms | 47 / 52 | −0.4 [−3.0, 2.1] | −4.3 | 3.8 [−0.4, 8.1] | 44 / 38 |
| 480 ms | Both | 103 / 112 | 84.5 [46.6, 127.4] | 0.0 | 84.5 [46.6, 127.4] | 84 / 63 |
| 480 ms | 0 ms | 56 / 60 | 151.4 [86.8, 225.4] | 0.0 | 151.4 [86.8, 225.4] | 48 / 39 |
| 480 ms | 40 ms | 47 / 52 | 4.7 [0.0, 13.2] | 0.0 | 4.7 [0.0, 13.2] | 36 / 24 |

The reversal-trained fit gained stable time on 24 launches, tied on 76 and lost on 4 at 240 ms. At 480 ms the counts were 20, 83 and 0. Among the 47 delayed pairs at 480 ms, only two gained stable time. On survival, 13 gained and one lost, a net increase of 25.5 percentage points [12.8, 40.4]. This additional survival analysis is exploratory. Staying airborne can still mean being far from the goal.

Both twins of both models had to be contact-free through the intervention. At the event 104 of 112 were eligible. At one second just 67 remained, 38 without delay and 29 with delay. For a second view, give each ineligible start zero gain and divide by all 112 launches. The reversal-trained gains then average 56.8 and 77.7 ms at 240 and 480 ms. This convention describes the yield over all starts. It does not estimate what the excluded bodies would have done.

## On an unchanged body with a different wire as control

Draw A and B as the first two distinct wires in the same seeded permutation. Separately reverse A alone and B alone at the event. Give the steady recipient each history and reverse one wire for its future. For each launch, average the two matching scores and subtract either the average of the two crossed scores or the average using steady history for both futures. Also require both models' B flights to be contact-free through the mark.

| Time | Queue | Eligible | Reverse-trained vs wrong, ms | Reverse-trained vs steady, ms | Steady-trained vs wrong, ms | Steady-trained vs steady, ms |
|---|---|---:|---:|---:|---:|---:|
| 240 ms | Both | 104 | 145.0 | 101.9 | 27.1 | 15.0 |
| 240 ms | 0 ms | 57 | 231.9 | 171.6 | 41.8 | 27.4 |
| 240 ms | 40 ms | 47 | 39.6 | 17.4 | 9.4 | 0.0 |
| 480 ms | Both | 102 | 194.5 | 84.8 | 36.2 | −13.3 |
| 480 ms | 0 ms | 55 | 292.0 | 156.7 | 56.4 | 1.1 |
| 480 ms | 40 ms | 47 | 80.4 | 0.6 | 12.6 | −30.2 |

The paired gap between models in the wrong-wire comparison was 117.9 ms [78.6, 159.5] at 240 ms and 158.3 ms [115.1, 202.6] at 480 ms. In delayed flights at 480 ms the matching donor beat the wrong donor by 80.4 ms [38.9, 121.5], yet its gain against steady memory was only 0.6 ms [−37.4, 36.2]. A wrong donor can hurt even when the right donor adds little.

## Why a positive match score can mislead

The original analysis averages the advantage of matching memory to future wiring across both recipients and both future signs. Damaging steady flight also raises that score. At 480 ms this term alone contributed 130.5 ms of the reversal-trained fit's 185.2 ms. Replacing the reversed donor with pre-event memory gave a match score of 5.9 ms [−5.1, 17.6] and a direct changed-body gain of 0.2 ms [−11.8, 15.7].

If positive matching is treated as evidence of extra stable time on the changed body, it gives false positives. At 240 ms, 44 of 64 positive scores for the reversal-trained fit and 40 of 43 for the steady-trained fit had zero or negative direct gain. At 480 ms those counts were 66 of 86 and 80 of 80. The steady-trained fit averaged +100.0 ms on matching while all 103 direct effects were exactly zero.

For the reversal-trained fit, the natural first-command difference on A minus the average on the other wires was +0.002 at 240 ms and +0.573 at 480 ms after correcting for initial polarity. At 240 ms changing the packet with steady memory contributed −0.219, while changing memory on that packet contributed +0.221. A small net command shift can hide two opposing effects.

These are reused public flights with one fit per training condition. Pointwise 95% percentile intervals resample paired launches 4,000 times with NumPy seed 6017099. They omit retraining variability and multiple-comparison correction. Whole-state swaps can create unfamiliar combinations of pose and memory. The results leave open whether the model explicitly identifies the wiring and how quickly it recovers.

## Reproduction

From the repository root, the first command reports both archives offline with NumPy. The next two replay the original memory swaps and then all 12 additional cells on CPU. The final command creates a separate supplement using the public checkpoints. Pass `--history PATH` to select a different history archive.

```sh
python -m lab.continual.loop.wire_specificity
python -m lab.continual.loop.history_switch --replay
python -m lab.continual.loop.wire_specificity --replay
python -m lab.continual.loop.wire_specificity --measure --out /tmp/wire-specificity.npz
```

The supplement binds to the original arrays by SHA-256. It stores the second wire, its pre-intervention ticks, donor and branch fingerprints, first issued and sent commands, and all additional outcome ticks. Validation checks the shared histories, wire assignment, frozen and current donors, unchanged recipient, queue boundaries and relaunch timing. CPU replay checks every recorded outcome. The report includes both checkpoints and their paired difference, with conditional means and per-launch yields for each delay group.
