# Does reversal history change how the controller flies?

[Training comparison](practice.md) · [Wrong-wire and delay controls](wire-specificity.md)

The follow-up controls separate help on the disturbed body from harm on the undisturbed body. Read the direct benefit on reversed flights first. A positive match score by itself can be misleading.

The plain event-reverse-a checkpoint used recent history to compensate for a hidden reversal. At 240 ms, give the unchanged body the reversed twin's recurrent state. Over the next second it gained 110 ms of stability if the future motor sign was reversed and lost 122 ms if it stayed unchanged. On the already disturbed body the corresponding effects were +61 and −32 ms. A response based only on the current packet would give zero effects.

## Matched public flights

The two plain students flew the same 112 generated 12-sensor launches, 16 per seed from 6017000 through 6017006. Each model flew a three-second prefix followed by five seconds with either unchanged wiring or one randomly chosen motor reversed. Only new commands changed sign. The controller remembered its issued commands and received no cue. Among launches still airborne at the switch, event-reverse-a achieved a late one-second hold in 29/106 reversed flights and 89/106 unchanged flights. Event-steady-a achieved 0/109 and 96/109 respectively. Late holds start at least one second after the switch and precede the first contact.

After 2, 6, 12 and 25 complete 40 ms packets, take each twin as the recipient in turn. Hold its body, motor queue, readings, feedback, previous command and current noise fixed. Before processing this packet, insert either twin's recurrent state. Cross both histories with both future motor signs. Each branch then runs closed loop for one second on common external draws. Later observations can diverge.

Count stable seconds before contact using the 20 ms thresholds in `change_flight`. The match advantage averages the difference between matching and mismatched history over both recipients and both future signs. Report pointwise 95% percentile intervals from 4,000 paired launch resamples with NumPy seed 6017099. Include a launch only while both twins of both models have remained contact-free through the intervention point.

| Elapsed | Paired launches | Reverse match, ms | Steady match, ms | Paired gap, ms |
|---|---:|---:|---:|---:|
| 80 ms | 104 | 0.2 [−4.2, 4.8] | 0.0 [−2.0, 2.0] | 0.2 [−5.0, 5.5] |
| 240 ms | 104 | 81.4 [57.1, 107.4] | 8.3 [−2.5, 19.2] | 73.1 [48.2, 100.1] |
| 480 ms | 103 | 185.2 [157.6, 214.9] | 100.0 [84.3, 117.0] | 85.1 [55.4, 117.2] |
| 1,000 ms | 67 | 299.6 [257.6, 342.8] | 143.0 [125.1, 160.6] | 156.6 [113.3, 202.5] |

The two future signs must be read separately. At 480 ms the steady-trained model had a positive match score mainly because reversed history damaged unchanged flight. It gained under 1 ms when given the reversed history on the unchanged body with reversed future wiring. The reversal-trained model gained about 96 ms in that condition. Its mean first-command shift was +0.579 on the affected wire and −0.035 across other wires after adjusting for original polarity. Positive points toward reversal compensation at nominal hover.

The intervention establishes useful history dependence on this pair of checkpoints. A general disturbance response can also depend on history. Transplanting a whole state can create unfamiliar combinations of memory and pose. These results leave open whether the controller represents the underlying wiring explicitly. The late comparisons select survivors. The intervals exclude retraining variation and have no correction for multiple comparisons.

## Reproduction

From the repository root, run the first command for an offline NumPy report. The second repeats every CPU branch and compares all stored arrays. The third creates a separate archive with the public weights in `research/round-12/local-study/students`.

```sh
python -m lab.continual.loop.history_switch
python -m lab.continual.loop.history_switch --replay
python -m lab.continual.loop.history_switch --measure --out /tmp/history-switch.npz
```

The archive holds natural and intervention tick codes, first issued and applied commands, sampled wiring and queue flags, checkpoint identities and branch fingerprints. Validation checks recipient and donor identities, unchanged pending signals via the recipient fingerprint, future signs, delayed-response boundaries, relaunch timing and exact reproduction of natural tick codes on matching branches. Full replay also checks off-diagonal outcomes that are physically possible but could differ from the original measurement.
