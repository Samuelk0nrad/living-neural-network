# Which motors change which sensor readings?

**The frozen controller learns some directions quickly, but its estimates of strength are poor.** On the two-joint arm, after 64 of its own actions, it predicted the direction of local motor effects with 88.4% accuracy weighted by effect size. It ranked the stronger motor correctly 66.7% of the time weighted by the strength gap. Its predicted effects had 21.2% of the true RMS magnitude. An offline linear fit to the same history reduced squared error by 89.1% against a zero-effect estimate. The network reduced it by 19.5%.

This exploratory probe uses the existing [sensor forecast](../../lab/continual/loop/policy.py) of the shared network. The [reward comparison](effect-design.md), [motor interaction study](interaction-design.md) and [opposite wiring experiment](wiring-design.md) asked about reward or choice. Here the target is the **change in each anonymous reading caused by changing a command**, before a later decision can intervene. No forecast, baseline or simulator copy selects a real action.

## How quickly does evidence about a hidden change help?

We used three Long Changing checkpoints, training seeds 1240–1242, on starts 2202000–2202063. All were frozen. Each row uses the same 64 final physical states for every history length and fit. The arm and polar arm have two motors. Arm 3 adds a third anonymous input to the existing two-joint arm. After a random signed permutation, the two actuator inputs are (a + c)/2 and (b − c)/2. This tests redundancy and coupling and keeps both commands in bounds. The mechanism still has two joints.

We generated 64 independent uniform motor vectors followed by two zero commands, each held for 40 ms. The two zeros give every reader identical recent commands. Each reader gets the usual anonymous readings, scalar feedback, elapsed time, motor noise and price. All predictions use the same final sensor and noise samples. We ran two comparisons.

- **Fresh** starts a new recurrent state with only the final *n* random commands and both zero commands. At zero it still sees the two coast transitions and their readings.
- **Rewired** retains the entire history. Before the final *n* random commands, we changed the recorded motor order using a cyclic shift and independent random polarities. The corresponding inverse wiring reproduces every physical input exactly. At the change the motors silently take their current meanings. Only earlier issued commands differ between these histories. Zero gives 64 old commands and no informative new commands. At 64 the two experiments coincide.

The table reports weighted sign accuracy for one motor at a time. Eight informative commands plus both coasts occupy 400 ms. The last column compares eight with zero on the rewired histories, in percentage points.

| Body | Fresh 0 | Fresh 8 | Rewired 0 | Rewired 2 | Rewired 8 | Rewired 16 | Rewired 32 | Both 64 | Gain at 8 [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm | .501 | .703 | .485 | .555 | .652 | .691 | .712 | .763 | +16.7 [13.5, 19.9] |
| Polar | .517 | .710 | .461 | .514 | .643 | .693 | .755 | .787 | +18.2 [14.6, 22.0] |
| Arm 3 | .510 | .610 | .519 | .559 | .611 | .629 | .659 | .693 | +9.2 [6.2, 12.2] |
| Tracker | .498 | .681 | .521 | .578 | .649 | .714 | .756 | .786 | +12.8 [9.0, 16.8] |
| Rover | .499 | .591 | .497 | .518 | .536 | .560 | .566 | .603 | +3.8 [1.4, 6.3] |
| Tanks | .487 | .615 | .537 | .557 | .582 | .573 | .583 | .615 | +4.6 [0.5, 8.6] |

We averaged the metrics over fits. The intervals resample complete starts 10,000 times in pairs with seed 2202064, keeping all three fits together. They describe start variation for these files only. At eight pulses one tanks fit lost 0.18 points. At 64, sign accuracy exceeded the fully old history in all 18 body and fit combinations. The trials share starts and histories. The intervals are descriptive without adjustment for multiple comparisons.

The time course measures how much recent evidence helps at a **fixed endpoint**. Each column changes when the wiring switched. It does not time the recovery of an autonomous driver on a single trajectory.

## How much of the physical effect is recovered?

Every query starts from an independent copy of the exact final world. The network first commits all proposed sensor displacements. We subtract the reference forecast and compare it with the difference of the two resulting sensor packets 40 ms later, with no added motor delay. This cancels movement shared by both branches. The wide reference is zero. Each motor is tested alone at ±0.7 and then in every simultaneous sign combination. There are nine commands including the reference for two motors and fifteen for three.

- **Sign** weights agreement by the absolute measured effect. **Rank** asks which motor has the larger absolute positive-minus-negative response on each sensor. Every pair of motors counts in proportion to its measured strength gap. Exact forecast ties score half and physical ties have zero weight.
- **Cosine** compares the flattened forecast and true effect vectors across starts, commands and sensors within each fit. **Scale** is their RMS ratio. **Skill** is one minus squared prediction error divided by squared true effect. A perfect estimate scores 1. Predicting zero scores 0. A negative value means more squared error than predicting zero.
- **Linear** fits each sensor's next increment to all issued motors and its own previous increment, using only that start's observed history. Inputs and targets are centered, the previous increment is standardized and its first value is zero before centering. The ridge penalty is 0.1. Only motor coefficients enter the predicted difference. This offline control measures available information. It never changes the network or receives post-query data.

### Same random history, 64 informative commands

Except for the joint column, scores refer to one motor changing at a time. Linear 8 uses the last eight informative commands and both coasts. Linear 64 uses the whole history.

| Body | Sign | Rank | Cosine | Scale | Skill | Joint skill | Linear 8 | Linear 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm | .763 | .560 | .343 | .170 | .100 | .098 | .955 | .994 |
| Polar | .787 | .581 | .441 | .435 | .200 | .192 | .533 | .746 |
| Arm 3 | .693 | .510 | .259 | .176 | .066 | .063 | .910 | .990 |
| Tracker | .786 | .552 | .426 | .350 | .184 | .181 | .993 | .999 |
| Rover | .603 | .481 | .242 | 4.938 | −22.144 | −23.983 | .654 | .821 |
| Tanks | .615 | .517 | .202 | 8.421 | −68.549 | −70.551 | .470 | .979 |

The strongest motor can obscure a second influence on the same sensor. Restricting the positive-minus-negative sign test to motors strictly weaker than the strongest, weighted accuracy was .664 on Arm, .703 on Polar and .644 on Arm 3. Tracker had no nonzero secondary effects. Different training fits mattered. On Arm single-motor skill was .199, .066 and .033 respectively.

Linear estimates also fail when the old wiring dominates the fit. With eight new pulses and 56 old ones, using the full rewired history gave −.599 skill on Arm and −.596 on Polar. The shorter fit above has the benefit of a window matching the change. Neither the network nor the offline fit receives a change signal.

### The controller's own history

As a follow-up, each checkpoint drove each body for 64 commands at the full reading rate, without forced coasts. We queried both the wide changes and **local** changes of ±0.1 around the next actual proposal, clipped to the motor limits. Private replay of all received packets and issued commands had to reproduce every forecast exactly. Each linear baseline uses the same 64 commands as its network. Here the fits can finish in different poses.

| Body | Local sign | Local rank | Local cosine | Local scale | Local skill | Local joint skill | Linear local skill | Wide skill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm | .884 | .667 | .539 | .212 | .195 | .195 | .891 | .195 |
| Polar | .809 | .631 | .532 | .419 | .281 | .282 | .532 | .273 |
| Arm 3 | .693 | .562 | .324 | .200 | .093 | .094 | .790 | .100 |
| Tracker | .862 | .644 | .538 | .307 | .241 | .241 | .979 | .230 |
| Rover | .629 | .629 | .230 | 4.507 | −18.335 | −18.367 | −.190 | −17.117 |
| Tanks | .761 | .512 | .432 | 6.418 | −37.777 | −37.693 | .787 | −38.920 |

A single multiplier cannot close most of this gap. Even fitting the best multiplier on the test outcomes separately for each body and checkpoint would yield local skill equal to each fit's squared cosine. Averaging those upper bounds gives .303 on Arm, .294 on Polar and .109 on Arm 3. Rover is difficult for the linear baseline too. The large negative scores on Rover and Tanks reflect very small true effects. Under random wide single-motor interventions their RMS sizes were .00219 and .00107 sensor units, compared with .08947 on Arm.

**Joint effects.** We also subtracted the sum of corresponding single-motor effects from each joint effect. After random histories, the norm of this physical residual was at most 0.21% of the joint effect norm on these bodies. After autonomous driving on Arm 3 it reached 10.0–15.5% for wide queries and 3.2–3.8% locally, depending on fit. These checkpoints use a single private pass whose sensory readout averages separate motor columns. The predicted residual was below 0.0004% of the true joint norm throughout the autonomous test. Additive effects can involve many sensors even when this interaction is zero.

## Limits and replay

The findings concern a particular 40 ms readout on public simulations, fresh random wiring and one constructed mapping. The experiments do not establish which information the motor policy uses, whether the same forecasts would help steering, or how the model handles a delayed effect. They give a concrete target for a future shared-learning comparison. Measure how well training improves signed, scaled differences on the same histories, then assess control independently.

The [per-start records](probes/influence/) include both history conditions. Run the [probe](../../lab/continual/loop/influence_probe.py) from the repository root. Each output directory contains per-start arrays, model digests and a JSON summary. The random-history arrays include all seven history lengths, including four pulses. A second run reproduced all six random-history archives array for array. The [tests](../../lab/tests/test_loop_influence_probe.py) independently replay physical steps, wiring, the ordinary packet clock, branch isolation and scoring.

```sh
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
out=$(mktemp -d)
.venv/bin/python -W error -m lab.continual.loop.influence_probe --out "$out/replay"
for fit in 1240 1241 1242; do
    .venv/bin/python -W error -m lab.continual.loop.influence_probe \
        --acting --fits "$fit" --out "$out/acting-$fit"
done
.venv/bin/python -W error -m unittest lab.tests.test_loop_influence_probe
```
