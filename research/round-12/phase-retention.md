# Does motor-effect prediction survive goal training?

**Two of six runs account for most of the drop in direction accuracy. Errors in the size of the predicted movement are more widespread.** We asked the model how a motor pulse would change each sensor reading. With 40 ms between readings, the two weakest goal checkpoints fell from 93.34% to 45.36% correct on average. The other four went from 94.47% to 93.64%. On the tracker those four still scored 97.74% for direction after goal training, yet predicted 2.71 times the actual magnitude. Direction scores give more weight to larger effects.

## Why might this happen?

Imagine the controller learns that pulsing one motor makes a reading increase. During physics practice it must also predict **how much** the reading will increase. During goal practice it can earn reward by steering toward a target and correcting after the next reading. The goal loss gives it no direct penalty for a wrong answer to the separate question “What would this motor pulse do?”

The [Longer schedule](capacity-design.md) uses the same recurrent weights for remembering past commands, choosing actions and privately forecasting consequences. During 8,192 [physics updates](../../lab/continual/loop/learning.py), random commands supply examples for predicting motion and feedback. During the next 24,576 updates, the model chooses its own actions and trains on reward alone. Changing shared weights to improve a decision can change the signals that reach the motion output, even when the output weights keep their direction.

We tested one simple explanation by **restoring the pretrained motion output**. In each fit the goal checkpoint's motion row was approximately 0.82759 times its physics row, with a relative residual below 0.000011. A positive multiplier preserves signs, and the bias cancels when we subtract the zero-command forecast. Replacing just that row and bias with the originals changed sign accuracy by at most 0.00115 percentage points in any body and fit at 80 ms, and by zero at 40 ms. The [restored forecasts](probes/phase-retention/restored.csv) implicate changes upstream of this row. This test cannot separate changes in stored history from changes in how a query uses it, or tell us how much information another decoder could recover.

[Online practice](../../lab/continual/loop/online.py) adds 12,288 updates. It brings back prediction and comparison losses with weight 0.065 every fourth pair of packets. For that local loss the preceding recurrent state is detached, so the prediction error cannot train earlier steps through that state. The reward objective, training worlds and timing also change. The comparison cannot identify which change explains the results.

## What happened in each run?

Each cell gives the weighted percentage of correct single-motor signs in the order **physics / goals / online**. All three checkpoints saw identical histories within a column. Each training seed denotes a separate fit.

| Fit | 80 ms history and target | 40 ms history and target |
| --- | ---: | ---: |
| 1240 | 96.92 / 90.13 / 75.83 | 93.51 / 95.10 / 79.19 |
| 1241 | 97.01 / 91.36 / 76.33 | 93.86 / 94.37 / 81.17 |
| 1242 | 97.21 / 42.07 / 59.61 | 91.48 / 42.69 / 61.48 |
| 1243 | 96.95 / 92.55 / 77.70 | 96.37 / 95.29 / 77.67 |
| 1244 | 97.27 / 52.02 / 64.37 | 95.20 / 48.03 / 62.05 |
| 1245 | 97.08 / 87.23 / 77.28 | 94.16 / 89.78 / 84.98 |
| **All six** | **97.07 / 75.89 / 71.85** | **94.09 / 77.54 / 74.42** |

At 80 ms, the two weak fits fell from 97.24% to 47.04% during goal practice. The other four went from 96.99% to 90.32%. We identified these groups after seeing the results and kept every fit in the primary mean. At both cadences, online practice improved direction accuracy for 1242 and 1244 and reduced it for the other four. All six ended below their physics scores. Restoring the physics row in the online models raised mean accuracy to 72.55% at 80 ms and 76.26% at 40 ms, while lowering mean cosine and skill.

The online minus physics difference was −25.22 percentage points at 80 ms (95% interval −26.76 to −23.69) and −19.67 at 40 ms (−21.17 to −18.17). The [intervals](probes/phase-retention/intervals.csv) resample all 64 start numbers together across fits, bodies and conditions, using 10,000 bootstrap draws with seed 2214064. They describe start variation for these fixed models. Six training runs give little information about how often either pattern will recur.

## Which parts of the prediction survive?

We recorded 32 independent random two-motor commands followed by two zero commands on the arm, rover, tracker and polar arm, using starts 2214000–2214063 on each. **Switched** swaps the two recorded motor wires and randomizes their polarities per start. Observations, feedback and private noise stay fixed. **Last eight** keeps the final eight pulses correctly labelled after 24 switched pulses. **Coasts** initializes a fresh reader for the two zero commands. The final query always uses the current wiring.

| Cadence | Stage | Correct history | Switched | Last eight | Coasts | Cosine on correct history |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 80 ms | Physics | 97.07% | 48.49% | 89.97% | 49.29% | 0.940 |
| 80 ms | Goals | 75.89% | 49.83% | 69.19% | 49.81% | 0.324 |
| 80 ms | Online | 71.85% | 48.77% | 63.79% | 50.15% | 0.346 |
| 40 ms | Physics | 94.09% | 47.96% | 88.28% | 49.67% | 0.877 |
| 40 ms | Goals | 77.54% | 48.57% | 71.28% | 49.93% | 0.361 |
| 40 ms | Online | 74.42% | 48.11% | 62.87% | 49.92% | 0.384 |

The correct motor record helps at every stage. At 40 ms, restoring just eight pulses adds 40.32, 22.71 and 14.76 percentage points over the switched condition. The remaining signal can coexist with poor magnitude estimates.

**Skill** measures the fractional reduction in squared error relative to predicting zero effect. Negative skill means that always predicting zero would have been more accurate. At 80 ms the physics checkpoints beat zero on all four bodies, with mean skill from 0.720 to 0.985. After goal practice the mean was negative on every body, even when averaging just the four stronger fits. The table shows averages over all six fits at 40 ms. Scale is the predicted norm divided by the measured norm. Small rover effects make relative errors especially large.

| Body | Skill, physics / goals / online | Online scale |
| --- | ---: | ---: |
| Arm | 0.989 / −0.556 / 0.111 | 0.181 |
| Rover | −1.769 / −1268.609 / −15.578 | 4.190 |
| Tracker | 0.940 / −3.885 / 0.209 | 0.375 |
| Polar | 0.803 / −6.965 / 0.222 | 0.487 |

## Measurement and replay

The [probe](../../lab/continual/loop/phase_retention.py) commits all forecasts before branching the simulator from each endpoint. Each effect is the sensor difference between holding a test command and holding zero. We use the [motor influence metrics](influence-probe.md) for the four single-motor commands at ±0.7. A predicted tie earns half credit. Absolute measured effects weight signs within each body and fit, then bodies and fits count equally. Cosine compares the flattened forecast and measured vectors. The [body and fit rows](probes/phase-retention/by_fit.csv) and [means](probes/phase-retention/summary.csv) also report joint-command signs and the ranking of motor strengths.

The 80 ms history uses four ticks per command, elapsed 1, price zero and independent noise per packet. The 40 ms history uses two ticks, elapsed 0.5 after the first packet, price 0.25 and shared noise per pair. Physics supervision targeted 80 ms and online supervision targeted 40 ms. Private queries use elapsed zero. Scoring the same forecasts against both fork lengths changed each correct-history mean sign by less than 0.2 percentage points, though scale changed substantially. Changing the history cadence also changes the physical trajectory, duration, price and noise schedule.

This exploratory replay measures one private forecast under imposed commands on four public simulations. It does not evaluate closed-loop reward, prove loss of all physical knowledge or test a remedy. No weights are fitted during evaluation.

From the repository root in the [NumPy environment](reproduce.md), run

```sh
export CUDA_VISIBLE_DEVICES= PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B -m unittest lab.tests.test_loop_phase_retention
.venv/bin/python -B -m lab.continual.loop.phase_retention
```

By default the replay verifies the [18 checkpoint hashes](probes/phase-retention/checkpoints.csv), shared training histories and online parent hashes, then checks every archived CSV field in memory. The files are [Longer checkpoints](capacity/models/) named `longer-<fit>-<stage>.npz`. The [tests](../../lab/tests/test_loop_phase_retention.py) check physical forks, history changes, the restored row, weighting, resampling and source identity. The replay uses exact labels and digests, with relative tolerance 10⁻⁶ and absolute tolerance 10⁻⁷ for floating-point values. To write a separate copy, append `--out lab/.cache/r12/phase-retention-replay` to the last command and use a new directory. No training cache or GPU is required.
