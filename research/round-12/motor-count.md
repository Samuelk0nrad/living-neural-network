# How much does one motor change a sensor forecast?

**With two motor histories copied out to 16 columns, changing one command had one eighth the effect on the single-pass forecast.** The RMS difference fell from 0.016365 to 0.002046. Changing every copy of that motor restored the full response. The first output of the pulsed motor stayed essentially constant in both cases.

This exploratory test measures sensitivity to an input. It has no physical target, reward comparison or closed-loop trajectory. It cannot establish that the smaller forecast is wrong or that the architecture needs to change.

## What changed between the two branches?

Each of nine Long Run and nine Paired checkpoints saw the same 32 synthetic histories with four sensors, drawn with seed 6006. We warmed the frozen [controller](../../lab/continual/loop/policy.py) for 12 packets at 40 ms per packet, including the first. Each pair of packets shared a motor noise draw. Commands came from an external sequence throughout. Long Run uses one private forecast pass and Paired uses two joint passes. Both use training seeds 1240–1248, but their training differs, so the comparison cannot isolate query depth.

From the warmed state, we set motor 0 to +0.5 in one branch and −0.5 in the other. We recorded the private sensor forecast for each command. Separately, we issued that command and recorded the motor proposals after the next two packets. Both branches received identical sensor readings, scalar feedback, noise and subsequent commands. In particular, the first proposal could not change the command entering the second update.

- **Repeated** tiles the two warmed columns and their command and noise sequences in pairs. Only the first copy of motor 0 receives the pulse. This keeps the pre-pulse motor mean fixed.
- **Coherent** uses the same copies but pulses every copy of motor 0. Half of the columns change at every size.
- **Independent** warms the controller again using the first *M* motor sequences from a common draw of 16. The original columns keep their input sequences, but the additional columns can change the motor mean during warmup and hence the original hidden states. The three panels coincide at two motors.

## Measurements

Each entry averages nine fit-level root mean square (RMS) differences between branches. We take the RMS over histories and, for the forecast, also over sensors. Own is motor 0 and peer is motor 1. The first proposal of every unpulsed motor was identical in the two branches. The [full table](probes/motor-count/summary.csv) also includes independent histories with one and three motors.

| Family | Panel | Motors | Forecast | Own first | Own second | Peer second |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Long Run | Repeated | 2 | 0.016365 | 0.20144 | 0.30240 | 0.07602 |
| Long Run | Repeated | 4 | 0.008182 | 0.20144 | 0.30861 | 0.03613 |
| Long Run | Repeated | 8 | 0.004091 | 0.20144 | 0.31195 | 0.01786 |
| Long Run | Repeated | 16 | 0.002046 | 0.20144 | 0.31375 | 0.00892 |
| Long Run | Coherent | 16 | 0.016365 | 0.20144 | 0.30240 | 0.07602 |
| Long Run | Independent | 16 | 0.002194 | 0.17582 | 0.30617 | 0.00991 |
| Paired | Repeated | 2 | 0.022211 | 0.20150 | 0.30904 | 0.07033 |
| Paired | Repeated | 4 | 0.011143 | 0.20150 | 0.31222 | 0.03494 |
| Paired | Repeated | 8 | 0.005584 | 0.20150 | 0.31438 | 0.01726 |
| Paired | Repeated | 16 | 0.002796 | 0.20150 | 0.31551 | 0.00857 |
| Paired | Coherent | 16 | 0.022211 | 0.20150 | 0.30904 | 0.07033 |
| Paired | Independent | 16 | 0.002768 | 0.22442 | 0.32480 | 0.00754 |

With **independent histories**, the ratio of the 16-motor forecast RMS to the two-motor RMS ranged from 0.122 to 0.150 across Long Run fits and 0.111 to 0.142 across Paired fits. The peer's second response fell in all 18 comparisons. The pulsed motor's first response grew in three of nine Long Run fits and six of nine Paired fits. These ranges describe the [individual fits](probes/motor-count/by_fit.csv) on the same synthetic inputs.

## Why the single-pass result follows from the readout

Let Δ denote the positive branch minus the negative branch, and let *z* be the per-pair readout after one pass. The update pools the **previous** hidden state over motors. Only the pulsed column *j* sees a different command during this pass. The forecast for sensor *s* averages readout channel 1 across *M* motors and divides by five, matching the [training scale](../../lab/continual/loop/learning.py). Thus

```text
Δforecast[s] = sum_m Δz[s,m,1] / (5M) = Δz[s,j,1] / (5M)
```

Copying both histories preserves the numerator, giving exactly 2/M times the two-motor difference in real arithmetic. Pulsing every copy multiplies the numerator by M/2 and cancels that factor. The motor proposal pools over **sensors** within its own column. Its first response has no motor-count divisor.

At the second packet the pulsed column can reach a peer through the change in the motor mean, Δh[s,j] / M. The nonlinear update can change the gain. The same issue arises on the second private pass of a joint query. Neither response has the exact single-pass identity. For example, the repeated Paired forecast had a 16-to-2 ratio of 0.12587 using the two means. The test measures one peer at a fixed depth, with no claim about total influence over all peers or later feedback.

Training layouts in these files used one to three motors. The [practice worlds](../../lab/continual/loop/practice.py) scale the base motor axes by `1 / sqrt(max(M/2, 1))` before further perturbations and dynamics. The appropriate physical effect can depend on the body. Assessing accuracy requires [measured sensor differences](influence-probe.md) under matched interventions.

## Reproduce

From the repository root in the [NumPy environment](reproduce.md), the [probe](../../lab/continual/loop/motor_count.py) checks the three CSVs in memory by default. It requires no simulator, training cache or GPU. The archived run used Python 3.13.13 and NumPy 2.5.5.

```sh
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B -m lab.continual.loop.motor_count
.venv/bin/python -B -m unittest lab.tests.test_loop_motor_count
```

To generate a separate copy, supply a new directory. Existing destinations are refused.

```sh
.venv/bin/python -B -m lab.continual.loop.motor_count --out lab/.cache/r12/motor-count-replay
```

The [checkpoint list](probes/motor-count/checkpoints.csv) records paths, SHA-256 digests, query type, clock and layouts. The 252 fit rows and 28 summary rows leave peer fields blank for a single motor. A blank identity error means we did not test that identity for that row. The [tests](../../lab/tests/test_loop_motor_count.py) also check the scaling before averaging, both controls, clamping and archive comparison.

The maximum pointwise error across the forecast identities was 1.267 × 10⁻⁷. For the pulsed motor's first response it was 2.325 × 10⁻⁶. Replay uses absolute tolerances of 2 × 10⁻⁶ for forecast identities and 2 × 10⁻⁵ for motor identities, including both second responses in the coherent control. CSV comparison uses those tolerances for the maximum errors, 10⁻⁶ for RMS values and exact checks for the peer's first response, missing values and metadata.
