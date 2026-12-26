# Can the frozen controller distinguish motor polarities?

In P113, the physics checkpoint could forecast the immediate effect of a motor after balanced commands. In autonomous flight, an apparent 67% decoding accuracy survived rotating the motor rows. The difference matters because guessing one sign for an entire body can score well without identifying any individual motor.

## P113 results

Each entry is a percentage on fresh launches. “Pair” gives each mixed-sign body one vote for ranking positive ports above negative ports. Ties receive half credit. “Rotated” shifts the moments predictions by one port within each body. “Forecast” scores the native immediate vertical flow contrast. “Command” scores the ordinary next motor output against the thrust-increasing sign.

| Weights | History | Raw pair | Moments | Rotated | Moments pair | Forecast | Command |
|---|---|---:|---:|---:|---:|---:|---:|
| Physics | Balanced | 98.5 | 64.0 | 49.0 | 69.6 | 73.4 | 50.5 |
| Online | Balanced | 98.5 | 59.7 | 50.4 | 64.6 | 58.5 | 50.0 |
| Reward | Balanced | 98.5 | 55.4 | 50.8 | 60.2 | 53.1 | 50.3 |
| Both | Balanced | 98.5 | 54.5 | 49.0 | 54.7 | 52.3 | 50.2 |
| Physics | Auto | 49.9 | 67.4 | 68.8 | 51.1 | 49.2 | 49.3 |
| Online | Auto | 87.1 | 66.2 | 54.2 | 66.7 | 60.0 | 45.3 |
| Reward | Auto | 56.3 | 66.4 | 67.2 | 47.1 | 55.5 | 47.4 |
| Both | Auto | 62.2 | 55.3 | 53.5 | 50.3 | 50.9 | 49.3 |

These are separate questions.

- **Available in observations.** An external fit uses the largest initial sensor change as a downward acceleration cue. It regresses increments on 60 ms filtered commands, an intercept, an initial transient and a trend, choosing the lower residual of two queue lengths. Its physical prior limits what raw accuracy says about the controller.
- **Decodable from memory.** Moments combines the actual attention pool, mean and standard deviation across sensors. With autonomous history, online beat rotation by 12.0 ± 2.7 percentage points. Physics differed by −1.4 ± 1.8 points. A body-wide oracle guessing the majority sign reached 67.7%. A shuffled-life or donor comparison alone misses this confound. Other readouts use the attention pool alone, a centered row selected and oriented by the initial cue, or the true oriented flow row. The latter two supply extra information to the analyst.
- **Used for prediction.** On balanced histories the physics forecast lost 25.8 ± 3.6 points when another life's memory replaced its prior state before the identical final packet. This establishes dependence on history. It cannot isolate which features caused the gain.
- **Used for control.** The private forecasts never feed the actuator here. Braking and steering can require reducing thrust. Next-command agreement cannot establish either use or neglect of polarity for reward.

## Fresh launches

A [second panel](probes/polarity-repeat.npz) used new training and test lives for the probes, starting at seed 5011700. The four controllers were unchanged. Each percentage below measures how often the fitted readout correctly ordered oppositely wired motors in the same body, averaged over 433 of 512 test lives that contained both signs. The readout used the attention pool, mean and standard deviation of recurrent activity.

| Checkpoint | Balanced commands | Autonomous commands |
| --- | ---: | ---: |
| Physics | 72.3% | 50.9% |
| Online | 67.6% | 64.0% |
| Reward | 62.7% | 49.0% |
| Both | 55.8% | 49.9% |

In the autonomous test, swapping motor positions reduced overall polarity accuracy by 10.4 ± 2.6 percentage points for Online and −0.2 ± 1.0 points for Physics. On balanced commands the Physics forecast lost 26.5 ± 3.5 points when supplied another life's memory. These findings repeat on new bodies drawn from the same generator. They do not measure variation across training runs.

## Protocol and replay

The [archive](probes/polarity.npz) contains signed ranks preserving within-body order and ties, simulator outcomes, per-life cosines, seeds and weight hashes. The table uses the original P113 batches. Each checkpoint shares ancestry with the others. They provide one training example per condition. This exploratory result describes those weights and these generated starts.

Each of 32 seeds generates 32 public 38-sensor ColdLesson launches. Conditions share the same draws. The first 16 seeds (5011300–5011315) fit one affine map per readout shared over ports, standardized on fitting lives only with normalized ridge penalty 0.0001. The next 16 seeds supply 512 test lives, including 457 mixed-sign bodies. A negative control permutes fitting labels by whole life. The donor shifts prior memory within its own batch. Reported half-widths are 1.96 standard errors over lives, conditional on fitted maps and weights. They omit fit uncertainty, donor reuse and multiple comparisons.

Balanced uses two signed Walsh periods. Auto uses each model's own commands. Both use a single ordinary call per 40 ms packet, including the observation after command 16. Online has no optional deliberation in this comparison. Single private queries compare +0.7 and −0.7 on one port. Forks from the same world score the immediate effect across all 38 channels and on oriented vertical flow. Immediate scores use 245 active, unqueued lives with nonzero effects on all ports. Neither labels nor forks reach the controller.

From the repo root, validate and print all scores with NumPy alone.

```sh
python -m lab.continual.loop.polarity_probe
```

With the Round 12 CPU training environment, replay into a new file.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m lab.continual.loop.polarity_probe --run --out lab/.cache/r12/polarity-replay.npz
```

All four sets of weights are archived. The loader checks exact SHA-256 digests. Use `--public` to limit the run to the two capacity checkpoints. Add `--seed 5011700` for disjoint replication data. Omit `--run` and pass `--out FILE` to validate a new archive. Replay uses the repo's public Loop and pulse arithmetic. The original used factored contractions, so roundoff can change near ties.
