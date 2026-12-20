# Can the same dynamics model work in unfamiliar sensor units?

The [first hardware test](drives.md) missed its primary target. A potential
explanation is the predictor's fixed unit for history. It divides every
change by 0.1 and then caps it at ±4. At 100 ms, between 23% and 82% of
the changes in the five recorded speed signals exceeded that limit. The
comparable fraction for the single-signal simulated training layout
was below one percent. The motor data are now development evidence.

This study borrows the idea of undoing a local normalization on the
forecast output from [Kim et al., ICLR 2022](https://openreview.net/pdf?id=cGDAkQo1C0p#page=2).
We apply a different operation to each wire's recent **changes**. It
adds no learned parameters, explicit sensors, device labels or network
layers. This is a general choice of representation and needs its own
test. It might help where scale was wrong and hurt wherever the magnitude
of motion contains information about what the next command can do.

## Protocol before training

Train six independent pairs of the same 3,745-weight predictor,
initializations 290–295, on the same simulated examples as in the
[drive test](drives.md). The only training difference is how we encode
the eight preceding measured changes and the next target change.
Keep initial parameters, number of examples, batch order, loss,
optimizer and number of updates identical.

For each query and signal calculate the square root of the mean squared
change over its last eight transitions, with zero padding for missing
samples. Use 0.1 if and only if all eight changes are zero. Divide each
past change by that signal's scale before clipping to ±4. Divide the
target by the same scale in the normalized loss. Multiply the predicted
change by that scale to return to the original units. The current target
never enters the scale estimate. For a longer prediction advance the
window with raw predicted changes and recompute the scale. A rollout
that grows unstable counts against its model.

Use all five original [drive recordings](drives.md) at the primary
100 ms interval and the same 76 forecast starts. For a check on a new
mechanism, use just the estimation record of the [Cascaded Tanks
benchmark](https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks).
Here a pump feeds two tanks and a sensor measures the lower tank.
Use column `uEst` divided by 10 as the command, leaving `yEst` in
recorded units. We chose the command unit from the apparatus scale
in figure 2 of the supplied report, before measuring prediction error.
These 1,024 samples are four seconds apart. Forecast from row 20 to
row 1,019 inclusive, counting from zero. Give the same known input plan
to all methods, forecast first and learn from only the next measurement.
Do not use the validation columns. This is a rolling forecast on one
estimation record. It is not a benchmark submission.

## Comparisons

| Version | Simulated training | History and loss on recordings | Online updates |
|---|---|---|---|
| Original | Fixed | Fixed | Yes |
| Change at deployment | Fixed | Local | Yes |
| Train and deploy | Local | Local | Yes |
| Scratch | None | Local | Yes |
| Local frozen | Local | Local | No |
| Last value | None | Most recent observation | No |
| Linear | None | Original linear reference | Latest 32 |

All neural updates use the existing Adam rate 0.001 and the latest
32 genuine transitions. Every method and recording starts with a fresh
copy. The primary metric is next-sample RMSE, averaged over the five
speed records for one fit and evaluated separately on the tank. Require
lower mean error for train-and-deploy versus original, scratch and last
value **separately**, with at least five of six fits in each direction
on each apparatus, before calling this a transferable improvement.
Compare against deployment-only to identify the contribution of changing
pretraining, and against frozen to assess the contribution of learning
from measurements. Keep the linear comparator even if it beats all
networks. Report forecasts at two and four samples as diagnostics.

The same recordings serve all six fits. No amount of repeating these
fits can turn the two physical systems into a hardware control test.
Only the tank is new for this intervention. Neither machine supplied
data for the original simulation training or a command from a learner.

## Original sources and reproduction

Use [the drive archive](drives.md#reproduce-from-the-original-files) and
the [Cascaded Tanks data, version 1](https://doi.org/10.4121/12960104.v1)
by Schoukens, Mattsson, Wigren and Noël, via 4TU.ResearchData.
See the [source terms](https://creativecommons.org/licenses/by-sa/4.0/).
The original files stay in a local cache. The repository reports
prediction errors, without copying the recordings, photographs or video.

```sh
mkdir -p lab/.cache/continual
curl -fLSs 'https://data.4tu.nl/file/d4810b78-6cdd-48fe-8950-9bd601e5f47f/3b697e42-01a4-4979-a370-813a456c36f5' -o lab/.cache/continual/cascaded-tanks.zip
uv run --locked -m lab.continual.reproduce --only signal-scale --jobs 3
```

Expected SHA-256 of the tank archive is
`eb0fa05851e8a7136846c2e3b61fbef87def78d0852c86ab91b02ac5db541b51`.
