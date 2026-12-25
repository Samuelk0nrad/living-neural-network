# A · Learning to propose continuous commands from experience

[Round 11 protocol](protocol.md) · [Nominations](nominations.md) · [Scaling study](direct-scale.md) · [Generator](../../lab/continual/proposals/direct.py) · [Pilot measurements](data/direct-pilot.json)

**The generator learned to propose stronger motor commands. Most of the gain persisted without access to recent experience.** In four follow-up pilots, direct-select increased reward by 0.00342 over the original sampler on identical decisions. A retrained version that ignored the generator's entire history recovered 92.7% of that gain. The remaining advantage was positive in each fit and largest with three motors. These are short actions in generated training families. The driving study asks whether a body benefits when it has to live with the consequences.

## Why this approach

- [Van de Wiele and colleagues, 2020](https://arxiv.org/abs/2001.08116) use a learned proposal distribution to make maximization over a large action space tractable. Here we retain the existing Rank evaluator, train proposals against measured alternatives, and separate the best available return from the return actually selected.
- [Byravan and colleagues, 2021](https://arxiv.org/abs/2110.03363) evaluate learned proposals and distilling expensive model-based planning into a policy. This motivates using more alternatives at training time than the controller can afford during a visit. Their locomotion experiments involve different models, tasks and data.
- [Bhattacharyya, Schiele and Fritz, CVPR 2018](https://arxiv.org/abs/1806.07772) train a stochastic sequence predictor using a best-of-many objective. Here the closest sample can earn credit for matching a measured action, leaving room for other options.
- [Zaheer and colleagues, NeurIPS 2017](https://arxiv.org/abs/1703.06114) motivate pooling shared features over a set. Our set consists of interchangeable motor channels. The signs on the wires can change independently, so we add a symmetry for polarity.

## What the generator reads

The same network serves every motor. It reads up to sixteen completed commands and their [eight-field feedback records](../round-10/protocol.md), plus a private independent uniform draw per proposed motor coordinate. It sees no current probe forecasts, simulator state, body label, motor ID, future reward or explicit event. The separate Rank network still uses the current observation, movement history and temporary reward correction. Zero and four pairs of opposing proposals stay on the menu. A single forward pass generates the other ten or twelve options.

One learned projection transforms each motor's command history into a 16-dimensional signed vector. Its elementwise square supplies local information, and averaging those squares over all motors gives a shared context. A gate combines both with the normalized feedback record. The generator learns a center and positive scale for each motor. The center uses the signed vector multiplied by the gate. The scale uses only the gate. Each output is the hyperbolic tangent of the center plus the scaled random draw.

Reordering command and noise channels reorders outputs. Negating the old commands and draws of just one channel negates that output while preserving the others. A motor with no observed commands starts with zero center and can still propose nonzero movements. Conditioned on the record, coordinates are sampled independently. This limits the generator's ability to propose correlated motor combinations. The network has 2,865 fitted scalars and stores 256 normalization values. Its parameter count is independent of the number of motors. The [tests](../../lab/tests/test_proposals_direct.py) check these algebraic properties at up to 17 motors. Shape support alone gives no evidence about reward at that size.

## Four training criteria

The [dataset](../../lab/continual/proposals/dataset.py) measures 65 commands from identical simulator states. Each label averages true reward across two consecutive 80 ms applications of one command. Optimization uses ten generated options per example. All objectives start from identical weights and draw the same minibatches and noise for a given fit.

- **direct-imitate** minimizes mean squared distance from every sample to the best measured action. It can learn to place all options near an average, even if a different direction is sometimes better.
- **direct-cover** charges only the closest generated sample to that winner.
- **direct-value** interpolates returns at each generated command, then maximizes the best estimated return. For an action with M coordinates, the weight of each training command is proportional to the exponential of its negative mean squared distance divided by (3/65) raised to the power 2/M. This smooth surrogate can be inaccurate near the boundaries and in sparsely sampled regions.
- **direct-select** uses the same interpolation for both measured returns and predicted Rank scores. It includes the nine original probes in the training comparison. It weights each alternative's measured or interpolated return by a softmax of predicted scores multiplied by four and divided by the RMS of all 65 predicted scores, floored at 0.000001. Maximizing this sum rewards options that the controller is likely to choose. The teacher scores the 65 options together. Rank centers scores by menu, so these training scores only approximate the ranking on the smaller menu. At evaluation the simulator measures the true result of each actual option and Rank recomputes all scores together.

Each pilot uses 8,192 training decisions and 4,096 development decisions. Eight passes with batches of 256 give 256 optimization steps per model. The optimizer is Adam with a learning rate of 0.003. The decision to carry direct-select forward used only fit 1000 and the mean true reward of the command selected on development paths. The subsequent comparisons cannot change the nomination. Main training scales to 32,768 decisions per fit.

## Additional diagnostics after nomination

- **direct-static** trains and runs direct-select with the two conditioning inputs zeroed at the generator. The teacher and final evaluator always retain their own histories. This leaves an input-independent learned scale and a zero center.
- **reassigned** replaces the generator's entire command and feedback record together. Each group contains 16 pairs at the same family, layout and step. We average all 16 cyclic shifts of the pairs, including the original assignment. Each position sees each possible source once. This gives the expectation of the additive scores under a uniform permutation of the pairs. The noise, actual probes, physics and Rank input remain native. Exchanged records can be incompatible with the recipient's state.
- **independent** transforms the fresh draws using the same radius-square rule as the baseline, without adding the opposing partners. **uniform** uses the draws directly. **sign** replaces each coordinate by its sign, a deliberately extreme control. These controls are diagnostic and receive exactly the same random draws as the generator.

The most promising menu in hindsight came from the sign control on the four later fits. It trailed direct-select by 0.000185 in selected reward. On average, only 28.3% of direct-select's improvement in the best available return translated into higher selected reward relative to the original sampler. This is a ratio of mean differences. It neither isolates the effect of conditioning nor estimates the globally best continuous action. Every measurement comes from a state visited by the original Rank driver. A larger command can look good over 160 ms and still cause later instability.

## Reproduce

From the repository root, use the same training interpreter as the [previous study](../round-10/reproduce.md). The published [pilot script](../../lab/continual/proposals/direct_study.py) verifies the archive and tables using only NumPy. The archive stores fit-level summaries, hashes of weights, training inputs and per-decision simulation records, and the 16 reassignment means. Rebuilding the records requires the training environment.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.proposals.direct_study
gpu=lab/.cache/r7/env/bin/python
"$gpu" -W error -m unittest lab.tests.test_proposals_direct
"$gpu" -W error -m lab.continual.proposals.dataset --inits {1000..1004} --splits pilot --resume
"$gpu" -W error -m lab.continual.proposals.direct_study --run --compare
```

The comparison excludes elapsed time. A second GPU run reproduced the five pilot fits for each objective, input hashes, generated menu measurements and all assignment checks. Different device and library builds can affect floating-point results. To publish newly reviewed local measurements, run the last command with `--publish` in place of `--run --compare`.

## Development results

Fit 1000 selected the primary case. The four later fits are diagnostic. Each reported value averages the indicated fits equally. Higher true reward is better. The best available score uses private simulator copies and cannot drive the controller.

| Generator | Selected 1000 | Best 1000 | Selected 1001–1004 | Best 1001–1004 | Wins vs baseline on later fits |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.291503 | 0.312570 | 0.275407 | 0.296721 | — |
| direct-imitate | 0.289442 | 0.306475 | 0.273396 | 0.290533 | 0 / 4 |
| direct-cover | 0.293804 | 0.319252 | 0.277828 | 0.303226 | 4 / 4 |
| direct-value | 0.294822 | 0.324456 | 0.278725 | 0.309103 | 4 / 4 |
| direct-select | 0.294964 | 0.324310 | 0.278830 | 0.308830 | 4 / 4 |
| direct-static | 0.294359 | 0.324274 | 0.278579 | 0.308931 | 4 / 4 |
| independent | 0.290907 | 0.312231 | 0.275480 | 0.296800 | 3 / 4 |
| uniform | 0.291679 | 0.314543 | 0.276288 | 0.299157 | 4 / 4 |
| sign | 0.294918 | 0.325435 | 0.278645 | 0.310029 | 4 / 4 |
| reassigned | 0.294519 | 0.323637 | 0.278565 | 0.308383 | 4 / 4 |

### Did selecting with the right record help?

Entries give the actual reward of direct-select minus the comparison on the same histories. Each fit column covers 4,096 decisions. The last three columns use the four later fits, split by motor count.

| Against | 1000 | 1001 | 1002 | 1003 | 1004 | One motor | Two motors | Three motors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | +0.003460 | +0.003258 | +0.002757 | +0.003776 | +0.003900 | +0.001693 | +0.003847 | +0.004304 |
| direct-value | +0.000141 | +0.000206 | +0.000136 | -0.000062 | +0.000138 | +0.000071 | -0.000041 | +0.000430 |
| direct-static | +0.000604 | +0.000246 | +0.000349 | +0.000125 | +0.000281 | +0.000058 | +0.000093 | +0.000758 |
| reassigned | +0.000444 | +0.000097 | +0.000522 | +0.000186 | +0.000254 | +0.000053 | +0.000229 | +0.000548 |
| uniform | +0.003285 | +0.002274 | +0.002269 | +0.002883 | +0.002740 | +0.001145 | +0.002893 | +0.003234 |
| sign | +0.000045 | -0.000090 | +0.000457 | +0.000084 | +0.000289 | +0.000039 | +0.000088 | +0.000524 |

### How large were the generated commands?

These are averages of per-fit summaries over seeds 1001–1004. Magnitudes use only the generated coordinates. Each row excludes the nine common probes. Wall time is the median of the four post-training runs, including input preparation and any wide scoring, during concurrent work on the local GPU.

| Generator | Median magnitude | Above 0.95 | Seconds |
| --- | ---: | ---: | ---: |
| direct-imitate | 0.1943 | 0.00% | 0.287 |
| direct-cover | 0.7321 | 9.04% | 0.368 |
| direct-value | 0.9951 | 69.53% | 0.364 |
| direct-select | 0.9903 | 65.84% | 0.509 |
| direct-static | 0.9953 | 69.66% | 0.439 |
| independent | 0.3272 | 2.66% | — |
| uniform | 0.5010 | 5.07% | — |
| sign | 1.0000 | 100.00% | — |
