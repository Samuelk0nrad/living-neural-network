# C · Learned refinement of proposed commands

## Pilot design recorded before scoring

22 December 2026. Can a shared stochastic generator learn an update from nine probes and their predicted consequences, given only enough predictions for 10 or 12 more commands? All nine initial commands stay eligible. The same frozen Rank controller ranks the combined menu. The generator never sees the true result of a command it has yet to issue. We score each result in the simulator after selection.

### Evidence that motivated the design

- [Sacks and Boots, Learning to Optimize in Model Predictive Control, ICRA 2022](https://arxiv.org/abs/2212.02603) trained a small-budget controller to imitate an expert with a much larger sample budget. Their simulated robotics results motivate learning a proposal update. Here the teacher has 65 simulator measurements including the initial nine, while the student only gets predictions for nine. We train a shared motor rule across anonymous layouts.
- [Lange and colleagues, Discovering Evolution Strategies via Meta-Black-Box Optimization, ICLR 2023](https://arxiv.org/abs/2211.11260) learned how to recombine sampled solutions in a way that is insensitive to their order. That matters here because the probe order has no physical meaning. We also require permutation equivariance across motors and reversal of any motor's sign convention.
- [Hansen, Su and Wang, TD-MPC2, ICLR 2024](https://arxiv.org/abs/2310.16828) combine learned policy proposals and search in a learned world model across tasks. Their longer action sequences and task information make the setup different. Here the ranking horizon is two applications of one command and every motor shares a single rule.
- [Rupprecht and colleagues, Learning in an Uncertain World, ICCV 2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Rupprecht_Learning_in_an_ICCV_2017_paper.pdf) proposed training multiple hypotheses by giving the closest hypothesis most of the credit. We compare that idea with the [energy score of Gneiting and Raftery, 2007](https://doi.org/10.1198/016214506000001437), which rewards a distribution for placing mass near the observed answer while keeping appropriate spread.

### Frozen pilot comparison

The three objectives share initialization, minibatch order, noise and the same residual generator. Train for eight passes, 256 decisions per batch. For each training history the simulator measures the true mean reward from holding each of 65 commands over 160 ms. A measured winner is only the best in this finite set.

1. **Cover** minimizes distance from the closest of ten generated commands to that winner.
2. **Energy** trains the generated distribution to match the winner with a sample energy score, using independent noise draws.
3. **Utility** optimizes a differentiable approximation to the true reward of the command the frozen scorer would choose. A local interpolation of the 65 measured outcomes and forecasts supplies gradients in training. The surrogate can be wrong in gaps between samples.

Select the candidate with the highest average **actually selected** true reward on the 4,096 development decisions of fit 1000. Also report the best available return on the menu. A more promising menu alone cannot establish that the controller can use it. These development results select a hypothesis. Independent fits and autonomous visits are needed to judge transfer.

## Additional diagnostic plan

Recorded after fit 1000 selected Utility and before running the comparisons on fits 1001–1004. Retain the selected method even if another variant later looks better. Evaluate the original three objectives, unchanged Rank, and these controls on all five pilot seeds. Separate the selection seed from the four additional pilots. The following comparisons are exploratory.

- **Static** trains and runs the same Utility generator with blank historical inputs. The frozen predictor and Rank still receive the full history, so this tests what the generator gains by reading the record explicitly.
- **No probes** removes the probe commands, their forecasts and the nine scores only at the generator input in training and use. All nine probes stay in the eventual menu. Training still has the same teacher outcomes and selection surrogate.
- **Wide Rank** replaces the training approximation to the scorer with scores computed by Rank over all 65 measured actions. Rank depends on the rest of the menu. These wide scores differ from the scores used on the final 19 or 21 options.
- **Reassigned history** shifts the 16 completed commands and outcomes together by two rows within the group of 32 visits at the same time, training layout and physics family. **Reassigned probes** similarly shifts the nine commands, forecasts and scores together. Only the generator receives the displaced inputs. Neither reassignment changes the real probes, noise or final ranking rule. Twins are adjacent so a two-row shift avoids assigning the paired copy. This can create incompatible records and is not a natural intervention.
- **Anchor alone** uses the best probe as the initial center and preserves the starting noise scale. **Spread alone** uses the same noise with zero center. Both remove the learned update. They help reveal what comes from the fixed distribution or anchoring alone.

Use the same 8,192 training decisions and 4,096 development decisions per fit across conditions. Each development decision shares an actual visited state and offered probes. The full controller continues down the original Rank path. The alternatives are tested in copies. These results only answer whether replacing the next command improved the two-interval score on those paths.

## What the generator learns

The [implementation](../../lab/continual/proposals/hybrid.py) converts each command into one row per motor. For each motor it collects 14 signed quantities. These include the command at the winning probe, covariations between probe commands and each of the five predicted signals, covariations between past commands and seven observed quantities, and the most recent command. Tied probes contribute their average. The seven quantities summarize reward, errors of both forecasts at predicted and observed readings, motion error and motion size. Empty rows contribute nothing.

Each motor receives the same 40 additional features. They summarize the magnitude of the signed inputs across motors, spread of predictions across probes and recent observed quantities. The network uses the same two 24-unit hidden layers on each motor and on a reflected copy of its signed inputs. Subtracting the two outputs for the center makes its learned update change sign when a motor is reversed. Adding the two outputs for the scale makes the spread invariant. This construction also allows reordering all motors and probes. The center starts at the winning probe. The network adds a learned residual and scales independent uniform noise before applying a hyperbolic tangent. No network width depends on the number of motors.

The mixture over commands can still be limited. Each motor receives independent noise after the network computes its conditional center and scale. The model cannot sample correlated deviations across motors in one command at fixed inputs. The choice of summary features, the number of probes, the symmetric residual, and the noise family are design choices. The residual and the spread are learned. There is no identity input for the body, wiring, physics family or goal.

### What the objectives approximate

**Cover** minimizes the average of the smallest per-motor mean squared error to the teacher winner. Only one generated option needs to match. **Energy** takes the mean Euclidean distance of the samples from the teacher winner and subtracts half the mean distance within five independent pairs of samples. Both distances are divided by the square root of the number of motors. These losses treat an action almost tied with the winner the same as a far worse action at the same distance. The finite teacher search is also sensitive to which commands were sampled.

**Utility** uses all 65 measured rewards. For a training menu it estimates a common forecast blend by constrained least squares on the nine known scores, with the coefficient limited to the interval from zero to one. It applies the blend to all 65 pairs of forecasts and normalizes by score standard deviation. For every generated command it interpolates the measured rewards and approximate scores on the 65 actions with weights proportional to `exp(-d² / b)`, where `d²` is the mean squared motor difference and `b = (3/65)^(2/motors)`. It includes the nine original commands at their measured rewards and approximate scores, then maximizes expected reward under a softmax of four times these scores. The surrogate may be particularly inaccurate near sharp discontinuities or where a motor has little influence. The exact Rank rule and the actual simulator measure development results.

The training setup uses Adam with learning rate 0.003. These runs use the [direct generator's batches](../../lab/continual/proposals/direct.py) to match the row order and latent noise. The input split, initialization and sign symmetry stay fixed across the original three objectives. The [hybrid scale experiment](hybrid-scale.md) separately changes learning capacity and data volume.

### Additional reassignment check

After seeing the one-offset comparison, we also averaged all 16 pair-preserving cyclic offsets including the original match, retaining the positions within each pair. The group contains 32 visits at the same check, family and layout. Each visit receives each possible same-position record once. The result is the exact mean for a uniform reassignment of entire pairs within these groups. It does not estimate the spread across possible permutations. The [reassignment code](../../lab/continual/proposals/hybrid_swaps.py) checks the selected and best outcomes at offsets zero and two against the earlier full measurements.

## Measured pilot results

**Utility was nominated.** On seed 1000, its average selected reward narrowly exceeded Energy's. Only Cover, Energy and Utility entered the nomination. All other comparisons and pilots are diagnostics.

Selected is mean true reward of the command Rank picked. Best is the hindsight maximum over that same menu. Utility lead and Wins compare Utility with that row on the four additional pilot fits only. Each mean covers 4,096 decisions per fit. Within each fit the decisions reuse trajectories and weights.

| Method | 1000 selected | 1000 best | 1001–1004 selected | 1001–1004 best | Utility lead | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.291503 | 0.312570 | 0.275407 | 0.296721 | +0.004305 | 4 |
| hybrid-cover | 0.294348 | 0.319553 | 0.278659 | 0.304008 | +0.001053 | 4 |
| hybrid-energy | 0.295648 | 0.322234 | 0.279702 | 0.306771 | +0.000010 | 2 |
| hybrid-utility | 0.295754 | 0.319303 | 0.279712 | 0.303999 | +0.000000 | 0 |
| hybrid-static | 0.294890 | 0.322280 | 0.279234 | 0.305001 | +0.000478 | 4 |
| no-probes | 0.294270 | 0.320759 | 0.279233 | 0.306816 | +0.000479 | 4 |
| wide-rank | 0.295448 | 0.319823 | 0.279516 | 0.303740 | +0.000196 | 4 |
| swap-history | 0.293900 | 0.317456 | 0.277413 | 0.301407 | +0.002299 | 4 |
| swap-probes | 0.293207 | 0.316906 | 0.277337 | 0.301409 | +0.002375 | 4 |
| anchor | 0.293555 | 0.315985 | 0.277745 | 0.300328 | +0.001967 | 4 |
| spread | 0.291610 | 0.313959 | 0.276078 | 0.298494 | +0.003634 | 4 |

### Did the effect repeat?

The entries below are changes in selected reward from the unchanged sampler. All four later fits improved with Utility. Energy offered better available actions on average and effectively tied on selected reward. The difference between their mean selected scores was only 0.0000102.

| Method | 1001 | 1002 | 1003 | 1004 |
| --- | ---: | ---: | ---: | ---: |
| baseline | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| hybrid-cover | +0.003653 | +0.002202 | +0.003531 | +0.003623 |
| hybrid-energy | +0.004544 | +0.003608 | +0.004345 | +0.004683 |
| hybrid-utility | +0.003931 | +0.003594 | +0.004668 | +0.005028 |
| hybrid-static | +0.003797 | +0.002976 | +0.004118 | +0.004419 |
| no-probes | +0.003328 | +0.003493 | +0.003950 | +0.004532 |
| wide-rank | +0.003770 | +0.003346 | +0.004448 | +0.004874 |
| swap-history | +0.002220 | +0.001533 | +0.002205 | +0.002065 |
| swap-probes | +0.001634 | +0.001066 | +0.002347 | +0.002673 |
| anchor | +0.002397 | +0.001470 | +0.002604 | +0.002881 |
| spread | +0.000738 | +0.000011 | +0.000838 | +0.001098 |

Utility gained over both Static and No probes on all four later fits, but most of the improvement survived removing either source. Both controls retained access to both sources in the final scorer. The larger losses on reassignment include the cost of mismatched inputs and cannot be attributed entirely to each input's information content.

### All pair-preserving reassignments

Positive means the correct match outperformed the average over all sixteen offsets, including the identity. These rows also distinguish improving the selected command from improving the best available return.

| Record | Outcome | 1000 | 1001 | 1002 | 1003 | 1004 | Mean 1001–1004 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| history | selected | +0.001765 | +0.001535 | +0.001701 | +0.002106 | +0.001998 | +0.001835 |
| history | best | +0.001885 | +0.002291 | +0.001810 | +0.002313 | +0.002585 | +0.002250 |
| probes | selected | +0.002418 | +0.002020 | +0.002103 | +0.002300 | +0.002134 | +0.002139 |
| probes | best | +0.002659 | +0.002456 | +0.002395 | +0.001896 | +0.002718 | +0.002366 |

### When was the additional record useful?

These are descriptive slices of the four follow-up pilots. Columns report Utility minus the named comparison in selected reward. Layouts 0, 1, 2 and 3 have 1, 2, 3 and 2 motors respectively. Different motor counts also change the number of sensors and underlying worlds. These comparisons cannot isolate the effect of adding a motor.

| Slice | Value | Decisions | Baseline | Static | No probes |
| --- | ---: | ---: | ---: | ---: | ---: |
| motors | 1 | 4096 | +0.001670 | +0.000100 | -0.000089 |
| motors | 2 | 8192 | +0.004638 | +0.000709 | +0.000394 |
| motors | 3 | 4096 | +0.006274 | +0.000392 | +0.001218 |
| layout | 0 | 4096 | +0.001670 | +0.000100 | -0.000089 |
| layout | 1 | 4096 | +0.003713 | -0.000207 | +0.000019 |
| layout | 2 | 4096 | +0.006274 | +0.000392 | +0.001218 |
| layout | 3 | 4096 | +0.005564 | +0.001625 | +0.000770 |
| step | 3 | 2048 | +0.005042 | -0.000895 | +0.000267 |
| step | 6 | 2048 | +0.004613 | +0.000114 | +0.000075 |
| step | 11 | 2048 | +0.003601 | +0.000133 | +0.000379 |
| step | 14 | 2048 | +0.005350 | +0.001420 | +0.000118 |
| step | 19 | 2048 | +0.003692 | +0.001443 | +0.000859 |
| step | 22 | 2048 | +0.003958 | +0.000401 | +0.000737 |
| step | 27 | 2048 | +0.004570 | +0.000681 | +0.000774 |
| step | 30 | 2048 | +0.003616 | +0.000525 | +0.000625 |

On the first measured decision after three commands, the history-free generator actually led Utility. In layout 1 the average change against Static was also negative. Under one motor the generator without probes had a small advantage. Aggregate gains do not imply that either source helps on every layout or at every moment.

### Cost and reproducibility

Each trained generator has 1,969 fitted parameters and 80 normalization statistics. The table shows median fit time and maximum allocated GPU memory across five runs under concurrent load. These measurements exclude generating data and simulating evaluation. Each run made 256 updates.

| Objective | Seconds | Peak MiB |
| --- | ---: | ---: |
| hybrid-cover | 0.516 | 19.1 |
| hybrid-energy | 0.429 | 19.1 |
| hybrid-utility | 0.493 | 37.5 |
| hybrid-static | 0.488 | 37.5 |
| no-probes | 0.508 | 37.5 |
| wide-rank | 0.672 | 37.5 |

The [pilot archive](data/hybrid-pilot.npz) contains training fingerprints, weights, resource counts, selected and best rewards for every decision, and the score change predicted against the original winning probe. The [offset archive](data/hybrid-swaps.npz) stores means by group of 32 for every offset. Both open with `numpy.load(..., allow_pickle=False)`. To check the tables and matching controls without a GPU, run the following from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.proposals.hybrid_swaps --check
.venv/bin/python -W error -m lab.continual.proposals.hybrid_pilot --check
.venv/bin/python -W error -m unittest lab.tests.test_proposals_hybrid
```

For a full replay use the project training environment, with the same single-thread settings. Replace the two `--compare` options by `--run` to replace the archives. Then regenerate this section with `hybrid_pilot --publish`. Timing and allocation are excluded from replay digests.

Pilot digest `b2fa6cdbb38cfe08bba5a6913a6997003299184178e4717c37b3414100da9044`. Offset digest `baf530683e7d00515e7e28054b3e7e51cf2ddb11e2f8bce614227d3aef62da1b`.

```sh
gpu=lab/.cache/r7/env/bin/python
r=lab.continual.proposals
"$gpu" -W error -m "$r.dataset" --inits {1000..1004} --splits pilot --resume
"$gpu" -W error -m "$r.hybrid_pilot" --compare
"$gpu" -W error -m "$r.hybrid_swaps" --compare
```

See the [pilot code](../../lab/continual/proposals/hybrid_pilot.py), [tests](../../lab/tests/test_proposals_hybrid.py) and [main comparison protocol](protocol.md).
