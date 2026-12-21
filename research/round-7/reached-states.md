# Does longer history still help on states reached by the controller?

**Yes, on these generated worlds.** Reading 32 movements instead of eight
improved sustained reward for both models in all six fits, with immediate
and delayed motors. The same models lost reward in all six fits on the
seven evaluation bodies. Neither using controller-generated histories
nor handing control back after 80 ms reproduced that reversal here.

## What changed when each model drove?

The [protocol](reached-protocol.md) was locked at `2df198c`. Both columns
give the change in mean reward from eight to 32 observations. **Higher
is better.** Parentheses count improvements in six paired training fits.
The [seven-body results](motion.md) come from earlier saved visits.
All new simulations use only the four familiar training families.

| Model | Motor delay | Generated worlds, 10.24 s | Seven bodies, 20 s |
| --- | ---: | ---: | ---: |
| Attention | 0 ms | +0.04657 (6/6) | -0.06579 (0/6) |
| Attention | 40 ms | +0.12131 (6/6) | -0.12523 (0/6) |
| Signed | 0 ms | +0.03263 (6/6) | -0.07549 (0/6) |
| Signed | 40 ms | +0.06636 (6/6) | -0.13942 (0/6) |

Each fit uses 32 starts with hidden, independently sampled goals. Share
starts, targets, menus and wiring across all policies and both delays.
An actual 40 ms motor delay keeps the previous request active for half
the first interval after each change. The controller gets no delay flag.
The next table gives absolute 128-command reward. Power is the mean
squared request. Change is the mean squared difference between successive
requests. Both use the last 32 commands at each checkpoint, averaged over
the two checkpoints and both timings.

| Path | Reward 0 ms | Reward 40 ms | Power | Squared change |
| --- | ---: | ---: | ---: | ---: |
| Uniform | -0.3924 | -0.3919 | 0.3300 | 0.6558 |
| Held | -0.4365 | -0.4355 | 0.3304 | 0.1514 |
| Random menu | -0.3874 | -0.3877 | 0.2097 | 0.4153 |
| Attention 8 | +0.5978 | +0.3383 | 0.4136 | 0.5580 |
| Attention 32 | +0.6443 | +0.4596 | 0.3852 | 0.4970 |
| Signed 8 | +0.6151 | +0.3796 | 0.4046 | 0.5534 |
| Signed 32 | +0.6477 | +0.4460 | 0.3977 | 0.5108 |
| Requests shuffled | +0.1413 | +0.0547 | 0.4002 | 0.7285 |

## Did a different command help on the same history?

After 32 and 128 real commands, all four observers ranked the same 19
or 21 alternatives. Each branch inherited the full physical state,
including the pending request. **Regret** is the reward lost against
the best choice if held for 160 ms. Random cost is the expected regret
for a uniform choice from the menu. It measures the available reward
spread. For this table **lower is better**. Changes subtract the eight
observation model from its matched 32 observation model.

| History | Timing | Random cost | Attention 8 | Change at 32 | Signed 8 | Change at 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 0 ms | 0.04174 | 0.01286 | -0.00278 (5/6) | 0.01297 | -0.00245 (5/6) |
| Uniform | 40 ms | 0.02084 | 0.00849 | -0.00187 (5/6) | 0.00868 | -0.00227 (6/6) |
| Held | 0 ms | 0.03878 | 0.01717 | -0.00624 (5/6) | 0.01659 | -0.00544 (5/6) |
| Held | 40 ms | 0.01941 | 0.00850 | -0.00302 (5/6) | 0.00906 | -0.00255 (5/6) |
| Random menu | 0 ms | 0.04861 | 0.01267 | -0.00151 (4/6) | 0.01334 | -0.00214 (5/6) |
| Random menu | 40 ms | 0.02426 | 0.00936 | -0.00291 (4/6) | 0.00868 | -0.00218 (4/6) |
| Attention 8 | 0 ms | 0.08008 | 0.03982 | -0.00761 (5/6) | 0.03821 | -0.00614 (3/6) |
| Attention 8 | 40 ms | 0.04346 | 0.02696 | -0.00682 (6/6) | 0.02556 | -0.00378 (5/6) |
| Attention 32 | 0 ms | 0.07094 | 0.03865 | -0.01068 (6/6) | 0.03738 | -0.00743 (4/6) |
| Attention 32 | 40 ms | 0.04102 | 0.02785 | -0.00230 (3/6) | 0.02805 | -0.00429 (6/6) |
| Signed 8 | 0 ms | 0.07971 | 0.04166 | -0.00922 (6/6) | 0.04098 | -0.00955 (6/6) |
| Signed 8 | 40 ms | 0.04430 | 0.02539 | -0.00481 (5/6) | 0.02620 | -0.00652 (5/6) |
| Signed 32 | 0 ms | 0.07551 | 0.03592 | -0.00798 (6/6) | 0.03765 | -0.00878 (5/6) |
| Signed 32 | 40 ms | 0.04375 | 0.02652 | -0.00478 (6/6) | 0.02537 | -0.00347 (4/6) |
| All drivers | 0 ms | 0.07656 | 0.03901 | -0.00887 (6/6) | 0.03855 | -0.00798 (6/6) |
| All drivers | 40 ms | 0.04313 | 0.02668 | -0.00468 (6/6) | 0.02629 | -0.00451 (6/6) |
| Requests shuffled | 0 ms | 0.07951 | 0.03806 | -0.00476 (6/6) | 0.03803 | -0.00458 (6/6) |
| Requests shuffled | 40 ms | 0.04100 | 0.02274 | -0.00395 (6/6) | 0.02191 | -0.00396 (6/6) |

All drivers gives each of the four controller paths equal weight.
The mean advantage held for 16/16 combinations of observer type, driver
and delay, although some individual fits lost. Uniform and Held reproduce
a subset of the [earlier audit](motion-command.md). Random menu uses the
same proposal distribution as the controller paths. Shuffling replays
each driver's requested vectors in a different order within commands
1–32 and 33–128. This preserves the complete set of past actions at
both checkpoints, while changing the states reached.

## Does the choice still help if the next command changes?

On the four controller paths, try the chosen command once, then let the
same frozen Original controller replan using the actual branch feedback
and matched menus. Report mean reward differences over the indicated
duration, including the first 80 ms. The held column uses the first
request twice. **Higher is better.**

| Model | Timing | First 80 ms | Hold 160 ms | Replan 160 ms | Replan 800 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention | 0 ms | +0.00295 (6/6) | +0.00887 (6/6) | +0.00597 (6/6) | +0.00493 (5/6) |
| Attention | 40 ms | +0.00074 (6/6) | +0.00468 (6/6) | +0.00405 (6/6) | +0.00988 (6/6) |
| Signed | 0 ms | +0.00294 (6/6) | +0.00798 (6/6) | +0.00535 (6/6) | +0.00504 (6/6) |
| Signed | 40 ms | +0.00068 (6/6) | +0.00451 (6/6) | +0.00391 (6/6) | +0.01131 (6/6) |

At 800 ms all four mean differences still favor a longer history.
A common continuation policy isolates the initial choice under that
policy. A different continuation could favor different initial actions.

## How accurate were the forecasts?

On the same controller paths, errors measure command effects relative
to zero drive. Null predicts no effect. We pool squared errors within
each fit before taking its square root, then average the six fits.
Ranking counts all command pairs with half credit for ties.

| Observer | Timing | Rank | Motion / null RMSE | Reward gap / null RMSE | Regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention 8 | 0 ms | 71.01% | 0.04900 / 0.07567 | 0.04949 / 0.05778 | 0.03901 |
| Attention 8 | 40 ms | 67.61% | 0.03588 / 0.05116 | 0.02948 / 0.02958 | 0.02668 |
| Attention 32 | 0 ms | 75.61% | 0.03207 / 0.07567 | 0.04629 / 0.05778 | 0.03014 |
| Attention 32 | 40 ms | 71.37% | 0.02741 / 0.05116 | 0.02966 / 0.02958 | 0.02200 |
| Signed 8 | 0 ms | 71.02% | 0.04705 / 0.07567 | 0.04950 / 0.05778 | 0.03855 |
| Signed 8 | 40 ms | 67.91% | 0.03559 / 0.05116 | 0.02930 / 0.02958 | 0.02629 |
| Signed 32 | 0 ms | 75.37% | 0.03140 / 0.07567 | 0.04595 / 0.05778 | 0.03058 |
| Signed 32 | 40 ms | 71.42% | 0.02612 / 0.05116 | 0.02822 / 0.02958 | 0.02178 |

## What remains unexplained?

The models handle the histories they create in these worlds. The
other study also changes the mechanisms, sensors, reward functions,
duration and failure resets. This experiment cannot isolate those
differences. It reuses development fits and simulation seeds. The
same physical prefix can appear in several comparisons.

**Next test.** Repeat the same four-observer comparison on the seven
evaluation bodies. First compare reward at the same 10.24 s duration,
then at 20 s. Record resets and preserve all pending motor requests in
every fork. If a body loses the short advantage before a reset, compare
motion and reward errors separately on its visited histories.

## Reproduce

The [saved data](./data/reached-states.json) have one row per `cells`
entry. Each row begins with `paths`, followed by one `metrics` vector
per model in `drivers` order. Only live histories append `live_extra`.
The [report](../../lab/continual/attention/reached_results.py) checks all
checkpoint hashes, matched branch controls and request statistics.

```sh
.venv/bin/python -m lab.continual.attention.reached_results --check
.venv/bin/python -m unittest lab.tests.test_attention_reached
```

The [evaluation](../../lab/continual/attention/reached_study.py) uses the
[matched simulator forks](../../lab/continual/attention/reached.py) and
the existing files in `lab/.cache/r7/motion`. Run from the project root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 11 .venv/bin/python -m lab.continual.attention.reached_study --jobs 3 --output research/round-7/data/reached-states.json
.venv/bin/python -m lab.continual.attention.reached_results
```
