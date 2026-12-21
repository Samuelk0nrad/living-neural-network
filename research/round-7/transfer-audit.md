# Why does longer history lose reward on the seven evaluation bodies?

**Better predictions of movement did not reliably identify the commands
that earn more reward.** More history reduced average motion error and
regret on known distance objectives in every fit at both timings for
both model types. Yet accuracy ranking commands by the body's actual
reward fell in all four comparisons. The rover lost the most reward and
was also an exception to the improvement in motion prediction.

The [protocol](transfer-audit-protocol.md) was locked at `e9c8fb5`.
All 1,344 visits reproduced the [saved scores and failure counts](./data/motion.json)
exactly. Compare the same [long-visit models](motion.md) reading 32
past movements versus eight, keeping their reward window at eight.
Each figure averages six paired fits. Counts in parentheses show how
many fits improved. These are reused development starts, with no new
selection or training.

## Did the longer test cause the reversal?

Reward columns give the change in mean reward. Higher is better.
Failure columns count events over all visits, eight-history model first
and 32-history model second. The shorter duration matches the
[generated-world test](reached-states.md).

| Model | Delay | Reward, 10.24 s | Reward, 20 s | Failures, 10.24 s | Failures, 20 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention | 0 ms | -0.08061 (0/6) | -0.06579 (0/6) | 392 / 381 | 810 / 774 |
| Attention | 40 ms | -0.08914 (1/6) | -0.12523 (0/6) | 415 / 401 | 828 / 798 |
| Signed | 0 ms | -0.05377 (0/6) | -0.07549 (0/6) | 389 / 371 | 807 / 766 |
| Signed | 40 ms | -0.11746 (0/6) | -0.13942 (0/6) | 416 / 401 | 833 / 796 |

The loss is already present at 10.24 s. The longer models recorded
fewer total failures in each comparison. A simple increase in crash
count cannot account for their lower reward.

## Which bodies account for the difference?

Reward changes show **0 ms / 40 ms**. The final three columns show
**attention / signed** changes pooled over both timings. A lower
motion error or proxy regret is better. A higher rank percentage is
better. Rank changes are percentage-point differences.

| Body | Attention, 20 s reward | Signed, 20 s reward | Motion error | Proxy regret | Native rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | -0.1356 / -0.3338 | -0.1146 / -0.2260 | -0.01151 / -0.00795 | -0.00825 / +0.00148 | -3.08% / -3.21% |
| Reaching arm | -0.0071 / -0.0781 | -0.0259 / -0.0529 | -0.02485 / -0.01926 | -0.02183 / -0.01899 | -0.94% / -0.81% |
| Planar drone | +0.0107 / +0.0152 | +0.0092 / +0.0005 | -0.00220 / -0.00413 | -0.00742 / -0.00771 | +0.08% / +0.67% |
| Cart and pole | +0.1084 / +0.0685 | +0.1404 / +0.1244 | -0.00638 / -0.00513 | -0.01683 / -0.01593 | +4.68% / +3.89% |
| Tracker | -0.0350 / -0.2462 | -0.1182 / -0.1972 | -0.02681 / -0.02337 | -0.01826 / -0.01725 | -5.01% / -5.08% |
| Quadcopter | -0.0262 / -0.0020 | -0.0181 / -0.0229 | +0.00035 / -0.00175 | -0.00406 / -0.00693 | -1.01% / -0.41% |
| Rover | -0.3758 / -0.3002 | -0.4013 / -0.6019 | +0.00161 / +0.00220 | +0.00529 / +0.00522 | -7.70% / -9.23% |

The rover exposes only two offset readings and hides its heading. Its
motion error and proxy regret worsened at both timings. On the tracker,
motion error fell but native ranking got worse. The cart and pole gained
reward at both timings. Even setting the rover aside after seeing these
results, mean 20 s reward over the other six bodies changed by
-0.0551 for attention and -0.0418 for signed weighting.

## Which part of the prediction changed?

After 32 and 128 real commands, all four observers ranked the same menu
from the driver's complete history. Every command was tried twice on its
own copy of the physical state, including any pending motor request.
Regret is the loss against the best choice over 160 ms. **Negative
changes in regret are improvements.**

Swap the two models' predicted readings offline. The motion part is the
change in regret from substituting longer-history motion, averaged over
the two readouts. The readout part does the reverse. Their sum recovers
the native change. The two components trained together and may interact.

| Model | Delay | Native regret | Motion part | Readout part | Eligible regret | Proxy regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Attention | 0 ms | +0.00018 (3/6) | +0.00004 (3/6) | +0.00014 (3/6) | +0.00269 (2/6) | -0.01206 (6/6) |
| Attention | 40 ms | +0.00036 (2/6) | +0.00048 (2/6) | -0.00013 (4/6) | +0.00219 (2/6) | -0.00833 (6/6) |
| Signed | 0 ms | -0.00097 (4/6) | -0.00082 (5/6) | -0.00016 (3/6) | +0.00128 (3/6) | -0.00844 (6/6) |
| Signed | 40 ms | +0.00157 (1/6) | +0.00132 (1/6) | +0.00024 (2/6) | +0.00358 (0/6) | -0.00874 (6/6) |

The movement and readout changes have mixed signs. Absolute changes in
short-term regret are small relative to the 20 s reward losses. The
proxy scores use the known distance formula described below. They
measure the usefulness of motion predictions for a different objective.

Eligible regret uses only menus with a reward difference, no fall or
crash in the preceding 32 commands and none in any measured branch.
Pool these menus within each fit before averaging fits. Flags may overlap.

| Delay | Menus | Flat | Recent failure | Branch failure | Eligible |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 ms | 1344 | 291 | 499 | 73 | 832 |
| 40 ms | 1344 | 300 | 554 | 68 | 780 |

## What if sensor movement were known?

Rank and regret compare the normal forecast with the result of supplying
the **measured** endpoints to that model's readout offline. Endpoints
cannot fully represent a reward averaged over four ticks or a hidden
reset. This check is neither a usable policy nor an upper bound.

The proxy replaces the entire readout offline with four known distance
scores on pairs of visible wires. Apply each score to predicted and
measured endpoints. Compare its regret with random choice on those
same objectives. These wires can have little connection with the native
goal. Neither the actual endpoints nor proxy scores entered the live
controller. Motion and reward gap errors compare effects relative to zero
drive, alongside a null prediction of no effect.

| Model | Delay | Motion / null RMSE | Gap / null RMSE | Rank / measured | Regret / measured | Proxy / random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Attention 8 | 0 ms | 0.09736 / 0.12219 | 0.07637 / 0.05498 | 61.57% / 67.28% | 0.03451 / 0.02886 | 0.05349 / 0.13467 |
| Attention 8 | 40 ms | 0.06951 / 0.08631 | 0.04741 / 0.02942 | 58.97% / 64.35% | 0.01880 / 0.01651 | 0.03641 / 0.08965 |
| Attention 32 | 0 ms | 0.08516 / 0.12219 | 0.07785 / 0.05498 | 59.75% / 68.11% | 0.03469 / 0.02764 | 0.04143 / 0.13467 |
| Attention 32 | 40 ms | 0.06199 / 0.08631 | 0.05569 / 0.02942 | 57.08% / 64.91% | 0.01916 / 0.01646 | 0.02809 / 0.08965 |
| Signed 8 | 0 ms | 0.09441 / 0.12219 | 0.07486 / 0.05498 | 62.05% / 67.88% | 0.03497 / 0.02826 | 0.05013 / 0.13467 |
| Signed 8 | 40 ms | 0.06904 / 0.08631 | 0.04706 / 0.02942 | 59.66% / 65.03% | 0.01792 / 0.01623 | 0.03575 / 0.08965 |
| Signed 32 | 0 ms | 0.08504 / 0.12219 | 0.07877 / 0.05498 | 59.70% / 68.21% | 0.03400 / 0.02703 | 0.04169 / 0.13467 |
| Signed 32 | 40 ms | 0.06147 / 0.08631 | 0.05672 / 0.02942 | 57.96% / 65.26% | 0.01948 / 0.01539 | 0.02701 / 0.08965 |

Using measured readings improved average rank for each model and
timing. The longer model's readout also gave slightly lower mean regret
than the shorter one with these measurements. That weakens a simple
explanation in which the longer model only learned a worse readout.
Every model's reward gap error exceeded the no-effect error despite
ranking more than half of all pairs correctly.

## Where did command choices change?

The three numbers for each method are the change in native regret and
its motion and readout contributions, respectively. Random cost is the
regret from uniform choice among proposals.

| Body | Delay | Attention, regret / motion / readout | Signed, regret / motion / readout | Random cost |
| --- | ---: | ---: | ---: | ---: |
| Telescoping arm | 0 ms | +0.00090 / +0.00452 / -0.00362 | +0.00212 / +0.00381 / -0.00169 | 0.04688 |
| Telescoping arm | 40 ms | -0.00088 / -0.00006 / -0.00082 | -0.00117 / -0.00084 / -0.00032 | 0.01716 |
| Reaching arm | 0 ms | +0.00049 / +0.00028 / +0.00021 | -0.00620 / -0.00499 / -0.00121 | 0.12927 |
| Reaching arm | 40 ms | +0.00776 / +0.00767 / +0.00009 | +0.01015 / +0.00984 / +0.00031 | 0.07862 |
| Planar drone | 0 ms | -0.00208 / -0.00151 / -0.00057 | -0.00357 / -0.00329 / -0.00028 | 0.01507 |
| Planar drone | 40 ms | +0.00160 / +0.00044 / +0.00115 | +0.00064 / -0.00041 / +0.00105 | 0.00382 |
| Cart and pole | 0 ms | -0.00944 / -0.01123 / +0.00179 | -0.00869 / -0.00894 / +0.00025 | 0.03397 |
| Cart and pole | 40 ms | -0.00839 / -0.00982 / +0.00143 | -0.00513 / -0.00545 / +0.00032 | 0.01814 |
| Tracker | 0 ms | +0.00704 / +0.00230 / +0.00474 | +0.00368 / +0.00076 / +0.00292 | 0.08742 |
| Tracker | 40 ms | -0.00061 / +0.00139 / -0.00200 | +0.00221 / +0.00165 / +0.00057 | 0.04500 |
| Quadcopter | 0 ms | -0.00179 / -0.00118 / -0.00060 | -0.00234 / -0.00204 / -0.00030 | 0.00120 |
| Quadcopter | 40 ms | -0.00000 / -0.00000 / -0.00000 | +0.00053 / +0.00026 / +0.00027 | 0.00043 |
| Rover | 0 ms | +0.00613 / +0.00709 / -0.00096 | +0.00817 / +0.00895 / -0.00079 | 0.04025 |
| Rover | 40 ms | +0.00302 / +0.00376 / -0.00074 | +0.00372 / +0.00423 / -0.00051 | 0.02481 |

The delayed reaching arm and the rover show higher regret mainly when
substituting longer-history motion forecasts. On the cart and pole that
substitution helps. These averages allow different effects across bodies
to cancel. They cannot establish a single cause of the transfer loss.

The first four rows below condition on which controller generated the
history. The last two change the checkpoint and pool all drivers.
These checks use 21 proposals, versus 19 at the main checkpoints.
Only nine commands are available at the first check.

| History | Attention, 0 ms | Attention, 40 ms | Signed, 0 ms | Signed, 40 ms |
| --- | ---: | ---: | ---: | ---: |
| Attention 8 | -0.00099 (3/6) | +0.00094 (2/6) | -0.00069 (4/6) | +0.00269 (1/6) |
| Attention 32 | +0.00190 (2/6) | -0.00094 (4/6) | -0.00011 (2/6) | -0.00018 (2/6) |
| Signed 8 | +0.00330 (3/6) | -0.00093 (3/6) | +0.00071 (2/6) | +0.00108 (1/6) |
| Signed 32 | -0.00350 (5/6) | +0.00236 (2/6) | -0.00381 (4/6) | +0.00267 (1/6) |
| All after 9 | +0.00000 (3/6) | -0.00021 (3/6) | -0.00041 (3/6) | -0.00016 (3/6) |
| All after 223 | +0.00504 (1/6) | +0.00205 (2/6) | +0.00173 (3/6) | +0.00311 (1/6) |

## Does releasing the command after 80 ms change the answer?

Every observer's preferred command runs once, followed by the same
frozen Original controller replanning from the actual branch feedback.
Reward differences include the first command. Higher is better for
reward. The last column changes the fraction of continuations with a
failure, where lower is better. The hold column repeats the initial
command for a second interval.

| Model | Delay | First 80 ms | Hold 160 ms | Replan 160 ms | Replan 800 ms | Failure chance, 800 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Attention | 0 ms | +0.00020 (3/6) | -0.00018 (3/6) | +0.00038 (4/6) | +0.00000 (3/6) | -0.00818 (5/6) |
| Attention | 40 ms | -0.00049 (2/6) | -0.00036 (2/6) | -0.00051 (2/6) | +0.00167 (3/6) | +0.00446 (1/6) |
| Signed | 0 ms | +0.00051 (4/6) | +0.00097 (4/6) | +0.00082 (4/6) | -0.00420 (1/6) | -0.00446 (4/6) |
| Signed | 40 ms | -0.00062 (1/6) | -0.00157 (1/6) | -0.00156 (1/6) | +0.00475 (3/6) | -0.00074 (2/6) |

The small 800 ms changes have inconsistent signs across fits. Giving
the Original controller responsibility for later decisions tests the
first choice under one continuation. It does not measure how errors
accumulate under the longer model's own subsequent decisions.

**Next test.** At the same example and update budget, vary hidden
orientation and turning dynamics across generated worlds. Independently
vary whether reward is measured at the endpoint or averaged over physics
ticks. Compare the four combinations using the same anonymous signals
and no body-specific rules. Check short command rankings alongside
full visits. These data cannot tell which intervention will help.

## Reproduce

The [data](./data/transfer-audit.json) group fits by body. Each entry
in `groups` order contains the individual visits, then shared scores and
observer scores by checkpoint. Each checkpoint averages four starts.
Columns are defined by `visits`, `shared` and `metrics`. Error columns
store squared errors. Take their root after pooling within a fit.
The [report](../../lab/continual/attention/transfer_audit_results.py)
checks visit identities, branch consistency and failure flags.

```sh
.venv/bin/python -m lab.continual.attention.transfer_audit_results --check
.venv/bin/python -m unittest lab.tests.test_attention_transfer_audit
```

The [runner](../../lab/continual/attention/transfer_audit_study.py) uses the
[matched copies](../../lab/continual/attention/transfer_audit.py) and the
frozen files in `lab/.cache/r7/motion`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 11 .venv/bin/python -m lab.continual.attention.transfer_audit_study --jobs 4 --output research/round-7/data/transfer-audit.json
.venv/bin/python -m lab.continual.attention.transfer_audit_results
```
