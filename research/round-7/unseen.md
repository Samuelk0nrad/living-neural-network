# Can a prediction test tell which model will control a new body?

These data describe all 108 [GPU fits](scale.md) on the same fresh
4,096 generated lives. The 32,768 forks span all four training
families, four layouts and both delays. We did this diagnostic
after seeing some control outcomes, including the poor performance
of the largest original predictor on fit 344. An initial check of 128
other lives used a different seed. Neither test affects selection.

## Which improvements carried over?

Compare the same seed across each indicated change. Count a control win
only when mean reward improved on the seven evaluation bodies with
ordinary motors and with a 40 ms delay. The two middle pairs of columns
show how often a prediction metric improved and how many of those gains
also won at both control timings. Lower loss and cost are better.
The same seeds recur across comparisons.

| Change | Pairs | Lower prediction loss | Also won both | Lower decision cost | Also won both | Won both in total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh vs replay | 18 | 12 | 2 | 9 | 1 | 3 |
| Small vs fresh | 18 | 17 | 12 | 18 | 13 | 13 |
| Medium vs small | 18 | 17 | 2 | 12 | 2 | 2 |
| Large vs medium | 18 | 15 | 5 | 10 | 3 | 7 |
| Largest vs large | 18 | 8 | 1 | 9 | 1 | 4 |
| Attention vs original | 36 | 36 | 9 | 36 | 9 | 9 |
| Signed vs original | 36 | 36 | 15 | 36 | 15 | 15 |
| Signed vs attention | 36 | 30 | 8 | 33 | 10 | 11 |

## What did the models predict?

The first loss is measured on the final 1,024 optimizer updates.
Validation applies the same two-step objective after freezing the model.
Motion, reward and reward advantage errors are root mean squared errors.
Motion compares changes in the original sensor units. Advantage is the
mean reward with a command held twice minus the mean with zero drive.
Correct counts choices between those two commands with half credit
for ties. Cost is lost reward relative to the better command.

The final two columns switch to actual control with Adaptive 8/16 and
a menu of 19 or 21 commands, averaged across six fits. The validation
loss uses the training setting of eight outcomes, penalty 0.01 and
no test-time calibration. A validation pair tests the generator's own
reward. In control, each evaluation body supplies its own objective.

| Model | Train | Validation | Motion | Reward | Advantage | Correct | Cost | Ordinary | 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| replay-original | 0.16366 | 0.16219 | 0.06972 | 0.08606 | 0.03482 | 77.11% | 0.004141 | +0.05919 | -0.07408 |
| replay-attention | 0.14388 | 0.14174 | 0.06483 | 0.08304 | 0.03398 | 79.38% | 0.003666 | +0.04339 | -0.05311 |
| replay-signed | 0.14026 | 0.13942 | 0.06424 | 0.08179 | 0.03367 | 80.58% | 0.003395 | +0.06060 | -0.00538 |
| fresh-original | 0.16576 | 0.16112 | 0.06943 | 0.08687 | 0.03463 | 77.10% | 0.004098 | +0.04099 | -0.10484 |
| fresh-attention | 0.14535 | 0.14141 | 0.06469 | 0.08307 | 0.03386 | 79.51% | 0.003643 | +0.04671 | -0.04628 |
| fresh-signed | 0.14191 | 0.13804 | 0.06387 | 0.08269 | 0.03353 | 80.64% | 0.003373 | +0.05073 | -0.02087 |
| small-original | 0.15073 | 0.15207 | 0.06727 | 0.08101 | 0.03376 | 79.39% | 0.003661 | +0.08968 | -0.05193 |
| small-attention | 0.13563 | 0.13388 | 0.06274 | 0.07875 | 0.03307 | 81.22% | 0.003242 | +0.06962 | -0.00353 |
| small-signed | 0.13238 | 0.13097 | 0.06207 | 0.07819 | 0.03281 | 81.68% | 0.003110 | +0.07597 | +0.01893 |
| medium-original | 0.14452 | 0.14232 | 0.06477 | 0.08066 | 0.03338 | 79.93% | 0.003535 | +0.07159 | -0.04055 |
| medium-attention | 0.13191 | 0.12945 | 0.06155 | 0.07812 | 0.03284 | 81.22% | 0.003201 | +0.06116 | +0.00194 |
| medium-signed | 0.12855 | 0.12798 | 0.06116 | 0.07763 | 0.03262 | 81.53% | 0.003106 | +0.07498 | -0.00596 |
| large-original | 0.14377 | 0.14165 | 0.06460 | 0.07988 | 0.03343 | 79.99% | 0.003496 | +0.08442 | +0.00118 |
| large-attention | 0.13064 | 0.12751 | 0.06093 | 0.07855 | 0.03279 | 81.36% | 0.003163 | +0.06126 | -0.00640 |
| large-signed | 0.12725 | 0.12424 | 0.06007 | 0.07787 | 0.03256 | 81.62% | 0.003106 | +0.06153 | +0.00728 |
| largest-original | 0.14486 | 0.14166 | 0.06427 | 0.08078 | 0.03355 | 80.11% | 0.003460 | +0.03405 | -0.07061 |
| largest-attention | 0.13078 | 0.12749 | 0.06071 | 0.07869 | 0.03295 | 81.10% | 0.003203 | +0.03902 | -0.01743 |
| largest-signed | 0.12868 | 0.12552 | 0.06021 | 0.07842 | 0.03266 | 81.22% | 0.003164 | +0.03328 | -0.02464 |

## Why look at the million-weight model?

Fit 344 prompted this diagnostic. The first six rows compare the same
algorithm across different training seeds. The final row uses the same
training seed and starts as 344 with fewer weights.

| Model | Train | Validation | Motion | Reward | Advantage | Correct | Cost | Ordinary | 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,079,610 · 340 | 0.14501 | 0.14861 | 0.06518 | 0.08477 | 0.03365 | 79.94% | 0.003464 | +0.07154 | -0.00015 |
| 1,079,610 · 341 | 0.14712 | 0.13891 | 0.06391 | 0.07959 | 0.03359 | 80.13% | 0.003494 | +0.08399 | -0.04619 |
| 1,079,610 · 342 | 0.14461 | 0.13943 | 0.06413 | 0.07878 | 0.03318 | 80.52% | 0.003361 | +0.08015 | -0.03999 |
| 1,079,610 · 343 | 0.14372 | 0.13739 | 0.06344 | 0.07839 | 0.03365 | 80.17% | 0.003460 | +0.13337 | +0.01450 |
| 1,079,610 · 344 | 0.14440 | 0.14088 | 0.06412 | 0.08044 | 0.03356 | 80.13% | 0.003457 | -0.27575 | -0.33490 |
| 1,079,610 · 345 | 0.14432 | 0.14473 | 0.06480 | 0.08252 | 0.03364 | 79.79% | 0.003527 | +0.11097 | -0.01695 |
| 277,818 · 344 | 0.14371 | 0.13871 | 0.06393 | 0.08000 | 0.03335 | 80.26% | 0.003467 | +0.04479 | -0.05741 |

Ordinary scores on the four identical starts for fit 344.

| Body | 1,079,610 | 277,818 | Difference |
| --- | ---: | ---: | ---: |
| Telescoping arm | -0.2684 | +0.4774 | -0.7458 |
| Reaching arm | -0.2473 | +0.0173 | -0.2646 |
| Planar drone | -0.8814 | -0.8743 | -0.0071 |
| Cart and pole | -0.1893 | -0.0208 | -0.1686 |
| Tracker | +0.6272 | +0.6623 | -0.0351 |
| Quadcopter | -0.5098 | -0.5233 | +0.0136 |
| Rover | -0.4612 | +0.5749 | -1.0361 |

By decision cost this file ranked 2 of six among the largest
original predictors. A small prediction error on the generator alone is
insufficient to certify performance on a different body. The control
comparisons also change the states visited, so they cannot isolate the
cause of a poor run.

The measurements use the exported weights in double precision on CPU.
The validation seed is 732311. [Archive](data/unseen.json) ·
[Calculation](../../lab/continual/attention/unseen.py) · [Reproduction](reproduce.md)
