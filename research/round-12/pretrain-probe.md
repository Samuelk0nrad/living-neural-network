# Can the controller still predict what a motor does?

[Physics budget](pretrain-scale.md) · [Test design](physics-sprint-design.md) · [Round 12](README.md)

Longer physics practice improved the pooled single-motor prediction in all eight training pairs. After goal training, all sixteen pooled forecasts scored below the zero-effect baseline. Online practice recovered part of the accuracy. The two budgets looked much closer by this stage.

A pulse changes one anonymous motor from −0.7 to +0.7 for 40 ms with all other commands zero. The model and simulator each compare two branches of the same state after 16 random commands. There is no physical time between the two private queries. The history is imposed even on a controller that would have chosen different commands.

## Single-motor prediction at each checkpoint

Short and long mean 2,048 and 8,192 physics updates. Each cell gives the mean over the same eight training fits. The count compares long to short within fit. Zero skill matches always predicting no effect. Skill is one minus squared prediction error divided by squared physical effect. Gain is predicted RMS divided by actual RMS. A gain of one has the right scale. The direction fraction weights each sign by the size of the actual effect and gives ties half credit.

| Stage | Family | Short skill | Long skill | Better fits | Short gain | Long gain | Short direction | Long direction |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Physics | Pooled | 0.599 | 0.697 | 8/8 | 0.897 | 0.995 | 0.914 | 0.936 |
| Physics | Simple | 0.671 | 0.747 | 8/8 | 0.919 | 1.017 | 0.945 | 0.960 |
| Physics | Mechanism | -0.059 | -0.074 | 4/8 | 1.227 | 1.314 | 0.844 | 0.864 |
| Physics | Arm | 0.604 | 0.744 | 8/8 | 0.825 | 0.930 | 0.892 | 0.926 |
| Physics | Planar flight | 0.530 | 0.572 | 7/8 | 1.039 | 1.088 | 0.943 | 0.958 |
| Physics | 3D thrust | -3.492 | -4.476 | 1/8 | 2.198 | 2.439 | 0.845 | 0.866 |
| Goals | Pooled | -1.178 | -2.123 | 2/8 | 1.181 | 1.556 | 0.710 | 0.719 |
| Goals | Simple | -0.322 | -0.708 | 2/8 | 0.729 | 0.985 | 0.700 | 0.687 |
| Goals | Mechanism | -36.436 | -55.133 | 2/8 | 5.724 | 7.181 | 0.596 | 0.639 |
| Goals | Arm | -0.385 | -0.749 | 2/8 | 0.779 | 1.025 | 0.784 | 0.772 |
| Goals | Planar flight | -3.017 | -5.064 | 1/8 | 1.855 | 2.423 | 0.669 | 0.716 |
| Goals | 3D thrust | -58.703 | -103.619 | 1/8 | 7.572 | 10.179 | 0.593 | 0.662 |
| Online | Pooled | 0.059 | 0.069 | 5/8 | 0.269 | 0.387 | 0.789 | 0.813 |
| Online | Simple | 0.071 | 0.110 | 5/8 | 0.180 | 0.259 | 0.748 | 0.806 |
| Online | Mechanism | -1.290 | -2.909 | 0/8 | 1.217 | 1.780 | 0.627 | 0.682 |
| Online | Arm | 0.089 | 0.134 | 6/8 | 0.179 | 0.263 | 0.876 | 0.880 |
| Online | Planar flight | 0.063 | 0.032 | 5/8 | 0.450 | 0.621 | 0.794 | 0.794 |
| Online | 3D thrust | -2.188 | -5.039 | 0/8 | 1.648 | 2.377 | 0.682 | 0.673 |

## What the pooled score hides

The pooled score sums errors across sensor values within a fit. Large responses dominate it. The 3D rotor simulation showed overprediction even immediately after physics practice. For the longer schedule after online practice, the pooled gain is below one and the 3D gain is above two. One global multiplier could make either side worse.

As a control, exchange the complete recurrent state between lives before asking the question. Compare this with ordinary single pulses, reversing a whole vector of commands, and predicting the next reading change.

| Stage | Budget | Single | Exchanged memory | Whole vector | Next change |
|---|---|---:|---:|---:|---:|
| Physics | Short | 0.5985 | -0.7913 | 0.6234 | 0.5326 |
| Physics | Long | 0.6973 | -0.9532 | 0.7161 | 0.5700 |
| Goals | Short | -1.1780 | -1.4795 | -1.2151 | -5.9361 |
| Goals | Long | -2.1229 | -2.5798 | -2.1529 | -6.2983 |
| Online | Short | 0.0587 | -0.0793 | 0.0599 | 0.1495 |
| Online | Long | 0.0690 | -0.1653 | 0.0542 | 0.1501 |

These measurements use the existing forecast output. They cannot distinguish a stale output from loss of information in the recurrent state. They also cannot establish why reward declined. The 3D test has 14 channels, four motors and two extra oscillators. It is separate from the public 38-channel quad.

## Reproduction

This exploratory check followed the registered [control comparison](pretrain-scale-design.md). Each fit uses a fresh block of 48 lives per family, reused across both budgets and all three stages. Seeds start at 2,377,001 and increase by two per fit. Within each fit the commands, sensor noise and environments are paired. The [eight records](local-study/pretraining/) include checkpoint digests, the protocol, family counts and measurements.

Run the command below in the training environment to regenerate the scores and compare every field.

```sh
python -m lab.continual.loop.pretrain_probe --replay
```
