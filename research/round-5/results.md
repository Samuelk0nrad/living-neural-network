# Round 5 · All measurements

These tables are computed from the [saved trials](./data) by the
[report code](../../lab/continual/report.py). See the [decisions](README.md)
and [reproduction guide](reproduce.md). Higher reward is better within
a body. Lower prediction error and fewer crashes are better. A paired
win requires a strictly higher score. Each difference is computed before
rounding. The same starting weights serve several trials. Read the
training-seed columns as replications, without treating individual
decisions as independent evidence. The [additional experiments](comparisons.md)
include the rover and new controls for memory, reward and prediction.

## A · What changed when the learner came back?

The [confirmation](confirmation.md) uses 48 paired two-minute lives per
condition and route. Six training initializations each contribute eight
lives. The five-second mean reward of the three returns is the primary
outcome. Each of the two first-body returns counts once. The second body
returns once. The third body is the raw drone. Crashes are per drone visit.

The gap is the returning learner's reward minus the reward of a private
copy that skipped intervening experience. A negative gap means lost
control. Source change is the final minus initial prediction error on
fresh examples of the original training distribution. Positive means
some prediction accuracy was lost. All errors are root mean squared errors
unless noted otherwise.

### Ordinary arm, delayed arm and drone

| Model / update | First A | First B | Return A | Return B | Return A again | Return mean | Gap | Crashes | Source change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base/frozen | −0.064 | −0.230 | −0.014 | −0.172 | −0.142 | −0.110 | −0.033 | 14.19 | +0.000 |
| base/online | +0.001 | −0.548 | −0.166 | −0.508 | −0.338 | −0.337 | −0.213 | 14.23 | +0.028 |
| base/slow | −0.011 | −0.468 | +0.052 | −0.432 | −0.167 | −0.182 | −0.171 | 14.35 | +0.009 |
| base/fast_only | −0.017 | −0.250 | −0.036 | −0.238 | −0.113 | −0.129 | −0.152 | 13.90 | +0.001 |
| scratch/online | −0.096 | −0.711 | −0.320 | −0.684 | −0.524 | −0.509 | −0.249 | 14.42 | −0.002 |
| gated/slow | −0.121 | −0.500 | −0.111 | −0.507 | −0.199 | −0.272 | −0.204 | 14.75 | +0.003 |
| switch_gru/slow | +0.036 | −0.359 | +0.254 | −0.430 | +0.071 | −0.035 | −0.090 | 14.25 | +0.003 |

Each numbered column is one training seed. The last row compares the two GRUs directly with matched update rules.

| Difference | Mean | Wins | 20 | 21 | 22 | 23 | 24 | 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base/online vs frozen | −0.228 | 9/48 | −0.176 | −0.288 | −0.266 | −0.262 | −0.107 | −0.267 |
| base/slow vs frozen | −0.073 | 16/48 | −0.022 | −0.125 | −0.099 | −0.066 | +0.022 | −0.146 |
| base/fast_only vs frozen | −0.019 | 22/48 | +0.061 | −0.010 | −0.169 | −0.010 | +0.046 | −0.033 |
| scratch/online vs frozen | −0.400 | 8/48 | −0.468 | −0.529 | −0.406 | −0.372 | −0.347 | −0.276 |
| gated/slow vs frozen | −0.163 | 16/48 | −0.358 | −0.261 | −0.134 | −0.005 | −0.037 | −0.181 |
| switch_gru/slow vs frozen | +0.074 | 26/48 | +0.046 | +0.003 | +0.089 | +0.171 | +0.194 | −0.056 |
| Switch GRU vs ordinary GRU | +0.237 | 35/48 | +0.404 | +0.264 | +0.223 | +0.176 | +0.231 | +0.125 |

The following paired changes compare each returning learner with its own paused copy.

| Difference | Mean | Wins | 20 | 21 | 22 | 23 | 24 | 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base/frozen | −0.033 | 20/48 | +0.077 | −0.055 | −0.106 | −0.067 | −0.048 | +0.003 |
| base/online | −0.213 | 11/48 | −0.119 | −0.260 | −0.367 | −0.262 | −0.093 | −0.180 |
| base/slow | −0.171 | 11/48 | −0.142 | −0.255 | −0.157 | −0.151 | −0.146 | −0.173 |
| base/fast_only | −0.152 | 10/48 | −0.107 | −0.143 | −0.241 | −0.165 | −0.136 | −0.118 |
| scratch/online | −0.249 | 8/48 | −0.295 | −0.256 | −0.405 | −0.277 | −0.137 | −0.123 |
| gated/slow | −0.204 | 12/48 | −0.212 | −0.394 | −0.312 | −0.140 | −0.176 | +0.012 |
| switch_gru/slow | −0.090 | 10/48 | −0.121 | −0.136 | −0.135 | −0.084 | +0.000 | −0.067 |

### Tethered body, arm and drone

| Model / update | First A | First B | Return A | Return B | Return A again | Return mean | Gap | Crashes | Source change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base/frozen | +0.307 | −0.174 | +0.463 | −0.112 | +0.455 | +0.269 | −0.081 | 14.27 | +0.000 |
| base/online | +0.552 | −0.476 | +0.209 | −0.287 | −0.016 | −0.031 | −0.671 | 14.12 | +0.026 |
| base/slow | +0.458 | −0.510 | +0.770 | −0.313 | +0.503 | +0.320 | −0.285 | 14.65 | +0.010 |
| base/fast_only | +0.453 | −0.369 | +0.544 | −0.043 | +0.471 | +0.324 | −0.330 | 14.10 | +0.001 |
| scratch/online | +0.025 | −0.604 | −0.073 | −0.474 | −0.187 | −0.244 | −0.853 | 14.44 | −0.003 |
| gated/slow | +0.459 | −0.360 | +0.461 | −0.105 | +0.409 | +0.255 | −0.398 | 14.50 | +0.002 |
| switch_gru/slow | +0.383 | −0.355 | +0.686 | +0.105 | +0.598 | +0.463 | −0.240 | 14.35 | +0.002 |

Each numbered column is one training seed. The last row compares the two GRUs directly with matched update rules.

| Difference | Mean | Wins | 20 | 21 | 22 | 23 | 24 | 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base/online vs frozen | −0.300 | 10/48 | −0.284 | −0.387 | −0.391 | −0.142 | −0.205 | −0.393 |
| base/slow vs frozen | +0.051 | 26/48 | +0.117 | +0.017 | −0.180 | +0.206 | +0.203 | −0.057 |
| base/fast_only vs frozen | +0.055 | 29/48 | +0.033 | −0.103 | +0.015 | +0.172 | +0.160 | +0.054 |
| scratch/online vs frozen | −0.513 | 7/48 | −0.552 | −0.392 | −0.690 | −0.288 | −0.392 | −0.767 |
| gated/slow vs frozen | −0.014 | 22/48 | −0.038 | −0.161 | −0.009 | +0.271 | −0.021 | −0.126 |
| switch_gru/slow vs frozen | +0.194 | 35/48 | +0.151 | +0.148 | +0.129 | +0.440 | +0.286 | +0.012 |
| Switch GRU vs ordinary GRU | +0.208 | 37/48 | +0.189 | +0.308 | +0.138 | +0.168 | +0.307 | +0.138 |

The following paired changes compare each returning learner with its own paused copy.

| Difference | Mean | Wins | 20 | 21 | 22 | 23 | 24 | 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base/frozen | −0.081 | 15/48 | −0.145 | −0.032 | −0.026 | −0.137 | −0.111 | −0.034 |
| base/online | −0.671 | 1/48 | −0.493 | −0.798 | −0.762 | −0.753 | −0.585 | −0.635 |
| base/slow | −0.285 | 1/48 | −0.239 | −0.311 | −0.300 | −0.326 | −0.262 | −0.272 |
| base/fast_only | −0.330 | 0/48 | −0.350 | −0.426 | −0.286 | −0.423 | −0.269 | −0.228 |
| scratch/online | −0.853 | 0/48 | −0.909 | −0.709 | −0.991 | −0.697 | −0.755 | −1.057 |
| gated/slow | −0.398 | 2/48 | −0.353 | −0.524 | −0.413 | −0.400 | −0.418 | −0.281 |
| switch_gru/slow | −0.240 | 5/48 | −0.218 | −0.302 | −0.304 | −0.198 | −0.224 | −0.197 |

### Development · all learning configurations

Twelve matched lifetimes per configuration on the original route. The
first two columns of reward show initial visits, before any return.
Early reward covers the first five seconds. The penultimate column
gives prediction error at birth. A scratch model can improve this
number while still controlling the body poorly. These development
trials informed candidate selection.

| Model / update | Weights | First arm | First delayed | Return mean | Gap | Crashes | Source before | Source after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base/online | 3750 | −0.058 | −0.232 | −0.415 | −0.242 | 14.33 | 0.04103 | 0.06695 |
| base/frozen | 3750 | −0.053 | +0.001 | −0.167 | −0.075 | 14.33 | 0.04103 | 0.04103 |
| base/slow | 3750 | −0.105 | −0.285 | −0.149 | +0.002 | 14.00 | 0.04103 | 0.04902 |
| base/replay | 3750 | −0.056 | −0.297 | −0.213 | −0.085 | 14.08 | 0.04103 | 0.05871 |
| base/anchored | 3750 | −0.056 | −0.254 | −0.357 | −0.219 | 14.08 | 0.04103 | 0.06288 |
| base/adaptive | 3750 | −0.058 | −0.291 | −0.306 | −0.150 | 14.08 | 0.04103 | 0.06685 |
| long/frozen | 6822 | −0.255 | −0.368 | −0.248 | −0.048 | 14.17 | 0.04189 | 0.04189 |
| long/online | 6822 | −0.140 | −0.369 | −0.454 | −0.114 | 14.25 | 0.04189 | 0.06969 |
| long/slow | 6822 | −0.112 | −0.314 | −0.310 | −0.195 | 13.75 | 0.04189 | 0.04999 |
| matched/frozen | 3769 | −0.467 | −0.281 | −0.250 | −0.089 | 14.50 | 0.04278 | 0.04278 |
| matched/online | 3769 | −0.202 | −0.378 | −0.491 | −0.125 | 14.33 | 0.04278 | 0.06863 |
| matched/slow | 3769 | −0.372 | −0.284 | −0.266 | −0.180 | 13.67 | 0.04278 | 0.04798 |
| scratch/online | 3750 | −0.254 | −0.612 | −0.603 | −0.312 | 14.00 | 0.07308 | 0.07053 |
| scratch/slow | 3750 | −0.406 | −0.589 | −0.593 | −0.178 | 14.08 | 0.07308 | 0.06572 |
| rates/hyper | 3750 | −0.054 | −0.280 | −0.398 | −0.146 | 14.50 | 0.04103 | 0.07987 |
| rates/gate | 3750 | −0.079 | −0.405 | −0.367 | −0.095 | 14.25 | 0.04103 | 0.06299 |
| retention/rehearsal | 3750 | −0.081 | −0.322 | −0.211 | −0.152 | 13.92 | 0.04103 | 0.04940 |
| retention/importance | 3750 | −0.059 | −0.197 | −0.374 | −0.168 | 14.58 | 0.04103 | 0.06473 |
| recurrent/frozen | 1382 | −0.782 | −0.687 | −0.721 | +0.055 | 14.08 | 0.04470 | 0.04470 |
| recurrent/online | 1382 | −0.775 | −0.645 | −0.646 | −0.142 | 14.17 | 0.04470 | 0.06207 |
| recurrent/slow | 1382 | −0.759 | −0.615 | −0.603 | −0.020 | 14.00 | 0.04470 | 0.04737 |
| gated/frozen | 3750 | −0.104 | −0.356 | −0.316 | −0.141 | 15.17 | 0.04000 | 0.04000 |
| gated/online | 3750 | −0.027 | −0.338 | −0.453 | −0.202 | 14.42 | 0.04000 | 0.05952 |
| gated/slow | 3750 | −0.115 | −0.280 | −0.159 | −0.131 | 14.83 | 0.04000 | 0.04284 |
| base/fast_only | 3750 | −0.106 | −0.184 | −0.132 | −0.089 | 14.17 | 0.04103 | 0.04211 |
| base/consolidation | 3750 | −0.106 | −0.235 | −0.152 | −0.083 | 14.17 | 0.04103 | 0.04383 |
| base/learned_scalar | 3750 | −0.152 | −0.538 | −0.444 | −0.252 | 14.50 | 0.04103 | 0.08251 |
| base/learned_tensor | 3750 | −0.082 | −0.283 | −0.525 | −0.263 | 14.25 | 0.04103 | 0.08128 |
| switch_gru/frozen | 3750 | +0.028 | −0.073 | −0.189 | +0.041 | 14.75 | 0.04166 | 0.04166 |
| switch_gru/slow | 3750 | +0.064 | −0.018 | −0.058 | −0.137 | 14.00 | 0.04166 | 0.04415 |

The base model has eight transitions of history. Long uses sixteen,
matched uses sixteen with fewer hidden units. The GRU trained on switches
is called switch_gru. The table counts predictor parameters. The learned
gate has three additional coefficients, and fitted rates and Adam moments
are update state. All baseline runs used the reference pretraining data
except scratch. For the learned-rate conditions, each column below is
the fitted rate for one weight array, fixed during deployment.

| Seed and method | Input weights | Input bias | Output weights | Output bias |
| --- | ---: | ---: | ---: | ---: |
| 0 · learned_scalar | 0.00365982 | 0.00365982 | 0.00365982 | 0.00365982 |
| 0 · learned_tensor | 0.000143615 | 0.000105013 | 0.00365982 | 0.000102594 |
| 1 · learned_scalar | 0.00365982 | 0.00365982 | 0.00365982 | 0.00365982 |
| 1 · learned_tensor | 0.0001651 | 0.000101472 | 0.00365982 | 0.000102055 |
| 2 · learned_scalar | 0.00365982 | 0.00365982 | 0.00365982 | 0.00365982 |
| 2 · learned_tensor | 0.000206112 | 0.000101732 | 0.00365982 | 0.000101524 |

### New arrivals

Each position reports early reward of the experienced learner minus a
fresh copy of its original self on the same physical instance. Visit
one ties by construction. The mean is over visits two through six,
then over the 48 lives. Wins and ties count lives, not visits.

| Model / update | 2 | 3 | 4 | 5 | 6 | Mean | Wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base/online | −0.357 | −0.268 | −0.337 | −0.361 | −0.331 | −0.331 | 3/48 | 0 |
| base/slow | −0.175 | −0.382 | −0.361 | −0.213 | −0.221 | −0.271 | 1/48 | 0 |
| base/frozen | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0/48 | 48 |
| gated/slow | −0.125 | −0.198 | −0.110 | −0.160 | −0.059 | −0.130 | 15/48 | 0 |
| base/fast_only | −0.062 | −0.186 | −0.091 | −0.051 | +0.017 | −0.074 | 15/48 | 0 |
| base/consolidation | −0.074 | −0.244 | −0.121 | −0.080 | −0.178 | −0.139 | 12/48 | 0 |
| base/learned_scalar | −0.377 | −0.371 | −0.358 | −0.420 | −0.331 | −0.371 | 1/48 | 0 |
| base/learned_tensor | −0.341 | −0.414 | −0.387 | −0.373 | −0.248 | −0.353 | 1/48 | 0 |
| switch_gru/frozen | +0.085 | −0.036 | −0.018 | −0.054 | −0.018 | −0.008 | 23/48 | 0 |
| switch_gru/slow | −0.027 | −0.190 | −0.063 | −0.216 | −0.190 | −0.137 | 10/48 | 0 |
| gated/frozen | −0.017 | −0.137 | −0.043 | +0.032 | −0.027 | −0.039 | 19/48 | 0 |

| Difference | Mean | Wins | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base/online | −0.331 | 3/48 | −0.334 | −0.382 | −0.390 | −0.362 | −0.254 | −0.262 |
| base/slow | −0.271 | 1/48 | −0.229 | −0.359 | −0.248 | −0.283 | −0.264 | −0.240 |
| base/frozen | +0.000 | 0/48 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| gated/slow | −0.130 | 15/48 | −0.161 | −0.195 | −0.069 | −0.108 | −0.112 | −0.138 |
| base/fast_only | −0.074 | 15/48 | −0.099 | −0.103 | +0.001 | −0.091 | −0.088 | −0.067 |
| base/consolidation | −0.139 | 12/48 | −0.164 | −0.185 | −0.105 | −0.168 | −0.116 | −0.098 |
| base/learned_scalar | −0.371 | 1/48 | −0.427 | −0.397 | −0.250 | −0.452 | −0.370 | −0.334 |
| base/learned_tensor | −0.353 | 1/48 | −0.379 | −0.406 | −0.299 | −0.386 | −0.333 | −0.314 |
| switch_gru/frozen | −0.008 | 23/48 | −0.003 | +0.033 | −0.039 | −0.037 | −0.024 | +0.020 |
| switch_gru/slow | −0.137 | 10/48 | −0.145 | −0.259 | −0.037 | −0.057 | −0.211 | −0.115 |
| gated/frozen | −0.039 | 19/48 | −0.035 | +0.025 | +0.021 | −0.043 | −0.131 | −0.068 |

## B · Can it control unfamiliar interfaces?

### Confirmation · three bodies in one life

Each row averages 48 paired lives. Mean reward is computed over
whole visits to the named body and then over lives. A tethered body
with five readings and three motors was absent from training. The
arm and cart with a pole use all their native channels. No condition
receives a target index. A gap uses early rewards on returns compared
with the isolated copy. Falls are counted per 20-second cart visit.

| Method | Tether | Arm | Cart | Tether gap | Arm gap | Falls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| motion | +0.139 | −0.517 | −0.217 | −0.080 | −0.059 | 11.79 |
| motion_frozen | +0.183 | −0.456 | −0.216 | −0.085 | +0.024 | 11.81 |
| scratch | −0.673 | −0.855 | −0.331 | +0.043 | +0.035 | 13.04 |
| delta | −0.153 | −0.577 | −0.533 | −0.028 | +0.006 | 15.06 |
| temporary_varied | −0.001 | −0.472 | −0.362 | −0.112 | −0.047 | 13.38 |
| neutral | −0.752 | −0.786 | −0.093 | +0.000 | +0.000 | 10.56 |
| random | −0.632 | −0.816 | −0.307 | +0.000 | +0.000 | 12.85 |

The paired differences below compare the motion readout to sending zero commands and to leaving pretrained weights frozen.

| Difference | Mean | Wins | 20 | 21 | 22 | 23 | 24 | 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cable vs zero | +0.891 | 48/48 | +0.908 | +0.953 | +0.798 | +0.884 | +0.876 | +0.927 |
| cable vs frozen | −0.045 | 21/48 | +0.067 | +0.011 | −0.301 | −0.052 | −0.107 | +0.114 |
| arm vs zero | +0.269 | 45/48 | +0.121 | +0.288 | +0.378 | +0.208 | +0.322 | +0.300 |
| arm vs frozen | −0.061 | 18/48 | −0.016 | −0.019 | +0.015 | −0.160 | −0.112 | −0.071 |
| cartpole vs zero | −0.124 | 6/48 | −0.085 | −0.152 | −0.072 | −0.131 | −0.135 | −0.171 |
| cartpole vs frozen | −0.001 | 21/48 | −0.015 | −0.077 | −0.023 | +0.034 | +0.041 | +0.031 |

### Confirmation · reversing the goal on the tether

The physical observation function stays fixed. The hidden reward optimum
reverses after ten seconds. Both variants were trained on varied goals.
The endpoint is mean reward over seconds 10–20.

| Readings / motors | Readout | 10–15 s | 15–20 s | 10–20 s |
| --- | ---: | ---: | ---: | ---: |
| 2/2 | fixed | −0.101 | −0.082 | −0.091 |
| 2/2 | temporary | +0.270 | +0.701 | +0.486 |
| 5/3 | fixed | −0.159 | −0.227 | −0.193 |
| 5/3 | temporary | −0.281 | −0.117 | −0.199 |

| Difference | Mean | Wins | 20 | 21 | 22 | 23 | 24 | 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2/2 memory vs fixed | +0.577 | 47/48 | +0.609 | +0.448 | +0.647 | +0.544 | +0.586 | +0.629 |
| 5/3 memory vs fixed | −0.006 | 24/48 | +0.007 | +0.142 | +0.047 | +0.100 | −0.231 | −0.097 |

### Development · predicting changes

These errors use identical random commands for the original shared
reward-channel model and a persistence baseline that predicts no change.
Each result averages twelve 200-decision trials. Compare errors within
the same body. Different sensor units can dominate their pooled error.

| Body | Readings / motors | Sensor error | No change | Reward error | Stable reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| slide | 2/2 | 0.03685 | 0.09584 | 0.05740 | 0.09020 |
| lattice | 3/1 | 0.03984 | 0.06190 | 0.03911 | 0.05138 |
| rotors | 8/2 | 0.10685 | 0.16793 | 0.08277 | 0.13783 |
| contact | 5/4 | 0.10066 | 0.13209 | 0.05605 | 0.08270 |
| arm | 8/2 | 0.19206 | 0.24662 | 0.09703 | 0.10503 |
| raw_drone | 8/2 | 0.23571 | 0.24047 | 0.16133 | 0.16697 |
| cartpole | 5/1 | 0.17227 | 0.16708 | 0.51853 | 0.54840 |
| tracker | 4/2 | 0.09059 | 0.12893 | 0.04808 | 0.06432 |
| quad | 38/4 | 0.22608 | 0.22535 | 0.26269 | 0.26553 |

### Development · whole-visit control

The same 12 trials per body, using native rewards. Slow, frozen, online
and four steps refer to the first model predicting changes in reward.
Four steps uses slow updates. The known-target control sees the two goal
indices and is available only in the generator. All other planners use
two steps and 25 candidate commands.

| Body | Zero | Random | Scratch | Frozen | Online | Slow | Four steps | Known target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| slide | −0.664 | −0.548 | −0.421 | −0.462 | −0.426 | −0.454 | −0.446 | +0.636 |
| lattice | −0.577 | −0.585 | −0.235 | −0.141 | −0.090 | −0.134 | −0.114 | −0.027 |
| rotors | +0.021 | −0.094 | −0.187 | −0.238 | −0.215 | −0.234 | −0.208 | +0.540 |
| contact | −0.701 | −0.572 | −0.563 | −0.388 | −0.440 | −0.395 | −0.408 | +0.601 |
| arm | −0.767 | −0.803 | −0.811 | −0.543 | −0.573 | −0.524 | −0.538 | — |
| raw_drone | −0.761 | −0.837 | −0.855 | −0.882 | −0.878 | −0.881 | −0.874 | — |
| cartpole | −0.100 | −0.290 | −0.404 | −0.521 | −0.524 | −0.533 | −0.506 | — |
| tracker | −0.348 | −0.815 | −0.911 | −0.806 | −0.856 | −0.832 | −0.845 | — |
| quad | −0.257 | −0.479 | −0.504 | −0.549 | −0.538 | −0.515 | −0.519 | — |

The follow-up predicts absolute reward from predicted readings.
The motion version also sees the eight latest sensor changes.
The same initial states, proposal draws and exploration rules apply.
Actual command choices and later states can diverge.
Wins compare slow motion against zero motor input.

| Body | Absolute frozen | Absolute slow | Motion frozen | Motion slow | Gain vs zero | Wins | Crashes or falls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| slide | +0.558 | +0.561 | +0.533 | +0.552 | +1.216 | 12/12 | 0.00 |
| lattice | −0.224 | −0.101 | −0.107 | −0.111 | +0.466 | 11/12 | 0.00 |
| rotors | +0.065 | +0.069 | +0.159 | +0.158 | +0.136 | 10/12 | 0.00 |
| contact | +0.229 | +0.390 | +0.354 | +0.390 | +1.091 | 12/12 | 0.00 |
| arm | −0.548 | −0.573 | −0.386 | −0.367 | +0.400 | 10/12 | 0.00 |
| raw_drone | −0.799 | −0.818 | −0.836 | −0.831 | −0.070 | 4/12 | 11.67 |
| cartpole | −0.147 | −0.146 | −0.272 | −0.267 | −0.167 | 1/12 | 12.25 |
| tracker | −0.182 | −0.219 | +0.024 | +0.005 | +0.353 | 12/12 | 0.00 |
| quad | −0.497 | −0.501 | −0.517 | −0.496 | −0.238 | 0/12 | 10.00 |

### Development · switching native interfaces

The original reward-channel network moved from cart and pole to arm to
cart and pole to quadcopter to arm to cart and pole. These rows show
early reward in each visit and the three return gaps.

| Updates | Cart | Arm | Cart | Quad | Arm | Cart | Gap 1 | Gap 2 | Gap 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| slow | −0.445 | −0.638 | −0.526 | −0.468 | −0.443 | −0.529 | +0.018 | +0.034 | +0.009 |
| frozen | −0.448 | −0.545 | −0.564 | −0.472 | −0.444 | −0.559 | +0.012 | −0.016 | −0.001 |
| online | −0.415 | −0.401 | −0.534 | −0.472 | −0.656 | −0.498 | +0.038 | −0.025 | +0.068 |

### Development · reward memory and varied tasks

Fixed and temporary refer to the absence or presence of a fast regression
on the last eight real rewards. Varied changes the reward labels used
during pretraining. The shifted and reversal conditions share their first
half. Whole-visit rewards are shown except for the two columns after the
reversal. The original arm and tracker rewards are unchanged.

| Body / fit / updates | Centered | Shifted | Reversal | 10–15 s | 15–20 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| slide · fixed · slow | +0.561 | −0.124 | −0.130 | −0.116 | −0.096 |
| contact · fixed · slow | +0.390 | −0.178 | −0.126 | −0.021 | −0.076 |
| slide · fixed · frozen | +0.558 | −0.129 | −0.124 | −0.071 | −0.123 |
| contact · fixed · frozen | +0.229 | −0.227 | −0.129 | −0.010 | −0.007 |
| slide · fixed_varied · slow | +0.582 | −0.090 | −0.125 | −0.131 | −0.095 |
| contact · fixed_varied · slow | +0.338 | −0.172 | −0.131 | −0.099 | −0.059 |
| slide · fixed_varied · frozen | +0.537 | −0.153 | −0.158 | −0.126 | −0.145 |
| contact · fixed_varied · frozen | +0.300 | −0.176 | −0.126 | −0.080 | −0.031 |
| slide · temporary · slow | +0.556 | +0.368 | +0.313 | +0.109 | +0.542 |
| contact · temporary · slow | +0.261 | −0.292 | −0.269 | −0.198 | −0.260 |
| slide · temporary · frozen | +0.456 | +0.312 | +0.216 | +0.080 | +0.320 |
| contact · temporary · frozen | +0.166 | −0.288 | −0.174 | −0.171 | −0.025 |
| slide · temporary_varied · slow | +0.536 | +0.442 | +0.379 | +0.245 | +0.533 |
| contact · temporary_varied · slow | +0.067 | −0.163 | −0.148 | −0.203 | −0.032 |
| slide · temporary_varied · frozen | +0.429 | +0.375 | +0.299 | +0.246 | +0.433 |
| contact · temporary_varied · frozen | +0.048 | −0.192 | −0.269 | −0.307 | −0.286 |

| Fit / updates | Arm | Tracker |
| --- | ---: | ---: |
| fixed · frozen | −0.548 | −0.182 |
| fixed · slow | −0.573 | −0.219 |
| fixed_varied · frozen | −0.538 | −0.164 |
| fixed_varied · slow | −0.617 | −0.240 |
| temporary · frozen | −0.421 | −0.360 |
| temporary · slow | −0.495 | −0.371 |
| temporary_varied · frozen | −0.443 | −0.540 |
| temporary_varied · slow | −0.452 | −0.591 |

## C · What improved with scale?

Frozen weights and known goal channels. Source error is the average of
four family-specific root mean square errors. The test reward is native
to each body. Early reward spans five seconds. The scale study trained
a single two-sensor, two-motor layout. The count shown is trainable
weights including biases. Distinct transitions count each experience
once regardless of training repetitions.

### Confirmation · frozen models on the tether

| Condition | Weights | Transitions | Updates | Source error | Early | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| anchor | 3745 | 131072 | 8192 | 0.03155 | +0.613 | +0.828 |
| large | 20225 | 131072 | 8192 | 0.03117 | +0.611 | +0.830 |
| narrow | 3745 | 131072 | 8192 | 0.03366 | +0.619 | +0.845 |
| steps_16384 | 3745 | 524288 | 8192 | 0.03167 | +0.611 | +0.835 |

Differences compare early reward with the anchor. A method can win more paired lives but have a lower mean if its losses are larger.

| Difference | Mean | Wins | 20 | 21 | 22 | 23 | 24 | 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| large vs anchor | −0.001 | 32/48 | +0.018 | −0.017 | −0.005 | −0.022 | −0.008 | +0.025 |
| narrow vs anchor | +0.007 | 28/48 | +0.018 | −0.018 | −0.008 | +0.036 | −0.006 | +0.020 |
| steps_16384 vs anchor | −0.001 | 26/48 | +0.016 | +0.000 | −0.025 | −0.000 | −0.010 | +0.010 |

### Development · budgets and control

The anchor trains a width-48 model on a four-family mixture with randomized
coefficients. Small and large change only width. Narrow uses sliding bodies.
Fixed coefficients leave placement, orientation, topology and wiring free.
The steps rows match 8,192 updates using repeated data. The passes rows
match eight passes instead. Both series include the anchor.

| Condition | Weights | Episodes | Transitions | Passes | Updates | Source error | Arm early | Delayed early | Drone early | Drone crashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| anchor | 3745 | 4096 | 131072 | 8 | 8192 | 0.03076 | −0.051 | −0.262 | −0.932 | 13.50 |
| small | 737 | 4096 | 131072 | 8 | 8192 | 0.03248 | −0.082 | −0.258 | −0.929 | 13.17 |
| large | 20225 | 4096 | 131072 | 8 | 8192 | 0.03044 | −0.133 | −0.235 | −0.925 | 13.00 |
| fixed | 3745 | 4096 | 131072 | 8 | 8192 | 0.03196 | −0.359 | −0.139 | −0.924 | 13.50 |
| narrow | 3745 | 4096 | 131072 | 8 | 8192 | 0.03300 | +0.018 | −0.153 | −0.935 | 13.50 |
| narrow_fixed | 3745 | 4096 | 131072 | 8 | 8192 | 0.03417 | −0.276 | −0.105 | −0.935 | 13.83 |
| steps_256 | 3745 | 256 | 8192 | 128 | 8192 | 0.03323 | −0.082 | −0.272 | −0.934 | 13.33 |
| passes_256 | 3745 | 256 | 8192 | 8 | 512 | 0.03603 | −0.083 | −0.205 | −0.920 | 13.17 |
| steps_1024 | 3745 | 1024 | 32768 | 32 | 8192 | 0.03139 | −0.102 | −0.233 | −0.930 | 13.58 |
| passes_1024 | 3745 | 1024 | 32768 | 8 | 2048 | 0.03281 | −0.219 | −0.156 | −0.931 | 13.33 |
| steps_16384 | 3745 | 16384 | 524288 | 2 | 8192 | 0.03106 | −0.017 | −0.248 | −0.935 | 13.67 |
| passes_16384 | 3745 | 16384 | 524288 | 8 | 32768 | 0.03002 | −0.082 | −0.192 | −0.932 | 13.25 |

### Development · action effects and full visits

A copied world answers what would happen under the opposite command.
No copy is used for control or learning. Effect error measures the error
in the predicted difference between the two changes. In the delayed arm
the next reading cannot depend on the command just issued. Its true
immediate effect is zero. Low effect error there can indicate that the
model ignores the current motor rather than understanding the delay.

| arm | Full reward | Late reward | Prediction error | No change | Effect error | No effect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| anchor | +0.067 | +0.033 | 0.09389 | 0.09268 | 0.05915 | 0.08444 |
| small | +0.046 | +0.056 | 0.09279 | 0.09268 | 0.06276 | 0.08444 |
| large | +0.042 | +0.056 | 0.09413 | 0.09268 | 0.05836 | 0.08444 |
| fixed | −0.138 | −0.105 | 0.09788 | 0.09268 | 0.07405 | 0.08444 |
| narrow | +0.140 | +0.150 | 0.09158 | 0.09268 | 0.05783 | 0.08444 |
| narrow_fixed | −0.099 | −0.114 | 0.09351 | 0.09268 | 0.07225 | 0.08444 |
| steps_256 | +0.037 | +0.010 | 0.09521 | 0.09268 | 0.06283 | 0.08444 |
| passes_256 | +0.018 | +0.013 | 0.09917 | 0.09268 | 0.06158 | 0.08444 |
| steps_1024 | +0.003 | −0.108 | 0.09451 | 0.09268 | 0.06010 | 0.08444 |
| passes_1024 | −0.029 | −0.041 | 0.09791 | 0.09268 | 0.05912 | 0.08444 |
| steps_16384 | +0.071 | +0.071 | 0.09270 | 0.09268 | 0.05969 | 0.08444 |
| passes_16384 | +0.051 | +0.042 | 0.09127 | 0.09268 | 0.05933 | 0.08444 |

| delayed_arm | Full reward | Late reward | Prediction error | No change | Effect error | No effect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| anchor | −0.134 | −0.153 | 0.09688 | 0.09241 | 0.04101 | 0.00000 |
| small | −0.133 | −0.150 | 0.09735 | 0.09241 | 0.04281 | 0.00000 |
| large | −0.078 | −0.072 | 0.09697 | 0.09241 | 0.04135 | 0.00000 |
| fixed | −0.099 | −0.194 | 0.09707 | 0.09241 | 0.04472 | 0.00000 |
| narrow | −0.071 | −0.082 | 0.09433 | 0.09241 | 0.04015 | 0.00000 |
| narrow_fixed | +0.003 | +0.006 | 0.09212 | 0.09241 | 0.04032 | 0.00000 |
| steps_256 | −0.092 | −0.065 | 0.09820 | 0.09241 | 0.04542 | 0.00000 |
| passes_256 | −0.059 | −0.053 | 0.10604 | 0.09241 | 0.03515 | 0.00000 |
| steps_1024 | −0.175 | −0.234 | 0.09735 | 0.09241 | 0.04247 | 0.00000 |
| passes_1024 | −0.138 | −0.233 | 0.10208 | 0.09241 | 0.03911 | 0.00000 |
| steps_16384 | −0.129 | −0.146 | 0.09580 | 0.09241 | 0.04065 | 0.00000 |
| passes_16384 | −0.081 | −0.070 | 0.09465 | 0.09241 | 0.03897 | 0.00000 |

| raw_drone | Full reward | Late reward | Prediction error | No change | Effect error | No effect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| anchor | −0.896 | −0.856 | 0.11479 | 0.09528 | 0.04365 | 0.00794 |
| small | −0.897 | −0.863 | 0.11175 | 0.09528 | 0.04499 | 0.00794 |
| large | −0.889 | −0.851 | 0.11583 | 0.09528 | 0.04217 | 0.00794 |
| fixed | −0.898 | −0.865 | 0.11397 | 0.09528 | 0.03772 | 0.00794 |
| narrow | −0.896 | −0.859 | 0.10991 | 0.09528 | 0.03705 | 0.00794 |
| narrow_fixed | −0.900 | −0.862 | 0.10662 | 0.09528 | 0.03049 | 0.00794 |
| steps_256 | −0.886 | −0.836 | 0.11707 | 0.09528 | 0.04748 | 0.00794 |
| passes_256 | −0.892 | −0.851 | 0.12443 | 0.09528 | 0.02570 | 0.00794 |
| steps_1024 | −0.895 | −0.856 | 0.11548 | 0.09528 | 0.04399 | 0.00794 |
| passes_1024 | −0.895 | −0.856 | 0.12239 | 0.09528 | 0.03927 | 0.00794 |
| steps_16384 | −0.897 | −0.856 | 0.11338 | 0.09528 | 0.04304 | 0.00794 |
| passes_16384 | −0.899 | −0.864 | 0.11016 | 0.09528 | 0.03895 | 0.00794 |

## Development after confirmation

These [additional controls](integration.md) use the development families
and public bodies. They add no tuning trials on the tether.

### More readings or more motors?

Readings and motor counts change independently on the same physical
system. A zero command replaces the hidden third motor. The score is mean
reward in the ten seconds after reversal. Fixed and temporary share the
same varied training objectives. Each row has 24 paired trials.

| Body | Readings / motors | Fixed | Temporary | Difference | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| slide | 2/2 | −0.122 | +0.378 | +0.499 | 22/24 |
| slide | 2/3 | −0.135 | +0.331 | +0.466 | 23/24 |
| slide | 5/2 | −0.229 | −0.320 | −0.091 | 10/24 |
| slide | 5/3 | −0.211 | −0.329 | −0.118 | 6/24 |
| contact | 2/2 | −0.128 | +0.320 | +0.448 | 21/24 |
| contact | 2/3 | −0.138 | +0.284 | +0.422 | 22/24 |
| contact | 5/2 | −0.248 | −0.279 | −0.032 | 9/24 |
| contact | 5/3 | −0.267 | −0.320 | −0.053 | 10/24 |

Changes in the temporary fit's advantage at fixed counts are computed within each life. Columns 30–35 are training seeds.

| Difference | Mean | Wins | 30 | 31 | 32 | 33 | 34 | 35 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| slide · 5 vs 2 readings at 2 motors | −0.590 | 2/24 | −0.963 | −0.531 | −0.689 | −0.275 | −0.739 | −0.345 |
| slide · 5 vs 2 readings at 3 motors | −0.585 | 1/24 | −0.720 | −0.389 | −0.574 | −0.586 | −0.638 | −0.601 |
| slide · 3 vs 2 motors at 2 readings | −0.033 | 10/24 | −0.123 | −0.165 | −0.105 | +0.071 | −0.072 | +0.195 |
| slide · 3 vs 2 motors at 5 readings | −0.028 | 12/24 | +0.121 | −0.024 | +0.010 | −0.240 | +0.028 | −0.061 |
| contact · 5 vs 2 readings at 2 motors | −0.479 | 4/24 | −0.880 | −0.310 | −0.497 | −0.233 | −0.742 | −0.214 |
| contact · 5 vs 2 readings at 3 motors | −0.474 | 2/24 | −0.497 | −0.536 | −0.530 | −0.244 | −0.556 | −0.483 |
| contact · 3 vs 2 motors at 2 readings | −0.026 | 6/24 | −0.119 | +0.131 | −0.141 | −0.041 | −0.117 | +0.129 |
| contact · 3 vs 2 motors at 5 readings | −0.021 | 11/24 | +0.265 | −0.095 | −0.174 | −0.052 | +0.069 | −0.140 |

### Switching experience with the shared interface

The motion model receives the same targets, commands and current readings.
Only the preceding history changes. Each condition has 24 lives per route.
The paired difference uses early reward averaged over three returns.
The lab route starts on the arm. The generated route starts on the slide.

| Route / updates | Ordinary | Mixed | First A | First B | Return A | Return B | Return A again | Gap | Crashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| generated / fast_only | +0.294 | +0.285 | +0.066 | +0.151 | +0.265 | +0.309 | +0.280 | −0.054 | 0.00 |
| generated / frozen | +0.245 | +0.294 | +0.128 | +0.105 | +0.253 | +0.323 | +0.307 | −0.045 | 0.00 |
| generated / slow | +0.177 | +0.228 | +0.064 | +0.121 | +0.264 | +0.201 | +0.220 | −0.053 | 0.00 |
| lab / fast_only | −0.638 | −0.557 | −0.536 | −0.870 | −0.361 | −0.856 | −0.455 | −0.014 | 23.21 |
| lab / frozen | −0.639 | −0.583 | −0.502 | −0.887 | −0.400 | −0.856 | −0.492 | +0.002 | 23.21 |
| lab / slow | −0.612 | −0.605 | −0.550 | −0.876 | −0.468 | −0.847 | −0.500 | −0.005 | 22.71 |

First visits, individual returns, gaps and total crashes above use mixed training. Paired changes below compare mixed to ordinary training.

| Difference | Mean | Wins | 30 | 31 | 32 | 33 | 34 | 35 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| generated / fast_only | −0.010 | 10/24 | −0.163 | +0.050 | +0.075 | +0.018 | −0.062 | +0.024 |
| generated / frozen | +0.049 | 14/24 | −0.037 | −0.031 | +0.264 | +0.034 | +0.100 | −0.037 |
| generated / slow | +0.052 | 14/24 | +0.107 | +0.110 | +0.069 | −0.050 | +0.102 | −0.028 |
| lab / fast_only | +0.081 | 13/24 | −0.086 | +0.122 | +0.016 | +0.047 | +0.098 | +0.292 |
| lab / frozen | +0.057 | 14/24 | +0.169 | +0.006 | +0.073 | −0.024 | −0.037 | +0.152 |
| lab / slow | +0.007 | 12/24 | +0.019 | −0.038 | +0.034 | +0.003 | −0.208 | +0.233 |

### Learning to weight sensor histories

These 24 new paired trials per layout compare the same temporary
readout before and after adding a shared trainable weight for each
signal's contribution. Each cell reports the last ten seconds after
reversal. The same transformation applies to all wires.

| Body | Readings / motors | Uniform | Learned | Difference | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| slide | 2/2 | +0.468 | +0.476 | +0.008 | 16/24 |
| slide | 2/3 | +0.382 | +0.395 | +0.013 | 14/24 |
| slide | 5/2 | −0.122 | −0.023 | +0.099 | 17/24 |
| slide | 5/3 | −0.242 | −0.093 | +0.149 | 14/24 |
| lattice | 2/2 | +0.478 | +0.485 | +0.007 | 12/24 |
| lattice | 2/3 | +0.525 | +0.515 | −0.010 | 10/24 |
| lattice | 5/2 | −0.154 | +0.077 | +0.231 | 16/24 |
| lattice | 5/3 | −0.029 | +0.189 | +0.218 | 20/24 |
| rotors | 2/2 | +0.211 | +0.236 | +0.025 | 12/24 |
| rotors | 2/3 | +0.248 | +0.208 | −0.040 | 7/24 |
| rotors | 5/2 | −0.089 | +0.039 | +0.127 | 22/24 |
| rotors | 5/3 | −0.097 | +0.030 | +0.127 | 18/24 |
| contact | 2/2 | +0.450 | +0.511 | +0.061 | 20/24 |
| contact | 2/3 | +0.402 | +0.371 | −0.031 | 12/24 |
| contact | 5/2 | −0.167 | −0.018 | +0.149 | 18/24 |
| contact | 5/3 | −0.262 | −0.006 | +0.257 | 19/24 |

Within each life, average across both motor counts and all four bodies before comparing training seeds.

| Difference | Mean | Wins | 40 | 41 | 42 | 43 | 44 | 45 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 readings | +0.004 | 14/24 | +0.030 | +0.015 | +0.059 | −0.041 | −0.020 | −0.020 |
| 5 readings | +0.170 | 20/24 | +0.172 | +0.160 | +0.190 | +0.110 | +0.220 | +0.167 |

### Does it matter which wire gets each weight?

Six fresh models have frozen weights. The temporary fit still changes
on each observation. The same trained network either uses the gain on
the corresponding sensor, gives all of them the mean gain or rotates
the gains to other wires. Each of the 24 instances averages the four
development families. The target reverses at ten seconds. The score
covers seconds 10–20. Only the units on the three extra readings change.

| Extra readings | Aligned | Mean | Rotated |
| --- | ---: | ---: | ---: |
| ×1 | +0.054 | −0.157 | −0.161 |
| ×0.25 | −0.015 | +0.006 | −0.039 |

| Difference | Mean | Wins | 50 | 51 | 52 | 53 | 54 | 55 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ×1 vs mean | +0.212 | 22/24 | +0.111 | +0.251 | +0.198 | +0.315 | +0.226 | +0.168 |
| ×1 vs rotated | +0.215 | 21/24 | +0.061 | +0.236 | +0.221 | +0.359 | +0.179 | +0.235 |
| ×0.25 vs mean | −0.020 | 11/24 | −0.041 | +0.002 | −0.070 | −0.018 | −0.044 | +0.049 |
| ×0.25 vs rotated | +0.025 | 12/24 | −0.056 | +0.030 | +0.011 | +0.049 | −0.054 | +0.169 |

### Training with different units

These six new pairs of models have the same architecture and training
budget. Only the scale of the training readings changes. Each reversal
score averages the four development families in the final ten seconds.
Quarter divides the extras by four. Random changes all visible units.
The native scores average full 20-second visits without any change to
the public body. Both use frozen weights and update reward memory.

| Test units | Original training | Varied units | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| original | −0.015 | −0.038 | −0.024 | 11/24 |
| quarter | +0.029 | −0.001 | −0.031 | 11/24 |
| random | −0.199 | −0.147 | +0.052 | 15/24 |

| Public body | Zero | Original training | Varied units | Change | Wins | Wins vs zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm | −0.799 | −0.298 | −0.277 | +0.021 | 14/24 | 22/24 |
| raw_drone | −0.806 | −0.867 | −0.864 | +0.003 | 13/24 | 3/24 |
| cartpole | −0.104 | −0.432 | −0.380 | +0.052 | 14/24 | 0/24 |
| tracker | −0.358 | −0.235 | −0.344 | −0.109 | 5/24 | 12/24 |
| quad | −0.268 | −0.555 | −0.557 | −0.003 | 13/24 | 0/24 |

Mean paired differences compare varied units with the original training.

| Difference | Mean | Wins | 60 | 61 | 62 | 63 | 64 | 65 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | −0.024 | 11/24 | +0.051 | −0.039 | −0.092 | −0.043 | −0.021 | +0.002 |
| quarter | −0.031 | 11/24 | −0.016 | +0.053 | −0.050 | +0.112 | −0.174 | −0.110 |
| random | +0.052 | 15/24 | +0.141 | +0.010 | −0.051 | +0.054 | +0.186 | −0.027 |
| arm | +0.021 | 14/24 | −0.009 | −0.004 | −0.042 | +0.033 | +0.092 | +0.055 |
| raw_drone | +0.003 | 13/24 | −0.010 | +0.003 | −0.005 | +0.021 | +0.000 | +0.011 |
| cartpole | +0.052 | 14/24 | +0.086 | +0.047 | +0.031 | +0.105 | −0.019 | +0.060 |
| tracker | −0.109 | 5/24 | −0.059 | −0.069 | −0.221 | −0.127 | −0.013 | −0.165 |
| quad | −0.003 | 13/24 | −0.021 | +0.021 | −0.003 | +0.003 | −0.054 | +0.038 |

### Learned memory for every wire

The [joint study](integration.md#can-one-learner-combine-recurrence-and-flexible-wiring)
uses the same physical episodes, batch schedule, optimizer and two-step
search for all four models. Fixed history has 4,010 parameters. The
slightly narrower recurrent version has 4,002. Switch means that whole
action and response suffixes have been exchanged between episodes.
Each condition uses 24 matched lives from six new initializations.

On the lab route A is the arm, B the planar drone and C the tracker.
On the generated route A slides, B collides and C rotates. The reward
is the mean of the first five seconds of each visit. Each return counts
once. Gap compares the three returns with copies that skipped other
bodies. Crashes are per two-minute lifetime. The neutral row is shared
between the two update rules.

#### Lab route · slow weights

| Memory | Weights | A | B | A again | C | B again | A last | Returns | Gap | Crashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 4010 | −0.469 | −0.887 | −0.494 | −0.215 | −0.797 | −0.559 | −0.617 | −0.040 | 22.75 |
| fixed_switch | 4010 | −0.467 | −0.884 | −0.399 | −0.218 | −0.796 | −0.567 | −0.587 | −0.031 | 22.75 |
| learned | 4002 | −0.450 | −0.881 | −0.486 | −0.275 | −0.789 | −0.614 | −0.629 | −0.006 | 24.00 |
| learned_switch | 4002 | −0.574 | −0.875 | −0.470 | −0.295 | −0.824 | −0.452 | −0.582 | +0.024 | 24.29 |
| neutral | 0 | −0.772 | −0.861 | −0.792 | −0.461 | −0.802 | −0.689 | −0.761 | +0.000 | 17.00 |

Each difference is the return reward of learned memory trained on switches minus the named comparison.

| Difference | Mean | Wins | 70 | 71 | 72 | 73 | 74 | 75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | +0.035 | 14/24 | +0.045 | −0.026 | +0.180 | −0.056 | −0.062 | +0.127 |
| fixed_switch | +0.005 | 14/24 | +0.067 | −0.090 | +0.118 | +0.055 | −0.047 | −0.070 |
| learned | +0.047 | 14/24 | +0.052 | +0.008 | +0.195 | +0.064 | −0.135 | +0.100 |
| neutral | +0.179 | 19/24 | +0.342 | +0.028 | +0.278 | +0.165 | +0.062 | +0.200 |

#### Lab route · frozen weights

| Memory | Weights | A | B | A again | C | B again | A last | Returns | Gap | Crashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 4010 | −0.469 | −0.888 | −0.418 | −0.117 | −0.819 | −0.479 | −0.572 | −0.038 | 23.29 |
| fixed_switch | 4010 | −0.459 | −0.870 | −0.411 | −0.166 | −0.804 | −0.489 | −0.568 | −0.024 | 22.46 |
| learned | 4002 | −0.427 | −0.886 | −0.417 | +0.096 | −0.813 | −0.407 | −0.546 | +0.015 | 24.17 |
| learned_switch | 4002 | −0.516 | −0.894 | −0.460 | −0.003 | −0.797 | −0.513 | −0.590 | +0.019 | 23.79 |
| neutral | 0 | −0.772 | −0.861 | −0.792 | −0.461 | −0.802 | −0.689 | −0.761 | +0.000 | 17.00 |

Each difference is the return reward of learned memory trained on switches minus the named comparison.

| Difference | Mean | Wins | 70 | 71 | 72 | 73 | 74 | 75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | −0.018 | 13/24 | +0.009 | +0.114 | +0.002 | −0.042 | −0.159 | −0.031 |
| fixed_switch | −0.022 | 12/24 | −0.104 | −0.004 | −0.059 | +0.156 | −0.089 | −0.032 |
| learned | −0.044 | 13/24 | −0.119 | −0.084 | −0.100 | +0.126 | −0.089 | +0.002 |
| neutral | +0.171 | 19/24 | +0.259 | +0.170 | +0.148 | +0.280 | +0.039 | +0.131 |

#### Generated route · slow weights

| Memory | Weights | A | B | A again | C | B again | A last | Returns | Gap | Crashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 4010 | +0.040 | +0.113 | +0.299 | +0.012 | +0.082 | +0.155 | +0.179 | −0.088 | 0.00 |
| fixed_switch | 4010 | −0.016 | +0.163 | +0.357 | +0.038 | +0.085 | +0.158 | +0.200 | −0.049 | 0.00 |
| learned | 4002 | +0.100 | +0.176 | +0.321 | +0.128 | +0.202 | +0.318 | +0.281 | −0.149 | 0.00 |
| learned_switch | 4002 | +0.189 | +0.117 | +0.295 | +0.094 | +0.210 | +0.405 | +0.303 | −0.091 | 0.00 |
| neutral | 0 | −0.426 | −0.438 | −0.773 | −0.134 | −0.816 | −0.825 | −0.805 | +0.000 | 0.00 |

Each difference is the return reward of learned memory trained on switches minus the named comparison.

| Difference | Mean | Wins | 70 | 71 | 72 | 73 | 74 | 75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | +0.124 | 15/24 | +0.061 | +0.105 | +0.115 | +0.121 | −0.042 | +0.387 |
| fixed_switch | +0.103 | 14/24 | −0.007 | −0.006 | +0.303 | +0.072 | +0.089 | +0.168 |
| learned | +0.022 | 11/24 | −0.166 | +0.157 | +0.091 | −0.083 | +0.031 | +0.105 |
| neutral | +1.108 | 24/24 | +0.972 | +1.173 | +1.130 | +0.999 | +1.231 | +1.142 |

#### Generated route · frozen weights

| Memory | Weights | A | B | A again | C | B again | A last | Returns | Gap | Crashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 4010 | +0.072 | +0.067 | +0.337 | +0.072 | +0.315 | +0.373 | +0.342 | −0.022 | 0.00 |
| fixed_switch | 4010 | −0.056 | +0.078 | +0.423 | +0.052 | +0.330 | +0.371 | +0.375 | −0.017 | 0.00 |
| learned | 4002 | +0.119 | +0.190 | +0.425 | +0.185 | +0.442 | +0.374 | +0.414 | −0.030 | 0.00 |
| learned_switch | 4002 | +0.175 | +0.226 | +0.369 | +0.136 | +0.243 | +0.363 | +0.325 | −0.047 | 0.00 |
| neutral | 0 | −0.426 | −0.438 | −0.773 | −0.134 | −0.816 | −0.825 | −0.805 | +0.000 | 0.00 |

Each difference is the return reward of learned memory trained on switches minus the named comparison.

| Difference | Mean | Wins | 70 | 71 | 72 | 73 | 74 | 75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | −0.017 | 11/24 | −0.064 | −0.181 | +0.096 | +0.081 | −0.135 | +0.104 |
| fixed_switch | −0.050 | 9/24 | −0.068 | −0.155 | +0.011 | −0.104 | −0.163 | +0.179 |
| learned | −0.089 | 10/24 | −0.092 | −0.027 | −0.068 | −0.103 | −0.220 | −0.024 |
| neutral | +1.130 | 24/24 | +1.089 | +1.183 | +1.135 | +1.085 | +1.046 | +1.240 |
