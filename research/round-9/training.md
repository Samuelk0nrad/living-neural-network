# What each model used to learn

All 144 fits used one NVIDIA GeForce RTX 4080 SUPER running PyTorch 2.13.0+cu130
with CUDA 13.0. The same twelve seeds generated the same 32,768
trajectories and 262,144 two-command examples per fit. All variants
use 8,192 updates of 256 examples. The full training data contain
eighteen past reward records, including padding. Models using only
the last eight see exactly the original examples.

Setup includes transfer and graph capture. Train measures the updates.
Both give the median across twelve fits and exclude world generation.
Memory gives the largest peak framework allocation during any one fit.
Other CPU work ran concurrently. These are descriptive estimates.
The last column is mean training loss over the final 1,024 updates.
A model can have lower loss and still choose worse actions.

| Training | Weights | Ridge | Adaptive | Slope | Features | Setup (s) | Train (s) | MiB | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 4,073 | 0.01 | No | No | plain | 0.12 | 8.09 | 167.3 | 0.135611 |
| Ridge | 4,073 | 0.001 | No | No | plain | 0.21 | 8.10 | 167.3 | 0.134378 |
| Window | 4,073 | 0.01 | Yes | No | plain | 0.27 | 10.54 | 294.0 | 0.135948 |
| Ridge + window | 4,073 | 0.001 | Yes | No | plain | 0.26 | 10.56 | 294.0 | 0.134848 |
| Slope | 4,073 | 0.01 | No | Yes | plain | 0.21 | 8.70 | 166.5 | 0.142039 |
| Ridge + slope | 4,073 | 0.001 | No | Yes | plain | 0.21 | 8.70 | 166.5 | 0.139635 |
| Window + slope | 4,073 | 0.01 | Yes | Yes | plain | 0.27 | 11.81 | 294.7 | 0.144031 |
| Matched | 4,073 | 0.001 | Yes | Yes | plain | 0.28 | 11.83 | 294.7 | 0.139970 |
| Local | 4,649 | 0.01 | No | No | local | 0.22 | 8.32 | 172.4 | 0.134655 |
| Cross | 4,649 | 0.01 | No | No | cross | 0.21 | 8.34 | 174.0 | 0.134196 |
| Matched + local | 4,649 | 0.001 | Yes | Yes | local | 0.30 | 12.17 | 304.0 | 0.136535 |
| Matched + cross | 4,649 | 0.001 | Yes | Yes | cross | 0.29 | 12.24 | 306.2 | 0.139941 |

All models run the same calibrated adaptive estimator in the live test.
The training options above change which operations the model learns
through. They never assign names or functions to sensor inputs.

[Full training records and timings](data/visits.json) · [Choices](decisions.md)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)
