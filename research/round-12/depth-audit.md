# Does the training gradient point toward useful private updates?

[Protocol and equations](depth-audit-design.md) · [Whole visits](private-timing.md) · [Overview](README.md)

We compared 1,920 separate decisions on fresh training worlds across twelve frozen Metered files. Each decision has three measured outcomes. The first logit controls whether to update memory at all. The second controls a further update conditional on taking the first.

## Direction and size

Agreement gives more weight to larger conditional derivatives. Smaller always suggests lowering the logit. Cosine compares directions across all probes within a training block. Length divides the training gradient norm by the measured derivative norm. Brackets give descriptive 95% resampling intervals over training blocks. Undefined counts cover zero lengths in the cosine comparison.

| Charge | Gradient | Logit | Agreement | Smaller | Over smaller | Cosine | Length | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paid | Sampled | First | 0.571 [0.500, 0.647] | 0.584 [0.513, 0.649] | -0.013 [-0.113, 0.087] | 0.069 [-0.026, 0.164] | 2.922 [2.139, 3.824] | 0 |
| Paid | Sampled | Second | 0.512 [0.469, 0.556] | 0.571 [0.518, 0.623] | -0.059 [-0.119, 0.006] | -0.002 [-0.106, 0.103] | 0.977 [0.836, 1.138] | 0 |
| Paid | Averaged | First | 0.589 [0.511, 0.668] | 0.584 [0.513, 0.649] | 0.005 [-0.098, 0.103] | 0.070 [-0.077, 0.210] | 1.780 [1.359, 2.271] | 0 |
| Paid | Averaged | Second | 0.528 [0.445, 0.602] | 0.571 [0.518, 0.623] | -0.043 [-0.134, 0.036] | 0.007 [-0.121, 0.117] | 0.759 [0.576, 0.969] | 0 |
| Local fee removed | Sampled | First | 0.570 [0.500, 0.647] | 0.581 [0.511, 0.646] | -0.011 [-0.111, 0.090] | 0.069 [-0.026, 0.164] | 2.923 [2.140, 3.825] | 0 |
| Local fee removed | Sampled | Second | 0.511 [0.468, 0.556] | 0.569 [0.516, 0.621] | -0.058 [-0.118, 0.008] | -0.002 [-0.107, 0.103] | 0.977 [0.836, 1.138] | 0 |
| Local fee removed | Averaged | First | 0.589 [0.511, 0.667] | 0.581 [0.511, 0.646] | 0.008 [-0.096, 0.105] | 0.070 [-0.077, 0.210] | 1.780 [1.360, 2.272] | 0 |
| Local fee removed | Averaged | Second | 0.528 [0.444, 0.602] | 0.569 [0.516, 0.621] | -0.041 [-0.133, 0.038] | 0.007 [-0.121, 0.117] | 0.759 [0.576, 0.969] | 0 |

Sampled uses the depth drawn in the actual training calculation. Averaged integrates that gradient over the three possible depths at this instant. The second half removes the known fee for the current choice on both sides. All later charges remain. Disagreement after averaging can reflect the approximation for a finite memory change, later request gradients and gradient clamps.

At 384 final packets the extra updates could only incur fees. The largest absolute difference from that known gradient across all four passes was 6.75e-10.

## What did a request buy?

These changes use the sum of rewards minus call charges through the end of the training life. Each history has one intervention. A positive result favors the learned distribution over a fixed stop or reassignment across same-age lives. Prices vary across lives. Hindsight uses information unavailable to the controller.

| Comparison | Mean change [95% interval] | Positive blocks |
| --- | ---: | ---: |
| Requested − stop | -0.086014 [-0.170414, 0.009701] | 2/12 |
| Requested − reassigned | 0.000882 [-0.008115, 0.009536] | 6/12 |
| Hindsight best − stop | 0.874940 [0.710383, 1.069941] | 12/12 |

The agreement columns below use the sampled gradient after removing the initial fee. The value changes include all fees.

| Packet | First agreement | Second agreement | Requested − stop | Requested − reassigned |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.5362 | 0.4943 | -0.335229 [-0.666113, 0.025410] | 0.008340 [-0.017282, 0.032644] |
| 15 | 0.5890 | 0.5474 | -0.012831 [-0.165363, 0.148911] | -0.015722 [-0.046811, 0.012908] |
| 32 | 0.7733 | 0.7152 | -0.077441 [-0.132006, -0.026589] | 0.010890 [-0.004455, 0.028826] |
| 49 | 0.8458 | 0.6915 | -0.001761 [-0.014394, 0.012120] | 0.000747 [-0.001803, 0.003308] |
| 60 | 0.7584 | 0.9106 | -0.002805 [-0.003413, -0.002241] | 0.000154 [-0.000006, 0.000330] |

The logits are local to one decision. Changing shared weights affects many decisions and can change which histories occur. This test cannot establish that a replacement gradient improves training, that extra updates generalize to unfamiliar bodies or that the network plans.
