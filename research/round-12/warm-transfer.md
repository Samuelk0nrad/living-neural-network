# Does a motor warm-up transfer to a second simulator?

[Protocol](warm-transfer-design.md) · [Project bodies](warmup.md) · [Overview](README.md)

Each controller used its final weights after 3,072 online updates. Each task had 96 paired starts at each motor delay. We averaged eight seconds of native reward and gave each domain equal weight within its suite. All differences are descriptive. The 95% intervals resample twelve paired blocks.

The interaction subtracts the effect of rehearsal after immediate joint training from its effect after motor warm-up. It can be positive even if rehearsal hurts both. Positive counts show the breadth of each gain. The last column gives the range of gains when we omit one domain at a time.

A single task can drive a domain average. Staying still can earn balance reward, and nearly zero means can hide occasional sparse rewards. These familiar simulated tasks provide no test on hardware.

## Fourteen original tasks

| Method | Equal domains | Equal tasks | 0 ms | 40 ms | First half | Last half | Motor power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0.084645 | 0.104766 | 0.083955 | 0.085336 | 0.084152 | 0.085139 | 0.457747 |
| Immediate joint | 0.093862 | 0.110697 | 0.092835 | 0.094889 | 0.088054 | 0.099670 | 0.459917 |
| Motor warm-up | 0.083324 | 0.099958 | 0.082857 | 0.083790 | 0.083020 | 0.083627 | 0.459968 |
| Gradual release | 0.095293 | 0.107847 | 0.086868 | 0.103719 | 0.089766 | 0.100821 | 0.444233 |
| Warm-up + rehearsal | 0.088891 | 0.102314 | 0.082579 | 0.095202 | 0.082778 | 0.095004 | 0.464140 |
| Joint + rehearsal | 0.086832 | 0.099254 | 0.089085 | 0.084579 | 0.083751 | 0.089913 | 0.460921 |

| Comparison | Mean difference [95% interval] | Positive blocks | Domains up | Tasks up | Omit one domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Motor warm-up − Immediate joint | -0.010539 [-0.024137, 0.003751] | 4 / 12 | 2 / 7 | 4 / 14 | -0.013057 to -0.007565 |
| Gradual release − Immediate joint | 0.001431 [-0.011860, 0.015597] | 8 / 12 | 5 / 7 | 9 / 14 | -0.004305 to 0.005540 |
| Immediate joint − Sequential | 0.009217 [-0.004795, 0.021879] | 8 / 12 | 3 / 7 | 6 / 14 | 0.001473 to 0.013103 |
| Warm-up + rehearsal − Joint + rehearsal | 0.002059 [-0.008499, 0.013230] | 6 / 12 | 6 / 7 | 8 / 14 | 0.000398 to 0.004183 |
| Joint + rehearsal − Immediate joint | -0.007030 [-0.017421, 0.002213] | 5 / 12 | 3 / 7 | 5 / 14 | -0.009723 to -0.003412 |
| Warm-up + rehearsal − Motor warm-up | 0.005567 [-0.002841, 0.014016] | 8 / 12 | 6 / 7 | 9 / 14 | 0.002235 to 0.007469 |
| Warm-up + rehearsal − Immediate joint | -0.004971 [-0.016292, 0.007035] | 4 / 12 | 3 / 7 | 5 / 14 | -0.009325 to -0.001396 |
| Interaction | 0.012597 [0.000196, 0.025274] | 8 / 12 | 5 / 7 | 8 / 14 | 0.009582 to 0.015415 |

| Domain | Sequential | Immediate joint | Motor warm-up | Gradual release | Warm-up + rehearsal | Joint + rehearsal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Acrobot | 0.002606 | 0.002464 | 0.002954 | 0.002664 | 0.004276 | 0.004118 |
| Ball in cup | 0.107344 | 0.113333 | 0.087070 | 0.119818 | 0.100078 | 0.110768 |
| Cartpole | 0.177248 | 0.174310 | 0.165176 | 0.178056 | 0.165984 | 0.160729 |
| Finger | 0.129293 | 0.115191 | 0.104549 | 0.091970 | 0.098707 | 0.093611 |
| Pendulum | 0.032891 | 0.030859 | 0.035430 | 0.032734 | 0.037591 | 0.037331 |
| Point mass | 0.061868 | 0.083930 | 0.079519 | 0.119779 | 0.105078 | 0.093058 |
| Reacher | 0.081270 | 0.136947 | 0.108568 | 0.122031 | 0.110521 | 0.108210 |

| Task | Sequential | Immediate joint | Motor warm-up | Gradual release | Warm-up + rehearsal | Joint + rehearsal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Acrobot · Swingup | 0.005081 | 0.004844 | 0.005908 | 0.005236 | 0.008252 | 0.007792 |
| Acrobot · Swingup sparse | 0.000130 | 0.000085 | 0.000000 | 0.000091 | 0.000299 | 0.000443 |
| Ball in cup · Catch | 0.107344 | 0.113333 | 0.087070 | 0.119818 | 0.100078 | 0.110768 |
| Cartpole · Balance | 0.489531 | 0.505302 | 0.469738 | 0.513145 | 0.474532 | 0.458383 |
| Cartpole · Balance sparse | 0.216992 | 0.190286 | 0.189076 | 0.192552 | 0.181230 | 0.179967 |
| Cartpole · Swingup | 0.002469 | 0.001652 | 0.001890 | 0.006526 | 0.008175 | 0.004566 |
| Cartpole · Swingup sparse | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Finger · Spin | 0.008841 | 0.007396 | 0.003424 | 0.003099 | 0.003398 | 0.007214 |
| Finger · Turn easy | 0.257383 | 0.198177 | 0.188346 | 0.175690 | 0.197318 | 0.155742 |
| Finger · Turn hard | 0.121654 | 0.140000 | 0.121875 | 0.097122 | 0.095404 | 0.117878 |
| Pendulum · Swingup | 0.032891 | 0.030859 | 0.035430 | 0.032734 | 0.037591 | 0.037331 |
| Point mass · Easy | 0.061868 | 0.083930 | 0.079519 | 0.119779 | 0.105078 | 0.093058 |
| Reacher · Easy | 0.136484 | 0.220247 | 0.157422 | 0.189883 | 0.176445 | 0.168451 |
| Reacher · Hard | 0.026055 | 0.053646 | 0.059714 | 0.054180 | 0.044596 | 0.047969 |

## Six tasks with larger bodies

| Method | Equal domains | Equal tasks | 0 ms | 40 ms | First half | Last half | Motor power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 0.063349 | 0.075802 | 0.063549 | 0.063148 | 0.062409 | 0.064289 | 0.555107 |
| Immediate joint | 0.061700 | 0.073304 | 0.061774 | 0.061626 | 0.061356 | 0.062045 | 0.578259 |
| Motor warm-up | 0.060573 | 0.072193 | 0.059324 | 0.061823 | 0.060673 | 0.060474 | 0.570906 |
| Gradual release | 0.061954 | 0.073204 | 0.060139 | 0.063770 | 0.061770 | 0.062139 | 0.565585 |
| Warm-up + rehearsal | 0.060026 | 0.070966 | 0.057082 | 0.062970 | 0.061939 | 0.058113 | 0.588606 |
| Joint + rehearsal | 0.060086 | 0.071611 | 0.059913 | 0.060259 | 0.059767 | 0.060405 | 0.585602 |

| Comparison | Mean difference [95% interval] | Positive blocks | Domains up | Tasks up | Omit one domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Motor warm-up − Immediate joint | -0.001127 [-0.006404, 0.004701] | 5 / 12 | 1 / 4 | 3 / 6 | -0.001530 to -0.000693 |
| Gradual release − Immediate joint | 0.000254 [-0.004995, 0.005306] | 6 / 12 | 2 / 4 | 3 / 6 | -0.000542 to 0.000907 |
| Immediate joint − Sequential | -0.001649 [-0.007469, 0.004388] | 5 / 12 | 2 / 4 | 3 / 6 | -0.002798 to 0.000538 |
| Warm-up + rehearsal − Joint + rehearsal | -0.000060 [-0.004471, 0.004428] | 7 / 12 | 3 / 4 | 3 / 6 | -0.001198 to 0.001150 |
| Joint + rehearsal − Immediate joint | -0.001614 [-0.004682, 0.001095] | 6 / 12 | 0 / 4 | 1 / 6 | -0.002151 to -0.000943 |
| Warm-up + rehearsal − Motor warm-up | -0.000547 [-0.004683, 0.004391] | 5 / 12 | 2 / 4 | 3 / 6 | -0.001741 to 0.001071 |
| Warm-up + rehearsal − Immediate joint | -0.001674 [-0.007131, 0.003880] | 5 / 12 | 2 / 4 | 3 / 6 | -0.002433 to 0.000208 |
| Interaction | 0.001067 [-0.003146, 0.005494] | 6 / 12 | 2 / 4 | 3 / 6 | -0.000505 to 0.002014 |

| Domain | Sequential | Immediate joint | Motor warm-up | Gradual release | Warm-up + rehearsal | Joint + rehearsal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cheetah | 0.051500 | 0.053299 | 0.050870 | 0.055940 | 0.053902 | 0.050549 |
| Fish | 0.198346 | 0.190137 | 0.188219 | 0.188432 | 0.182816 | 0.186508 |
| Hopper | 0.003072 | 0.002887 | 0.002644 | 0.002975 | 0.002876 | 0.002813 |
| Manipulator | 0.000477 | 0.000478 | 0.000561 | 0.000469 | 0.000509 | 0.000474 |

| Task | Sequential | Immediate joint | Motor warm-up | Gradual release | Warm-up + rehearsal | Joint + rehearsal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cheetah · Run | 0.051500 | 0.053299 | 0.050870 | 0.055940 | 0.053902 | 0.050549 |
| Fish · Upright | 0.324907 | 0.307211 | 0.301931 | 0.305325 | 0.297653 | 0.301037 |
| Fish · Swim | 0.071785 | 0.073064 | 0.074508 | 0.071538 | 0.067980 | 0.071979 |
| Hopper · Stand | 0.005970 | 0.005656 | 0.005159 | 0.005702 | 0.005590 | 0.005462 |
| Hopper · Hop | 0.000174 | 0.000117 | 0.000129 | 0.000248 | 0.000162 | 0.000164 |
| Manipulator · Bring ball | 0.000477 | 0.000478 | 0.000561 | 0.000469 | 0.000509 | 0.000474 |
