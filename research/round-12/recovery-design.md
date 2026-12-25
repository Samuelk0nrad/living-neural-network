# Can the model learn from what it sees after a fall?

[Physical practice](coverage-design.md) · [Flight measurements](flight-design.md) · [Shared controller](architecture.md)

## A distinction between two kinds of missing gradient

In [the practice simulator](../../lab/continual/loop/rigs.py), crossing a boundary gives a fixed failure reward. The position and orientation at impact remain visible for a short recovery period. The next launch starts at rest. The previous training code stopped derivatives through the impact position and each repeated observation. It preserved the forward readings and the gradient through the controller's existing memory. That was a conservative choice at a discontinuity.

There are two separate problems.

1. An action can slightly change the observed position of a fallen body without changing when it falls. The observation can change the next command *after* the restart. There is a smooth derivative through this path within a fixed sequence of contacts.
2. An action can change the instant of impact or avert it completely. Automatic differentiation through a Boolean threshold cannot represent that event change. [Suh and colleagues](https://proceedings.mlr.press/v162/suh22b.html) explain why this distinction matters in differentiable control.

Restore the first path, including the repeated readings up to relaunch. Keep the same launch, contact decision, objective, controller, clip limits and gradient cuts between 64-tick windows. The controller never receives a crash flag or a new training target. This changes only derivatives in the training simulator.

## What we saw before designing the test

An independent reviewer took the Long Changing, Lag and Focus files from fit 1240 on 80 shared generated worlds. All worlds had the same contact timing under the two tiny perturbations. On the 164 controller–world combinations involving a fall, the original derivative identified the better direction in 136. Retaining the observation derivative gave 164. The 76 combinations without falls already agreed. With a change of 5% of available symmetric motor range, correct directions increased from 183 to 201 of 240. The mean advantage over a random branch barely changed, from +0.004033 to +0.004017. More correct signs can still miss the largest consequences. The reviewer used full fresh readings, unpenalized physical return and no clipping. These 240 rows share worlds and starting weights.

The first three [coverage](coverage-design.md) blocks and the intermediate development curves informed this question. No controller has yet been trained with this change. We also tested a fixed interpolation of Lag or Focus weights with the parent on the 24 development starts. It exposed a tradeoff between flight and earlier skills. It supplies no controller for this test.

## Two checks, different claims

**Derivative audit.** Repeat the diagnostic in double precision with the original distribution of zero, partial and full motor delays, 80 new paired synthetic worlds per fit and all twelve fits. Seeds 80441000–80441023 generate the standard single-precision practice draws. Promote them to double precision before the rollout. The pilot also drew its random inputs in double precision. Compare the first command on alternating motors, followed by feedback from the resulting path. Use symmetric local differences of 0.000001 and the larger 5% perturbations. Report actual gains as well as signs. Separate changes that alter contact timing. Replaying a fixed contact tape is an artificial diagnostic because a body can move beyond a true boundary. It is never a training target. Include validation that both gradient versions produce exactly the same forward history before training.

**Training.** Use the [Lag and Focus](coverage-design.md) training recipes and all twelve starting files unchanged. Train two additional versions with the observation path attached, named Attached and Attached Focus. Lag includes four ordinary windows out of eight. Focus replaces these with another flight group. Pair each method only with its own training control for the two principal contrasts. One thousand and twenty-four updates per fit, CPU with four threads, identical initial weights, streams and optimizer schedules. Keep the same eligibility for requesting a new measurement. No component is added to the deployed model. The same weights must still learn to control every body.

## What counts as evidence?

Use 96 paired starts **1430000–1430095** for every file. Follow the [native](coverage-design.md) and [20 and 60 second flight](flight-design.md) procedures including the zero-input, hover and expert controls. Include Rank and Long Changing. The first 20 seconds of flight must exactly match a separately run native visit. These are familiar bodies on fresh starts. The [blind panel](blind-design.md) remains fixed at 19 entries and excludes both new methods. Its original decision rule stays unchanged.

There are two primary differences. Compare Attached minus Lag and Attached Focus minus Focus for planar reward over the first 20 seconds, averaging the two motor delays and eight starts within each training block. Use one-sided exact paired sign tests dropping ties, Holm correction over the two differences and 20,000 paired block resamples with seed 12009. Require a positive mean and lower 95% limit, at least ten positive blocks and adjusted p below .05. A mixed result supports only the specific training schedule that passed.

Inspect each delay separately, time to first crash, crashes per airborne minute, tracking error in flight, performance at 60 seconds, mean of ten other bodies and performance after hidden goal reversal. Report any body failing the −0.05 paired lower-bound margin against the corresponding training control. These checks are descriptive. No adoption or general transfer claim follows from this experiment. A better numerical derivative without better control only confirms a training-signal error.
