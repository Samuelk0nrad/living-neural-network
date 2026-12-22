# Replication · Can interaction in the correction alone transfer?

22 December 2026. Recorded after the [placement study](sensor-protocol.md)
had completed its decision measurements. At this point no Fit cross
model had yet driven the whole-visit evaluation. The attention
study had started training, with no choice results. This replication
is limited to one training proposal that we chose from the placement
study. We will not use any of those results again as replication data.

In the placement study, Fit cross missed 0.021542 reward versus
Original’s 0.022604. The paired change was −0.001062 with a 95%
interval of [−0.001687, −0.000512]. The result **failed** the
predeclared test. Nine fits improved, short of ten. Its adjusted
sign-test probability was 0.219. Against Fit local, all twelve
improved. The result was concentrated on the reaching arm. Removing
it reduced the improvement to 0.000140 across the other six bodies.

## What repeats unchanged

Train just Original, Fit local and Fit cross. Fit cross changes
the features in the temporary ridge correction by conditioning
on the mean of the other sensors at each instant. The initial reward
prediction still uses the original feature formula. This leaves both
the training rule and the deployment rule unchanged. Fit local has
the same number of weights and uses only the same sensor. Use the
original architectures, initialization, examples per seed, order
generator, updates and evaluation code. Freeze each file.

Use training seeds 980–991, starts 156000–156095 and paired
resampling seed 9817. Use the [primary protocol](protocol.md)
including all 10,752 common choices on seven bodies, 20,000
paired draws of the twelve fits, the four timings on eleven
bodies, all goal and switch tests, protected outcomes and crashes.

There is one planned candidate, Fit cross. Require lower mean
missed reward than Original, the upper 95% bound below zero,
at least ten of twelve improvements and a one-sided sign test
at 0.05. Holm adjustment with one comparison leaves it unchanged.
Also require a negative interval and ten wins against Fit local.
Report omitting the reaching arm separately as well as every
other single omission. Retain the same whole-visit and omission
requirements for recommending a recipe. No file is being selected.
This experiment cannot reverse the placement study’s decision.

## Transfer check

Also measure choices on the four mechanisms outside the seven-body
average, Tray, Crane, Tanks and Wheel. Use the same frozen Original
drivers, new starts, two delays, eight decision instants and menus.
Match the full driver visits on each of these bodies to the
independently recorded visits. This adds 6,144 decisions per model.
Report per-body effects and the equally weighted four-body mean
separately. These choices do not count toward the primary test.
Reserve claims of a general transfer gain for an improvement on
this separate mean with a negative interval and ten wins. These
are known simulator designs absent from training. Fresh starts
do not establish transfer to entirely new designs or real hardware.
