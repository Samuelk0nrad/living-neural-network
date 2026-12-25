# Does the network recognize *this* need for another call?

Written on 23 December after the [allocation study](allocation-design.md) beat shuffled and even schedules. Its advantage against exchanges preserving both time and individual call counts was much smaller. We are using those same twelve training blocks and physical starts. This is an explanatory test, separate from the original statistical claims.

## One intervention at a time

Compare the networks trained to estimate the benefit of a call and those trained directly through the trajectory. Replay each network's own ordinary visits at price 0.25, including 16 lives per block on each primary body and both motor lags. All 22 probe times come from the earlier [opportunity tests](../../lab/continual/loop/opportunities.py). Each time, save the probability *before* the first command has had any observable consequences. Check the actual request against the archived schedule.

From the identical point after the first command is sent, make three copies.

1. Withhold the optional call.
2. Run the same network with a fresh measurement.
3. Run it with the same inputs as its previous call, its issued command and no new observation.

Keep physics and the motor queue moving in all three. After this one intervention each copy makes all later choices for itself with fresh measurements available at any subsequent request. Use common random numbers. Sum the four cycle rewards, including the first cycle, and subtract 0.005 per requested call. Define Δ as the difference relative to withholding. The private intervention keeps the original measured timing history, whereas the [whole-visit private study](private-design.md) withholds *all* extra readings.

## How to read the estimate

Within a training block, body, lag and exact physical time, let p be one life's request probability and m the mean across lives. The average of (p − m) × Δ is the advantage of matching requests to individual histories over permuting these probabilities among the lives at that instant. This keeps the expected count at that instant. It does not keep each life's budget. It is an expected difference in a **single decision**, conditional on the visited histories. Summing these over a visit would double-count overlapping futures and ignore changes in later states.

We also subtract each life's average deviation over the sampled times before multiplying by Δ. This diagnostic removes additive effects of time and life. It is a covariance, and the residuals themselves are not valid probabilities. A second check orders lives by p within each instant. We split ties evenly and weight each comparison by the absolute difference in net gain. All sampled instants get the same weight for the mean benefits, so the first seconds receive more weight than in a whole visit.

Report both motor lags and paired block intervals. The primary descriptive quantity is the fresh measurement advantage at the same instant for the benefit-trained model. Only its request logit has a training target in reward units. Compare that estimate to both a zero-gain prediction and a prediction of the fee alone. Training used 80% availability when granted. We also evaluate a mixture of the two single interventions at this proportion. Later readings remain available. No recorded alternative or special rule can influence an actual command.

## Additional check after the first replay

An independent reviewer pointed out that better placement and worthwhile use are different questions. For the expected gain of sampling the current request over denying it, compute the mean of p × Δ. For its gain over granting it, compute the mean of (p − 1) × Δ. These two contrasts use the same physical trajectories as the registered diagnostic. We added them after inspecting the first results.

The benefit-trained model gained +0.007205 versus denial with a fresh measurement but lost 0.000953 without one. A grant without fresh evidence can change **both** the immediate motor and the hidden state. This test cannot isolate internal computation that changes only memory. The [full results](results.md) also compare each intervention against granting the call every time.
