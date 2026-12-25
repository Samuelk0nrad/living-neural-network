# Can the same controller learn when to use a spare moment?

Written on 23 December after the first three [random depth pilots](between-design.md) and before training any of these four controllers. The Vary pilot scored 0.1797 on the primary bodies when denied every spare update, 0.2273 with one and 0.1599 with two. The Hold pilot scored 0.2371, 0.2497 and 0.2121 respectively. On the four extra bodies both did best without the extra work. These are differences on a single training run. They suggest testing a decision about how many state updates to use. They do not establish that the controller can make this decision.

## One state, one continuing opportunity

Issue a motor command immediately on every 40 ms packet. All sensors always reach the network. The body moves under the command just sent or the one already queued. After issue the recurrent network can update its memory again. The only information used is the last actual packet, the command sent, the network's private state and a price. The neural state can change. The issued command remains fixed until a new real packet arrives. The next measurement preempts any more work.

Use the existing fourth zero-based readout coordinate as the logit for asking for one more update. A probability close to zero usually stops computation. A probability close to one usually continues it. After each extra update apply the same readout to the updated memory. Each opportunity is finite. We allow at most two spare calls in training. In the interrupted conditions the available time is sampled to allow zero, one or two calls with equal probability every 80 ms. The limit is never an input and the model never receives a step number. The measured price is a scalar, uniform on [0,1] and independent of the body and time limit. There is no separate policy or predictor for computation.

## Four new continuations

Use the same W parent, 101,640 parameters, physical draws, 3,072 updates and full-rate return objective as CM. The objective includes an optional charge for each requested update actually made. Private call time does not advance the body past the next packet. Different actions can take the controller to different subsequent states.

| Pilot | Available calls during training | Fee per extra call |
| --- | --- | --- |
| Available | Up to two | None |
| Metered | Up to two | 0.01 × price |
| Interrupted | Randomly shortened | None |
| Limited | Randomly shortened | 0.01 × price |

The training implementation computes the possible states densely. If the first two continuation probabilities are p and q, the probabilities of reaching each extra update are p and pq. Missing opportunities zero their respective probabilities. Reuse a single uniform draw with these two nested probabilities to sample the realized state. At evaluation use independent draws as each decision is reached. The two procedures produce the same distribution. Deployment only computes granted updates.

The motor gradient flows through the states used. Training approximates the derivative of future reward with respect to the decision by projecting its gradient on each incremental change of memory. For a linear downstream objective this gives the exact derivative of the expected reward with respect to the two continuation probabilities. For a nonlinear objective it is a biased local estimate, which can fail. The charge differentiates the exact expected extra work p + pq before any truncation. No labels specify when the controller should think.

## What would count as progress?

Use sixteen new starts 361000–361015, both motor delays, the seven principal and four supplementary bodies and the same twenty-second visits. Use a price of 0.25 and up to two extra calls. All versions see 500 real packets. Compare the learned schedule with the following alternatives on the **same weights**.

* Reshuffle the call counts in each life, retaining the exact total and frequency of each count.
* Spread each life's calls as evenly as possible, retaining the total.
* Rearrange the counts across lives at each observation, retaining the population budget at every instant.
* Use zero, one or two spare updates on every packet.

Also test a zero price, a price of one and time for one, four or eight calls. Four and eight exceed training. Report actual utility, cost and transfer separately. A difference from the no-call intervention can arise through dependence on a step. An improvement over equally trained CM and matched shuffles would be stronger evidence. Rerun CM, Vary and Hold with the same starts at fixed zero, one and two calls. There is one shared parent. A pilot cannot qualify a deployed policy or prove that more computation is planning.

See [the research basis](research.md) and [the measurements](spare.md).

## Reproduction

Use the [Round 12 environment](reproduce.md). Keep the original W and CM development files and the existing Vary and Hold references. In a checkout with no previous spare-time outputs run the following.

```sh
"$gpu" -u -m "$r.opportunity" --train --resume
"$py" -u -m "$r.opportunity" --evaluate --resume --jobs 6
"$py" -u -m "$r.opportunity" --replay --jobs 6
```

The independent replay checks the number of memory updates after each of the 500 individual observations as well as the outcomes.

## Follow-up · is the timing of an observation unambiguous?

Added on 23 December after the Available and Metered pilots, before running the four follow-ups. Metered earned +0.2965 while requesting private calls and +0.2635 without them on the main seven bodies. The same intervention on the extra four gave +0.034 and +0.232. Repeated state updates might interfere with the information used to estimate motion. Other possible explanations include unfamiliar dynamics, fixed training horizons, the policy depending on a particular distribution of updates and error in the learned request gradient.

The original input already includes the elapsed time since the last observation. In ordinary 40 ms operation that input has the values 0, 0.5 and 1 in units of 80 ms. A **timing flag** adds a second representation of the same public clock, one exactly when observation time has not advanced. It gives the existing shared affine map a separate learnable coefficient for that case. No action, termination or emergency procedure depends on the flag. This reuses the [timing feature](prediction-design.md) from earlier pilots. It adds 256 trainable coefficients to the 101,640 original weights. Do not equate any improvement to a discovery about thought. The interface itself supplies the distinction.

| Continuation | Timing flag | Initial contribution to state update logits | Available opportunities |
| --- | --- | ---: | --- |
| Metered | No | 0 | Two |
| Marked | Yes | 0 | Two |
| Damped | Yes | −2 | Two |
| Limited | No | 0 | Varies |
| Marked, limited | Yes | 0 | Varies |
| Damped, limited | Yes | −2 | Varies |

All flag coefficients are trainable. The candidate state contribution begins at zero in both variants. Marked starts with the same computations as Metered up to floating-point rounding. Damped initially writes less on a private update, a deliberately chosen initialization bias. Keep the four pilots’ exposure schedules, price, objective, camera-free inputs, full training stream and starts the same as the corresponding controls. All four get the same 0.01 × price fee.

To test reliance on the new coefficient, repeat the learned schedule with just that input column suppressed. Also suppress it while replaying the **original** numbers of spare calls at every packet. Keep the shapes and all physical timing unchanged. As a negative control require the next state at every real observation to be identical for identical histories when the flag is suppressed. These are exploratory tests on the same starts. If they help, a separate replication is needed before recommending either initialization.

### An important limit on interpreting the flag

An independent review identified an exact equivalence before the first flag checkpoint finished training. At this fixed rate, after startup the normalized elapsed time `e` is either 0 or 0.5. The flag equals `1 − 2e` on those two values. Add its learned column to the bias and subtract twice the column from the elapsed-time coefficient. The original, smaller affine map now produces identical values in real arithmetic for any state on the two steady clock values. The [one-step test](../../lab/tests/test_loop_extra.py) checks this with nonzero coefficients. At startup `e = 1` and the equivalence fails. Other arrival rates also break it.

The four new pilots test how the network is parameterized and initialized, including how it treats the first reading. Suppressing a learned column measures reliance on a particular set of coefficients. Neither test can establish that the smaller network lacked enough information to tell an internal update from a real reading.
