# Is the first step after pretraining too large?

[Evidence by restart position](practice-order.md) · [Practice order](batching-design.md) · [Physical practice](coverage-design.md)

## Why this test

After inspecting the short order experiment, an independent collaborator suggested looking at the very first updates separately. On ordinary worlds, the first four training updates on rigs changed mean reward by −.04530, compared with +.00060 averaged over the three later positions. Four ordinary updates changed it by −.02578 at restart, compared with +.00053 later. We reproduced these figures. The worlds and prior weights change during practice. The differences cannot identify the cause by themselves.

We also looked at the first five original coverage blocks, one longer development run and the collaborator’s early observations. The first four blocks showed a large drop on the rover, even though its score was absent from our initial four-body development panel. The rover is now an explicit follow-up outcome. We had not seen any completed restart intervention from the collaborator or our own code when we chose these comparisons.

## One change to the original schedule

Start all three conditions at each of the twelve original Long Changing files and use Lag’s exact public recipe. Each gets the same 1,024 optimizer updates, 80 rows, 64 intervals per update, shuffled motor and sensor layouts, lagged rigs, four consecutive windows per rig group and four ordinary windows afterward. Start AdamW with empty moments. Keep gradient clipping, weight decay, auxiliary losses, availability, starting model and exogenous draws identical within a fit. All use the single 101,640-parameter network and the scheduled final weights. The only intervention is the scalar applied to each optimizer learning rate.

Let j run from 0 to 1,023. The original rate is 0.0007 × (0.55 + 0.45 × cos(πj/1024)).

* **Lag** uses that schedule unchanged.
* **Ramped** multiplies it by min(1, (j+1)/128). The first update gets 1/128 of its original rate. From update 128 onward, the schedule matches Lag.
* **Matched sum** multiplies the original schedule by one constant. Divide the sum of Ramped rates by the sum of Lag rates. This controls the sum of nominal rates while preserving the original cosine shape. The sum does not fix how far the weights actually travel. AdamW adapts to gradients, and accumulated decay and the visited states can also change.

This is separate from the [motor-only warm-up](warmup-design.md). Here every parameter can learn from the first update onward. The comparison cannot tell whether carrying forward old optimizer moments would help. No sample from a hidden task enters training.

## New tests, specified before training

Reuse the [practice order panel](batching-design.md) at starts **1440000–1440095** for every file. Compare Ramped minus Lag and Ramped minus Matched sum. Test three outcomes for each contrast, six tests total. The first is mean reward over the ten bodies other than planar flight, averaging delays and bodies equally. The second is rover reward averaged across delays. The third is current-feedback reward in the ten seconds following a hidden goal reversal, averaged over the four families. The rover contributes to the ten-body average, so those results are related.

Within this family, use the same twelve paired training blocks of eight starts, 20,000 paired block resamples with seed 12009, exact one-sided sign test dropping ties and Holm adjustment over six tests. Require a positive mean and lower 95% limit, at least ten positive blocks and adjusted p below .05. To attribute an improvement to the timing of the ramp beyond a smaller total rate, require both comparisons on that outcome to pass. Claim an earlier skill improved while preserving planar performance only when the two lower limits for 20-second planar reward at 0 and 40 ms also exceed −0.05 against the same reference. A relative margin does not establish reliable flight.

Show the same per-body margins against Long Changing, the 21 checks against Rank and the 20 and 60 second flight measures. No new controller enters the live default or the 19-entry sealed panel. The four order contrasts and their eight tests remain as originally registered.
