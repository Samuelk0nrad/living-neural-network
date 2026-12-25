# Which findings survive a change of starts?

Recorded on 23 December after the first twelve Physics and Direct blocks on the [external suite](external-design.md) and their four-start [feedback interventions](response-design.md). With native feedback, Physics minus Direct was −0.0080 in the original comparison and +0.0036 on the four extra starts per training block. Re-centering the reward did not explain this difference. The two samples also changed each model’s initial worlds. This follow-up holds the physical trials constant across the independently trained models to measure the sensitivity to both factors.

## Crossed trials

Use 48 fresh starts 840000–840047. Run **every** training block on **every** start. Keep the 14 tasks, domain weights, shuffled wires, both motor delays, raw native reward and eight-second horizon from the original suite. The first 12 blocks still use their own original model files. As in the original study, Rank is the historical comparison and acts every 80 ms. Direct, Physics, Visible, Changing and Mixed each receive every available 40 ms packet. Run each of the zero-action and uniform-random references once on this common set. Neither depends on a training seed.

Store the full command and reward fingerprints, initial world and wire fingerprints, mean score, final-half score, power and peak for each visit. Require the same starts for every method, training block and motor delay. Keep the first external evaluation as reported. These new trials are separate. No checkpoints are selected or trained using the results.

## Analysis

Average the two motor delays and average tasks within a domain, then give equal weight to all seven domains. Each comparison gives a matrix of twelve paired training blocks by 48 identical physical starts. Report the mean, the number of positive averages on each axis, and the range of means when dropping any one domain. The individual measurements are dependent along both axes. Show three descriptive 95% percentile intervals over 20,000 paired resamples, using seed 12071. Draw training blocks alone, starts alone, then both independently with replacement. These describe sensitivity to the sampled training runs and trials for these seven domains. The domains themselves are fixed. The intervals make no claim of generalization to arbitrary environments. A method can have a small mean advantage and still fail most tasks.

Compare Physics with Direct, Rank and Idle. Compare Changing and Mixed with Visible and Rank. Report all seven contrasts, including any that change sign. Treat them as exploratory estimates because earlier results prompted the study.

## Reproduction

In the [external simulation environment](external-design.md) use `"$bench" -m lab.continual.loop.crossed --replay --jobs 6`. Use `--evaluate --resume` in a new directory to generate the same records. The two untrained references only need the row numbered 1240.

[Results and original transfer tests](external.md)

## Two extra controls after independent review

Added before starting this crossed study. The reviewer highlighted two qualifications. Rank gets half the sensor opportunities. The Physics recipe has 2,048 additional optimizer updates. Include the same Rank checkpoint running every 40 ms, as in the original benchmark. Add [Equal](equal-design.md), with 2,048 random-command prediction updates, 4,096 direct goal updates and 3,072 online practice updates. Show the additional Physics minus Rank at 40 ms, Equal minus Direct and Physics minus Equal comparisons separately. Keep the original seven contrasts. Include the result of weighting every task equally and the range of means over all single-domain omissions alongside the primary equal-domain mean. To understand when feedback matters, show the rate of reaching a first positive observation and compare native and muted feedback on the [feedback study](response-design.md). The first contact must be identical under the two messages. Zero is exactly what both versions receive up to that point.
