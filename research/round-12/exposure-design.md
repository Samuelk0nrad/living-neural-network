# Give the controller time to reach later states during training

Recorded on 24 December after seeing the first six matched [short and continued visits](practice-length-design.md), before training the three new conditions. We checked memory and running time with a discarded 48-update wide run on a separate random stream. The comparison below uses fresh training streams. Its simulator starts are separate from all earlier evaluations.

## Two explanations

A wider model does well over its training lifetime and loses ground in longer visits. It may need practice on states reached several seconds into an episode. It may also need to learn how a decision affects rewards more than 64 ticks later. A longer episode changes both. Train a third controller that lives just as long but can pass derivatives only within each 64-tick section.

Each of the eight independent runs 1240–1247 begins with its original Wider + longer weights after 8,192 physics, 24,576 goal and 12,288 online updates. Make three copies and start a fresh AdamW optimizer for each. The untouched file and the matching 128-wide Longer file are evaluation controls. The cell still receives elapsed time since the last observation. No input tells it the age of the episode, a gradient boundary or the time remaining.

| Continuation | Lives per update | Ticks per life | Maximum span of the gradient |
| --- | ---: | ---: | ---: |
| Short visits | 80 | 64 | 64 |
| Long visits, cut | 20 | 256 | 64 |
| Long visits, full | 20 | 256 | 256 |

Use 1,536 updates per continuation. Every update covers exactly 5,120 physical steps of 40 ms, with 640 positions for auxiliary training. Each continuation sees 7,864,320 physical steps over 256 cycles of the six training layouts. Keep delivery at 80%, unchanged action and sensor channels, quotes, fees, contact rules, prediction losses, clipping and weight decay. Use a cosine schedule starting at 0.000175, one quarter of the original starting rate, for all three continuations. Every run uses the final checkpoint. Equal step counts do not give equal wall time. The longer visits make fewer random starts and change the distribution and frequency of scheduled events.

Both 256-tick conditions start with the same weights and get the same world parameters, quotes and draws. Their first forward trajectories match. After each of the first three sets of 64 steps, the cut treatment detaches the physical world and all recurrent state, including feedback, pending motor commands and elapsed time. The values come through unchanged. All intermediate rewards contribute to a single update. Full training retains every differentiable path the original training code supports, with its usual gradient clamps and detached prediction targets. The discrete selection of a reading still uses the original surrogate derivative. Actual influence may die out well before 256 ticks. For the short treatment we match the stream seed and total step count. The shapes of the world draws differ. There is no one-to-one pairing of training worlds between lengths. Seed each continuation with 1210000 + fit for the stream.

## Fresh test

Use the [requested, always, traded and once schedules](cadence-design.md) on the seven main and four additional bodies. Start at 1190000 + 8 × block through 1190007 + 8 × block, test both delays for 20 seconds and quote 0.25. Every requested packet arrives. Use **requested physical reward on the seven main bodies**, averaging both delays and all eight starts equally within each fit. Test the following differences as one family of five.

1. Long visits, cut minus short visits. Does practice at greater ages help with the same limit on derivatives?
2. Long visits, full minus short visits. Does extending both together help?
3. Long visits, full minus long visits, cut. Does carrying gradients across boundaries help when the forward opportunities match?
4. Long visits, full minus the untouched wider parent. Does the complete change improve the starting controller?
5. Long visits, full minus Longer. Is the resulting wide controller better than the original smaller model?

Use [the eight-fit paired procedure](capacity-design.md) with 20,000 bootstrap draws, a one-sided sign test and Holm adjustment. Require a positive mean and lower interval endpoint and adjusted p below 0.05. The comparison to Longer includes extra training for the wide model. Results on four more bodies, other reading schedules, early and late windows, failure counts and [extended generated lives](practice-length-design.md) are descriptive. A gain in this study does not qualify a live replacement.

A better result with cut gradients still leaves several explanations, including a different distribution of world starts, scheduling of surprises, or more familiar late states. The two long runs are the cleaner test of carrying derivatives, within this training algorithm. Their comparison cannot show that the model explicitly imagines futures.

[Implementation](../../lab/continual/loop/exposure.py) · [Results](exposure.md) · [Research](research.md) · [Reproduction](reproduce.md)

## Gradient measurements

A review of a frozen parent on separate CPU worlds found that long gradients crossed the 0.5 global threshold more often. Each 512-update report therefore includes the mean gradient norm before global clipping, the fraction of all updates whose scale was below one and the mean multiplier including ones. For each per-update global norm n, use min(1, 0.5 / (n + 0.000001)) as in the training optimizer. Compute the scale before averaging. These extra columns are descriptive and have no influence on the update. They do not measure the effect of internal bounds on the state and command gradients. The full treatment differentiates through both physical and recurrent state across a boundary.
