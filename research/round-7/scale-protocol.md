# Can extra physics and a larger shared predictor improve control?

The [first motion comparison](motion.md) exposed two traps. A better
average with a 40 ms motor delay could depend on just the telescoping arm.
A longer history could also improve predictions during random play and
still make control worse. We want a larger model to earn its place by
controlling bodies, with the same measurements and time limits for all.

This protocol follows the [small checkpoint comparison](checkpoint-choice.md)
and the [joint fits](motion.md). No training for this comparison has run
yet. Timing pilots used 480 updates on a small repeated subset in order to
check the implementation. They did not evaluate a controller.

## What changes?

Keep the same 32-command visits, four physical families, four channel
layouts, mixture of 0 and 40 ms delay, 80 ms decision interval and eight
steps of motor history. Train the whole motion predictor, observation
gains and reward model on both forecasts. Use the same loss and Adam
schedule, including a fixed learning rate of 0.002. At every size compare
the existing shared predictor, normalized attention and signed mixing.
Match trainable weights to within one percent. The latter two always
start identically and differ only in how they combine past evidence.

| Size | Original width | Retrieval width | Projection | Original weights | Each retrieval model |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 48 | 41 | 16 | 4,058 | 4,073 |
| Medium | 208 | 193 | 32 | 49,818 | 49,913 |
| Large | 512 | 480 | 64 | 277,818 | 276,602 |
| Largest | 1,024 | 960 | 128 | 1,079,610 | 1,075,130 |

1. **Reproduce the schedule on the GPU.** Train the three small models
   on 4,096 visits with eight passes at batch size 32. Track differences
   from the previous double-precision CPU visits. Check loss and gradients
   directly on both devices. A finite precision change can alter both
   optimizer trajectories and a controller's actions over 20 seconds.
2. **Replace repeats with fresh experience.** Train the same three on
   32,768 visits with one pass at batch size 32. The first 4,096 visits
   are exactly the earlier data. This changes sample diversity and the
   order of the examples, keeping examples processed and updates fixed.
3. **Scale the work per update.** Use 32,768 visits for all twelve models,
   batch size 256, eight passes. Each fit sees 2,097,152 pairs in 8,192
   updates. Compare sizes on identical training examples and orders.
   Compare against the one-pass group separately. That contrast changes
   batch size and the number of examples processed together.

All 18 settings have 8,192 updates per fit on six training seeds 340–345.
Match the parameter count and data schedule within each trio. Record the
GPU time separately. An equal number of updates need not cost the same.
A computation comparison uses measured training time and a separate
budget check. No extra inference search or individual body rules are
allowed. Use ordinary 32-bit floating point on CUDA without reduced
precision matrix products. Export only numeric parameters to the existing
CPU controller. Always test **both** fixed eight and Adaptive 8/16 on each
of these 108 files. These methods are identical to the earlier options.
The reward coefficients can adapt during a visit. The network stays frozen.

## Decision fixed before training

Apply the [same development rule](memory-protocol.md#what-justifies-further-testing)
to all 36 combinations. Use the same starts 44000–44023, seven equally
weighted bodies and the goal checks. The references remain **the original
double-precision fixed and adaptive** results. Higher mean reward at both
timings, at least four of six positive pairs on each, and a positive
combined advantage after omitting any one body must hold against both.
Use the same tie order as in [the earlier comparison](motion-protocol.md).
A different 32-bit training trajectory alone is not a scaling result.
Do not nominate the small original with the old schedule under either
feedback rule. A gain specifically attributed to capacity, extra distinct
visits or the mixing rule also has to hold against the matched control
at both timings. Report all fits and controls regardless.

If any candidate qualifies, commit one choice before a fresh comparison.
Reserve seeds 660–671 and starts 92000–92095. Use the [same transfer
checks](../round-6/history-protocol.md), including four additional bodies,
motor changes, moving goals and longer delays. Also test unannounced
changes and unchanged controls. Resample twelve paired training runs
20,000 times with `default_rng(7312)`. Require both timing means to rise
against both references with at least ten paired wins each, no increase
in any ordinary failure total and no consistent losses in the independent
checks. Separately time complete model decisions against the 80 ms
interval. Do not select an individual live file on the confirmation data.
Without a qualifier, keep the previous controller. A new measurement
does not overwrite [the exact-file decision](checkpoint-choice.md).
